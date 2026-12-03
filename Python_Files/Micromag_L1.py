# Mini project - Layer 1
""" This work is a macrospin model of the Landau–Lifshitz–Gilbert equation with a damping-like spin–orbit torque (LLG-SOT). I am attempting at describing the magnetization as one vector (m), whose direction changes over time 
under the influence of these factors: magnetic fields, damping and spin-orbit torque """

#Libraries 

from __future__ import annotations
import os
os.environ.setdefault("CUDA_DEVICE", "-1")          # gotta force CPU
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  
import argparse
import time
from dataclasses import dataclass
from types import SimpleNamespace
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter
import scipy.fft as sfft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Constants 

E_CHARGE = 1.602176634e-19   # Electric charge, C
HBAR = 1.054571817e-34       # Planck cte reduced, J s  ---- electron spinns carry angular momentum of hbar/2
MU0 = 1.25663706212e-6       # Vaccum permeability, T m / A


# Film parameters settings

@dataclass(frozen = True)

class FilmSet: 
    name: str
    Ms: float                     # Saturation magnetization
    A: float                      # exchange stiff
    alpha: float                  # Gilbert damping
    gamma_over_2pi: float         # gyromagnetic ratio / 2pi = precession freq per Tesla
    eta_damp: float               # damping torque efficiency = fraction of charge current that becomess spin current
    tF: float
    Ku: float
    t_hm: float
    share_fixed: float | None = None
    rho_hm: float | None = None
    rho_f: float | None = None
    source: str = ""

    @property
    def gamma(self) -> float: 
        return 2 * np.pi * self.gamma_over_2pi

    @property
    def mu0_Meff(self) -> float:
        return MU0 * self.Ms - 2 * self.Ku / self.Ms

    @property
    def exchange_length(self) -> float: 
        return np.sqrt(2 * self.A / (MU0 * self.Ms ** 2))

    @property
    def hm_share(self) -> float:
        if self.share_fixed is not None:
            return self.share_fixed
        g_hm = self.t_hm / self.rho_hm
        g_f = self.tF / self.rho_f
        return g_hm / (g_hm + g_f)


_MS_A = 800e3
SET_A = FilmSet(
    name="A (NiFe/Pt, in-plane)", Ms=_MS_A, A=10e-12, alpha=0.0215, 
    gamma_over_2pi=28.3e9,
    eta_damp=0.085, tF=5e-9, Ku=(MU0 * _MS_A - 0.80) * _MS_A / 2,   # chosen so mu0*Meff = 0.80 T
    t_hm=5e-9, rho_hm=44.0, rho_f=90.0,
    source="Assumed Ms (800 kA/m); Meff=0.80 T target, shares from resistivities 44 (Pt) / 90 (NiFe)")

SET_B = FilmSet(
    name="B (W/CoFeB/MgO, PMA)", Ms=1050e3, A=19e-12, alpha=0.025, gamma_over_2pi=29.1e9,
    eta_damp=0.6, tF=1.4e-9, Ku=645e3, t_hm=5e-9, share_fixed=0.5,
    source="hm_share=0.5 is temporary, I did not source this from the paper")


# Geometry and current map (my attempt at not using comsol for now)

def bowtie_mask(L, W, dx, w_nc, opening_deg):
    """Bow-tie: half-width(x) = w_eff/2 + |x| tan(opening/2). nx, ny are even and the
    constriction width is a whole, even number of cells: w_eff = n_c*dx."""
    nx = 2 * int(round(L / (2 * dx)))
    ny = 2 * int(round(W / (2 * dx)))
    w_eff = 2 * int(round(w_nc / (2 * dx))) * dx
    x = (np.arange(nx) + 0.5) * dx - nx * dx / 2
    y = (np.arange(ny) + 0.5) * dx - ny * dx / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    hw = w_eff / 2 + np.abs(X) * np.tan(np.radians(opening_deg / 2))
    mask = np.abs(Y) <= hw
    rows = np.where(mask.any(axis=0))[0]
    return mask[:, rows.min(): rows.max() + 1]

def _grad(phi, mask, axis, dx): 
    """ Finitte-difference gradient inside the mask - central or one sided at the boundary"""
    
    fwd = np.roll(mask, -1, axis)
    bwd = np.roll(mask, 1, axis)
    sl = [slice(None), slice(None)]
    sl[axis] = -1
    fwd[tuple(sl)] = False
    sl[axis] = 0
    bwd[tuple(sl)] = False
    fwd &= mask
    bwd &= mask
    p, m_ = np.roll(phi, -1, axis), np.roll(phi, 1, axis)
    g = np.where(fwd & bwd, (p - m_) / 2, 0.0)
    g = np.where(fwd & ~bwd, p - phi, g)
    g = np.where(bwd & ~fwd, phi - m_, g)
    return g / dx

def solve_current(mask, dx, t_hm):
    """ Using the Laplace solve for the potential in the mask (left end = 1, right end = 0, with insulating sides
    This returns Jx, Jy in A/m^2 for 1 A of totalç current flowing in the heavy metal (thickness t_hm) """

    nx, ny = mask.shape 
    N = int(mask.sum())
    idx = -np.ones(mask.shape, dtype=int)
    idx[mask] = np.arange(N)
    ii, jj = np.nonzero(mask)
    me = idx[ii, jj]
    deg = np.zeros(N)
    R, C = [], []
    
    for di, dj in ((1, 0), (-1, 0), (0,1), (0, -1)):
        i2, j2 = ii + di, jj + dj
        inside = (i2 >= 0) & (i2 < nx) & (j2 >= 0) & (j2 < ny)
        ok = np.zeros_like(inside)
        ok[inside] = mask[i2[inside], j2[inside]]
        R.append(me[ok])
        C.append(idx[i2[ok], j2[ok]])
        deg[me[ok]] += 1
    R, C = np.concatenate(R), np.concatenate(C)
    K = sparse.coo_matrix((-np.ones(len(R)), (R, C)), shape=(N, N)) + sparse.diags(deg)
    K = K.tocsr()
    left = np.zeros(N, bool)
    right = np.zeros(N, bool)
    left[idx[0][mask[0]]] = True 
    right[idx[nx - 1][mask[nx - 1]]] = True
    fixed = left | right 
    phi = np.zeros(N)
    phi[left] = 1.0
    free = ~fixed
    rhs = -(K[:, np.where(fixed)[0]] @ phi[fixed])[free]
    phi[free] = spsolve(K[free][:, free].tocsc(), rhs)
    P = np.zeros(mask.shape)
    P[mask] = phi
    Jx = -_grad(P, mask, 0, dx) * mask
    Jy = -_grad(P, mask, 1, dx) * mask
    ic = nx // 2 
    I_raw = Jx[ic][mask[ic]].sum() * dx * t_hm   # current through the central cross-sec
    s = 1.0 / I_raw
    return Jx * s, Jy * s

def spin_polarization(Jx, Jy, mask):
    """ p = z_hat x J_hat = (-Jy, Jx, 0)/|J|  (default +y where there is no current) """

    Jm = np.hypot(Jx, Jy)
    p = np.zeros(mask.shape + (3,))
    p[..., 1] = 1.0
    ok = Jm > 1e-30
    p[ok, 0] = -Jy[ok] / Jm[ok]
    p[ok, 1] = Jx[ok] / Jm[ok]
    return p, Jm 

def graded_alpha(mask, dx, alpha, alpha_max, abs_nm):
    """ Quadratically increasing damping in the last abs_nm at both x-ends"""

    nx, ny = mask.shape
    x = (np.arange(nx) + 0.5) * dx
    d = np.minimum(x, nx * dx - x)
    ramp = np.clip((abs_nm * 1e-9 - d) / (abs_nm * 1e-9), 0, 1) ** 2
    a = alpha + (alpha_max - alpha) * ramp
    return np.repeat(a[:, None], ny, axis=1)

def field_vector(B_T, elev_deg, azim_deg):
    """ Elevation measured from the film plane, azimuth in plane from +x"""

    e, a = np.radians(elev_deg), np.radians(azim_deg)
    return B_T * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

# Analytic references (same formulas as Layer 0)

def kittel_f(fs, B):          # Hz, in-plane field
    return fs.gamma / (2 * np.pi) * np.sqrt(B * (B + fs.mu0_Meff))

def lam_gilbert(fs, B):       # 1/s
    return fs.alpha * fs.gamma * (B + 0.5 * fs.mu0_Meff) / (1 + fs.alpha ** 2)

def B_DLc(fs, B):             # T
    return fs.alpha * (B + 0.5 * fs.mu0_Meff)

def J_from_B_DL(fs, B_DL):    # A/m^2 in the heavy metal
    return (2 * E_CHARGE / HBAR) * fs.Ms * fs.tF * B_DL / fs.eta_damp


# Signal analysis (numpy only)

def estimate_frequency(t, y):
    y = y - np.mean(y)
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(idx) < 3:
        raise ValueError("not enough oscillation periods")
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    return 1.0 / np.mean(np.diff(tc))


def fit_decay_rate(t, y, min_peaks=5, min_rel=1e-3):
    """Envelope rate: >0 decay, <0 growth. Peaks below min_rel*max are ignored (numerical noise)."""
    pk, _ = find_peaks(y)
    pk = pk[(pk > 0) & (pk < len(y) - 1)]
    y0, y1, y2 = y[pk - 1], y[pk], y[pk + 1]
    denom = y0 - 2 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom
    height = y1 - 0.25 * (y0 - y2) * delta
    tpk = t[pk] + delta * (t[1] - t[0])
    good = (height > 0) & (height > min_rel * np.max(height))
    if good.sum() < min_peaks:
        raise ValueError("not enough peaks to fit the envelope")
    slope, _ = np.polyfit(tpk[good], np.log(height[good]), 1)
    return -slope


def mode_fft(t, rec, eq):
    """Hann-windowed FFT of the deviation from equilibrium. rec (nt,N,3), eq (N,3).
    Returns f (nf,), F (nf,N,3) complex."""
    dm = (rec - rec.mean(axis=0, keepdims=True)).astype(np.float32)
    w = np.hanning(len(t)).astype(np.float32)
    F = sfft.rfft(dm * w[:, None, None], axis=0)
    f = sfft.rfftfreq(len(t), t[1] - t[0])
    return f, F


def total_spectrum(F):
    return (np.abs(F) ** 2).sum(axis=(1, 2))


def top_peaks(f, P, n=3, fmin=0.3e9, prom=0.02):
    sel = f >= fmin
    pk, _ = find_peaks(P[sel], prominence=prom * P[sel].max())
    pk = pk[np.argsort(P[sel][pk])[::-1]][:n]
    return np.sort(np.where(sel)[0][pk])


def refine_peak(f, P, k):            # I placed this function here because the lowest mode is still falling outside the tolerance
    if k <= 0 or k >= len(P) - 1:
        return f[k]
    y0, y1, y2 = np.log(P[k - 1:k + 2] + 1e-30)
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return f[k] + d * (f[1] - f[0])

def to_grid(v, mask):
    g = np.full(mask.shape, np.nan)
    g[mask] = v
    return g


def band_power_map(F, f, f0, half_width, mask):
    """Dynamic-magnetisation power per cell integrated over [f0-hw, f0+hw] (the BLS detection band)."""
    sel = (f >= f0 - half_width) & (f <= f0 + half_width)
    if not sel.any():
        sel = np.zeros(len(f), bool)
        sel[np.argmin(np.abs(f - f0))] = True
    return to_grid((np.abs(F[sel]) ** 2).sum(axis=(0, 2)), mask)


def phase_map(F, k, mask):
    """Phase of the dominant dynamic component, relative to the cell of maximum amplitude."""
    c = np.argmax((np.abs(F[k]) ** 2).sum(axis=0))
    vec = F[k][:, c]
    ref = np.argmax(np.abs(vec))
    return to_grid(np.angle(vec * np.conj(vec[ref])), mask)


def bls_blur(power_grid, dx, fwhm_nm=360.0):
    """BLS forward model, spatial part: dynamic power convolved with the Gaussian laser spot.
    No hard wavevector cut-off (waves with k > 20 rad/um are detected in the group's papers)."""
    g = np.nan_to_num(power_grid, nan=0.0)
    return gaussian_filter(g, sigma=fwhm_nm * 1e-9 / 2.3548 / dx)


# magnum.np layer

def build_sim(fs, mask, dx, B_vec, alpha_map, Jx, Jy, *, pbc=(0, 0, 0),
              atol=1e-6, rtol=1e-6, cache_dir="demag_cache/", eta_field_ratio=0.0):
    import torch
    import magnumnp as mn
    from magnumnp.common import constants
    torch.set_default_dtype(torch.float64)
    constants.gamma = fs.gamma * MU0            # magnum.np: gamma*mu0 [m/(A s)], used with H in A/m

    nx, ny = mask.shape
    mesh = mn.Mesh((nx, ny, 1), (dx, dx, fs.tF), pbc=pbc)
    state = mn.State(mesh)
    T = lambda a: torch.as_tensor(np.asarray(a, dtype=float))
    msk = mask.astype(float)

    p, Jmag = spin_polarization(Jx, Jy, mask)
    state.material["Ms"] = T(fs.Ms * msk[:, :, None])
    state.material["A"] = T(fs.A * msk[:, :, None])
    state.material["Ku"] = T(fs.Ku * msk[:, :, None])
    state.material["Ku_axis"] = state.Constant([0.0, 0.0, 1.0])
    state.material["alpha"] = T(alpha_map[:, :, None])
    state.material["eta_damp"] = fs.eta_damp
    state.material["eta_field"] = fs.eta_damp * eta_field_ratio
    state.material["d"] = fs.tF
    state.material["p"] = T(p[:, :, None, :])
    state.material["je"] = T(np.zeros((nx, ny, 1)))

    demag = mn.DemagField(cache_dir=cache_dir)
    exchange = mn.ExchangeField()
    aniso = mn.UniaxialAnisotropyField()
    static = mn.ExternalField((np.asarray(B_vec) / MU0).tolist())
    pulse = dict(amp=0.0, t0=20e-12, sigma=5e-12, dir=np.array([0.0, 0.0, 1.0]))

    def pulse_h(st):
        t = float(st.t)
        a = pulse["amp"] * np.exp(-0.5 * ((t - pulse["t0"]) / pulse["sigma"]) ** 2)
        return (a * pulse["dir"]).tolist()

    pulse_term = mn.ExternalField(pulse_h)
    sot = mn.SpinOrbitTorque()
    llg = mn.LLGSolver([demag, exchange, aniso, static, pulse_term, sot], atol=atol, rtol=rtol)
    return SimpleNamespace(state=state, llg=llg, pulse=pulse, mask=mask, fs=fs, Jmag=Jmag,
                           torch=torch, nx=nx, ny=ny)


def set_m(sim, m_cells):
    """m_cells: (N,3) values for the magnetic cells, zero vector elsewhere."""
    m = np.zeros((sim.nx, sim.ny, 1, 3))
    m[sim.mask] = m_cells[:, None, :]
    sim.state.m = sim.torch.as_tensor(m)


def set_uniform_m(sim, direction):
    d = np.asarray(direction, float)
    set_m(sim, np.tile(d / np.linalg.norm(d), (int(sim.mask.sum()), 1)))


def m_cells(sim):
    return sim.state.m.detach().cpu().numpy()[:, :, 0, :][sim.mask]


def set_current(sim, I_total_A):
    """ Setting the heavy-metal current: je(x,y) = |J_per_A| * I_total * share (A/m^2)"""
    je = sim.Jmag * I_total_A * sim.fs.hm_share
    sim.state.material["je"] = sim.torch.as_tensor(je[:, :, None])


def relax(sim, maxiter=4000, dm_tol=1.0):
    ok = sim.llg.relax(sim.state, maxiter=maxiter, dm_tol=dm_tol)
    if not ok:
        print("  [CAREFUL] relax did not reach dm_tol. Continuing from the last state")
    m = m_cells(sim)
    print("equilibrium <m> =", m.mean(axis=0).round(4))
    return m


def run_record(sim, T, dt_out, label=""):
    nt = int(round(T / dt_out)) + 1
    rec = np.zeros((nt, int(sim.mask.sum()), 3), dtype=np.float32)
    t = np.zeros(nt)
    rec[0] = m_cells(sim)
    t0w = time.time()
    for k in range(1, nt):
        sim.llg.step(sim.state, dt_out)
        rec[k] = m_cells(sim)
        t[k] = float(sim.state.t)
        if k % max(1, nt // 10) == 0:
            print(f"  {label} {100 * k / nt:3.0f}%  t = {t[k] * 1e9:6.2f} ns   wall {time.time() - t0w:6.1f} s", flush=True)
    return t, rec


# Mode implementations

def common_setup(args):
    fs = SET_A if args.set.upper() == "A" else SET_B
    B = args.B_mT * 1e-3 if args.B_mT is not None else (0.03 if fs is SET_A else 0.4)
    elev, azim = (args.elev_deg, args.azim_deg)
    B_vec = field_vector(B, elev, azim)
    dx = args.dx_nm * 1e-9
    mask = bowtie_mask(args.L_nm * 1e-9, args.W_nm * 1e-9, dx, args.w_nc_nm * 1e-9, args.opening_deg)
    Jx, Jy = solve_current(mask, dx, fs.t_hm)
    alpha_map = graded_alpha(mask, dx, fs.alpha, args.alpha_max, args.abs_nm)
    return fs, B, B_vec, dx, mask, Jx, Jy, alpha_map


def print_header(fs, B, dx, mask, Jx, Jy):
    nx, ny = mask.shape
    ic = nx // 2
    Jc = np.hypot(Jx, Jy)[ic][mask[ic]].mean() * fs.hm_share     # A/m^2 per 1 A total current
    print(f"Film set {fs.name}\n  {fs.source}")
    print(f"  Ms={fs.Ms/1e3:.0f} kA/m  A={fs.A*1e12:.1f} pJ/m  alpha={fs.alpha}  gamma/2pi={fs.gamma_over_2pi/1e9:.1f} GHz/T"
          f"  mu0Meff={fs.mu0_Meff:.3f} T  eta_damp={fs.eta_damp}  tF={fs.tF*1e9:.1f} nm")
    print(f"  exchange length = {fs.exchange_length*1e9:.1f} nm, cell = {dx*1e9:.1f} nm; heavy-metal share = {fs.hm_share:.3f}")
    print(f"  mesh {nx} x {ny} x 1, magnetic cells = {int(mask.sum())}")
    print(f"  constriction width (central column) = {mask[ic].sum() * dx * 1e9:.1f} nm")
    print(f"  mean |J| in Pt at the constriction = {Jc*1e-3:.3e} A/m^2 per 1 mA total (share applied)")
    print(f"  Kittel f0 (uniform film, in-plane) = {kittel_f(fs, B)/1e9:.3f} GHz at {B*1e3:.0f} mT"
          if fs is SET_A else f"  field = {B*1e3:.0f} mT (PMA: no simple Kittel formula)")
    if fs is SET_A:
        Jcrit = J_from_B_DL(fs, B_DLc(fs, B))
        print(f"  macrospin threshold J_c = {Jcrit:.3e} A/m^2 -> I_c ~ {Jcrit/Jc*1e3:.2f} mA "
              f"(mean-J estimate; the real value is usually higher: edges, exchange stiffness)")


def mode_geometry(args):
    fs, B, B_vec, dx, mask, Jx, Jy, amap = common_setup(args)
    print_header(fs, B, dx, mask, Jx, Jy)
    p, Jm = spin_polarization(Jx, Jy, mask)
    nx, ny = mask.shape
    ext = [0, nx * dx * 1e9, 0, ny * dx * 1e9]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].imshow(mask.T, origin="lower", extent=ext, cmap="gray_r")
    ax[0].set_title("magnetic mask")
    im = ax[1].imshow(np.where(mask, Jm * fs.hm_share * 1e-3 / 1e9, np.nan).T, origin="lower", extent=ext, cmap="inferno")
    plt.colorbar(im, ax=ax[1], label="|J| (1e9 A/m$^2$ per 1 mA)")
    sk = (slice(None, None, 4), slice(None, None, 3))
    X, Y = np.meshgrid((np.arange(nx) + .5) * dx * 1e9, (np.arange(ny) + .5) * dx * 1e9, indexing="ij")
    ax[1].quiver(X[sk], Y[sk], Jx[sk], Jy[sk], color="w", scale=None)
    ax[1].set_title("current density (Pt)")
    im = ax[2].imshow(amap.T, origin="lower", extent=ext, cmap="viridis")
    plt.colorbar(im, ax=ax[2], label="alpha")
    ax[2].set_title("graded damping")
    for a in ax:
        a.set_xlabel("x (nm)"); a.set_ylabel("y (nm)")
    os.makedirs(args.outdir, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "l1_geometry.png"), dpi=150)
    print("saved", os.path.join(args.outdir, "l1_geometry.png"))


def mode_bench(args):
    fs, B, B_vec, dx, mask, Jx, Jy, amap = common_setup(args)
    print_header(fs, B, dx, mask, Jx, Jy)
    sim = build_sim(fs, mask, dx, B_vec, amap, Jx, Jy, atol=args.tol, rtol=args.tol)
    set_uniform_m(sim, B_vec + 1e-3 * np.array([1.0, 0, 1.0]) * np.linalg.norm(B_vec))
    tw = time.time()
    eq = relax(sim)
    print(f"relax: {time.time()-tw:.1f} s;  <m> = {eq.mean(axis=0).round(3)}")
    tw = time.time()
    sim.pulse["amp"] = args.pulse_mT * 1e-3 / MU0
    t, rec = run_record(sim, 0.1e-9, 10e-12, "bench")
    wall = time.time() - tw
    nrm = np.linalg.norm(rec, axis=2)
    print(f"0.1 ns took {wall:.1f} s  -> estimate for 6 ns: {wall*60/60:.0f} s, for 30 ns: {wall*300/60:.1f} min")
    print(f"|m| range: {nrm.min():.6f} .. {nrm.max():.6f}   NaN: {np.isnan(rec).any()}")
    print("OK" if (not np.isnan(rec).any() and abs(nrm.max() - 1) < 1e-6) else "CHECK: problem")


def mode_film(args):
    """Uniform periodic film vs analytics: validates magnum.np units, gamma, sign of the SOT."""
    fs = SET_A if args.set.upper() == "A" else SET_B
    if fs is not SET_A:
        print("film benchmark only meaningful for set A (in-plane film)"); return
    B = (args.B_mT if args.B_mT is not None else 30.0) * 1e-3
    n = 16
    dx = 8e-9
    mask = np.ones((n, n), bool)
    ones = np.ones((n, n))
    sim = build_sim(fs, mask, dx, np.array([0, B, 0]), fs.alpha * ones, ones * 0, ones * 0,
                    pbc=(10, 10, 0), atol=args.tol, rtol=args.tol)
    sim.Jmag = ones      # uniform: J = 1 A/m^2 * scale; we set je directly below
    B_dlc = B_DLc(fs, B)
    je_c = J_from_B_DL(fs, B_dlc)
    th = 0.02
    dt, T = 5e-12, 3e-9
    print(f"Kittel (analytic) {kittel_f(fs,B)/1e9:.4f} GHz   lambda {lam_gilbert(fs,B)/1e9:.4f} 1/ns   "
          f"B_DL,c {B_dlc*1e3:.3f} mT   J_c {je_c:.3e} A/m^2")
    res = {}
    for label, frac, psign in (("frac=0", 0.0, +1), ("frac=+0.5 (p || m: anti-damping)", 0.5, +1),
                               ("frac=+0.9", 0.9, +1), ("frac=-0.5 (p anti || m: extra damping)", 0.5, -1)):
        sim.state.material["p"] = sim.torch.as_tensor(np.tile([0, psign, 0.0], (n, n, 1, 1)).astype(float))
        sim.state.material["je"] = sim.torch.as_tensor(np.full((n, n, 1), frac * je_c))
        set_uniform_m(sim, [0, np.cos(th), np.sin(th)])
        sim.state.t = 0.0
        t, rec = run_record(sim, T, dt, label)
        mz = rec[:, :, 2].mean(axis=1)
        res[label] = (estimate_frequency(t, mz), fit_decay_rate(t, mz), frac * psign)
    lam0 = lam_gilbert(fs, B)
    f0 = res["frac=0"][0]
    print("\nResults (rel. error vs analytic; expect ~1% from finite cells / periodic images):")
    print(f"  Kittel   sim {f0/1e9:.4f} GHz  ref {kittel_f(fs,B)/1e9:.4f}  err {abs(f0-kittel_f(fs,B))/kittel_f(fs,B):.2e}")
    for lab, (f, lam, fr) in res.items():
        ref = lam0 * (1 - fr)
        print(f"  {lab:<42s} lambda sim {lam/1e9:+.4f} 1/ns  ref {ref/1e9:+.4f}  err {abs(lam-ref)/abs(ref):.2e}")
    fr = np.array([0.0, 0.5, 0.9]); lm = np.array([res["frac=0"][1], res["frac=+0.5 (p || m: anti-damping)"][1], res["frac=+0.9"][1]])
    s, c = np.polyfit(fr, lm, 1)
    print(f"  threshold (zero of lambda_eff) at {-c/s:.3f} x B_DL,c(analytic)   [should be ~1.00]")
    print("  If frac=+0.5 gives GROWTH-like (smaller) lambda as above -> sign convention p || m = anti-damping is right.")


def mode_linear(args):
    fs, B, B_vec, dx, mask, Jx, Jy, amap = common_setup(args)
    print_header(fs, B, dx, mask, Jx, Jy)
    sim = build_sim(fs, mask, dx, B_vec, amap, Jx, Jy, atol=args.tol, rtol=args.tol)
    set_uniform_m(sim, B_vec + 1e-3 * np.array([1.0, 0, 1.0]) * np.linalg.norm(B_vec))
    eq = relax(sim)
    sim.state.t = 0.0
    sim.pulse["amp"] = args.pulse_mT * 1e-3 / MU0
    sim.pulse["dir"] = np.array({"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[args.pulse_dir], float)
    t, rec = run_record(sim, args.T_ns * 1e-9, args.dt_ps * 1e-12, "linear")
    print("max |m(T)-m(0)| =", np.abs(rec[-1] - rec[0]).max())
    f, F = mode_fft(t, rec, eq)
    P = total_spectrum(F)
    pk = top_peaks(f, P, n=3)
    print("\nSpectral peaks (frequency resolution = %.0f MHz, set by --T-ns):" % (1e-6 / (t[-1])))
    for k in pk:
        print(f"   {refine_peak(f, P, k)/1e9:.3f} GHz   rel. power {P[k]/P.max():.2f}")
    if fs is SET_A:
        print(f"   uniform-film Kittel: {kittel_f(fs,B)/1e9:.3f} GHz (edge/constriction modes sit BELOW it)")

    nx, ny = mask.shape
    ext = [0, nx * dx * 1e9, 0, ny * dx * 1e9]
    hw = 100e6
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(4, max(len(pk), 1), height_ratios=[1.1, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(f * 1e-9, P / P.max() + 1e-12); ax.set_xlim(0.5, 15)
    for k in pk:
        ax.axvline(f[k] * 1e-9, color="r", ls=":")
    ax.set_xlabel("f (GHz)"); ax.set_ylabel("power (norm.)"); ax.set_title("ring-down spectrum")
    lines = []
    for c, k in enumerate(pk):
        pw = band_power_map(F, f, f[k], hw, mask)
        bl = bls_blur(pw, dx, args.spot_nm) * mask
        a1 = fig.add_subplot(gs[1, c]); a1.imshow((pw / np.nanmax(pw)).T, origin="lower", extent=ext, cmap="inferno")
        a1.set_title(f"|m_dyn|$^2$  {f[k]/1e9:.2f} GHz"); a1.set_xlabel("x (nm)")
        a2 = fig.add_subplot(gs[2, c]); a2.imshow((bl / bl.max()).T, origin="lower", extent=ext, cmap="inferno")
        a2.set_title(f"BLS-like ({args.spot_nm:.0f} nm spot)"); a2.set_xlabel("x (nm)")
        iy = ny // 2
        lines.append((f[k], bl[:, iy] / bl.max()))
    a3 = fig.add_subplot(gs[3, :])
    xs = (np.arange(nx) + .5) * dx * 1e9
    for fk, ln in lines:
        a3.plot(xs, ln, label=f"{fk/1e9:.2f} GHz")
    a3.set_xlabel("x (nm) along the constriction"); a3.set_ylabel("BLS-like intensity"); a3.legend()
    os.makedirs(args.outdir, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "l1_linear_modes.png"), dpi=150)
    np.savez(os.path.join(args.outdir, "l1_linear.npz"), f=f, P=P, peaks=f[pk], mask=mask, dx=dx)
    print("saved figures/l1_linear_modes.png and l1_linear.npz")


def growth_rate(t, amp, a_max=0.02, smooth=50):
    a = np.convolve(amp, np.ones(smooth) / smooth, mode="same")
    i0 = int(np.argmin(a[smooth:int(0.8 * len(a))])) + smooth
    hit = np.where(a[i0:] > a_max)[0]
    i1 = min(i0 + (hit[0] if len(hit) else len(a)), len(a) - smooth)
    if i1 - i0 < 100:
        return np.nan
    return np.polyfit(t[i0:i1], np.log(a[i0:i1]), 1)[0]


def mode_sot(args):
    fs, B, B_vec, dx, mask, Jx, Jy, amap = common_setup(args)
    print_header(fs, B, dx, mask, Jx, Jy)
    sim = build_sim(fs, mask, dx, B_vec, amap, Jx, Jy, atol=args.tol, rtol=args.tol)
    rng = np.random.default_rng(1)
    Is = np.array(args.I_mA, float)
    out, lam, best = {}, [], None
    for I in Is:
        print(f"\n--- I = {I:.2f} mA ---")
        set_current(sim, I * 1e-3)
        set_uniform_m(sim, B_vec + 1e-3 * np.array([1.0, 0, 1.0]) * np.linalg.norm(B_vec))
        eq = relax(sim)
        mm = eq + 0.03 * rng.standard_normal(eq.shape)
        mm /= np.linalg.norm(mm, axis=1, keepdims=True)
        set_m(sim, mm)
        sim.state.t = 0.0
        t, rec = run_record(sim, args.T_ns * 1e-9, args.dt_ps * 1e-12, f"{I:.1f} mA")
        amp = np.sqrt(((rec - eq[None]) ** 2).sum(axis=2).mean(axis=1))
        lam.append(growth_rate(t, amp))
        n0 = int(0.6 * len(t))
        f, F = mode_fft(t[n0:] - t[n0], rec[n0:], eq)
        P = total_spectrum(F)
       
        for c, nm in enumerate("xyz"):                           # Adding this so I can explain the 7.48GHz mode (I can't call it an auto-oscill mode yet)
            Pc = (np.abs(F[:, :, c]) ** 2).sum(axis=1)
            k = np.argmax(np.where(f > 0.3e9, Pc, 0))
            print(f"   comp {nm}: peak {f[k]/1e9:.2f} GHz")
       
        pk = top_peaks(f, P, n=1)
        fpk = f[pk[0]] if len(pk) else np.nan
        print(f"  growth rate {lam[-1]*1e-9:+.3f} 1/ns, final rms amplitude {amp[-1]:.3f}, dominant f {fpk/1e9:.3f} GHz")
        out[I] = (t, amp, f, P)
        best = (I, t, rec, eq, f, F, P)
    lam = np.array(lam)
    ok = np.isfinite(lam)
    Ith = np.nan
    if ok.sum() >= 2:
        s, c = np.polyfit(Is[ok], lam[ok], 1)
        Ith = -c / s
        print(f"\nLinear fit of growth rate -> threshold ~ {Ith:.2f} mA "
              f"({'inside' if Is.min() <= Ith <= Is.max() else 'EXTRAPOLATED: widen the --I-mA range'} the scan)")
        print("  Published NiFe/Pt device threshold ~ 2 mA (different geometry, Ms, Oersted field: compare trends, not digits)")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for I, (t, amp, f, P) in out.items():
        ax[0].semilogy(t * 1e9, amp + 1e-6, label=f"{I:.1f} mA")
    ax[0].set_xlabel("t (ns)"); ax[0].set_ylabel("rms |dm|"); ax[0].legend(); ax[0].set_title("amplitude vs time")
    ax[1].plot(Is, lam * 1e-9, "o-"); ax[1].axhline(0, color="k", lw=.5)
    ax[1].set_xlabel("I (mA)"); ax[1].set_ylabel("growth rate (1/ns)"); ax[1].set_title("threshold = zero crossing")
    I, t, rec, eq, f, F, P = best
    ax[2].plot(f * 1e-9, P / P.max()); ax[2].set_xlim(0, 15)
    ax[2].set_xlabel("f (GHz)"); ax[2].set_title(f"spectrum, last 40% of run, {I:.1f} mA")
    os.makedirs(args.outdir, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "l1_sot_scan.png"), dpi=150)
    # auto-oscillation mode map at the highest current
    pk = top_peaks(f, P, n=1)
    if len(pk):
        pw = band_power_map(F, f, f[pk[0]], 100e6, mask)
        bl = bls_blur(pw, dx, args.spot_nm) * mask
        nx, ny = mask.shape
        ext = [0, nx * dx * 1e9, 0, ny * dx * 1e9]
        fig2, a = plt.subplots(1, 2, figsize=(10, 3.4))
        a[0].imshow((pw / np.nanmax(pw)).T, origin="lower", extent=ext, cmap="inferno"); a[0].set_title(f"auto-oscillation, {f[pk[0]]/1e9:.2f} GHz")
        a[1].imshow((bl / bl.max()).T, origin="lower", extent=ext, cmap="inferno"); a[1].set_title("BLS-like")
        fig2.tight_layout(); fig2.savefig(os.path.join(args.outdir, "l1_sot_mode.png"), dpi=150)
    np.savez(os.path.join(args.outdir, "l1_sot.npz"), I=Is, lam=lam, Ith=Ith)
    print("saved figures/l1_sot_scan.png, l1_sot_mode.png, l1_sot.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["geometry", "film", "bench", "linear", "sot"])
    ap.add_argument("--set", default="A", choices=["A", "B", "a", "b"])
    ap.add_argument("--L-nm", type=float, default=1200)
    ap.add_argument("--W-nm", type=float, default=800)
    ap.add_argument("--w-nc-nm", type=float, default=150)
    ap.add_argument("--opening-deg", type=float, default=22)
    ap.add_argument("--dx-nm", type=float, default=8)
    ap.add_argument("--B-mT", type=float, default=None, help="default 30 (A) or 400 (B)")
    ap.add_argument("--elev-deg", type=float, default=0.0, help="field angle measured from the film plane")
    ap.add_argument("--azim-deg", type=float, default=90.0, help="in-plane angle from +x (90 = along y, collinear with p)")
    ap.add_argument("--abs-nm", type=float, default=150)
    ap.add_argument("--alpha-max", type=float, default=0.5)
    ap.add_argument("--T-ns", type=float, default=6.0)
    ap.add_argument("--dt-ps", type=float, default=10.0)
    ap.add_argument("--pulse-mT", type=float, default=1.0)
    ap.add_argument("--pulse-dir", default="z", choices=["x", "y", "z"])
    ap.add_argument("--spot-nm", type=float, default=360.0)
    ap.add_argument("--I-mA", type=float, nargs="+", default=[1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    {"geometry": mode_geometry, "film": mode_film, "bench": mode_bench,
     "linear": mode_linear, "sot": mode_sot}[args.mode](args)


if __name__ == "__main__":
    main()


