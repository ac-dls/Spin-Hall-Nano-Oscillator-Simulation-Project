# Mini project
""" This work is a macrospin model of the Landau–Lifshitz–Gilbert equation with a damping-like spin–orbit torque (LLG-SOT). I am attempting at describing the magnetization as one vector (m), whose direction changes over time 
under the influence of these factors: magnetic fields, damping and spin-orbit torque """

#Libraries 
from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import matplotlib


# Constants 

E_CHARGE = 1.602176634e-19  # Coulomb
HBAR = 1.054571817E-34  # J s
MU_B = 9.2740100783e-24  # J/T (Bohr magneton)
MUO = 1.25663706212e-6  # T m/A (Vaccum permeability)

# Device Parameters 

@dataclass(frozen=True)

class Params:
    """ Defining a permalloy-like film (in plane) on a Pt heavy metal. The values I use here were taken from paper's 2 
    methods section"""

    Ms: float = 800e3  # Saturation mag [A/m]
    t_F: float = 5e-9  # Ferromag thickness [m]
    alpha: float = 0.01  # Gilbert damping 
    theta_SH: float = 0.1  # Spin Hall angle 
    Ku: float = 0.0  # Uniaxial perpendic anisotropy [J/m^3]
    B_ext: tuple = (0.1, 0.0, 0.0)  # Applied field [T]
    g: float = 2.0  # lande g factor

    @property
    def gamma(self) -> float:
        """Gyromag ratio gamma = g mu_B / hbar; in rad s^-1 T^-1"""
        return self.g * MU_B / HBAR

    @property
    def muO_Meff(self) -> float: 
        """Effective magnetization = muO*Ms - 2Ku/Ms"""
        return MUO * self.Ms - 2*self.Ku / self.Ms

    @property
    def B(self) -> float:
        """Magnitude of applied field; in T"""
        return float(np.linalg.norm(self.B_ext))


# Used fields and torques 

def B_DL_from_J(J: float, p: Params) -> float: 
    """ Damping-like SOT field B_DL from heavy-metal current density J [in A/m^2]"""
    return (HBAR / (2.0 * E_CHARGE)) * p.theta_SH * J / (p.Ms * p.t_F)

def J_from_B_DL(B_DL: float, p: Params) -> float: 
    """ Inverse of B_DL_from_J now"""
    return (2.0 * E_CHARGE / HBAR) * p.Ms * p.t_F * B_DL / p.theta_SH

def effective_field(m: np.array, p: Params) -> np.array: 
    """ Eff = B_ext - muO*Meff * m_z * z_hat """
    B = np.array(p.B_ext, dtype=float)
    B[2] -= p.muO_Meff * m[2]
    return B 

def llg_sot_rhs(m: np.array, p: Params, B_DL: float, sigma: np.array) -> np.ndarray:
    """ Right side dm/dt of the LLG equation with damping-like SOT"""
    B_eff = effective_field(m, p)
    mxB = np.cross(m, B_eff)                # Precision term here
    mxs = np.cross(m, sigma)
    pref = -p.gamma / (1.0 + p.alpha ** 2)
    return pref * (
        mxB+ p.alpha * np.cross(m, mxB)   # Gilbert damping
        + B_DL * (np.cross(m, mxs) - p.alpha * mxs)   # SOT, + its O(alpha) term
    )


# Time integration now 

@dataclass
class Trajectory: 
    t: np.ndarray   # (N,) time, in seconds
    m: np.ndarray   # (N, 3) unit vector components

def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)

def simulate(
        p: Params,
        mO: str,
        t_max: float,
        dt_out: float = 0.5e-12,
        B_DL: float = 0.0,
        sigma=(-1.0, 0.0, 0.0),
        rtol: float = 1e-10,
        atol: float = 1e-12,
        method: str = "DOP853",
) -> Trajectory:
    """Integrating the macrospin LLG-SOT eq from t=0 to t_max. 
    dt_out is the output sampling interval"""

    mO = unit(mO)
    sigma = unit(sigma)
    t_eval = np.arange(0.0, t_max + 0.5 * dt_out, dt_out)
    print("DEBUG: Entering solve_ivp...", flush=True)

    sol = solve_ivp(
        lambda t, m: llg_sot_rhs(m, p, B_DL, sigma),
        (0.0, t_max),
        mO,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    print("DEBUG: solve_ivp finished!", flush=True)
    
    if not sol.success: 
        raise RuntimeError(sol.message)
    return Trajectory(t=sol.t, m=sol.y.T)


# Analytic predictions (in-plane film, B_ext || x_hat,  sigma || +-x_hat)

def kittel_frequency(p: Params) -> float: 
    """f0 = gamma/(2pi) sqrt(B(B + muO Meff)), in Hz"""
    return p.gamma / (2 * np.pi) * np.sqrt(p.B * (p. B + p.muO_Meff))

def damping_rate(p: Params) -> float:
    """ AMplitude decay rate lambda = alpha gamma (B + MUo Meff/2, in 1/s) """
    return p.alpha * p.gamma * (p.B + 0.5 * p.muO_Meff)

def effective_rate(p: Params, B_DL: float, antidamping: bool = True) -> float: 
    """ lambda_eff = gamma [alpha (B + muO Meff / 2) -/+ B_DL], <0 means there is growth """
    s = -1.0 if antidamping else 1.0
    return damping_rate(p) + s * p.gamma * B_DL

def critical_B_DL(p: Params) -> float:
    """Threshold B_DL,c = alpha (B + muO Meff / 2), in T] """
    return p.alpha * (p.B + 0.5 * p.muO_Meff)

def critical_J(p: Params) -> float: 
    """ Threshold current density J_c, in A/m^2 """
    return J_from_B_DL(critical_B_DL(p), p)


# Helpers for sygnal analysis 

def estimate_frequency(t: np.ndarray, y: np.ndarray) -> float: 
    """ Frequency from the interpolated positive-going zero crossings of y(t) """
    y = y - np.mean(y)
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(idx) < 3:
        raise ValueError("Not enough oscillation periods to estimate frequency, dude")
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    return 1.0 / np.mean(np.diff(tc))

def fit_decay_rate(t: np.ndarray, y: np.ndarray, min_peaks: int = 5) -> float: 
    """ Exponent decay rate lambda of the envelope of an oscillation y(t),
    Fits ln(peak height) vs  the time using parabolic-interpolated positive peaks,
    This returns lambda > 0 for decay and < 0 for growth """

    pk, _ = find_peaks(y)
    pk = pk[(pk > 0) & (pk < len(y) - 1)]
    y0, y1, y2 = y[pk - 1], y[pk], y[pk + 1]
    denom = y0 - 2 * y1 + y2
    delta = 0.5 * (y0 - y2)  / denom
    height = y1 - 0.25 * (y0 - y2) * delta
    tpk = t[pk] + delta * (t[1] - t[0])
    good = height > 0
    
    if good.sum() < min_peaks:
        raise ValueError("Not enough peaks to fir the envelope , dude")
    slope, _ = np.polyfit(tpk[good], np.log(height[good]), 1)
    return -slope


# Helpers before running the tests 

def _plot_decay(tr: Trajectory, p: Params, path: str) -> None:
    
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lam = damping_rate(p)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(tr.t * 1e9, tr.m[:, 1], lw=0.8, label="$m_y(t)$")
    a0 = np.max(np.abs(tr.m[:200, 1]))
    ax.plot(tr.t * 1e9, a0 * np.exp(-lam * tr.t), "r--", label=r"$A_0 e^{-\lambda t}$ (analytic)")
    ax.set_xlabel("t (ns)"); ax.set_ylabel("$m_y$"); ax.legend(); fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def _plot_threshold(fracs, lam, p: Params, path: str) -> None:
    
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(fracs, lam * 1e-9, "o", label="simulation")
    x = np.linspace(0, 1.1, 50)
    ax.plot(x, [effective_rate(p, f * critical_B_DL(p)) * 1e-9 for f in x], "r-", label="analytic")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(r"$B_{DL}/B_{DL,c}$"); ax.set_ylabel(r"$\lambda_{eff}$ (ns$^{-1}$)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_trajectory(tr: Trajectory, path: str, title: str = "") -> None:
    
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, lab in enumerate(("$m_x$", "$m_y$", "$m_z$")):
        axs[0].plot(tr.t * 1e9, tr.m[:, k], lw=0.7, label=lab)
    axs[0].set_xlabel("t (ns)"); axs[0].legend(); axs[0].set_title(title)
    axs[1].plot(tr.m[:, 1], tr.m[:, 2], lw=0.5)
    axs[1].set_xlabel("$m_y$"); axs[1].set_ylabel("$m_z$"); axs[1].set_aspect("equal")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# Time to run a few tests

def _report(name: str, value: float, ref: float, tol: float) -> bool:
    rel = abs(value - ref) / abs(ref)
    ok = rel < tol
    print(f"  {name:<34s} sim = {value:.6g}   ref = {ref:.6g}   rel.err = {rel:.2e}   "
          f"[{'PASS' if ok else 'FAIL'}]")
    return ok

def _small_kick(theta0: float = 0.02):
    """Small initial tilt away from +x (linear regime)."""
    return (np.cos(theta0), np.sin(theta0), 0.0)

def test_1_norm(p: Params) -> bool:
    print("Test 1: |m| conservation")
    tr = simulate(p, _small_kick(0.5), 5e-9, B_DL=0.3 * critical_B_DL(p))
    err = np.max(np.abs(np.linalg.norm(tr.m, axis=1) - 1.0))
    ok = err < 1e-8
    print(f" max | |m| - 1 | = {err:.2e}   [{'PASS' if ok else 'FAIL'}]")
    return ok

def test_2_kittel(p: Params, outdir: str | None = None) -> bool: 
    print("Test 2: Kittel Frequency (alpha = 0, B_DL = 0)")
    p0 = Params(**{**p.__dict__, "alpha": 0.0})
    tr = simulate(p0, _small_kick(0.01), 5e-9)
    f_sim = estimate_frequency(tr.t, tr.m[:, 1])
    return _report(f"f0 [Hz]", f_sim, kittel_frequency(p0), 1e-3)

def test_3_damping(p: Params, outdir: str | None = None) -> bool:
    print("Test 3: Gilbert damping rate (B_DL = 0)")
    tr = simulate(p, _small_kick(0.02), 5e-9)
    lam = fit_decay_rate(tr.t, tr.m[:, 1])
    ok = _report("lambda [1/s]", lam, damping_rate(p), 2e-2)
    if outdir:
        _plot_decay(tr, p, os.path.join(outdir, "test3_damping.png"))
    return ok

def test_4_sign(p: Params, frac: float = 0.5) -> bool:
    print("Test 4: SOT sign test - bellow the threshold")
    B_DL = frac * critical_B_DL(p)
    ok_all = True
    for sgn, anti in ((-1.0, True,), (+1.0, False)):
        tr = simulate(p, _small_kick(0.02), 5e-9, B_DL=B_DL, sigma=(sgn, 0, 
0))
        lam = fit_decay_rate(tr.t, tr.m[:, 1])
        label = f"sigma = {sgn:+.0f} x ({'anti-damping' if anti else 'extra damping'})"
        ok_all &= _report(label, lam, effective_rate(p, B_DL, anti), 3e-2)
    return ok_all

def test_5_threshold(p: Params, outdir: str | None = None) -> bool:
    """Scan B_DL / B_DL,c: measure the growth/decay rate; the zero crossing is the threshold."""
    print("Test 5: threshold from the zero of the effective damping rate")
    Bc = critical_B_DL(p)
    fracs = np.array([0.0, 0.25, 0.5, 0.75, 0.9])
    lam = []
    for f in fracs:
        tr = simulate(p, _small_kick(0.01), 8e-9, B_DL=f * Bc, sigma=(-1, 0, 0))
        lam.append(fit_decay_rate(tr.t, tr.m[:, 1]))
    lam = np.array(lam)
    slope, intercept = np.polyfit(fracs, lam, 1)
    frac_zero = -intercept / slope
    ok = _report("B_DL,c / B_DL,c(analytic)", frac_zero, 1.0, 2e-2)
    if outdir:
        _plot_threshold(fracs, lam, p, os.path.join(outdir, "test5_threshold.png"))
    return ok


def run_above_threshold(p: Params, factor: float = 1.2, t_max: float = 100e-9,
                        sigma=(-1.0, 0.0, 0.0)) -> Trajectory:
    """Exploratory run above threshold (NOT a pass/fail test).

    Needs a long window: growth from a small kick takes ~ln(1/theta0)/(gamma*(B_DL-B_DLc))
    and the trajectory must settle before reading off amplitude or frequency.
    """
    return simulate(p, _small_kick(0.01), t_max, dt_out=1e-12,
                    B_DL=factor * critical_B_DL(p), sigma=sigma)


def scan_above_threshold(p: Params, factors, t_max: float = 100e-9, tail: int = 30000):
    """For each B_DL/B_DL,c in `factors`, run and characterise the late-time state.

    Returns a list of dicts with: factor, mean m_x, mean peak of m_y, std of those
    peaks (~0 => periodic limit cycle, large => still in transient / irregular), and
    the oscillation frequency [Hz]. Always plot the trajectory before trusting these.
    """
    out = []
    for fac in factors:
        tr = run_above_threshold(p, factor=fac, t_max=t_max)
        y = tr.m[-tail:, 1]
        pk, _ = find_peaks(y)
        f = estimate_frequency(tr.t[-tail:], y) if len(pk) > 3 else np.nan
        out.append(dict(factor=fac, mx=tr.m[-tail:, 0].mean(),
                        my_peak=y[pk].mean() if len(pk) else np.nan,
                        my_peak_std=y[pk].std() if len(pk) else np.nan, f=f))
    return out


# Main goes here

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures", help="where to save figures")
    ap.add_argument("--above", type=float, default=None,
                    help="also run an exploratory simulation at this multiple of B_DL,c (e.g. 1.2)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    p = Params()
    print("Parameters:")
    print(f"  muO*Meff = {p.muO_Meff:.4f} T,  B = {p.B:.3f} T,  gamma = {p.gamma:.5e} rad/s/T")
    print(f"  f0 (Kittel)  = {kittel_frequency(p)/1e9:.4f} GHz")
    print(f"  lambda       = {damping_rate(p)/1e9:.4f} 1/ns  (tau = {1e9/damping_rate(p):.3f} ns)")
    print(f"  B_DL,c       = {critical_B_DL(p)*1e3:.3f} mT,   J_c = {critical_J(p):.3e} A/m^2\n")

    results = [
        test_1_norm(p),
        test_2_kittel(p),
        test_3_damping(p, args.outdir),
        test_4_sign(p),
        test_5_threshold(p, args.outdir),
    ]
    print(f"\n{sum(results)}/{len(results)} tests passed")

    if args.above is not None:
        tr = run_above_threshold(p, factor=args.above)
        plot_trajectory(tr, os.path.join(args.outdir, "above_threshold.png"),
                        title=f"B_DL = {args.above:.2f} B_DL,c")
        print(f"Exploratory run saved. Final m = {np.round(tr.m[-1], 3)}")


if __name__ == "__main__":
    main()


print("Done, dude!")
