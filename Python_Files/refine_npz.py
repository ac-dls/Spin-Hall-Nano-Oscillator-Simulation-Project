"""Refined peak frequencies from the l1_linear.npz files (no torch / magnum.np needed).
Usage:  python refine_npz.py fig_dx7p5\\l1_linear.npz fig_dx5\\l1_linear.npz figures_dx4\\l1_linear.npz
Method: log-parabola interpolation around each FFT peak (error ~0.01-0.02 GHz for isolated peaks)."""
import sys
import numpy as np
from scipy.signal import find_peaks


def refine_peak(f, P, k):
    if k <= 0 or k >= len(P) - 1:
        return f[k]
    y0, y1, y2 = np.log(P[k - 1:k + 2] + 1e-30)
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return f[k] + d * (f[1] - f[0])


for path in sys.argv[1:]:
    d = np.load(path)
    f, P = d["f"], d["P"]
    sel = f >= 0.3e9
    pk, _ = find_peaks(P[sel], prominence=0.02 * P[sel].max())
    idx = np.where(sel)[0][pk]
    top = np.sort(idx[np.argsort(P[idx])[::-1]][:4])
    print(f"{path}   (grid step {(f[1]-f[0])*1e-6:.0f} MHz)")
    for k in top:
        print(f"   {refine_peak(f, P, k)/1e9:7.3f} GHz   (grid {f[k]/1e9:6.3f})   rel. power {P[k]/P.max():.2f}")
