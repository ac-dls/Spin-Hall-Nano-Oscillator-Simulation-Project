# Spin Hall Nano-Oscillator Simulation Project

This project is a small, layered simulation of a spin Hall nano-oscillator (SHNO), written in Python and run on CPU using magnum.np. It goes from a single-spin (macrospin) model to a micromagnetic nano-constriction, adds spectral and mode analysis, and ends with a simple forward model of a micro-focused Brillouin light scattering (BLS) measurement.

I built it as a learning project to understand how spin-orbit torque drives auto-oscillations, and to find out, by checking every layer against known limits, where the model can and cannot be trusted. It is not a prediction for a specific device (see [Limitations](#limitations)).

**Explanation video:** https://drive.google.com/file/d/1dY4w_35cVWK0z1u-EG11r-pV-hJPlz0n/view?usp=drive_link

## What is in the project

| Layer | What it does | File |
| --- | --- | --- |
| 0. Macrospin | Landau-Lifshitz-Gilbert equation with a damping-like spin-orbit torque. Analytic checks of damping decay, threshold and torque sign | `Micromag_SH1.py` |
| 1. Micromagnetic constriction | NiFe/Pt bow-tie nano-constriction in [magnum.np](https://www.nature.com/articles/s41598-023-39192-5), with a 2D Laplace current map and absorbing ends. Modes: `geometry`, `film`, `bench`, `linear`, `sot` | `Micromag_L1.py` |
| 2. Spectra and mode maps | FFT of the recorded magnetization, spatial mode maps and a phase map | inside `Micromag_L1.py` |
| 3. BLS forward model | Mode power blurred with a 360 nm Gaussian, roughly a micro-focused laser spot | inside `Micromag_L1.py` |
| Helper | Refined peak frequencies from saved `l1_linear.npz` files (no PyTorch needed) | `refine_npz.py` |

Each layer was checked before the next one used it, and the same torque term is reused throughout.

## The model in brief

- **Device:** bow-tie constriction, 22 degree opening, 150 nm wide at the neck, 1200 nm long, NiFe (5 nm) under Pt (5 nm).
- **Current:** not assumed uniform. A 2D Laplace equation is solved on the same shape, so the current concentrates in the neck. The map is normalized per 1 mA.
- **Ends:** graded damping (up to 0.5 over 150 nm) absorbs spin waves instead of reflecting them.
- **Constriction width:** always an exact whole number of cells, so that changing the mesh never changes the geometry.
- **Parameters (film set A):**

| Quantity | Value |
| --- | --- |
| Saturation magnetization | 800 kA/m (assumed, not measured) |
| Exchange stiffness | 10 pJ/m |
| Gilbert damping | 0.0215 |
| gamma / 2 pi | 28.3 GHz/T |
| Damping-like torque efficiency | 0.085 |
| Effective field mu0 Meff | 0.80 T |
| Applied field | 30 mT along y (parallel to the spin polarization) |
| Current share in Pt | 0.672 |
| Uniform (Kittel) mode | 4.466 GHz |

## Main results

- **Layer 0:** the macrospin growth rate falls linearly with the normalized torque and crosses zero at the analytic threshold. The micromagnetic code, run on a uniform film, agrees with the macrospin analytics within about 0.5 percent.
- **Convergence:** the edge mode converges at second order in cell size toward about 3.29 GHz (full-length device). The 5 nm production mesh gives 2.93 GHz, about 11 percent below that limit, so absolute frequencies are good to roughly ten percent.
- **Threshold:** growth rates of -0.070, +0.248 and +0.549 per ns at 1.2, 1.6 and 2.0 mA give a threshold of about 1.29 mA. The macrospin estimate with the average current density is 1.48 mA.
- **Auto-oscillation at 2.0 mA:** the amplitude grows for about 12 ns, then saturates near 2.8 GHz, with harmonics. The oscillation sits in two lobes at the edges of the neck, about 150 nm apart.
- **Phase:** the two lobes differ in phase by about -77 degrees. This comes from one run with one seed, so it is a question to test, not a result.
- **BLS-like map:** with a 360 nm spot, the two lobes merge into one bright region.

## Figures

Figures are in the `figures/` folder (adjust the paths if yours differ).

![Geometry, current density and graded damping](figures/l1_geometry.png)
![Edge-mode convergence](figures/edge_mode_convergence.png)
![Threshold](figures/sot_threshold.png)
![Mode map and BLS-like map](figures/l1_sot_mode.png)
![Phase map](figures/l1_sot_phase.png)

## Requirements

- Python 3
- numpy, scipy, matplotlib
- PyTorch (CPU build) and [magnum.np](https://gitlab.com/magnum.np/magnum.np) 2.2.0

## How to run

Environment switches (set before running; on Windows PowerShell use `$env:NAME="value"`):

```
CUDA_DEVICE=-1             # force CPU
TORCHDYNAMO_DISABLE=1
KMP_DUPLICATE_LIB_OK=TRUE  # avoids an OpenMP duplicate-library error on Windows
```

Layer 1 needs a `--mode`:

```
python Micromag_L1.py --mode geometry                      # mask, current map, damping profile
python Micromag_L1.py --mode film                          # uniform-film check against macrospin
python Micromag_L1.py --mode bench                         # timing estimate for the chosen mesh
python Micromag_L1.py --mode linear --dx-nm 5              # ring-down: linear modes
python -u Micromag_L1.py --mode sot --dx-nm 5 --T-ns 16 --I-mA 2.0 --outdir s_dx5_phase
```

Useful options: `--dx-nm` (cell size), `--L-nm`, `--w-nc-nm`, `--opening-deg`, `--B-mT`, `--abs-nm`, `--T-ns`, `--I-mA` (one or several currents), `--outdir`. The cell size must give an even number of cells across the 150 nm neck (for example 7.5, 6.25, 5, 3.75, 3 or 2.5 nm).

A 5 nm, 16 ns run at one current takes on the order of 15 to 30 minutes on a laptop CPU.

To refine peak frequencies from saved data:

```
python refine_npz.py path/to/l1_linear.npz
```

## Limitations

- The saturation magnetization is assumed, and every frequency depends on it.
- There is no Oersted field from the current, and the temperature is 0 K (no thermal noise).
- The current map is 2D, with no thickness or interface effects.
- The 5 nm mesh underestimates the edge-mode frequency by about 11 percent. How the threshold changes with a finer mesh has not been tested.
- The phase offset comes from a single run with a single seed.
- Only the in-plane NiFe/Pt film was simulated. Nothing was compared with a measurement, and magnetoelastic effects are not modelled.

## Next steps

Add the Oersted field and thermal noise, repeat the phase test with other seeds, test the threshold on a finer mesh, run a perpendicular W/CoFeB/MgO stack, and compare the simulated maps with real micro-focused BLS data.

## References

1. F. Bruckner, S. Koraltan, C. Abert and D. Suess, [magnum.np: a PyTorch based GPU enhanced finite difference micromagnetic simulation framework for high level development and inverse design](https://www.nature.com/articles/s41598-023-39192-5), Scientific Reports 13, 12054 (2023).
2. A. A. Awad, P. Dürrenfeld, A. Houshang, M. Dvornik, E. Iacocca, R. K. Dumas and J. Åkerman, [Long-range mutual synchronization of spin Hall nano-oscillators](https://research.chalmers.se/en/publication/245137), Nature Physics 13, 292-299 (2017).
3. M. Dvornik, A. A. Awad and J. Åkerman, [On the origin of magnetization auto-oscillations in constriction-based spin Hall nano-oscillators](https://arxiv.org/abs/1702.04155), arXiv:1702.04155.
4. H. Mazraati et al., [Low operational current spin Hall nano-oscillators based on NiFe/W bilayers](https://ouci.dntb.gov.ua/works/4EEdv2N4), Applied Physics Letters 109 (24) (2016).
5. H. Fulara et al., [Spin-orbit torque-driven propagating spin waves](https://pmc.ncbi.nlm.nih.gov/articles/PMC6868678/), Science Advances 5 (9), eaax8467 (2019).
6. C. Kittel, Introduction to Solid State Physics, 8th ed., Wiley (2005).

## Author

Ana Carolina Dias de Lima dos Santos, M.Sc. in Nanotechnology Engineering, UFRJ/COPPE (Rio de Janeiro).
