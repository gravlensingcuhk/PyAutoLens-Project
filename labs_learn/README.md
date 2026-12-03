# The labs

Eight small programs, one per idea. Each prints a few numbers and saves a figure to `learn_output/`. They are the
fastest way to *see* what the text says: read the chapter, run the lab, change a number, run it again.

## Where to put them

Copy this `learn/` folder into the **project root**, next to `gw_lensing/` and `data/`:

```
PyAutoLens-Project/
    data/
    gw_lensing/
    learn/            <- here
```

Then run each from the project root, for example:

```bash
uv run python learn/01_lens_equation_sis.py
```

(They look for `gw_lensing/` themselves, so running from inside `learn/` also works.) Do not `git add learn/`: it is for
you, not for the repository.

## The labs

| lab | what you will see | needs | chapter |
| --- | --- | --- | --- |
| `01_lens_equation_sis.py` | the lens equation of the simplest lens solved by algebra and by a root finder; magnification and delay; a figure of the graphical solution | numpy, scipy, matplotlib, astropy | 1.6 |
| `02_newton_refinement.py` | Newton's method shrinking the error 1e-3 → 1e-9 → 1e-17; how a 0.5 mas position error becomes an hour of delay error | numpy, astropy | 3.8 |
| `03_magnification_is_an_area_ratio.py` | a colour-coded "L" traced through the real J18 lens: image areas equal \|μ\|, saddle images are mirror images | the project (autolens, `data/mock`) | 2.4, 2.6 |
| `04_arrival_time_landscape.py` | the arrival-time landscape of a toy lens; the matrix A at each flat spot tells minimum from saddle | numpy, matplotlib, astropy | 3.5-3.7 |
| `05_chirp_and_lensed_waveforms.py` | the chirp, its rising frequency, and the three Morse-phase copies; type II = −Hilbert transform | `gw_lensing/` | 4, 5.3 |
| `06_noise_snr_and_matched_filter.py` | detector noise curves, SNR, a check of the noise normalisation, the matched filter finding a signal at 40.000 s | `gw_lensing/` | 4.7, 6.2-6.5 |
| `07_toy_inference.py` | 2,000 simulated fits: amplitude scatter = 1/SNR, timing scatter = 1/(2π SNR f_rms), pulls | `gw_lensing/` | 6.8 |
| `08_nested_sampling_toy.py` | a 2-parameter nested sampler: live points close in on a peak; posterior and evidence match the exact answer | numpy, matplotlib | 6.11 |

Each lab runs in a few seconds.

## Things to try

* Lab 1: change `THETA_E` or the list of betas. What happens to the number of images when beta passes theta_E?
* Lab 2: change `CORE`. What does a smoother lens do to the size of the delay error?
* Lab 4: move the source (`BETA`) to (0.05, 0). What happens to the delay and the magnifications?
* Lab 5: change the masses in `gw_utils.chirp_mass_and_eta(10.0, 10.0)`. How does the chirp's duration change?
* Lab 7: change `MU` (a fainter image). Does the scatter follow 1/SNR?
* Lab 8: change `N_LIVE`. How does the error in the evidence change?
