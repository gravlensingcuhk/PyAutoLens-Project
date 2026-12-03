"""
Lab 7 - parameter estimation in miniature: how well can we measure an amplitude and a merger time?

Data from one image:  d(f) = a * h(f) * exp(-2 pi i f tau) + noise(f),   with the true a = 1 and tau = 0.
We know the SHAPE h(f) (the template) and ask for the two numbers a (amplitude) and tau (time shift).

For Gaussian noise the log-likelihood is   ln L = -1/2 (d - model | d - model) + constant,   where (a|b) is the
noise-weighted overlap from Lab 6. Expanding it for the amplitude gives a very simple result:

    ln L(a) = a (d|h) - 1/2 a^2 (h|h)    ->    a Gaussian in a, centred at  a_hat = (d|h)/(h|h)  with width  sigma_a = 1/sqrt((h|h)) = 1/SNR.

So: relative amplitude error = 1/SNR.  Timing is similar: sigma_tau = 1 / (2 pi SNR f_rms), where f_rms is the SNR-weighted
rms frequency (a signal with fast wiggles pins down its position better). This lab checks both with simulated noise.

The pipeline does exactly this, for 8 parameters at once (estimate_lensing.py) and checks it the same way (check_calibration.py).

Run from inside the project:   python learn/07_toy_inference.py         (needs numpy, matplotlib)
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for root in (os.getcwd(), os.path.dirname(HERE), os.path.join(HERE, "..", "..")):
    if os.path.isdir(os.path.join(root, "gw_lensing")):
        sys.path.insert(0, os.path.join(root, "gw_lensing"))
        break
else:
    raise SystemExit("run this inside the project (the folder that contains gw_lensing/)")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gw_utils as gw

Z, D_L, MU = 3.147, 27577.0, 4.403
mchirp, eta = gw.chirp_mass_and_eta(10.0, 10.0)
mchirp *= 1 + Z
DURATION = 64.0
df = 1.0 / DURATION
freqs = gw.freq_grid(DURATION, 5.0, 1.5 * gw.isco_frequency(20.0 * (1 + Z)))
psd = gw.load_psd("et", freqs)
h = np.sqrt(MU) * gw.inspiral_waveform(freqs, mchirp, eta, D_L, response=0.5)          # the template = the true signal (a = 1, tau = 0)
hh = gw.inner_product(h, h, psd, df)
snr = np.sqrt(hh)
density = 4 * df * np.abs(h) ** 2 / psd
f_mean = (density * freqs).sum() / density.sum()
f_rms = np.sqrt((density * freqs ** 2).sum() / density.sum())
f_eff = np.sqrt(f_rms ** 2 - f_mean ** 2)
print(f"SNR = {snr:.2f};  SNR-weighted frequencies: mean {f_mean:.1f} Hz, rms {f_rms:.1f} Hz, rms about the mean {f_eff:.1f} Hz\n")

rng = np.random.default_rng(7)
N_DRAWS = 2000
taus = np.arange(-4e-3, 4e-3, 2e-5)                               # trial time shifts [s]
phase_matrix = np.exp(-2j * np.pi * np.outer(taus, freqs))        # one row per trial shift
a_hat, tau_known_phase, tau_free_phase = [], [], []
for _ in range(N_DRAWS):
    d = h + gw.gaussian_noise(psd, df, rng)                       # the data: signal + noise
    a_hat.append(gw.inner_product(d, h, psd, df) / hh)            # maximum-likelihood amplitude
    z = phase_matrix @ (4 * df * np.conj(d) * h / psd)            # complex overlap of the data with the template shifted by each tau
    tau_known_phase.append(taus[np.argmax(z.real)])               # if the phase is known only Re z matters
    tau_free_phase.append(taus[np.argmax(np.abs(z))])             # if the phase is unknown we maximise over it too: |z|
a_hat, tau_known_phase, tau_free_phase = map(np.array, (a_hat, tau_known_phase, tau_free_phase))

print(f"amplitude a   : mean of a_hat = {a_hat.mean():.4f} (truth 1),  scatter = {a_hat.std():.4f},  prediction 1/SNR = {1 / snr:.4f}")
print(f"merger time   : phase known    : scatter = {1e3 * tau_known_phase.std():.3f} ms,  prediction 1/(2 pi SNR f_rms) = {1e3 / (2 * np.pi * snr * f_rms):.3f} ms")
print(f"                phase unknown  : scatter = {1e3 * tau_free_phase.std():.3f} ms,  prediction 1/(2 pi SNR f_eff) = {1e3 / (2 * np.pi * snr * f_eff):.3f} ms")
pulls = (a_hat - 1.0) * snr
print(f"pulls (a_hat - 1) x SNR: mean {pulls.mean():+.3f}, std {pulls.std():.3f}, fraction within 1 sigma {np.mean(np.abs(pulls) < 1):.3f}   (expect 0, 1, 0.683)")
print("\nIn the pipeline the phase is shared by the four images and fixed relative to each other by the Morse phases, so the 'phase known'")
print("timing formula applies, and a DELAY is the difference of two timings: sqrt(2) x 0.29 ms = 0.41 ms, which is what check_calibration.py reports.")

# ---- one noise draw: the posterior for a
d = h + gw.gaussian_noise(psd, df, rng)
grid = np.linspace(0.8, 1.2, 800)
lnL = grid * gw.inner_product(d, h, psd, df) - 0.5 * grid ** 2 * hh              # ln L(a), up to a constant
post = np.exp(lnL - lnL.max())
post /= np.trapezoid(post, grid)
cdf = np.cumsum(post) / post.sum()
lo, med, hi = np.interp([0.16, 0.5, 0.84], cdf, grid)
print(f"\none noise draw: posterior for a (flat prior): median {med:.4f}, 68% interval [{lo:.4f}, {hi:.4f}], half-width {(hi - lo) / 2:.4f} = 1/SNR")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
ax = axes[0]
ax.plot(grid, post, color="k")
ax.fill_between(grid, post, where=(grid > lo) & (grid < hi), color="C0", alpha=0.3, label="68% credible interval")
ax.axvline(1.0, color="C3", ls="--", label="truth a = 1")
ax.set(xlabel="amplitude a", ylabel="posterior probability density", title="ONE noise draw: the posterior is a Gaussian\nof width 1/SNR around the best fit")
ax.legend(fontsize=8)
ax = axes[1]
ax.hist(a_hat, bins=50, density=True, color="C0", alpha=0.6, label=f"{N_DRAWS} noise draws")
xs = np.linspace(0.8, 1.2, 300)
ax.plot(xs, np.exp(-0.5 * ((xs - 1) * snr) ** 2) * snr / np.sqrt(2 * np.pi), color="k", label="Gaussian, width 1/SNR")
ax.set(xlabel="best-fit amplitude a_hat", title="MANY noise draws: the best fits scatter\nexactly as the posterior width predicts")
ax.legend(fontsize=8)
ax = axes[2]
bins = np.linspace(-2.5, 2.5, 41)
ax.hist(1e3 * tau_known_phase, bins=bins, density=True, alpha=0.5, color="C2", label="phase known")
ax.hist(1e3 * tau_free_phase, bins=bins, density=True, alpha=0.5, color="C1", label="phase unknown")
x = np.linspace(-2.5, 2.5, 400)
for sig, c in ((1e3 / (2 * np.pi * snr * f_rms), "C2"), (1e3 / (2 * np.pi * snr * f_eff), "C1")):
    ax.plot(x, np.exp(-0.5 * (x / sig) ** 2) / (sig * np.sqrt(2 * np.pi)), color=c)
ax.set(xlabel="best-fit merger time minus truth [ms]", title="timing: a fraction of a millisecond;\nbetter if the phase is known")
ax.legend(fontsize=8)
fig.tight_layout()
os.makedirs("learn_output", exist_ok=True)
fig.savefig("learn_output/lab7_toy_inference.png", dpi=140)
print("figure saved to learn_output/lab7_toy_inference.png")
