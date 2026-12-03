"""
Lab 6 - detector noise, signal-to-noise ratio and the matched filter.

A detector records  d(t) = signal(t) + noise(t).  We cannot see a gravitational-wave signal by eye; we find it by
asking "how well does the data match the expected shape?". This lab builds that up step by step:

  1. the noise level of a detector is a curve S_n(f): noise power per hertz (we use the ET-like curve of the pipeline);
  2. noise-weighted overlap of two signals:   (a|b) = 4 * sum_f  Re[ conj(a(f)) * b(f) ] / S_n(f) * df ;
  3. signal-to-noise ratio of a signal h:      SNR = sqrt( (h|h) )  - frequencies where the detector is quiet count more;
  4. check that our noise generator has the right size:  <(n|n)> = 2 x (number of frequency bins);
  5. the matched filter: slide the template along the data; the match peaks at the merger time and its height is ~ the SNR.

Run from inside the project:   python learn/06_noise_snr_and_matched_filter.py        (needs numpy, matplotlib)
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

Z, D_L = 3.147, 27577.0
mchirp, eta = gw.chirp_mass_and_eta(10.0, 10.0)
mchirp *= 1 + Z
DURATION, F_LOW = 64.0, 5.0
df = 1.0 / DURATION
freqs = gw.freq_grid(DURATION, F_LOW, 1.5 * gw.isco_frequency(20.0 * (1 + Z)))
mu = 4.403                                                   # image 1 of the default run
h = np.sqrt(mu) * gw.inspiral_waveform(freqs, mchirp, eta, D_L, response=0.5)

# ---- 1-3. noise curves and SNR
print("1. detector noise: amplitude spectral density sqrt(S_n) at a few frequencies  [1e-24 per sqrt(Hz)]")
print(f"   {'detector':>9} | " + " ".join(f"{f:>7.0f} Hz" for f in (10, 20, 50, 100)))
curves = {}
for name in ("aligo", "et", "ce"):
    curves[name] = gw.load_psd(name, freqs)
    wide = gw.load_psd(name, np.array([10.0, 20.0, 50.0, 100.0]))
    print(f"   {name:>9} | " + " ".join(f"{1e24 * np.sqrt(v):>10.2f}" for v in wide))
print("\n2-3. signal-to-noise ratio of image 1 (mu = 4.40) in each detector:  SNR = sqrt( 4 df sum |h|^2 / S_n )")
for name, psd in curves.items():
    print(f"   {name:>9}: SNR = {gw.optimal_snr(h, psd, df):6.2f}")
psd = curves["et"]
print("   (a SNR below ~8 is usually not detectable: with the aLIGO design curve this merger is invisible, with ET or CE it is loud.)\n")

# ---- 4. is the noise generator the right size?
rng = np.random.default_rng(1)
values = [gw.inner_product(n, n, psd, df) for n in (gw.gaussian_noise(psd, df, rng) for _ in range(2000))]
print(f"4. noise check: mean (n|n) over 2000 noise draws = {np.mean(values):.0f};  expected 2 x {freqs.size} bins = {2 * freqs.size}")
print("   With this normalisation 'SNR^2 = (h|h)' is correctly scaled against noise: pure noise has (n|n) ~ 2 per bin.\n")

# ---- 5. matched filter
T_TRUE = 40.0                                                # merger time in the data segment [s]
signal = gw.lensed_image(h, freqs, 1.0, 0.0, T_TRUE)         # the signal, merger at t = 40 s (already includes sqrt(mu))
data = signal + gw.gaussian_noise(psd, df, rng)
template = gw.inspiral_waveform(freqs, mchirp, eta, D_L, response=0.5) * np.sqrt(mu)        # same shape, merger at t = 0
norm = np.sqrt(gw.inner_product(template, template, psd, df))
n_time = int(DURATION * 256)
q = np.zeros(n_time // 2 + 1, dtype=complex)
q[np.round(freqs * DURATION).astype(int)] = 4 * df * np.conj(template) * data / psd
# z(t) = 4 df sum_f conj(template) data / S_n  exp(2 pi i f t): an inverse Fourier transform gives the match for EVERY shift at once
z = np.fft.ifft(np.concatenate([q, np.zeros(n_time - q.size, dtype=complex)])) * n_time
snr_t = np.abs(z) / norm
times = np.arange(n_time) / 256.0
peak = np.argmax(snr_t)
print(f"5. matched filter: the match peaks at t = {times[peak]:.3f} s (true merger time {T_TRUE} s), height {snr_t[peak]:.1f}; "
      f"the signal's SNR is {norm:.1f} (the noise moves the height by about +-1)")
print(f"   away from the peak the match is just noise: typical value {np.median(snr_t):.2f}, largest {np.max(snr_t[np.abs(times - T_TRUE) > 1]):.2f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
wide_f = np.geomspace(3, 1000, 400)
for name, c in zip(("aligo", "et", "ce"), ("C0", "C1", "C2")):
    ax.loglog(wide_f, np.sqrt(wide_f * gw.load_psd(name, wide_f)), color=c, label=f"noise: {name}")
ax.loglog(freqs, 2 * freqs * np.abs(h), color="C3", lw=2.5, label="signal: image 1 (mu = 4.4)")
ax.set(xlim=(3, 300), ylim=(5e-25, 1e-20), xlabel="frequency [Hz]", ylabel="characteristic strain  (signal 2 f |h|;  noise sqrt(f S_n))",
       title="signal vs detector noise: the signal must rise\nabove the noise curve (ET, CE yes; aLIGO no)")
ax.legend(fontsize=8)
ax = axes[1]
whiten = np.zeros(n_time // 2 + 1, dtype=complex)
whiten[np.round(freqs * DURATION).astype(int)] = data / np.sqrt(psd)
w = np.fft.irfft(whiten, n=n_time)
ax.plot(times, w / w.std(), color="C0", lw=0.4)
ax.axvline(T_TRUE, color="C3", ls="--", lw=0.8)
ax.set(xlim=(0, DURATION), xlabel="time in the segment [s]", ylabel="whitened data [noise sigma]", title="the data: signal (merger at 40 s, dashed) is hidden in noise")
ax = axes[2]
ax.plot(times, snr_t, color="k", lw=0.8)
ax.axvline(T_TRUE, color="C3", ls="--", lw=0.8)
ax.set(xlim=(30, 50), xlabel="trial merger time [s]", ylabel="matched-filter SNR", title=f"the matched filter finds it: peak {snr_t[peak]:.1f} at {times[peak]:.2f} s")
fig.tight_layout()
os.makedirs("learn_output", exist_ok=True)
fig.savefig("learn_output/lab6_noise_snr_matched_filter.png", dpi=140)
print("figure saved to learn_output/lab6_noise_snr_matched_filter.png")
