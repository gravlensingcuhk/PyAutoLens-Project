"""
Lab 5 - the chirp, and what lensing does to it.

A merging binary emits a "chirp": a wave whose frequency and amplitude both rise until the merger. A lensed image of that chirp is
the same chirp with three changes (gw_utils.lensed_image):
    * amplitude x sqrt(|mu|)                       (louder)
    * arrives `delay` later                        (a time shift: a phase proportional to frequency)
    * extra Morse phase exp(i pi n)                (a CONSTANT phase: n = 0 minimum, 1/2 saddle, 1 maximum)

This lab draws the chirp for the J18 merger (10 + 10 solar masses at z = 3.147), and then shows that
    * a constant phase is NOT a time shift: type-II (saddle) images have a different waveform SHAPE
    * type II = minus the Hilbert transform of the original, type III = minus the original

Run from anywhere in the project:   python learn/05_chirp_and_lensed_waveforms.py    (needs numpy, scipy, matplotlib)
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
from scipy.signal import hilbert

import gw_utils as gw

# ---- the merger: source-frame masses, redshift and distance of the J18 mock
Z_SOURCE, D_L_MPC = 3.147, 27577.0
mchirp_src, eta = gw.chirp_mass_and_eta(10.0, 10.0)
mchirp = mchirp_src * (1 + Z_SOURCE)                      # detector-frame ("redshifted") chirp mass
f_isco = gw.isco_frequency(20.0 * (1 + Z_SOURCE))
print(f"chirp mass: {mchirp_src:.2f} Msun at the source -> {mchirp:.2f} Msun in the detector frame; the signal ends at the ISCO, {f_isco:.1f} Hz")

DURATION, F_LOW, SAMPLE_RATE, T_MERGER = 64.0, 5.0, 512.0, 48.0
freqs = gw.freq_grid(DURATION, F_LOW, 1.5 * f_isco)
h = gw.inspiral_waveform(freqs, mchirp, eta, D_L_MPC, response=0.5)        # frequency-domain waveform, merger at t = 0, phase 0


def to_time(spectrum_values):
    """Inverse Fourier transform of a positive-frequency spectrum into strain versus time (what a detector records)."""
    n = int(DURATION * SAMPLE_RATE)
    full = np.zeros(n // 2 + 1, dtype=complex)
    full[np.round(freqs * DURATION).astype(int)] = spectrum_values
    return np.fft.irfft(full, n=n) * SAMPLE_RATE


t = np.arange(int(DURATION * SAMPLE_RATE)) / SAMPLE_RATE - T_MERGER       # time relative to the merger [s]
copies = {n: to_time(gw.lensed_image(h, freqs, 1.0, n, T_MERGER)) for n in (0.0, 0.5, 1.0)}   # mu = 1 to isolate the phase effect
type_I, type_II, type_III = copies[0.0], copies[0.5], copies[1.0]

# ---- numerical checks of the statements in the docstring
hil = hilbert(type_I).imag                                                # scipy: analytic signal = x + i H[x]
scale = np.abs(type_I).max()
print(f"type III + type I           : max |sum| / max|h| = {np.abs(type_III + type_I).max() / scale:.1e}   (-> type III is minus the original: a sign flip)")
print(f"type II  + Hilbert(type I)  : max |sum| / max|h| = {np.abs(type_II + hil).max() / scale:.1e}   (-> type II is minus the Hilbert transform of the original)")
shifted = to_time(gw.lensed_image(h, freqs, 1.0, 0.0, T_MERGER + 0.004))   # the same chirp 4 ms later: a different thing
mask = (t > -0.2) & (t < 0.05)
best_shift = min(np.linspace(-0.01, 0.01, 2001), key=lambda s: np.abs(np.interp(t[mask] - s, t, type_II) - type_I[mask]).max())
print(f"best time shift that makes type II look like type I: {best_shift * 1e3:+.2f} ms leaves a residual of "
      f"{np.abs(np.interp(t[mask] - best_shift, t, type_II) - type_I[mask]).max() / scale:.0%} of the peak: no shift reproduces it, the SHAPE is different.")
print(f"\nan image with mu = 4.40 has strain amplitude x{np.sqrt(4.403):.2f} (not x4.4): sqrt of the flux magnification.")

# ---- figure
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
ax = axes[0, 0]
ax.plot(t, type_I * 1e23, color="C3", lw=0.7)
ax.set(xlim=(-23, 1), xlabel="time to merger [s]", ylabel="strain [1e-23]", title="the chirp (unlensed, mu = 1): louder and faster until the merger")
tau = np.linspace(0.02, 30, 500)                                          # time before merger
Tc = mchirp * gw.MTSUN_SI
f_of_tau = (1 / np.pi) * (5 / (256 * tau)) ** 0.375 * Tc ** -0.625
ax = axes[0, 1]
keep = f_of_tau <= f_isco                                                   # the waveform (and this formula) stop at the ISCO
ax.plot(-tau[keep], f_of_tau[keep], color="k")
ax.axhline(f_isco, color="0.6", ls="--"); ax.text(-29, f_isco + 1.5, f"ISCO, {f_isco:.0f} Hz: our waveform ends here", fontsize=8)
ax.set(xlim=(-30, 1), ylim=(0, 65), xlabel="time to merger [s]", ylabel="gravitational-wave frequency [Hz]",
       title="frequency rises ever faster (leading-order formula)")
ax = axes[1, 0]
mask = (t > -0.3) & (t < 0.05)
ax.plot(t[mask], type_I[mask] * 1e23, color="C0", label="type I (minimum): n = 0")
ax.plot(t[mask], type_II[mask] * 1e23, color="C1", label="type II (saddle): n = 1/2")
ax.plot(t[mask], type_III[mask] * 1e23, color="C2", ls="--", label="type III (maximum): n = 1")
ax.set(xlabel="time to merger [s]", ylabel="strain [1e-23]", title="the last 0.3 s: the Morse phase changes the SHAPE (all three have mu = 1)")
ax.legend(loc="upper left", fontsize=8)
ax = axes[1, 1]
ax.loglog(freqs, np.abs(h), color="C3", label="|h(f)|  (the Fourier transform of the chirp)")
guide = np.abs(h[3]) * (freqs / freqs[3]) ** (-7 / 6)
ax.loglog(freqs, guide, color="k", ls=":", label=r"$f^{-7/6}$ (inspiral power law)")
ax.set(xlabel="frequency [Hz]", ylabel="|h(f)|  [1/Hz]", title="the same signal as a spectrum: it ends at the ISCO")
ax.legend(fontsize=8)
fig.tight_layout()
os.makedirs("learn_output", exist_ok=True)
fig.savefig("learn_output/lab5_chirp_and_lensed_waveforms.png", dpi=140)
print("figure saved to learn_output/lab5_chirp_and_lensed_waveforms.png")
