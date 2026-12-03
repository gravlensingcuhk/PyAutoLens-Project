"""
Lab 1 - the lens equation for the simplest lens, solved by algebra and by computer.

A singular isothermal sphere (SIS) bends every ray by the same angle, theta_E (the Einstein radius),
towards the lens centre. Along the line through the lens and the source the lens equation is

    beta = theta - alpha(theta),     alpha(theta) = theta_E * sign(theta)

beta  = where the source really is        theta = where we see an image of it
This lab (a) solves it with algebra, (b) solves it by finding where the curve theta -> beta(theta)
crosses a given height, (c) turns the answers into magnifications and time delays, and (d) draws it.

Run it from anywhere:   python 01_lens_equation_sis.py          (needs numpy, scipy, matplotlib, astropy)
"""

import os

import astropy.constants as const
import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck15
from scipy.optimize import brentq

THETA_E = 1.0                    # Einstein radius [arcsec]
Z_LENS, Z_SOURCE = 0.5, 2.0      # redshifts of the toy lens and source
ARCSEC = np.pi / 648000.0        # 1 arcsec in radians


def alpha(theta):
    """Deflection of an SIS (arcsec): constant size theta_E, always pointing away from the lens centre."""
    return THETA_E * np.sign(theta)


def beta_of(theta):
    """The lens equation: the source position that a ray seen in direction theta really came from."""
    return theta - alpha(theta)


def fermat(theta, beta):
    """Geometric + gravitational delay (arcsec^2) for an SIS, along the line through lens and source.

    0.5 * (theta - beta)^2 is the extra path length of the bent ray; theta_E * |theta| is the lens potential psi.
    """
    return 0.5 * (theta - beta) ** 2 - THETA_E * np.abs(theta)


# --- conversion from arcsec^2 of Fermat potential to days: (D_dt / c) * (arcsec in rad)^2
D_l = Planck15.angular_diameter_distance(Z_LENS)
D_s = Planck15.angular_diameter_distance(Z_SOURCE)
D_ls = Planck15.angular_diameter_distance_z1z2(Z_LENS, Z_SOURCE)
D_dt = (1 + Z_LENS) * D_l * D_s / D_ls                       # the "time-delay distance"
DAYS_PER_ARCSEC2 = (D_dt / const.c).to(u.day).value * ARCSEC ** 2
print(f"toy lens at z={Z_LENS}, source at z={Z_SOURCE}: D_dt = {D_dt.to(u.Gpc):.3f}  ->  1 arcsec^2 of Fermat potential = {DAYS_PER_ARCSEC2:.2f} days\n")


def solve_numerically(beta):
    """All theta with beta_of(theta) = beta, found by bracketing a sign change on each side of the lens."""
    roots = []
    for lo, hi in ((1e-9, 10.0), (-10.0, -1e-9)):            # the curve jumps at theta = 0, so search each side
        f = lambda t: beta_of(t) - beta
        if f(lo) * f(hi) < 0:
            roots.append(brentq(f, lo, hi))
    return sorted(roots, reverse=True)                        # outer image first


print(f"{'beta':>5} | {'#':>1} | {'theta (numerical)':>18} {'theta (algebra)':>16} | {'mu':>8} {'mu (algebra)':>13} | {'delay [days]':>13} {'algebra':>9}")
for beta in (0.1, 0.3, 0.6, 1.2):
    thetas = solve_numerically(beta)
    algebra = [beta + THETA_E] + ([beta - THETA_E] if beta < THETA_E else [])
    # magnification of a circularly symmetric lens: (theta / beta) * (d theta / d beta); for an SIS d theta / d beta = 1
    mus = [t / beta for t in thetas]
    mus_alg = [1 + THETA_E / beta] + ([1 - THETA_E / beta] if beta < THETA_E else [])
    phis = [fermat(t, beta) for t in thetas]
    delays = [(p - min(phis)) * DAYS_PER_ARCSEC2 for p in phis]
    delay_alg = [0.0] + ([2 * THETA_E * beta * DAYS_PER_ARCSEC2] if beta < THETA_E else [])
    # (the outer image is the minimum and arrives first; with two images the inner one is the saddle and arrives later)
    for k, t in enumerate(thetas):
        print(f"{beta:>5.2f} | {k + 1:>1} | {t:>+18.6f} {algebra[k]:>+16.6f} | {mus[k]:>+8.4f} {mus_alg[k]:>+13.4f} | {delays[k]:>13.5f} {delay_alg[k]:>9.5f}")
    print("      " + ("two images" if len(thetas) == 2 else "only one image: the source lies outside the Einstein radius"))

# --- the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
th = np.concatenate([np.linspace(-3, -1e-6, 400), np.linspace(1e-6, 3, 400)])
ax1.plot(th[th < 0], beta_of(th[th < 0]), color="k", lw=2)
ax1.plot(th[th > 0], beta_of(th[th > 0]), color="k", lw=2, label=r"$\beta(\theta)=\theta-\alpha(\theta)$")
for beta, color in ((0.3, "tab:blue"), (1.2, "tab:green"), (0.0, "tab:red")):
    ax1.axhline(beta, color=color, ls="--", lw=1.2)
    for t in (solve_numerically(beta) if beta > 0 else [THETA_E, -THETA_E]):
        ax1.scatter(t, beta, color=color, s=60, zorder=5)
    ax1.text(-2.95, beta + 0.07, f"source at beta = {beta}", color=color, fontsize=9)
ax1.axvline(0, color="0.7", lw=0.8)
ax1.set(xlabel=r"direction we look, $\theta$ [arcsec]", ylabel=r"where the ray started, $\beta$ [arcsec]", xlim=(-3, 3), ylim=(-2.5, 2.5),
        title="Solving the lens equation graphically:\nevery crossing of the dashed line is an image")
ax1.legend(loc="lower right")

ax2.add_patch(plt.Circle((0, 0), THETA_E, fill=False, color="0.5", ls=":"))
ax2.scatter(0, 0, marker="+", s=200, color="k")
beta = 0.3
ax2.scatter(beta, 0, marker="*", s=300, color="gold", edgecolor="k", zorder=5, label="where the source really is")
for t, mu in zip(solve_numerically(beta), (1 + THETA_E / beta, 1 - THETA_E / beta)):
    ax2.scatter(t, 0, s=120, color="tab:red", edgecolor="k", zorder=5)
    ax2.annotate(f"image at {t:+.1f}\nmu = {mu:+.2f}", (t, 0), textcoords="offset points", xytext=(0, 14), ha="center")
ax2.set(xlabel="x [arcsec]", ylabel="y [arcsec]", aspect="equal", xlim=(-1.7, 1.9), ylim=(-1.3, 1.3),
        title="The same thing on the sky: images straddle the\nEinstein ring (dotted) on opposite sides of the lens (+)")
ax2.legend(loc="lower right")
fig.tight_layout()
out = os.path.join(os.getcwd(), "learn_output")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "lab1_lens_equation_sis.png"), dpi=140)
print(f"\nfigure saved to {os.path.join(out, 'lab1_lens_equation_sis.png')}")
