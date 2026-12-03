"""
Lab 4 - the arrival-time landscape: images sit at its flat spots, and its curvature is the magnification matrix.

Toy lens: a singular isothermal sphere, Einstein radius 1", source at beta = (0.3", 0). The time light needs
to reach us if we look in direction theta = (x, y) is

    T(theta) = (D_dt / c) * phi(theta),     phi(theta) = |theta - beta|^2 / 2  -  theta_E * |theta|
                                                         ^ extra path length       ^ lens potential psi (delays light near the lens)

 1. draw T(theta) as a map;
 2. the images are where the surface is flat (gradient zero): these are exactly the solutions of the lens equation;
 3. the CURVATURE there (the 2x2 matrix of second derivatives, the Hessian) is the matrix A of the lens:
    both curvatures positive -> a minimum (image arrives first, mu > 0); one negative -> a saddle (mu < 0);
    and mu = 1 / det A.

Run:   python 04_arrival_time_landscape.py         (needs numpy, matplotlib, astropy)
"""

import os

import astropy.constants as const
import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck15

THETA_E, BETA = 1.0, np.array([0.3, 0.0])                       # Einstein radius and source position (x, y) [arcsec]
Z_LENS, Z_SOURCE = 0.5, 2.0
ARCSEC = np.pi / 648000.0
D_l, D_s = Planck15.angular_diameter_distance(Z_LENS), Planck15.angular_diameter_distance(Z_SOURCE)
D_ls = Planck15.angular_diameter_distance_z1z2(Z_LENS, Z_SOURCE)
DAYS_PER_ARCSEC2 = ((1 + Z_LENS) * D_l * D_s / D_ls / const.c).to(u.day).value * ARCSEC ** 2


def phi(x, y):
    """Fermat potential [arcsec^2]: geometric part minus lens potential."""
    return 0.5 * ((x - BETA[0]) ** 2 + (y - BETA[1]) ** 2) - THETA_E * np.hypot(x, y)


def hessian(point, h=1e-3):
    """Matrix of second derivatives of phi by finite differences (the same idea as `jacobian` in inject_merger.py)."""
    f = lambda dx, dy: phi(point[0] + dx, point[1] + dy)
    H = np.zeros((2, 2))
    H[0, 0] = (f(h, 0) - 2 * f(0, 0) + f(-h, 0)) / h ** 2
    H[1, 1] = (f(0, h) - 2 * f(0, 0) + f(0, -h)) / h ** 2
    H[0, 1] = H[1, 0] = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h ** 2)
    return H


print(f"1 arcsec^2 of Fermat potential = {DAYS_PER_ARCSEC2:.2f} days for this toy lens\n")
images = [np.array([BETA[0] + THETA_E, 0.0]), np.array([BETA[0] - THETA_E, 0.0])]       # the two solutions of the lens equation
print("gradient of phi at the images (should be ~0: the landscape is flat there):")
for p in images:
    h = 1e-6
    grad = [(phi(p[0] + h, p[1]) - phi(p[0] - h, p[1])) / (2 * h), (phi(p[0], p[1] + h) - phi(p[0], p[1] - h)) / (2 * h)]
    print(f"   image at {p}: gradient = ({grad[0]:+.1e}, {grad[1]:+.1e})")
print("\ncurvature (Hessian = matrix A) at each image:")
print(f"   {'image':>10} {'eigenvalues of A':>22} {'det A':>8} {'type':>9} {'mu = 1/det A':>13} {'analytic 1 +- theta_E/beta':>28}")
for p, analytic in zip(images, (1 + THETA_E / BETA[0], 1 - THETA_E / BETA[0])):
    A = hessian(p)
    ev = np.linalg.eigvalsh(A)
    kind = "minimum" if (ev > 0).all() else ("saddle" if (ev < 0).sum() == 1 else "maximum")
    print(f"   x = {p[0]:+.1f}   [{ev[0]:+8.4f}, {ev[1]:+8.4f}]   {np.linalg.det(A):+8.4f} {kind:>9} {1 / np.linalg.det(A):>+13.4f} {analytic:>28.4f}")
print("\nThe eigenvalue 1 is the 'radial' direction (an isothermal lens does not stretch radially); the other is 1 - theta_E/r.")
print("A minimum has both eigenvalues > 0. The inner image has a negative one: along the tangential direction the surface curves DOWN.\n")

# --- figure
half = 2.0
axis = np.linspace(-half, half, 401)
X, Y = np.meshgrid(axis, axis)
T = (phi(X, Y) - phi(*images[0])) * DAYS_PER_ARCSEC2                  # days after the first image
fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), gridspec_kw={"width_ratios": [1.2, 1, 1]})
cs = axes[0].contourf(X, Y, np.clip(T, -30, 220), levels=np.linspace(-30, 220, 40), cmap="Blues_r")
axes[0].contour(X, Y, T, levels=np.linspace(-30, 220, 40), colors="k", linewidths=0.2)
fig.colorbar(cs, ax=axes[0], label="arrival time [days after the first image]")
for p, c, label in zip(images, ("tab:green", "tab:red"), ("minimum", "saddle")):
    axes[0].scatter(*p, s=120, color=c, edgecolor="k", zorder=5)
    axes[0].annotate(label, p, textcoords="offset points", xytext=(8, 8), weight="bold")
axes[0].scatter(*BETA, marker="*", s=220, color="gold", edgecolor="k", zorder=5)
axes[0].scatter(0, 0, marker="+", s=150, color="k")
axes[0].set(title="arrival-time landscape (dark = early)", xlabel="x [arcsec]", ylabel="y [arcsec]", aspect="equal")
xs = np.linspace(-2, 2.5, 800)
axes[1].plot(xs, (phi(xs, 0) - phi(*images[0])) * DAYS_PER_ARCSEC2, color="k")
for p, c in zip(images, ("tab:green", "tab:red")):
    axes[1].scatter(p[0], (phi(*p) - phi(*images[0])) * DAYS_PER_ARCSEC2, s=90, color=c, edgecolor="k", zorder=5)
axes[1].set(title="a slice along x (through lens and source):\nboth images are low points", xlabel="x [arcsec]", ylabel="days", ylim=(-5, 120))
ys = np.linspace(-1, 1, 400)
for p, c, label in zip(images, ("tab:green", "tab:red"), ("minimum: curves up both ways", "saddle: curves DOWN across")):
    axes[2].plot(ys, (phi(p[0], ys) - phi(*p)) * DAYS_PER_ARCSEC2, color=c, label=label)
axes[2].axhline(0, color="0.7", lw=0.8)
axes[2].set(title="a slice along y through each image\n(across the line joining lens and source)", xlabel="y [arcsec]", ylabel="days relative to the image")
axes[2].legend()
fig.tight_layout()
os.makedirs("learn_output", exist_ok=True)
fig.savefig("learn_output/lab4_arrival_time_landscape.png", dpi=140)
print("figure saved to learn_output/lab4_arrival_time_landscape.png")
