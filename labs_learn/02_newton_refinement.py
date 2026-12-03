"""
Lab 2 - why the image positions are "polished", and how Newton's method does it.

`al.PointSolver` finds images to about 0.5 milliarcseconds (0.0005"). That sounds negligible, but a time
delay is (D_dt / c) x [Fermat potential], and the library evaluates the Fermat potential at the image
position it is given. Evaluated slightly off the true image the result is wrong to FIRST order in the position
error, so 0.5 mas becomes about an hour of delay (a gravitational-wave detector times a merger to milliseconds).

This lab uses a smooth (softened) isothermal lens so that everything is differentiable, and shows
 (1) Newton's method converging on the lens equation in a few steps (this is `refine_position` in inject_merger.py);
 (2) what a 0.5 mas position error does to a time delay.

Run:   python 02_newton_refinement.py        (needs numpy, astropy)
"""

import astropy.constants as const
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck15

THETA_E, CORE = 1.0, 0.05                 # Einstein radius and core radius of the softened lens [arcsec]
Z_LENS, Z_SOURCE = 0.5, 2.0
ARCSEC = np.pi / 648000.0
BETA = 0.3                                # true source position [arcsec]

D_l, D_s = Planck15.angular_diameter_distance(Z_LENS), Planck15.angular_diameter_distance(Z_SOURCE)
D_ls = Planck15.angular_diameter_distance_z1z2(Z_LENS, Z_SOURCE)
DAYS_PER_ARCSEC2 = ((1 + Z_LENS) * D_l * D_s / D_ls / const.c).to(u.day).value * ARCSEC ** 2


def alpha(theta):                         # deflection of a softened isothermal sphere
    return THETA_E * theta / np.sqrt(theta ** 2 + CORE ** 2)


def dalpha(theta):                        # its derivative (how fast the deflection changes with direction)
    return THETA_E * CORE ** 2 / (theta ** 2 + CORE ** 2) ** 1.5


def psi(theta):                           # lensing potential: its derivative is alpha
    return THETA_E * (np.sqrt(theta ** 2 + CORE ** 2) - CORE)


def residual(theta):                      # how far theta is from solving the lens equation
    return theta - alpha(theta) - BETA


def jacobian(theta):                      # A = d beta / d theta = 1 - d alpha / d theta   (1-D version)
    return 1.0 - dalpha(theta)


# ---------------------------------------------------------------- (1) Newton's method
print("(1) Newton's method:  theta_new = theta - residual(theta) / A(theta)\n")
for name, guess in (("outer image", 1.30 + 0.0005), ("inner image", -0.70 - 0.0005)):
    theta = guess
    print(f"   {name}: starting 0.0005\" (0.5 mas) away from the answer")
    print(f"   {'step':>5} {'theta':>16} {'residual |theta - alpha - beta|':>34}")
    for step in range(5):
        print(f"   {step:>5} {theta:>16.12f} {abs(residual(theta)):>34.3e}")
        theta = theta - residual(theta) / jacobian(theta)
    print()
print("   The residual falls like 1e-4, 1e-9, 1e-19: each step roughly squares the error. That is why 10 iterations are plenty.\n")

# ---------------------------------------------------------------- (2) what a position error does to a delay
images = []
for guess in (1.30, -0.70):
    theta = guess
    for _ in range(10):
        theta = theta - residual(theta) / jacobian(theta)
    images.append(theta)


def library_style_fermat(theta):
    """What the library evaluates at a given position: 0.5 * |alpha(theta)|^2 - psi(theta).

    (It does not know the true beta; it uses beta_eff = theta - alpha(theta), which equals the true beta only at a true image.)
    """
    return 0.5 * alpha(theta) ** 2 - psi(theta)


def true_fermat(theta):
    """The Fermat potential with the TRUE source position: stationary at the true images."""
    return 0.5 * (theta - BETA) ** 2 - psi(theta)


print("(2) What a position error does to the arrival time of ONE image (library-style evaluation vs. the true Fermat potential)\n")
print(f"   {'position error':>15} | {'outer image: error':>20} | {'inner image: error':>20} | {'true-Fermat version (outer)':>28}")
for err in (0.0001, 0.0005, 0.002):
    lib1 = (library_style_fermat(images[0] + err) - library_style_fermat(images[0])) * DAYS_PER_ARCSEC2
    lib2 = (library_style_fermat(images[1] + err) - library_style_fermat(images[1])) * DAYS_PER_ARCSEC2
    tru1 = (true_fermat(images[0] + err) - true_fermat(images[0])) * DAYS_PER_ARCSEC2
    print(f"   {err * 1000:>11.1f} mas | {lib1 * 24 * 60:>14.1f} minutes | {lib2 * 24 * 60:>14.1f} minutes | {tru1 * 24 * 3600:>22.2f} seconds")
print(f"\n   Rule of thumb for this toy lens: error = theta_E x (position error) x (days per arcsec^2) = 1 x 0.0005 x {DAYS_PER_ARCSEC2:.1f} days = {0.0005 * DAYS_PER_ARCSEC2 * 24 * 60:.0f} minutes at 0.5 mas.")
print("   The last column is what you would get if the code knew the true beta and used 0.5*(theta - beta)^2 - psi: that function is flat at")
print("   the true images, so the error is second order (seconds). The library cannot use that form, so the positions must be polished first.\n")

err = 0.0005
d_same = ((library_style_fermat(images[1] + err) - library_style_fermat(images[0] + err)) - (library_style_fermat(images[1]) - library_style_fermat(images[0]))) * DAYS_PER_ARCSEC2
d_opp = ((library_style_fermat(images[1] - err) - library_style_fermat(images[0] + err)) - (library_style_fermat(images[1]) - library_style_fermat(images[0]))) * DAYS_PER_ARCSEC2
print("   A delay is the DIFFERENCE of two arrival times, so the two errors can add or cancel depending on their signs:")
print(f"     both images 0.5 mas too far out : delay error = {d_same * 24 * 60:+7.1f} minutes")
print(f"     one in, one out (equal and opposite): delay error = {d_opp * 24 * 60:+7.1f} minutes   <- the errors happen to cancel")
print("   The real solver's errors have random signs and sizes: on the J18 mock they moved a delay by up to 63 minutes.")
