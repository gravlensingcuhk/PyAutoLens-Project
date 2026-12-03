"""
Lab 3 - magnification is an area ratio (and negative magnification is a mirror image).

Lensing does not change the surface brightness of a source (brightness per unit area on the sky), it only
stretches the picture. So an image that covers mu times more area is mu times brighter. The code computes mu
as 1 / det A. This lab checks that against brute force on your real J18 lens:

  1. find the four images of the merger (the same function inject_merger.py uses);
  2. put a small 'L'-shaped source around the merger's position beta (an L, because it is not mirror-symmetric);
  3. for every pixel of the sky around each image, trace the ray back:  beta_pixel = theta - alpha(theta).
     If it lands inside the L, that pixel belongs to the image of the L;
  4. count the pixels: area of the image / area of the L should equal |mu|.

Run from the project root:   uv run python learn/03_magnification_is_an_area_ratio.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for root in (os.getcwd(), os.path.dirname(HERE), os.path.join(HERE, "..", "..")):          # find the project root
    if os.path.isdir(os.path.join(root, "gw_lensing")) and os.path.isdir(os.path.join(root, "data", "mock")):
        os.chdir(root)
        sys.path.insert(0, os.path.join(root, "gw_lensing"))
        break
else:
    raise SystemExit("run this from the project root (the folder that contains gw_lensing/ and data/)")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import inject_merger as im

tracer, lens_galaxy, source = im.load_mock("COSJ100018+022138")
beta = np.array([-0.02025, -0.07928])                      # the merger of the default run (seed 1)
images = im.lensed_images_from(tracer, beta, source.redshift)


def L_labels(dy, dx, scale):
    """The source: an 'L'. 0 = outside, 1 = corner, 2 = end of the vertical bar, 3 = end of the foot."""
    stroke, bar, foot = 0.0025 * scale, 0.0075 * scale, 0.0045 * scale
    vertical = (dx >= -stroke / 2) & (dx <= stroke / 2) & (dy >= -stroke / 2) & (dy <= bar)
    horizontal = (dy >= -stroke / 2) & (dy <= stroke / 2) & (dx >= -stroke / 2) & (dx <= foot)
    labels = np.zeros(dy.shape, dtype=int)
    labels[vertical | horizontal] = 1
    labels[vertical & (dy > 0.55 * bar)] = 2
    labels[horizontal & (dx > 0.55 * foot)] = 3
    return labels


def measure(scale, pixel, half_width):
    """Area ratio (image / source) for every image, plus the image pictures."""
    fine = 0.00002 * scale
    s_axis = np.arange(-0.004 * scale, 0.012 * scale, fine)
    sy, sx = np.meshgrid(s_axis, s_axis, indexing="ij")
    source_labels = L_labels(sy, sx, scale)
    source_area = (source_labels > 0).sum() * fine ** 2          # number of source pixels x pixel area
    axis = np.arange(-half_width, half_width, pixel)
    ratios, pictures = [], []
    for image in images:
        centre = np.array(image["yx"])
        yy, xx = np.meshgrid(axis + centre[0], axis + centre[1], indexing="ij")
        theta = np.column_stack([yy.ravel(), xx.ravel()])        # every pixel of the sky around this image
        back = theta - im.deflections(tracer, theta)             # trace each one back to the source plane
        labels = L_labels(back[:, 0].reshape(yy.shape) - beta[0], back[:, 1].reshape(yy.shape) - beta[1], scale)
        ratios.append((labels > 0).sum() * pixel ** 2 / source_area)
        pictures.append(labels)
    return ratios, pictures, (s_axis, source_labels, axis)


print("image   type     |mu| = 1/|det A|    area ratio (L, size x1)    area ratio (L, size x0.4)")
r_big, pictures, (s_axis, source_labels, axis) = measure(1.0, 0.00015, 0.045)
r_small, _, _ = measure(0.4, 0.00006, 0.02)
for image, big, small in zip(images, r_big, r_small):
    mu = abs(image["magnification"])
    print(f"  {image['image']}   {image['type']:>8}   {mu:>12.3f}      {big:>8.3f} ({big / mu - 1:+5.1%})          {small:>8.3f} ({small / mu - 1:+5.1%})")
print("\nThe areas match |mu| to a few percent. The small leftover is because the source is not a point:")
print("magnification varies a little across it. With a source 2.5 times smaller the agreement gets better,")
print("which is what we expect if the formula mu = 1/det A is right in the limit of a small source.\n")

cmap = ListedColormap(["white", "0.35", "tab:blue", "tab:orange"])
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
axes[0].imshow(source_labels, origin="lower", extent=(s_axis[0], s_axis[-1], s_axis[0], s_axis[-1]), cmap=cmap, vmin=0, vmax=3)
axes[0].set(title="source plane (an 'L')", xlabel="x - x_beta [arcsec]", ylabel="y - y_beta [arcsec]")
for k, (image, labels) in enumerate(zip(images, pictures)):
    axes[k + 1].imshow(labels, origin="lower", extent=(axis[0], axis[-1], axis[0], axis[-1]), cmap=cmap, vmin=0, vmax=3)
    axes[k + 1].set(title=f"image {image['image']} ({image['type']})\nmu = {image['magnification']:+.2f}, area x{r_big[k]:.2f}", xlabel="x - x_image [arcsec]")
    axes[k + 1].set_yticks([])
fig.suptitle("Minima keep the L's handedness; saddles are mirror images. Panels 1-4 share one scale; panel 0 is enlarged x6.", fontsize=9.5, y=1.03)
fig.tight_layout()
os.makedirs("learn_output", exist_ok=True)
fig.savefig("learn_output/lab3_magnification_area.png", dpi=140, bbox_inches="tight")
print("figure saved to learn_output/lab3_magnification_area.png")
