"""
Audit the hand-marked image positions against the best mass models.

For each lens: ray-shoot the marked positions through the max-likelihood
tracer of the best completed mass result, report the source-plane scatter
per position set, solve the multiple images of the mean source position
with `al.PointSolver`, and match the solved images back to the marks.

J18 gets two mark sets checked: the shipped `data/cowls_sam` copy (stale,
2026-11-03) and the reduction repo's re-marked copy (2026-11-05).

Outputs a table to stdout and one overlay figure per lens under
figures/positions_audit/.

Usage: uv run python data_prep/check_positions_marks.py
"""

import json
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from autonerves import jax_wrapper  # noqa: F401

import autolens as al

from slam_pipeline.positions_util import positions_sets_from

PYAUTOLENS_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REDUCTION = "/Users/samlange/Code/current_projects/JWST_lenses_data_reduction"

LENSES = {
    "COSJ095921+020638": {
        "label": "J0959",
        "band": "F150W",
        "pixel_scale": 0.03,
        "zip": (
            "output_sam_v10/mass_models/COSJ095921+020638/mass_EPL/"
            "a47af492232ecf7dec2fbefbd2b553de.zip"
        ),
        "tracer_entry": "files/tracer.json",
        "positions": ["data/cowls_sam/COSJ095921+020638/positions.json"],
        "positions_labels": ["shipped (= reduction repo)"],
        "model": "v10 aspNN mass_EPL",
    },
    "COSJ100018+022138": {
        "label": "J18",
        "band": "F150W",
        "pixel_scale": 0.03,
        "zip": (
            "output_sam_mb_v10/mass_models_mb/COSJ100018+022138_mb/"
            "mass_multipole/289936e3e29f3a65351f606f2252effe.zip"
        ),
        "tracer_entry": "analyses/analysis_0/files/tracer.json",
        "positions": [
            "data/cowls_sam/COSJ100018+022138/positions.json",
            REDUCTION + "/data/stamps/cowls-mahler/complex/"
            "COSJ100018+022138/F150W/stamp12_positions.json",
        ],
        "positions_labels": ["shipped (2026-11-03, STALE)", "reduction repo (2026-11-05 re-mark)"],
        "model": "mb-hil v10 mass_multipole",
    },
    "COSJ100024+021749": {
        "label": "J24",
        "band": "F444W",
        "pixel_scale": 0.06,
        "zip": (
            "output_sam_v10/mass_models/COSJ100024+021749/mass_multipole/"
            "dd7283a48e796d7fdee58d33579d53e4.zip"
        ),
        "tracer_entry": "files/tracer.json",
        "positions": ["data/cowls_sam/COSJ100024+021749/positions.json"],
        "positions_labels": ["shipped (= reduction repo)"],
        "model": "v10 aspNN mass_multipole",
    },
}


def tracer_from_zip(zip_path: str, entry: str):
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extract(entry, tmp)
        return al.from_json(os.path.join(tmp, entry))


def positions_info_from_zip(zip_path: str) -> str:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith("positions.info")]
        if not names:
            return "(no positions.info)"
        return z.read(names[0]).decode().strip()


def scatter_stats(sets, tracer):
    """Per-set source-plane scatter of the marks under the tracer."""
    out = []
    for positions in sets:
        marks = np.asarray(positions)
        deflections = np.asarray(
            tracer.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=marks))
        )
        beta = marks - deflections
        mean = beta.mean(axis=0)
        offsets = np.linalg.norm(beta - mean, axis=1)
        pairwise = np.linalg.norm(beta[:, None, :] - beta[None, :, :], axis=-1)
        out.append(
            {
                "marks": marks,
                "beta": beta,
                "mean": mean,
                "offsets": offsets,
                "max_pairwise": float(pairwise.max()),
                "max_offset": float(offsets.max()),
            }
        )
    return out


def solved_images(tracer, mean):
    solver = al.PointSolver.for_limits_and_scale(
        y_min=-2.5, y_max=2.5, x_min=-2.5, x_max=2.5,
        scale=0.05, pixel_scale_precision=0.001,
    )
    images = np.asarray(
        solver.solve(tracer=tracer, source_plane_coordinate=tuple(mean))
    )
    return images[np.isfinite(images).all(axis=1)]


def audit_lens(name, cfg):
    print(f"\n{'=' * 78}\n{cfg['label']} ({name}) — model: {cfg['model']}")
    tracer = tracer_from_zip(cfg["zip"], cfg["tracer_entry"])
    info = positions_info_from_zip(cfg["zip"])
    for line in info.splitlines():
        if "threshold" in line.lower() or "separation" in line.lower():
            print(f"  [zip positions.info] {line.strip()}")

    all_stats = []
    for pos_path, pos_label in zip(cfg["positions"], cfg["positions_labels"]):
        sets = positions_sets_from(pos_path)
        stats = scatter_stats(sets, tracer)
        all_stats.append(stats)
        print(f"\n  marks: {pos_label} ({os.path.basename(pos_path)})")
        for i, s in enumerate(stats):
            marks_str = ", ".join(f"({m[0]:+.3f},{m[1]:+.3f})" for m in s["marks"])
            print(f"    set {i + 1} [{marks_str}]")
            print(
                f"      beta mean ({s['mean'][0]:+.4f},{s['mean'][1]:+.4f})  "
                f"max offset from mean {s['max_offset']:.4f}\"  "
                f"max pairwise {s['max_pairwise']:.4f}\""
            )
            for m, o in zip(s["marks"], s["offsets"]):
                flag = "  <-- worst" if o == s["offsets"].max() and len(s["marks"]) > 2 else ""
                print(f"        ({m[0]:+.3f},{m[1]:+.3f}) -> offset {o:.4f}\"{flag}")
        for i, s in enumerate(stats):
            s["images"] = solved_images(tracer, s["mean"])
            print(f"      set {i + 1}: {len(s['images'])} solved images of the mean source position")
            for img in s["images"]:
                d = np.linalg.norm(s["marks"] - img, axis=1)
                j = int(np.argmin(d))
                print(
                    f"        image ({img[0]:+.3f},{img[1]:+.3f})  "
                    f"nearest mark ({s['marks'][j][0]:+.3f},{s['marks'][j][1]:+.3f}) "
                    f"at {d[j]:.4f}\""
                )
    return all_stats


def radial_median_subtract(data, cy, cx):
    """Azimuthal-median radial profile subtracted, interpolated per pixel."""
    yy, xx = np.indices(data.shape)
    r = np.hypot(yy - cy, xx - cx)
    r_int = np.round(r).astype(int)
    max_r = r_int.max()
    medians = np.zeros(max_r + 1)
    for i in range(max_r + 1):
        vals = data[r_int == i]
        medians[i] = np.nanmedian(vals) if vals.size else 0.0
    counts = np.bincount(r_int.ravel(), minlength=max_r + 1)
    smooth = np.convolve(medians * counts, np.ones(5) / 5, mode="same") / np.convolve(
        counts, np.ones(5) / 5, mode="same"
    )
    smooth[~np.isfinite(smooth)] = 0.0
    return data - smooth[r_int]


def figure(name, cfg, all_stats):
    data = fits.getdata(
        os.path.join(
            PYAUTOLENS_PROJECT, "data/cowls_sam", name, cfg["band"], "data.fits"
        )
    )
    ps = cfg["pixel_scale"]
    ny, nx = data.shape
    cy, cx = (ny - 1) / 2, (nx - 1) / 2
    # North-up, East-left stamps: array row -> +y downward is wrong; row 0 is
    # North so y increases upward as row index decreases. autolens (y,x) with
    # +y North: y = (cy - row) * ps, x = (cx - col) * ps... but stamps cut on
    # CD=diag(-1,1) have East left, so x = (col - cx)*ps is East-left +x.
    extent = [(nx / 2 - nx / 2) * 0.0]  # placeholder
    extent = [-(cx * ps), ((nx - 1 - cx) * ps), -(cy * ps), ((ny - 1 - cy) * ps)]
    residual = radial_median_subtract(np.nan_to_num(data, nan=0.0), cy, cx)
    r = {"J0959": 1.2, "J18": 1.2, "J24": 1.6}[cfg["label"]]
    fig, ax = plt.subplots(figsize=(7, 7))
    lim = np.nanpercentile(np.abs(residual), 99.5)
    ax.imshow(
        residual, origin="upper",
        extent=[extent[0], extent[1], extent[3], extent[2]],
        cmap="RdBu_r", vmin=-lim, vmax=lim,
    )
    colours = ["w", "r", "cyan", "magenta"]
    for k, stats in enumerate(all_stats):
        for i, s in enumerate(stats):
            ax.scatter(
                s["marks"][:, 1], s["marks"][:, 0],
                facecolors="none", edgecolors=colours[2 * k % len(colours)],
                s=180, linewidths=1.6, label=f"{cfg['positions_labels'][k]} set {i + 1}",
            )
            ax.scatter(
                s["images"][:, 1], s["images"][:, 0], marker="x", s=90,
                c=colours[(2 * k + 1) % len(colours)],
                label=f"solved images {cfg['positions_labels'][k]} set {i + 1}",
            )
    ax.set_xlim(r, -r)
    ax.set_ylim(-r, r)
    ax.set_xlabel("x (\")")
    ax.set_ylabel("y (\")")
    ax.set_title(f"{cfg['label']} marks audit ({cfg['band']}, lens median-subtracted)")
    ax.legend(fontsize=7, loc="upper right")
    out = os.path.join(
        PYAUTOLENS_PROJECT, "figures/positions_audit", f"{cfg['label']}_marks_audit.png"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    for name, cfg in LENSES.items():
        stats = audit_lens(name, cfg)
        figure(name, cfg, stats)


if __name__ == "__main__":
    main()
