"""
Subhalo Detection Runner (final refine stage)
=============================================

This is the last stage of the tiled subhalo pipeline, run as ONE job **after**
all tile jobs (``main_subhalo.py``) have finished. It mirrors the third search
of the reference ``detect.py`` grid-search pipeline (``subhalo_refine``): it

  1. reads the per-tile summaries to find the highest-evidence tile,
  2. loads that tile's completed Result,
  3. refits the whole image plane with a DM subhalo whose (y, x) centre is a
     Gaussian **centred on that tile's best-fit subhalo position** (no longer
     confined to a tile), and
  4. compares the refined log-evidence to the no-subhalo baseline to give the
     final detection significance.

Launch it once, after the tiles + ``combine_tiles.py``:

    python subhalo_refine.py

Testing branch: dataset, filter and the path_prefixes are HARDCODED below
(J24 / F277W / final_outputs). The only optional command-line input is:

Arguments
---------
argv[1]  mass   search name  (optional, default "mass_EPL")
"""

import json
import os
import sys
from os import path

from autonerves import jax_wrapper  # noqa: F401  (sets JAX env before other imports)

import autofit as af
import autolens as al
from autonerves import conf
import numpy as np

from slam_pipeline.subhalo import tiling
from slam_pipeline.subhalo.loaders import load_result


# ---------------------------------------------------------------------------
# Paths (identical layout to the main_runner_*.py / main_subhalo.py scripts)
# ---------------------------------------------------------------------------
# Repo root = the parent of this script's proposed_subhalo/ directory, so the
# scripts run locally (or on any cluster checkout) without a hard-coded path.
cosma_path = path.dirname(path.dirname(path.abspath(__file__)))
workspace_path = cosma_path
config_path = path.join(cosma_path, "config")
data_path = path.join(workspace_path, "data", "cowls_sam")

use_jax = True


# ---------------------------------------------------------------------------
# Hardcoded target (testing branch) + command-line arguments
# ---------------------------------------------------------------------------
dataset_name = "COSJ100024+021749"
filt = "F277W"
# Chain outputs (READ-ONLY input) live per lens + filter:
# final_outputs/<dataset>/<filt>/<prefix>/. The baseline, tile results and the
# refine search live under subhalo_outputs/<dataset>/<filt>/ instead, so
# final_outputs/ stays a clean mirror of the finished chains.
CHAIN_OUTPUT_PATH = path.join(cosma_path, "final_outputs", dataset_name, filt)
output_path = path.join(cosma_path, "subhalo_outputs", dataset_name, filt)
conf.instance.push(new_path=config_path, output_path=output_path)
MASS_PREFIX = "mass_models"
MASS_NAME = str(sys.argv[1]) if len(sys.argv) > 1 else "mass_EPL"
# Must match the tag main_subhalo.py / prepare_subhalo_baseline.py derived from
# the same mass name, so the refine stage loads the matching baseline and tiles.
MASS_TAG = MASS_NAME.replace("mass_", "")


# ---------------------------------------------------------------------------
# Refine configuration  <-- keep in sync with main_subhalo.py where relevant
# ---------------------------------------------------------------------------
# Keep in sync with main_subhalo.py: NFWSph sampled in (kappa_s, r_s), Amvrosiadis
# priors. r_s limits are in kpc and converted to arcsec at the lens redshift.
SUBHALO_KAPPA_S_LIMITS = [1e-4, 1.0]            # log-uniform: -4 < log10(kappa_s) < 0
SUBHALO_SCALE_RADIUS_KPC_LIMITS = [1e-3, 10.0]  # log-uniform: -3 < log10(r_s/kpc) < 1
CENTRE_SIGMA_SCALE = 1.0           # 'a' for model_centred_absolute (Gaussian centre-prior width)
N_LIVE = 600                       # nautilus live points (larger than tiles: final refined fit)
N_BATCH = 16

FILTER_PIXEL_SCALES = {
    "F444W": 0.06,
    "F277W": 0.06,
    "F150W": 0.03,
    "F115W": 0.03,
}
PSF_FILENAME = "psf.fits"  # the reduction's STPSF kernel (data/cowls_sam/README.md); psf95pc.fits existed only in data/cowls/


# ---------------------------------------------------------------------------
# Dataset: load and mask (identical to main_subhalo.py)
# ---------------------------------------------------------------------------
ps = FILTER_PIXEL_SCALES[filt]
dataset_path = path.join(data_path, dataset_name, filt)

dataset = al.Imaging.from_fits(
    data_path=path.join(dataset_path, "data.fits"),
    noise_map_path=path.join(dataset_path, "noise_map.fits"),
    psf_path=path.join(dataset_path, PSF_FILENAME),
    pixel_scales=ps,
    check_noise_map=False,
)

with open(path.join(data_path, dataset_name, "info.json"), "r") as file:
    info_file = json.load(file)

# One grid per source feature: a single grid or, since 2026-11-03, a list of them (the top-level
# slam_pipeline.positions_util "__Position Sets__"; J18's E+W and N+S pairs are two sets).
_positions_obj = al.from_json(file_path=path.join(data_path, dataset_name, "positions.json"))
positions = [
    al.Grid2DIrregular(values=g)
    for g in (_positions_obj if isinstance(_positions_obj, list) else [_positions_obj])
]
mask_extra_galaxies = al.Mask2D.from_fits(
    file_path=path.join(dataset_path, "mask_extra_galaxies.fits"),
    pixel_scales=dataset.pixel_scales,
    invert=True,
)
dataset = dataset.apply_noise_scaling(mask=mask_extra_galaxies)
mask_radius = info_file["mask_radius"]
mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)
dataset = dataset.apply_mask(mask=mask)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[4, 2, 1],
    radial_list=[0.2, 0.4],
    centre_list=[(0.0, 0.0)],
)
dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)
dataset = dataset.apply_sparse_operator_cpu()


# ---------------------------------------------------------------------------
# Load the completed mass-stage result (chain is NOT re-run). source_pix[1] is
# NOT loaded: source model, adapt images and positions all come from the mass
# result (tiling.analysis_from mirrors the main pipeline's positions flow).
# ---------------------------------------------------------------------------
mass_analysis = al.AnalysisImaging(
    dataset=dataset,
    use_jax=use_jax,
    positions_likelihood_list=[al.PositionsLH(threshold=0.2, positions=p) for p in positions],
)
mass_result = load_result(
    output_path=CHAIN_OUTPUT_PATH,
    path_prefix=MASS_PREFIX,
    unique_tag=dataset_name,
    name=MASS_NAME,
    analysis=mass_analysis,
)

# The analysis the refine fit runs with: identical construction to the
# baseline and tile fits (adapt images from the mass-stage result).
subhalo_analysis = tiling.analysis_from(
    dataset=dataset,
    mass_result=mass_result,
    positions=positions,
)


# ---------------------------------------------------------------------------
# Load the shared no-subhalo baseline (produced by prepare_subhalo_baseline.py).
# ---------------------------------------------------------------------------
baseline_unique_tag = f"{dataset_name}_subhalo_baseline_{MASS_TAG}"
baseline_analysis = subhalo_analysis
subhalo_no_subhalo_result = load_result(
    output_path=output_path,
    path_prefix="subhalo",
    unique_tag=baseline_unique_tag,
    name="subhalo_base",
    analysis=baseline_analysis,
)
baseline_log_evidence = float(subhalo_no_subhalo_result.samples.log_evidence)
print(f"Loaded no-subhalo baseline; log_evidence = {baseline_log_evidence:.4f}")


# ---------------------------------------------------------------------------
# Find the highest-evidence tile from the per-tile summary JSONs.
# ---------------------------------------------------------------------------
summary_dir = path.join(output_path, "subhalo_tiles", MASS_TAG)
tile_files = sorted(f for f in os.listdir(summary_dir) if f.startswith("tile_") and f.endswith(".json"))
if not tile_files:
    raise FileNotFoundError(
        f"No tile summaries in {summary_dir}. Run the tile jobs (main_subhalo.py) first."
    )

records = [json.load(open(path.join(summary_dir, f))) for f in tile_files]
winner = max(records, key=lambda r: r["delta_log_evidence"])
winner_index = int(winner["tile_index"])
print(
    f"Highest-evidence tile: index {winner_index} "
    f"(delta_logE = {winner['delta_log_evidence']:.3f}, "
    f"centre = ({winner['best_fit_centre_y']:.3f}, {winner['best_fit_centre_x']:.3f}) arcsec, "
    f"kappa_s = {winner['best_fit_kappa_s']:.3e}, "
    f"r_s = {winner['best_fit_scale_radius']:.3f} arcsec)"
)


# ---------------------------------------------------------------------------
# Load the winning tile's full Result (needed for model_centred_absolute).
# ---------------------------------------------------------------------------
winning_tile_result = load_result(
    output_path=output_path,
    path_prefix="subhalo",
    unique_tag=f"{dataset_name}_subhalo_tile_{MASS_TAG}_{winner_index:03d}",
    name=f"subhalo_tile_{winner_index:03d}",
    analysis=tiling.analysis_from(
        dataset=dataset,
        mass_result=mass_result,
        positions=positions,
    ),
)


# ---------------------------------------------------------------------------
# Refine: full-frame fit with the subhalo centre a Gaussian at the winner.
# ---------------------------------------------------------------------------
settings_search = af.SettingsSearch(
    path_prefix="subhalo",
    unique_tag=f"{dataset_name}_subhalo_refine_{MASS_TAG}",
    info=None,
    session=None,
    number_of_cores=16,
)

refine_result = tiling.subhalo_refine(
    settings_search=settings_search,
    dataset=dataset,
    mass_result=mass_result,
    subhalo_no_subhalo_result=subhalo_no_subhalo_result,
    winning_tile_result=winning_tile_result,
    subhalo_mass=af.Model(al.mp.NFWSph),
    kappa_s_limits=SUBHALO_KAPPA_S_LIMITS,
    scale_radius_kpc_limits=SUBHALO_SCALE_RADIUS_KPC_LIMITS,
    centre_sigma_scale=CENTRE_SIGMA_SCALE,
    positions=positions,
    n_live=N_LIVE,
    n_batch=N_BATCH,
)


# ---------------------------------------------------------------------------
# Summary: final detection significance vs the no-subhalo baseline.
# ---------------------------------------------------------------------------
refine_log_evidence = float(refine_result.samples.log_evidence)
subhalo_inst = refine_result.instance.galaxies.subhalo.mass

# Derive M_200 and concentration from the fitted (kappa_s, r_s), as in main_subhalo.py.
lens_redshift = subhalo_no_subhalo_result.instance.galaxies.lens.redshift
source_redshift = subhalo_no_subhalo_result.instance.galaxies.source.redshift
kpc_per_arcsec = float(
    al.cosmo.Planck15().kpc_per_arcsec_from(redshift=lens_redshift, xp=np)
)

summary = {
    "dataset": dataset_name,
    "filter": filt,
    "mass_name": MASS_NAME,
    "winning_tile_index": winner_index,
    "log_evidence_no_subhalo": baseline_log_evidence,
    "log_evidence_with_subhalo_refined": refine_log_evidence,
    "delta_log_evidence_refined": refine_log_evidence - baseline_log_evidence,
    "best_fit_kappa_s": float(subhalo_inst.kappa_s),
    "best_fit_scale_radius": float(subhalo_inst.scale_radius),  # arcsec
    "best_fit_scale_radius_kpc": float(subhalo_inst.scale_radius) * kpc_per_arcsec,
    "best_fit_concentration": float(
        subhalo_inst.concentration(
            redshift_profile=lens_redshift, redshift_source=source_redshift
        )
    ),
    "best_fit_mass_at_200": float(
        subhalo_inst.mass_at_200_solar_masses(
            redshift_object=lens_redshift, redshift_source=source_redshift
        )
    ),
    "best_fit_centre_y": float(subhalo_inst.centre[0]),
    "best_fit_centre_x": float(subhalo_inst.centre[1]),
}

with open(path.join(summary_dir, "refine.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY", json.dumps(summary, indent=2))
print(f"\nWrote {path.join(summary_dir, 'refine.json')}")
