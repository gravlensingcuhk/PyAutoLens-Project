"""
Subhalo Detection Runner (one job per image-plane tile)
=======================================================

This is the efficient "load-from-output" mode. It does **not** re-run the
source -> light -> mass SLaM chain. Your submitted ``main_runner_*.py`` jobs
already wrote those results to ``final_outputs/`` (read-only input); the
no-subhalo baseline from ``prepare_subhalo_baseline.py`` and everything this
script writes live under ``subhalo_outputs/``. This script loads both back via
the Aggregator and runs only the single subhalo tile it is responsible for.

Launch 16 independent jobs, one per tile, e.g.:

    python main_subhalo.py 0
    python main_subhalo.py 1
    ...
    python main_subhalo.py 15

Testing branch: dataset, filter and the path_prefixes are HARDCODED below
(J24 / F277W / final_outputs). The only command-line inputs are:

Arguments
---------
argv[1]  tile index         0 .. (NUMBER_OF_TILES**2 - 1)
argv[2]  mass   search name (optional, default "mass_EPL";
                            pass "mass_multipole" to detect on the PowerLaw +
                            multipoles model instead. The name is folded into
                            all unique_tags / summary dirs so EPL and multipole
                            scans never collide.)

Each job writes its own result under a tile-specific ``unique_tag`` and a small
summary JSON under
``subhalo_outputs/<dataset>/<filter>/subhalo_tiles/<mass_tag>/tile_###.json``.
After all 16 finish, run ``combine_tiles.py`` to assemble the delta-log-evidence
map.
"""

import json
import os
import sys
import time
from os import path

from autonerves import jax_wrapper  # noqa: F401  (sets JAX env before other imports)

import autofit as af
import autolens as al
from autonerves import conf
import numpy as np

from slam_pipeline.subhalo import tiling, detect
from slam_pipeline.subhalo.loaders import (
    load_result,
    load_search_output,
    log_evidence_of,
)


# ---------------------------------------------------------------------------
# Paths (identical layout to the main_runner_*.py scripts)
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
# final_outputs/<dataset>/<filt>/<prefix>/. All subhalo searches and tile
# summaries WRITE under subhalo_outputs/<dataset>/<filt>/ instead, so
# final_outputs/ stays a clean mirror of the finished chains.
CHAIN_OUTPUT_PATH = path.join(cosma_path, "final_outputs", dataset_name, filt)
output_path = path.join(cosma_path, "subhalo_outputs", dataset_name, filt)
conf.instance.push(new_path=config_path, output_path=output_path)

tile_index = int(sys.argv[1])

# path_prefix where the already-finished chain's mass stages live.
MASS_PREFIX = "mass_models"
# The base smooth mass model for subhalo detection. The main runners fit BOTH
# "mass_EPL" (PowerLaw) and, after it, "mass_multipole" (PowerLaw + m=3,4
# multipoles) under MASS_PREFIX. Default is "mass_EPL"; pass "mass_multipole"
# to build detection on the final, most complete smooth model instead (so
# residuals are not just smooth-mass inadequacy).
MASS_NAME = str(sys.argv[2]) if len(sys.argv) > 2 else "mass_EPL"
# Short tag ("multipole" / "EPL") folded into every unique_tag and the summary
# dir, so an EPL-based scan and a multipole-based scan never collide on disk
# (a baseline fit on one mass model must never be loaded for tiles built on
# the other).
MASS_TAG = MASS_NAME.replace("mass_", "")

# Pixel scale + PSF per filter. CHECK these against your data reduction.
FILTER_PIXEL_SCALES = {
    "F444W": 0.06,
    "F277W": 0.06,
    "F150W": 0.03,
    "F115W": 0.03,
}
PSF_FILENAME = "psf.fits"  # the reduction's STPSF kernel (data/cowls_sam/README.md); psf95pc.fits existed only in data/cowls/





# ---------------------------------------------------------------------------
# Dataset: load and mask (identical to main_runner_*.py)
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
# Subhalo scan configuration  <-- TUNE HERE
# ---------------------------------------------------------------------------
GRID_DIMENSION_ARCSEC = np.round(2*mask_radius)        # search region is +- this many arcsec
NUMBER_OF_TILES = 4                # tiles per side -> 4x4 = 16 jobs
# NFWSph is sampled DIRECTLY in (kappa_s, scale_radius) with independent
# log-uniform priors, matching Amvrosiadis et al.: -4 < log10(kappa_s) < 0 and
# -3 < log10(r_s/kpc) < 1. Concentration is free (derived post-hoc from kappa_s
# & r_s, NOT tied to a mass-concentration relation); M_200 & c are recorded in
# the JSON via the profile's cosmology methods. r_s limits are in kpc and are
# converted to arcsec at the lens redshift inside tiling.py.
SUBHALO_KAPPA_S_LIMITS = [1e-4, 1.0]          # log-uniform: -4 < log10(kappa_s) < 0
SUBHALO_SCALE_RADIUS_KPC_LIMITS = [1e-3, 10.0]  # log-uniform: -3 < log10(r_s/kpc) < 1
N_LIVE = 200                       # nautilus live points per tile
N_BATCH = 16                       # match request_cpus: one full JAX vmap wave over 16 cores

# Build the tile we are responsible for.
tiles = tiling.make_tiles(
    grid_dimension_arcsec=GRID_DIMENSION_ARCSEC,
    number_of_tiles=NUMBER_OF_TILES,
)
tile = tiles[tile_index]
print(
    f"RUNNING Dataset: {dataset_name}, Filter: {filt}, Tile {tile_index} "
    f"(iy={tile['iy']}, ix={tile['ix']}; "
    f"y [{tile['y0']:.2f},{tile['y1']:.2f}], x [{tile['x0']:.2f},{tile['x1']:.2f}]) "
    f"on mass model {MASS_NAME}"
)

# ---------------------------------------------------------------------------
# Load the COMPLETED mass-stage result (the chain is NOT re-run).
#
# source_pix[1] is NOT loaded: the fits take their source model, adapt images
# AND positions threshold from the mass result (tiling.analysis_from mirrors
# the main pipeline's positions flow: hand-marked sets, threshold = 3x the
# mass result's scatter on the marks, floored 0.075, capped 0.15).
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
print(f"Loaded {MASS_NAME} result from {CHAIN_OUTPUT_PATH}.")

# The analysis every subhalo-stage fit (baseline + tiles) runs with: adapt
# images from the mass-stage result, hand-marked positions with the main
# pipeline's chained-threshold flow.
subhalo_analysis = tiling.analysis_from(
    dataset=dataset,
    mass_result=mass_result,
    positions=positions,
)


# ---------------------------------------------------------------------------
# No-subhalo baseline: ONE shared result for all 16 tiles.
#
# It is written under a tile-independent unique_tag by
# prepare_subhalo_baseline.py. If that preparation job is still running when a
# tile starts, wait for it (rather than 16 jobs racing to fit the same
# baseline). If it never appears, fall back to fitting it here.
# ---------------------------------------------------------------------------
baseline_unique_tag = f"{dataset_name}_subhalo_baseline_{MASS_TAG}"
BASELINE_WAIT_TIMEOUT_S = 6 * 3600  # 6 h; raise if your baseline takes longer
BASELINE_POLL_S = 60


def _baseline_completed() -> bool:
    try:
        so = load_search_output(
            output_path=output_path,
            path_prefix="subhalo",
            unique_tag=baseline_unique_tag,
            name="subhalo_base",
        )
        return bool(so.is_complete)
    except FileNotFoundError:
        return False


if not _baseline_completed():
    print(
        f"No-subhalo baseline ({baseline_unique_tag}/subhalo_base) not found. "
        f"Waiting up to {BASELINE_WAIT_TIMEOUT_S/3600:.1f} h for "
        f"prepare_subhalo_baseline.py to finish..."
    )
    waited = 0
    while waited < BASELINE_WAIT_TIMEOUT_S and not _baseline_completed():
        time.sleep(BASELINE_POLL_S)
        waited += BASELINE_POLL_S
        if waited % 600 == 0:
            print(f"  ...still waiting for baseline ({waited/60:.0f} min elapsed)")

if not _baseline_completed():
    # Fallback: fit the baseline in this job. The unique_tag is shared, so if
    # multiple tiles reach here the filesystem-level resume ensures only one
    # samples; the rest load the completed result.
    print("Baseline still absent after wait; fitting it in this job as a fallback.")
    settings_baseline = af.SettingsSearch(
        path_prefix="subhalo",
        unique_tag=baseline_unique_tag,
        info=None,
        session=None,
        number_of_cores=16,
    )
    detect.subhalo_no_subhalo(
        settings_search=settings_baseline,
        dataset=dataset,
        analysis=subhalo_analysis,
        mass_result=mass_result,
        n_batch=N_BATCH,
        use_chained_model=False,
        reset_multipoles=True,
        reset_shear=True,
    )

# Load the (now complete) baseline as a full Result.
subhalo_no_subhalo_result = load_result(
    output_path=output_path,
    path_prefix="subhalo",
    unique_tag=baseline_unique_tag,
    name="subhalo_base",
    analysis=subhalo_analysis,
)
subhalo_no_subhalo_settings_dict = {
    "chaining": False,
    "reset_multipoles": True,
    "reset_shear": True,
}
baseline_log_evidence = float(subhalo_no_subhalo_result.samples.log_evidence)
print(f"Loaded no-subhalo baseline; log_evidence = {baseline_log_evidence:.4f}")


# ---------------------------------------------------------------------------
# SUBHALO TILE FIT: the only Nautilus run this job performs.
# ---------------------------------------------------------------------------
tile_unique_tag = f"{dataset_name}_subhalo_tile_{MASS_TAG}_{tile_index:03d}"

settings_search = af.SettingsSearch(
    path_prefix="subhalo",
    unique_tag=tile_unique_tag,
    info=None,
    session=None,
    number_of_cores=16,
)

subhalo_mass = af.Model(al.mp.NFWSph)

tile_result = tiling.subhalo_tile(
    settings_search=settings_search,
    dataset=dataset,
    mass_result=mass_result,
    subhalo_no_subhalo_result=subhalo_no_subhalo_result,
    subhalo_no_subhalo_settings_dict=subhalo_no_subhalo_settings_dict,
    tile=tile,
    subhalo_mass=subhalo_mass,
    kappa_s_limits=SUBHALO_KAPPA_S_LIMITS,
    scale_radius_kpc_limits=SUBHALO_SCALE_RADIUS_KPC_LIMITS,
    positions=positions,
    n_live=N_LIVE,
    n_batch=N_BATCH,
)


# ---------------------------------------------------------------------------
# Summary: write one JSON per tile so combine_tiles.py can build the map.
# ---------------------------------------------------------------------------
summary_dir = path.join(output_path, "subhalo_tiles", MASS_TAG)
os.makedirs(summary_dir, exist_ok=True)

tile_log_evidence = float(tile_result.samples.log_evidence)
subhalo_inst = tile_result.instance.galaxies.subhalo.mass

# Derive M_200 and concentration from the fitted (kappa_s, r_s) under Planck15
# (the same cosmology PyAutoLens/Amvrosiadis use), using the lens & source
# redshifts. r_s is also reported in kpc (the units of the Amvrosiadis prior).
lens_redshift = subhalo_no_subhalo_result.instance.galaxies.lens.redshift
source_redshift = subhalo_no_subhalo_result.instance.galaxies.source.redshift
kpc_per_arcsec = float(
    al.cosmo.Planck15().kpc_per_arcsec_from(redshift=lens_redshift, xp=np)
)

summary = {
    "dataset": dataset_name,
    "filter": filt,
    "mass_name": MASS_NAME,
    "tile_index": tile_index,
    "number_of_tiles": NUMBER_OF_TILES,
    "grid_dimension_arcsec": GRID_DIMENSION_ARCSEC,
    "tile": tile,
    "log_evidence_no_subhalo": baseline_log_evidence,
    "log_evidence_with_subhalo": tile_log_evidence,
    "delta_log_evidence": tile_log_evidence - baseline_log_evidence,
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

with open(path.join(summary_dir, f"tile_{tile_index:03d}.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY", json.dumps(summary, indent=2))
print(f"\nWrote {path.join(summary_dir, f'tile_{tile_index:03d}.json')}")
