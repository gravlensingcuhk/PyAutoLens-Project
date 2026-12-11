"""
Prepare the no-subhalo baseline (run ONCE, before the 16 tile jobs)
===================================================================

The tiled subhalo scan compares every tile's log-evidence against a SINGLE
no-subhalo baseline. Running that baseline once (instead of once per tile)
saves ~16 baseline fits' worth of compute and gives every tile the *same* reference evidence,
which is what makes the delta-log-evidence map clean and comparable.

This script:

  1. loads the masked dataset exactly as the main runners do;
  2. loads the already-completed smooth mass model result (default
     ``mass_EPL``) from ``final_outputs/`` via the Aggregator (the chain is
     NOT re-run; source_pix[1] is not needed — source model, adapt images and
     positions all come from the mass-stage result);
  3. runs ONE ``af.Nautilus`` fit of the mass model *without* a subhalo,
     writing it to a tile-independent ``unique_tag`` so every tile job loads
     the same baseline.

Launch it on its own, e.g.:

    uv run python prepare_subhalo_baseline.py

Testing branch: dataset, filter and the path_prefixes are HARDCODED below
(J24 / F277W / final_outputs). The only optional command-line input is:

Arguments
---------
argv[1]  mass   search name  (optional, default "mass_EPL")

Pass argv[1]="mass_multipole" to base detection on the PowerLaw + multipoles
model instead.
"""

import json
import sys
from os import path

from autonerves import jax_wrapper  # noqa: F401  (sets JAX env before other imports)

import autofit as af
import autolens as al
from autonerves import conf
import numpy as np

from slam_pipeline.subhalo import detect
from slam_pipeline.subhalo.loaders import load_search_output, log_evidence_of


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
# final_outputs/<dataset>/<filt>/<prefix>/. The baseline search WRITES under
# subhalo_outputs/<dataset>/<filt>/ instead, so final_outputs/ stays a clean
# mirror of the finished chains.
CHAIN_OUTPUT_PATH = path.join(cosma_path, "final_outputs", dataset_name, filt)
output_path = path.join(cosma_path, "subhalo_outputs", dataset_name, filt)
conf.instance.push(new_path=config_path, output_path=output_path)
mass_prefix = "mass_models"
# Smooth mass model the detection builds on (mass_EPL is fit first, then
# mass_multipole with m=3,4 multipoles). The baseline MUST match the mass model
# the tiles load in main_subhalo.py, so it shares the same default.
mass_name = str(sys.argv[1]) if len(sys.argv) > 1 else "mass_EPL"
# Short tag folded into the baseline unique_tag so an EPL baseline and a
# multipole baseline coexist; MUST match the tag the tile jobs derive from
# their own mass-name argument.
mass_tag = mass_name.replace("mass_", "")

# Pixel scale per filter. CHECK against your data reduction if you change filters.
FILTER_PIXEL_SCALES = {
    "F444W": 0.06,
    "F277W": 0.06,
    "F150W": 0.03,
    "F115W": 0.03,
}
PSF_FILENAME = "psf.fits"  # the reduction's STPSF kernel (data/cowls_sam/README.md); psf95pc.fits existed only in data/cowls/

ps = FILTER_PIXEL_SCALES[filt]


# ---------------------------------------------------------------------------
# Dataset: load and mask (identical to main_runner_*.py)
# ---------------------------------------------------------------------------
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

print(
    f"BASELINE  Dataset: {dataset_name}, Filter: {filt}, Mask: {mask_radius}\n"
    f"          mass_prefix={mass_prefix}, mass_name={mass_name}"
)


# ---------------------------------------------------------------------------
# Load the COMPLETED mass-stage result via the Aggregator (the chain is NOT
# re-run). source_pix[1] is NOT loaded: the baseline takes its source model,
# adapt images and positions threshold from the mass result (tiling.analysis_from
# mirrors the main pipeline's positions flow: hand-marked sets, threshold = 3x
# the mass result's scatter on the marks, floored 0.075, capped 0.15).
# ---------------------------------------------------------------------------
from slam_pipeline.subhalo import tiling  # noqa: E402
from slam_pipeline.subhalo.loaders import load_result  # noqa: E402

mass_analysis = al.AnalysisImaging(
    dataset=dataset,
    use_jax=use_jax,
    positions_likelihood_list=[al.PositionsLH(threshold=0.2, positions=p) for p in positions],
)
mass_result = load_result(
    output_path=CHAIN_OUTPUT_PATH,
    path_prefix=mass_prefix,
    unique_tag=dataset_name,
    name=mass_name,
    analysis=mass_analysis,
)

# The analysis the baseline fit runs with: identical construction to the tile
# fits (adapt images from the mass-stage result, hand-marked positions).
subhalo_analysis = tiling.analysis_from(
    dataset=dataset,
    mass_result=mass_result,
    positions=positions,
)


# ---------------------------------------------------------------------------
# Run the no-subhalo baseline ONCE, under a tile-independent unique_tag so all
# 16 tile jobs load the exact same result.
#
# If this baseline was already produced (e.g. a re-run), Nautilus sees the
# .completed marker and returns instantly without re-sampling.
# ---------------------------------------------------------------------------
N_BATCH = 16  # match request_cpus: one full JAX vmap wave over 16 cores

baseline_unique_tag = f"{dataset_name}_subhalo_baseline_{mass_tag}"

settings_search = af.SettingsSearch(
    path_prefix="subhalo",
    unique_tag=baseline_unique_tag,
    info=None,
    session=None,
    number_of_cores=16,
)

subhalo_no_subhalo_result, subhalo_no_subhalo_settings_dict = detect.subhalo_no_subhalo(
    settings_search=settings_search,
    dataset=dataset,
    analysis=subhalo_analysis,
    mass_result=mass_result,
    n_batch=N_BATCH,
    use_chained_model=False,
    reset_multipoles=True,
    reset_shear=True,
)

baseline_log_evidence = float(subhalo_no_subhalo_result.samples.log_evidence)

print("\n=== SUBHALO BASELINE COMPLETE ===")
print(f"  dataset        : {dataset_name}")
print(f"  filter         : {filt}")
print(f"  unique_tag     : {baseline_unique_tag}")
print(f"  mass_name      : {mass_name}")
print(f"  log_evidence   : {baseline_log_evidence:.4f}")
print(
    "Tile jobs will load this result from:\n"
    f"  {path.join(output_path, 'subhalo', baseline_unique_tag, 'subhalo_base')}"
)
