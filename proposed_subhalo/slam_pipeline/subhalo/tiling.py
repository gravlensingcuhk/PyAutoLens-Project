"""
Subhalo Detection: Image-Plane Tiling
=====================================

The existing ``detect.subhalo_grid_search`` runs an ``af.SearchGridSearch``, which
evaluates every grid cell **inside a single process / single job**. For large
subhalo scans on a cluster it is faster and more robust to split the image plane
into a 2D grid of tiles and farm each tile out to an **independent job** (one
HTCondor job, one Nautilus fit, one tile).

This module mirrors the model-building logic of
``slam_pipeline.subhalo.detect.subhalo_grid_search`` exactly, but replaces the
grid search with a single ``af.Nautilus`` fit whose subhalo (y, x) centre is
confined to ONE tile via uniform priors.

Coordinate convention (PyAutoLens):
    centre_0 = image-plane **y** coordinate  (vertical, row)
    centre_1 = image-plane **x** coordinate  (horizontal, col)

Layout / row-major order used here:
    for iy in range(n):          # y (centre_0), top -> bottom
        for ix in range(n):      # x (centre_1), left -> right
            index = iy * n + ix
"""

import logging
from typing import Dict, List, Optional

import numpy as np

import autofit as af
import autolens as al

logger = logging.getLogger(__name__)

# Positions-penalty constants, mirroring the main pipeline
# (slam_pipeline/positions_util.py + main_runner_J24.py): the threshold is
# FACTOR x the previous result's source-plane scatter on the HAND-MARKED
# positions, floored at MINIMUM_THRESHOLD and capped at MAXIMUM_THRESHOLD.
# The cap matches main_runner_J24.py (positions_threshold_max = 0.15).
POSITIONS_FACTOR = 3.0
POSITIONS_MINIMUM_THRESHOLD = 0.075
POSITIONS_MAXIMUM_THRESHOLD = 0.15


def make_tiles(
    grid_dimension_arcsec: float = 3.0,
    number_of_tiles: int = 5,
) -> List[Dict[str, float]]:
    """
    Split the square search region ``[-grid_dimension_arcsec, +grid_dimension_arcsec]``
    (in arcseconds) into a ``number_of_tiles x number_of_tiles`` grid of tiles.

    Parameters
    ----------
    grid_dimension_arcsec
        Half-side length of the square search region centred on (0, 0)".
    number_of_tiles
        Number of tiles per side. Total jobs = number_of_tiles**2.

    Returns
    -------
    list of dict, one per tile, each with:
        index        : 0 .. (n*n - 1)            (row-major, y outer, x inner)
        iy, ix       : integer tile coordinates
        y0, y1       : centre_0 (y) prior bounds -> lower/upper (arcsec)
        x0, x1       : centre_1 (x) prior bounds -> lower/upper (arcsec)
    """
    n = int(number_of_tiles)
    if n < 1:
        raise ValueError("number_of_tiles must be >= 1")

    edges = np.linspace(-float(grid_dimension_arcsec), float(grid_dimension_arcsec), n + 1)

    tiles: List[Dict[str, float]] = []
    for iy in range(n):  # y (centre_0)
        for ix in range(n):  # x (centre_1)
            tiles.append(
                {
                    "index": iy * n + ix,
                    "iy": iy,
                    "ix": ix,
                    "y0": float(edges[iy]),
                    "y1": float(edges[iy + 1]),
                    "x0": float(edges[ix]),
                    "x1": float(edges[ix + 1]),
                }
            )
    return tiles


def _lens_model_from(
    mass_result,
    subhalo_no_subhalo_settings_dict: dict,
) -> af.Model:
    """
    Build the lens model component for the subhalo search, exactly as
    ``detect.subhalo_grid_search`` does.

    This is factored out so the no-subhalo baseline and every tile use the
    identical lens model construction (the only thing that differs between
    them is whether a subhalo galaxy is added).
    """
    if subhalo_no_subhalo_settings_dict.get("chaining", False):
        lens = mass_result.model_centred.galaxies.lens
        if subhalo_no_subhalo_settings_dict.get("reset_multipoles", False):
            # NOTE: the upstream detect.py has a latent typo where it sets
            # ``lens.multipole.m = ...`` for multipole_1/_3/_4. We set the
            # attribute on EACH multipole model itself, which is correct.
            if hasattr(lens, "multipole_1"):
                lens.multipole_1 = af.Model(al.mp.PowerLawMultipole)
                lens.multipole_1.m = 1
            if hasattr(lens, "multipole_3"):
                lens.multipole_3 = af.Model(al.mp.PowerLawMultipole)
                lens.multipole_3.m = 3
            if hasattr(lens, "multipole_4"):
                lens.multipole_4 = af.Model(al.mp.PowerLawMultipole)
                lens.multipole_4.m = 4
        if subhalo_no_subhalo_settings_dict.get("reset_shear", False):
            lens.shear = af.Model(al.mp.ExternalShear)
    else:
        lens = mass_result.model.galaxies.lens

    return lens


def positions_likelihood_list_from(
    mass_result,
    positions: Optional[List[al.Grid2DIrregular]],
    factor: float = POSITIONS_FACTOR,
    minimum_threshold: float = POSITIONS_MINIMUM_THRESHOLD,
    maximum_threshold: Optional[float] = POSITIONS_MAXIMUM_THRESHOLD,
) -> List[al.PositionsLH]:
    """
    The ``positions_likelihood_list`` for a subhalo-stage fit, mirroring the
    main pipeline (``slam_pipeline.positions_util.positions_likelihood_list_from``,
    reimplemented here because this directory is self-contained):

    - one ``PositionsLH`` per hand-marked position SET (``positions.json``;
      the marks are observations, never re-derived by ray-tracing the previous
      result's source centre, which is what undermagnified the old chains);
    - each threshold is ``factor`` x ``mass_result``'s source-plane scatter on
      that set, floored at ``minimum_threshold`` and capped at
      ``maximum_threshold``;
    - a set whose penalty cannot be built (fewer than two finite positions) is
      dropped with a warning, as in the main runners;
    - with no marked positions, falls back to the stock solved-positions
      penalty from ``mass_result``.
    """
    if not positions:
        return [
            mass_result.positions_likelihood_from(
                factor=factor,
                minimum_threshold=minimum_threshold,
                maximum_threshold=maximum_threshold,
            )
        ]

    positions_lh_list = []
    for positions_set in positions:
        try:
            threshold = mass_result.positions_threshold_from(
                factor=factor,
                minimum_threshold=minimum_threshold,
                maximum_threshold=maximum_threshold,
                positions=positions_set,
            )
            if maximum_threshold is not None:
                threshold = min(threshold, maximum_threshold)
            positions_lh = al.PositionsLH(
                positions=positions_set, threshold=threshold
            )
        except al.exc.PositionsException as e:
            logger.warning(f"Position penalty dropped: {e}")
            continue
        if positions_lh is not None:
            positions_lh_list.append(positions_lh)
    return positions_lh_list


def analysis_from(
    dataset,
    mass_result,
    positions: Optional[List[al.Grid2DIrregular]] = None,
    maximum_threshold: Optional[float] = POSITIONS_MAXIMUM_THRESHOLD,
) -> al.AnalysisImaging:
    """
    Build the ``AnalysisImaging`` for a (no-)subhalo fit.

    Adapt images come from the MASS-STAGE result (not source_pix[1]): the mass
    stage is the model the subhalo fits are chained from, so the mesh /
    regularization weights and the chained source priors stay consistent with
    each other. The positions penalty uses the hand-marked positions with the
    main pipeline's chained-threshold flow (see
    ``positions_likelihood_list_from``).
    """
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=mass_result
    )
    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    return al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=positions_likelihood_list_from(
            mass_result=mass_result,
            positions=positions,
            maximum_threshold=maximum_threshold,
        ),
    )


def scale_radius_arcsec_limits_from_kpc(
    scale_radius_kpc_limits: List[float], redshift: float
) -> List[float]:
    """
    Convert r_s prior bounds from kpc (the units Amvrosiadis et al. quote,
    ``-3 < log10(r_s/kpc) < 1``) to arcsec, which is what ``NFWSph.scale_radius``
    expects. The conversion uses ``kpc_per_arcsec`` at the lens ``redshift`` under
    Planck15 (the same cosmology PyAutoLens uses to derive M_200 / concentration),
    so the physical prior matches regardless of the dataset's redshift.
    """
    kpc_per_arcsec = float(
        al.cosmo.Planck15().kpc_per_arcsec_from(redshift=redshift, xp=np)
    )
    return [
        scale_radius_kpc_limits[0] / kpc_per_arcsec,
        scale_radius_kpc_limits[1] / kpc_per_arcsec,
    ]


def subhalo_tile(
    settings_search: af.SettingsSearch,
    dataset,
    mass_result: af.Result,
    subhalo_no_subhalo_result: af.Result,
    subhalo_no_subhalo_settings_dict: dict,
    tile: Dict[str, float],
    subhalo_mass: af.Model,
    kappa_s_limits: list = [1e-4, 1.0],
    scale_radius_kpc_limits: list = [1e-3, 10.0],
    positions: Optional[List[al.Grid2DIrregular]] = None,
    n_live: int = 200,
    n_batch: int = 20,
) -> af.Result:
    """
    Fit a DM subhalo whose (y, x) centre is confined to a single image-plane
    tile, reusing the model-building logic of ``detect.subhalo_grid_search``.

    The returned result's ``samples.log_evidence`` is compared against the
    no-subhalo baseline (same model, no subhalo) to form one cell of the
    delta-log-evidence map.
    """

    analysis = analysis_from(
        dataset=dataset,
        mass_result=mass_result,
        positions=positions,
    )

    # --- Subhalo galaxy with an NFW mass profile ------------------------
    # NFWSph is sampled DIRECTLY in kappa_s and scale_radius (r_s), matching
    # Amvrosiadis et al.: independent log-uniform priors -4 < log10(kappa_s) < 0
    # and -3 < log10(r_s/kpc) < 1. Concentration is left free (derived post-hoc
    # from kappa_s/r_s), NOT tied to a mass-concentration relation. M_200 and c
    # are recorded in the JSON summary via the profile's cosmology methods.
    lens_redshift = subhalo_no_subhalo_result.instance.galaxies.lens.redshift

    subhalo = af.Model(al.Galaxy, mass=subhalo_mass)

    subhalo.mass.kappa_s = af.LogUniformPrior(
        lower_limit=kappa_s_limits[0], upper_limit=kappa_s_limits[1]
    )
    scale_radius_limits = scale_radius_arcsec_limits_from_kpc(
        scale_radius_kpc_limits, redshift=lens_redshift
    )
    subhalo.mass.scale_radius = af.LogUniformPrior(
        lower_limit=scale_radius_limits[0], upper_limit=scale_radius_limits[1]
    )
    # Confine the subhalo centre to THIS tile only (the whole point of tiling).
    subhalo.mass.centre_0 = af.UniformPrior(
        lower_limit=tile["y0"], upper_limit=tile["y1"]
    )
    subhalo.mass.centre_1 = af.UniformPrior(
        lower_limit=tile["x0"], upper_limit=tile["x1"]
    )

    subhalo.redshift = lens_redshift

    # --- Lens + source model, mirrored from detect.subhalo_grid_search --
    lens = _lens_model_from(
        mass_result=mass_result,
        subhalo_no_subhalo_settings_dict=subhalo_no_subhalo_settings_dict,
    )
    source = al.util.chaining.source_from(result=mass_result)

    model = af.Collection(
        galaxies=af.Collection(lens=lens, subhalo=subhalo, source=source),
    )

    search = af.Nautilus(
        name=f"subhalo_tile_{tile['index']:03d}",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


def subhalo_refine(
    settings_search: af.SettingsSearch,
    dataset,
    mass_result: af.Result,
    subhalo_no_subhalo_result: af.Result,
    winning_tile_result: af.Result,
    subhalo_mass: af.Model,
    kappa_s_limits: list = [1e-4, 1.0],
    scale_radius_kpc_limits: list = [1e-3, 10.0],
    centre_sigma_scale: float = 1.0,
    positions: Optional[List[al.Grid2DIrregular]] = None,
    n_live: int = 600,
    n_batch: int = 16,
) -> af.Result:
    """
    Final SUBHALO PIPELINE stage: refit the whole frame with a DM subhalo whose
    (y, x) centre is a Gaussian **initialized from the highest-evidence tile**,
    rather than confined to a tile.

    This mirrors ``detect.subhalo_refine`` (the third search of the reference
    grid-search pipeline), but takes the single best tile from the tiled scan in
    place of an ``af.SearchGridSearch`` result. The subhalo centre prior is a
    GaussianPrior centred on the winning tile's best-fit centre (via
    ``winning_tile_result.model_centred_absolute(a=centre_sigma_scale)``), so the
    subhalo is free to move across the whole image plane while being pulled toward
    the detected position. The lens (mass + multipoles) and source are freed and
    initialized from the winning tile.

    The returned result's ``samples.log_evidence`` is compared against the
    no-subhalo baseline to give the final detection significance.

    Parameters
    ----------
    winning_tile_result
        The full ``Result`` of the tile with the highest log-evidence (the
        strongest detection), whose best-fit subhalo centre seeds the Gaussian
        centre prior.
    centre_sigma_scale
        The ``a`` passed to ``model_centred_absolute``: the Gaussian centre-prior
        sigma is ``a`` x the winning tile's 1-sigma centre error. Larger values
        loosen the position prior across the frame.
    """

    analysis = analysis_from(
        dataset=dataset,
        mass_result=mass_result,
        positions=positions,
    )

    # Subhalo galaxy: NFWSph sampled in (kappa_s, r_s), centre a Gaussian seeded
    # from the winning tile. Same Amvrosiadis priors as the tile fit.
    lens_redshift = subhalo_no_subhalo_result.instance.galaxies.lens.redshift

    subhalo = af.Model(
        al.Galaxy,
        redshift=lens_redshift,
        mass=subhalo_mass,
    )
    subhalo.mass.kappa_s = af.LogUniformPrior(
        lower_limit=kappa_s_limits[0], upper_limit=kappa_s_limits[1]
    )
    scale_radius_limits = scale_radius_arcsec_limits_from_kpc(
        scale_radius_kpc_limits, redshift=lens_redshift
    )
    subhalo.mass.scale_radius = af.LogUniformPrior(
        lower_limit=scale_radius_limits[0], upper_limit=scale_radius_limits[1]
    )
    subhalo.mass.centre = winning_tile_result.model_centred_absolute(
        a=centre_sigma_scale
    ).galaxies.subhalo.mass.centre

    subhalo.redshift = lens_redshift

    # Lens + source freed, initialized from the winning tile's model.
    model = af.Collection(
        galaxies=af.Collection(
            lens=winning_tile_result.model.galaxies.lens,
            subhalo=subhalo,
            source=winning_tile_result.model.galaxies.source,
        ),
    )

    search = af.Nautilus(
        name="subhalo_refine",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)
