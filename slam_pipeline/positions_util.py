"""
The multiple-image position penalty for every stage after SOURCE LP.

Ported from the HST project (pyauto `z_projects/HST_lensing_mass_light/hpc/slam_pipeline/
positions_util.py`) on 2026-10-28.

__Why This Exists__

The SLaM templates chain the position penalty with
`previous_result.positions_likelihood_from(factor=3.0, minimum_threshold=0.075)` and no
`positions=` argument, which re-derives the multiple images from the previous result: the
source centre is ray-traced back through the maximum-likelihood mass model. For a pixelized
source the "centre" is the *brightest source pixel*, which on a 40 x 40 RTU reconstruction can
be a noise spike far outside the caustic. The point solver then finds a single image and falls
back to walking the source centre inwards until something multiply images, returning positions
that are nowhere near the arc.

That is what undermagnified J18 (`updated_output/`, 2026-10-27): `mass_EPL` and
`mass_multipole` were handed one point on the lens centre at radius 0.11" and one in empty sky
at radius 0.67", with a 0.075" threshold. The only power laws that map those to the same source
position have a tiny Einstein radius and a steep slope, and the chain went from theta_E 0.40"
(`source_pix[2]`) to 0.20" with slope 2.8, the source reconstructing the ring itself. J24 got
the same kind of positions (radius 0.17" and 1.07") and kept theta_E 0.66" only because its
best model sits at the threshold (0.074" against 0.075"), so its mass model was biased too.

__Which Positions__

The hand-marked `positions.json` positions are passed through every stage: they are
observations, and SOURCE LP was fitted to them, so the chain keeps the same constraint instead
of swapping in whatever images the solver happens to find. A lens with no marked positions
falls back to the solved ones, as upstream.

__The Threshold__

`factor` times the previous result's maximum source-plane separation of these positions,
floored at `minimum_threshold` and **capped at `maximum_threshold`**. The result still sets the
threshold; it no longer chooses the positions.

The cap exists because the SLaM factor-of-3 chaining compounds: in `updated_output_v2/`
(2026-10-28) J18's four marks scattered by 0.077" under SOURCE LP (one mark 0.1" off its knot),
so `source_pix[1]` ran at 0.23", drifted to a 0.19" scatter, and the mass stages ran at 0.57" on
a 0.37" Einstein radius, i.e. unconstrained; they went to theta_E 0.18" with the source
reconstructing the ring. J24 went the same way (0.18" then 0.46"). The runners pass a cap of a
few pixels (J18 0.1", J24 0.15"), which excludes the undermagnified solutions (the marks are
0.3" apart under them) while leaving room for marking error.

A lens whose penalty cannot be built (fewer than two finite positions, `PositionsException`)
runs without the penalty, with a warning, rather than aborting the stage.

__Position Sets__

`positions.json` holds one or more *sets* of positions, in the reduction's format
(`JWST_lenses_data_reduction/scripts/positions_io.py`): one set is a bare `Grid2DIrregular`
(every pre-2026-11-03 file), several are autoconf's list type, which `al.from_json` returns as
a Python list. A set is the multiple images of ONE source feature, which a mass model must map
back to one source-plane point. J18's four marks are two features (the E+W pair and the N+S
pair sit on different source clumps), so they are two sets: a single `PositionsLH` over all
four asked the mass model to map two different source points onto one, which pushed the chain
to shallow slopes and a fragmented source (`output_sam/`, 2026-11-03). `positions_sets_from`
reads the file; every stage gets one `PositionsLH` per set (the penalties add).
"""

import logging
import os
from typing import List, Optional, Sequence, Union

import autofit as af
import autolens as al

logger = logging.getLogger(__name__)

# The runners' chaining threshold floor (arcsec), shared by source_pix and the mass stages.
MINIMUM_THRESHOLD = 0.075

# The default threshold cap (arcsec); the runners pass a per-lens value, see "__The Threshold__".
MAXIMUM_THRESHOLD = 0.15


def positions_sets_from(file_path: str) -> List[al.Grid2DIrregular]:
    """
    The position sets of a `positions.json`: one `Grid2DIrregular` per source feature, in file
    order (one for a plain single-grid file). See "__Position Sets__".

    `PYAUTOLENS_POSITIONS_FILE` overrides `file_path` (A/B diagnostics of the marks, e.g. the
    2026-12-02 stale-vs-re-marked J18 source_lp stall test). Print the resolved file so the
    log records which marks the chain ran with.
    """
    override = os.environ.get("PYAUTOLENS_POSITIONS_FILE")
    if override:
        file_path = override
        print(f"POSITIONS: overridden to {file_path}", flush=True)
    obj = al.from_json(file_path=file_path)
    grids = obj if isinstance(obj, list) else [obj]
    return [al.Grid2DIrregular(values=grid) for grid in grids]


def _as_sets(positions) -> List[Optional[al.Grid2DIrregular]]:
    """`positions` as a list of sets: a list is taken as is, a single grid (or None) is one set."""
    if positions is None:
        return [None]
    if isinstance(positions, (list, tuple)):
        return list(positions)
    return [positions]


def positions_likelihood_list_from(
    result: af.Result,
    positions: Union[al.Grid2DIrregular, Sequence[al.Grid2DIrregular], None] = None,
    factor: float = 3.0,
    minimum_threshold: float = MINIMUM_THRESHOLD,
    maximum_threshold: Optional[float] = MAXIMUM_THRESHOLD,
) -> List[al.PositionsLH]:
    """
    The `positions_likelihood_list` for a stage chained from `result`: one penalty per set of
    hand-marked `positions` (a grid or a list of grids; when there are none, one penalty on the
    images solved from `result`), each with its threshold set from `result` on that set, floored
    at `minimum_threshold` and capped at `maximum_threshold` (`None` for no cap). A set with fewer
    than two finite positions is dropped with a warning. See the module docstring.
    """
    positions_lh_list = []
    for positions_set in _as_sets(positions):
        try:
            positions_lh = result.positions_likelihood_from(
                factor=factor,
                minimum_threshold=minimum_threshold,
                maximum_threshold=maximum_threshold,
                positions=positions_set,
            )
        except al.exc.PositionsException as e:
            logger.warning(f"Position penalty dropped: {e}")
            continue
        if positions_lh is not None:
            positions_lh_list.append(positions_lh)
    return positions_lh_list
