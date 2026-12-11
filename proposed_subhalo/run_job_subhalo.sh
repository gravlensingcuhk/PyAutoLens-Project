#!/bin/bash
# HTCondor job wrapper for one subhalo tile.
#
# CPUS_PER_TASK is 1 here (matching the other run_job_*.sh wrappers): the tile
# search is a single Nautilus run whose parallelism is controlled by
# number_of_cores / n_batch; we pin BLAS/MKL/OMP threads to 1 so they do not
# oversubscribe the cores Nautilus uses.

# use_jax=True -> Nautilus takes the JAX path (autofit search.py:130): parallelization
# is DISABLED (no multiprocessing pool, number_of_cores ignored). All parallelism is JAX
# vmap over the n_batch live points, executed by XLA on CPU. Pinning threads to 1 forces
# XLA single-threaded (observed speed-up ~1x). Let XLA use all allocated cores instead;
# there is no process pool, so no oversubscription risk.
export CPUS_PER_TASK="${CPUS_PER_TASK:-16}"   # match request_cpus in the .sub file
export OPENBLAS_NUM_THREADS=$CPUS_PER_TASK
export MKL_NUM_THREADS=$CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$CPUS_PER_TASK
export OMP_NUM_THREADS=$CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$CPUS_PER_TASK

# Dataset / filter / prefixes are hardcoded in main_subhalo.py (testing branch).
# $1 = tile index, $2 = mass search name (optional, mass_EPL or mass_multipole)
TILE_INDEX="$1"
MASS_NAME="${2:-mass_EPL}"

exec uv run python main_subhalo.py "$TILE_INDEX" "$MASS_NAME"
