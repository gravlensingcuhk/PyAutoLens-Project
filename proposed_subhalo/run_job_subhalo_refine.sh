#!/bin/bash
# HTCondor job wrapper for the final subhalo REFINE fit. Run ONCE, after all
# tile jobs finish: it loads the highest-evidence tile and refits the whole
# frame with the subhalo centre a Gaussian centred at that position.

# use_jax=True -> Nautilus takes the JAX path (no multiprocessing pool;
# number_of_cores ignored). Parallelism is a JAX vmap over n_batch on the XLA
# CPU threads, so let XLA use all allocated cores (no pool -> no oversubscription).
export CPUS_PER_TASK="${CPUS_PER_TASK:-16}"   # match request_cpus in the .sub file
export OPENBLAS_NUM_THREADS=$CPUS_PER_TASK
export MKL_NUM_THREADS=$CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$CPUS_PER_TASK
export OMP_NUM_THREADS=$CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$CPUS_PER_TASK

# Dataset / filter / prefixes are hardcoded in subhalo_refine.py (testing branch).
# $1 = mass search name (optional, mass_EPL or mass_multipole) -- MUST match
# what the tile jobs ran with.
MASS_NAME="${1:-mass_EPL}"

exec uv run python subhalo_refine.py "$MASS_NAME"
