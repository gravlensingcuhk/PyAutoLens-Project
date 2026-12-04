#!/bin/bash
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

# J0959's production chain used the legacy Hilbert image-mesh weighting (the v10 capped
# mesh), while the J18/J24 v11 chains use the default HilbertSNR. The weighting changes
# the adapt-image grids, so it must be set to resume or reproduce the archived J0959
# searches (phygpu passes it via sbatch --export; there is no --export here, so set it).
export PYAUTOLENS_HILBERT_WEIGHTING=legacy

exec uv run python main_runner_J0959.py "COSJ095921+020638"
