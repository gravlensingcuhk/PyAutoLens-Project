"""
Search and analysis settings shared by every stage
==================================================

One home for what every SLaM stage passes to Nautilus and to `al.AnalysisImaging`, and for the
environment switches that let the same runners fit on a GPU node (phygpu, SLURM) and on the
HTCondor CPU cluster. Ported from Sam's HST project (`z_projects/HST_lensing_mass_light/hpc/
slam_pipeline/search_util.py` and `dataset_util.py`, 2026-10-26).

__Contents__

- **Setup Search Stopping:** The `f_live` the setup searches stop at.
- **Likelihood-Call Caps:** Why every setup search has a hard ceiling, and how a capped search is reported.
- **The Sampler Pool:** Training Nautilus's networks on several CPU cores so a GPU is not idle-killed.
- **Mass Stage Bound Learning:** Env overrides for the mass stages' Nautilus settings when the bound never shrinks.
- **The Exploration-Stall Watchdog:** `PYAUTOLENS_STALL_CALLS` aborts an exploration that cannot terminate, and the stage restarts fresh.
- **Waiting For A Shared Search:** A second process reaching a search another one is fitting waits for it.
- **Batch Size:** `n_batch` from the environment: 16 on the CPU cluster, per lens on a GPU.
- **Out-Of-Memory Retry:** Why a runner restarts itself with a smaller batch instead of failing.
- **Analysis Settings:** Mixed precision and sparse curvature, from the environment, GPU only.
- **CPU Replay:** What keeps a GPU-written archive loadable by the CPU-side subhalo stages.

__Setup Search Stopping__

Nautilus stops building shells once the live set holds less than `f_live` of the evidence. The
setup searches use `SETUP_F_LIVE = 0.05`, not the library's 0.01: searches such as the HST
project's J0029-0055 SOURCE PIX 1 stalled for hours after converging while the last fraction of
the evidence trickled out of the live set. These stages only prepare the source, lens light and
mass start for the mass stages, so the small extra evidence error costs nothing downstream.
`f_live` is not part of a search's output identifier.

__Likelihood-Call Caps__

`f_live` does not catch every stall: a pixelized-source likelihood can be rugged enough that
Nautilus chases it indefinitely (J18's old Delaunay/AdaptSplit `source_pix[1]`: 130k calls, 13
days, ESS 2). Every setup search therefore has a hard ceiling, `SETUP_N_LIKE_MAX`, at about twice
the most calls a converged HST run of that stage needed. A search that reaches it stops and
writes its result as usual (good enough to seed the next stage), but `report_if_capped` says so
in the job log and appends a line to `<output_path>/capped_searches.txt`, so a capped lens is looked
at rather than trusted silently. `n_like_max` is not part of the output identifier either.

__The Sampler Pool__
On the vectorised (JAX) path Nautilus's own calculations between likelihood batches -- training
the bounding networks, drawing from the bounds -- run on the host, single-threaded, with the GPU
idle. phygpu auto-kills a job whose GPU sits below 5% utilisation for long. `Nautilus` here is
`af.Nautilus` with a CPU process pool for those calculations, sized by
`PYAUTOLENS_SAMPLER_PROCESSES` (default 1 = no pool; the phygpu activation script sets 4). The
pool's workers are spawned with JAX forced to the CPU and CUDA hidden, so none of them ever
touches the GPU, and each gets an equal share of `CPUS_PER_TASK` BLAS threads.

__Mass Stage Bound Learning__

The mass-stage likelihood has a hard plateau: models whose lensed positions miss the threshold
get a ~-1e7 penalty, so most of the prior volume is near-flat floor. Nautilus's learned bound then
fails to shrink below the prior volume (`f_live` pinned at 1.0, iterations crawling at thousands
of likelihood calls each, ESS ~ 1) and the search never converges: J0959's Delaunay/AdaptSplitPower
`mass_EPL` burned 300k calls / 19 h in this state (2026-11-16, job 485942) while the RTU chain of
the same lens escaped after 28k calls and finished in 64k. `mass_nautilus_overrides` lets a job
retry the mass stages with a larger live set (more good-region seeds and better bound training),
more bound networks, and more frequent bound rebuilds, without touching the model or any other
stage. `n_live` / `n_networks` / `n_like_new_bound` are Nautilus identifier fields, so an
overridden mass stage writes a fresh search directory rather than resuming a stalled checkpoint.
`PYAUTOLENS_MASS_N_EFF` lowers the discard-exploration top-up target (default 500) for the same
reason: a railed prior-boundary posterior plateaus at N_eff ~ 60 and never completes (J18
mass_EPL, 2026-11-29; the top-100 of 1.16M samples carried 51% of the weight).

__The Exploration-Stall Watchdog__

A likelihood-surface perturbation can leave Nautilus unable to finish *exploration*: the live
set never shrinks (`f_live` pinned at 1.0), bounds keep multiplying, and the search burns its
whole wall time without producing a stage result (J18's F150W source_lp with the 2026-11-05
re-marked positions, 2026-12-02: jobs 492825 / 492817, >1M calls, 28 h, vs 125k calls to finish
exploration with the stale marks; see `slam_pipeline/positions_util.py` "__The Soft Wall__").
`PYAUTOLENS_STALL_CALLS` (unset = off) is the exploration call budget: `Nautilus.iterations_from`
— which the vendored `call_search` invokes at every update chunk — raises `ExplorationStallError`
when `explored` is still False past the budget. `run_with_oom_retry` then drops the stalled
stage's checkpoint and its `.running` marker and re-executes the runner, so completed stages
replay and the stalled stage starts over on nautilus's nondeterministic default seeding (setting
`seed` would change the search identifiers and orphan the whole chain). After
`MAX_STALL_RESTARTS` restarts the error is raised and the job fails loudly. A slow-but-converged
top-up never trips the watchdog: `explored` is already True there. The budget should sit a few
times above the stage's healthy exploration length (J18 F150W source_lp: 125k calls; the stalled
runs passed 1M).

__Waiting For A Shared Search__

Several SLaM chains can share a stage: the Hilbert/Delaunay chains (`PYAUTOLENS_MESH=hilbert`,
`source_pix.py` "__The Hilbert Mesh__") share `source_lp[1]` with the RTU chain of the same lens
and output directory, and the AdaptSplit and ConstantSplit Hilbert chains share it with each
other. A finished stage replays read-only, any number of times at once. An *unfinished* one is
guarded by PyAutoFit's running-search lock, and a second process reaching it gets
`SearchInProgressError`. `Nautilus.fit` catches that error and polls once a minute until the
other process has archived the search, then fits again, which replays the archive. The job log
says what it is waiting for. The wait is capped at `SHARED_SEARCH_WAIT_MAX` so a holder that
stalls does not hold a GPU for a week; the error is then re-raised and the runner ends. Ported
from the HST project's `search_util.py` (commit c9853a7, 2026-11-01), where two slots of one job
started the same SOURCE LP and corrupted its checkpoint. So a Hilbert job may be submitted
before the RTU chain's `source_lp[1]` has finished.

__Batch Size__

`n_batch()` is the number of live points whose likelihoods JAX evaluates in one vmap call:
`PYAUTOLENS_N_BATCH`, default 16 (the CPU jobs' `CPUS_PER_TASK`; CLAUDE.md "JAX and cores"). On
phygpu each lens gets its own value (`cowls_n_batch_for` in `phygpu/activate.sh`, overridable per
submission as `<lens>:<n>`), because a fit's footprint depends on the lens. A pixelized fit's peak GPU memory scales
with it times the source pixel count (the PSF blur of the mapping matrix is one FFT per pixel per
batch point); lower it if a job dies out of memory. J18's 419 px frame ran out of the A6000's
48 GB at 20 x 625 = 12,500 FFTs (phygpu job 57684). It is not part of the output identifier (checked
2026-10-26: `source_pix[1]` has the same identifier at 16 and 20), so a chain may change it on
resume, e.g. when moving between the GPU and CPU clusters.

__Out-Of-Memory Retry__

There is no way to know a lens's largest batch in advance, so a runner whose `main` is wrapped in
`run_with_oom_retry` does not die when XLA cannot allocate. It catches the allocator failure,
sets `PYAUTOLENS_N_BATCH` to `floor(0.8 n_batch)` and re-executes itself with the same arguments.
Completed searches load instantly from their output folders, so only the stage that ran out
reruns. A batch that is too large fails at the first vmap call of a search, so a restart costs
one JAX compile, not hours of sampling. The lower batch holds for the rest of the chain.
Ported from the HST project's `hpc/mass/runners/_runner_util.py` (2026-10-27). The
factor of 0.8 rather than steps of one is that project's 2026-10-25 choice: stepping down one at
a time cost up to 100 minutes of restarts before a fit began. The same wrapper restarts the
process, with the same batch, when a sampler-pool worker dies (`BrokenProcessPool`, see
"__The Sampler Pool__"), at most `MAX_POOL_RESTARTS` times; the search resumes from its
checkpoint.

__Analysis Settings__

`analysis_settings()` builds the `al.Settings` every `al.AnalysisImaging` receives.
`PYAUTOLENS_MIXED_PRECISION=1` (set on phygpu) is PyAutoArray's `use_mixed_precision`: the
mapping cube and forward PSF FFT in single precision, upcast at the kernel multiply, so the
curvature matrix, positive-only solve and log-determinants stay double. The HST project measured
0.167 against 0.183 s per call and at most 0.005 nats shift. `PYAUTOLENS_SPARSE_CURVATURE=1`
turns on `use_sparse_curvature` (PyAutoArray `production/hst` 2026-10-26: the curvature matrix's
mapper rows from a transposed PSF blur and a sparse contraction instead of the dense B^T B
product; exact in exact arithmetic, JAX backend only). It is off by default and on in
`phygpu/activate.sh` since 2026-10-30 on the HST project's measurement (1.8x per call at mesh
50, exact on Delaunay mappers). Neither is part of the output identifier.

__CPU Replay__

The archives written on phygpu are read on the HTCondor CPU cluster by `proposed_subhalo/`,
which loads `source_pix[1]` and `mass_multipole` by directory. Nothing in an archive is
device-specific: `files/` holds JSON (model, search, settings, samples summary) and CSV
(samples), the images are PNG/FITS, and Nautilus's checkpoint is deleted on completion
(`output.yaml search_internal: false`). What has to match is the code: the CPU side must run
the same commit of this repository (the vendored `pyauto/` packages travel with it) with a plain
`uv sync`; the GPU side adds `--extra gpu`. The settings above are environment-driven with CPU
defaults, so the CPU runs build exactly the analyses they did before. The archives travel through
git: committed from the phygpu clone, merged onto `master`, pulled on the HTCondor cluster
(`phygpu/README.md`).
"""
import atexit
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

import autofit as af
import autolens as al
from autonerves import conf

# See "__Setup Search Stopping__".
SETUP_F_LIVE = 0.05

# See "__Likelihood-Call Caps__": ~2x the most calls a converged HST run of each stage needed.
SETUP_N_LIKE_MAX = {
    "source_pix_1": 100_000,
    "source_pix_2": 10_000,  # at 75 live points; source_pix.run_2 scales it by n_live // 75
}


# See "__Out-Of-Memory Retry__". The markers are lower case; the cuFFT one is J18's job 57684
# failure ("Failed to create cuFFT batched plan with scratch allocator").
MAX_POOL_RESTARTS = 3
OOM_MARKERS = (
    "out of memory",
    "resource_exhausted",
    "scratch allocator",
    "failed to allocate",
)

# See "__The Exploration-Stall Watchdog__".
MAX_STALL_RESTARTS = 2


class ExplorationStallError(RuntimeError):
    """
    Nautilus's exploration phase never finished: `n_like` passed `PYAUTOLENS_STALL_CALLS` with
    `explored` still False. Carries the search's output path so `run_with_oom_retry` can drop
    the stalled stage's checkpoint and restart it fresh. See "__The Exploration-Stall Watchdog__".
    """

    def __init__(self, output_path, n_like):
        self.output_path = str(output_path)
        self.n_like = int(n_like)
        super().__init__(
            f"exploration unfinished after {self.n_like} likelihood calls: {self.output_path}"
        )


def _stall_check(search, sampler) -> None:
    """
    The watchdog's per-update check ("__The Exploration-Stall Watchdog__"): raise
    `ExplorationStallError` when the sampler is still exploring past the call budget. Off unless
    `PYAUTOLENS_STALL_CALLS` is set. `explored` flips True the moment exploration ends, so a
    slow-but-converged top-up (the J18 F277W multipole plateau, 2026-12-01) never trips this —
    only an exploration that cannot terminate does.
    """
    budget = int(os.environ.get("PYAUTOLENS_STALL_CALLS", "0"))
    if budget <= 0 or getattr(sampler, "explored", True):
        return
    n_like = int(getattr(sampler, "n_like", 0))
    if n_like >= budget:
        raise ExplorationStallError(output_path=search.paths.output_path, n_like=n_like)


def n_batch() -> int:
    """See "__Batch Size__".

    PYAUTOLENS_N_BATCH (set per lens by the batch scripts) is the a/c-node
    (48 GB A6000) size. On an RTX 4090 (b nodes, 24 GB) it is scaled down by
    PYAUTOLENS_B_BATCH_SCALE (default 0.5): the 4090 is faster per thread, so
    the smaller batch roughly breaks even on wall time while staying out of
    OOM (2026-11-14).
    """
    n = int(os.environ.get("PYAUTOLENS_N_BATCH", "16"))
    try:
        import jax
        kind = jax.devices()[0].device_kind.lower()
    except Exception:
        try:
            import subprocess
            kind = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True).splitlines()[0].lower()
        except Exception:
            return n
    if "4090" in kind:
        scale = float(os.environ.get("PYAUTOLENS_B_BATCH_SCALE", "0.5"))
        return max(1, int(n * scale))
    return n


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def analysis_settings() -> al.Settings:
    """See "__Analysis Settings__". Says on stdout what it turned on, so a job log shows it."""
    kwargs = {}
    if _flag("PYAUTOLENS_MIXED_PRECISION"):
        kwargs["use_mixed_precision"] = True
    if _flag("PYAUTOLENS_SPARSE_CURVATURE"):
        kwargs["use_sparse_curvature"] = True
    if kwargs:
        print(f"ANALYSIS SETTINGS: {kwargs}", flush=True)
    return al.Settings(**kwargs)


def report_if_capped(search: af.Nautilus, result, stage: str) -> None:
    """
    Warn, and record in `<output_path>/capped_searches.txt`, when a search stopped at its
    `n_like_max` rather than converging. See "__Likelihood-Call Caps__".
    """
    n_like_max = search.n_like_max
    try:
        total = result.samples.total_samples
    except (AttributeError, KeyError, TypeError):
        return
    if n_like_max is None or n_like_max == float("inf") or total < n_like_max:
        return

    path = str(search.paths.output_path)
    print(
        f"\nWARNING: {stage} STOPPED AT ITS LIKELIHOOD-CALL CAP ({total} >= {n_like_max}) "
        f"without converging: {path}\nCheck this fit by eye before trusting what it seeds.\n"
    )

    log = Path(conf.instance.output_path) / "capped_searches.txt"
    seen = log.read_text() if log.is_file() else ""
    if path not in seen:
        with open(log, "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M}  {stage}  {total}/{n_like_max}  {path}\n")


# ---- The sampler pool (see "__The Sampler Pool__") -------------------------------------------

_POOL = None


def _noop(_):
    return None


class _ExecutorPool:
    """
    The executor as Nautilus's `NautilusPool` sees it: `map` and a size. Nautilus reads the size
    from the first of `_processes` / `_max_workers` it finds, and an executor's own `_processes`
    is a dict of its worker processes, not a count.
    """

    def __init__(self, executor, processes: int):
        self._executor = executor
        self._max_workers = processes

    def map(self, func, iterable):
        return self._executor.map(func, iterable)


def sampler_processes() -> int:
    """Size of the sampler pool (`PYAUTOLENS_SAMPLER_PROCESSES`, default 1); <= 1 means no pool."""
    return int(os.environ.get("PYAUTOLENS_SAMPLER_PROCESSES", "1"))


def mass_nautilus_overrides() -> dict:
    """See "__Mass Stage Bound Learning__". Empty unless the PYAUTOLENS_MASS_* env vars are set."""
    overrides = {}
    n_live = os.environ.get("PYAUTOLENS_MASS_N_LIVE")
    if n_live is not None:
        overrides["n_live"] = int(n_live)
    n_networks = os.environ.get("PYAUTOLENS_MASS_N_NETWORKS")
    if n_networks is not None:
        overrides["n_networks"] = int(n_networks)
    n_like_new_bound = os.environ.get("PYAUTOLENS_MASS_N_LIKE_NEW_BOUND")
    if n_like_new_bound is not None:
        overrides["n_like_new_bound"] = int(n_like_new_bound)
    split_threshold = os.environ.get("PYAUTOLENS_MASS_SPLIT_THRESHOLD")
    if split_threshold is not None:
        overrides["split_threshold"] = int(split_threshold)
    enlarge_per_dim = os.environ.get("PYAUTOLENS_MASS_ENLARGE_PER_DIM")
    if enlarge_per_dim is not None:
        overrides["enlarge_per_dim"] = float(enlarge_per_dim)
    if _flag("PYAUTOLENS_MASS_DISCARD_EXPLORATION"):
        overrides["discard_exploration"] = True
    n_eff = os.environ.get("PYAUTOLENS_MASS_N_EFF")
    if n_eff is not None:
        # The discard-exploration top-up target (default 500). A railed prior-boundary
        # posterior plateaus at N_eff ~60 and never completes (J18 mass_EPL, 2026-11-29).
        overrides["n_eff"] = int(n_eff)
    return overrides


def _sampler_pool(processes: int):
    """The process-wide CPU-only spawn pool for Nautilus's sampler calculations."""
    global _POOL
    if _POOL is None:
        threads = str(max(1, int(os.environ.get("CPUS_PER_TASK", "1")) // processes))
        cpu_only = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            cpu_only[key] = threads
        saved = {key: os.environ.get(key) for key in cpu_only}
        os.environ.update(cpu_only)
        try:
            executor = ProcessPoolExecutor(
                max_workers=processes, mp_context=multiprocessing.get_context("spawn")
            )
            # The executor starts workers on demand; start them all now, while the CPU-only
            # environment is in place, so none of them ever sees a GPU.
            list(executor.map(_noop, range(2 * processes)))
            _POOL = _ExecutorPool(executor, processes)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        atexit.register(executor.shutdown, wait=False, cancel_futures=True)
        print(f"NAUTILUS sampler pool: {processes} CPU processes x {threads} threads (spawn executor, JAX on CPU)")
    return _POOL


# See "__Waiting For A Shared Search__".
SHARED_SEARCH_POLL_SECONDS = 60
SHARED_SEARCH_WAIT_MAX = 24 * 3600  # a source_lp[1] takes hours; a stalled holder should not hold a GPU for a week


class Nautilus(af.Nautilus):
    """
    `af.Nautilus` with a CPU pool for the sampler's own calculations on the vectorised (JAX)
    path, which waits for a search another process is fitting. See "__The Sampler Pool__" and
    "__Waiting For A Shared Search__". With `PYAUTOLENS_SAMPLER_PROCESSES` unset the sampler is
    plain `af.Nautilus`'s.
    """

    def fit(self, model, analysis, **kwargs):
        from autofit.non_linear.paths.abstract import SearchInProgressError

        waited = 0.0
        while True:
            try:
                return super().fit(model=model, analysis=analysis, **kwargs)
            except SearchInProgressError as e:
                if waited == 0.0:
                    print(f"WAITING for another process's search: {e}", flush=True)
                if waited >= SHARED_SEARCH_WAIT_MAX:
                    raise
                time.sleep(SHARED_SEARCH_POLL_SECONDS)
                waited += SHARED_SEARCH_POLL_SECONDS

    @property
    def sampler_cls(self):
        from nautilus import Sampler

        processes = sampler_processes()
        if processes <= 1:
            return Sampler

        class PooledSampler(Sampler):
            def __init__(self, *args, pool=None, **kwargs):
                if pool is None and kwargs.get("vectorized"):
                    pool = (None, _sampler_pool(processes))
                super().__init__(*args, pool=pool, **kwargs)

        return PooledSampler

    def iterations_from(self, search_internal, iterations_per_full_update=None):
        # The vendored `call_search` calls this at every update chunk, which makes it the
        # watchdog's checkpoint ("__The Exploration-Stall Watchdog__"). No-op unless
        # PYAUTOLENS_STALL_CALLS is set.
        result = super().iterations_from(
            search_internal=search_internal,
            iterations_per_full_update=iterations_per_full_update,
        )
        _stall_check(self, search_internal)
        return result


# ---- JAX cache clearing between stages -------------------------------------------------------


def clear_jax_caches() -> None:
    """
    Free XLA's JIT compilation caches between chained pipeline stages.

    The multi-band runner executes 16+ searches in one process; each stage's JIT'd
    likelihood (different shapes per band/stage) stays cached in the device memory pool,
    which is preallocated at XLA_PYTHON_CLIENT_MEM_FRACTION=0.95. By the later stages the
    pool is exhausted and the next stage's first allocation fails at any n_batch (the
    2026-11-27 mb OOMs at the mass_EPL transition). Clearing between stages forfeits a
    few minutes of recompilation per stage in exchange for not dying at stage ~14.
    """
    try:
        import jax
        jax.clear_caches()
    except Exception as e:
        print(f"jax.clear_caches() failed (non-fatal): {e}", flush=True)


# ---- Out-of-memory retry (see "__Out-Of-Memory Retry__") -------------------------------------


def _restart() -> None:
    """Re-execute this runner with its own arguments and the (updated) environment."""
    if _POOL is not None:
        _POOL._executor.shutdown(wait=False, cancel_futures=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ["PYTHONUNBUFFERED"] = "1"  # the batch scripts launch the runners with python -u
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _fresh_restart_stalled_stage(output_path: str) -> None:
    """
    Force the stalled stage to start fresh on the next process run: delete its Nautilus
    checkpoint (otherwise the sampler resumes the same trajectory and re-stalls) and any
    `.running` marker the dead fit left behind (otherwise the restarted process waits on its
    own previous incarnation). Completed stages are untouched — their zips / `.completed`
    markers replay as usual. The fresh trajectory comes from nautilus's nondeterministic
    default seeding; no seed is set because `seed` enters the search identifier when set, which
    would orphan every completed stage of the chain.
    """
    out = Path(output_path)
    checkpoint = out / "files" / "search_internal" / "checkpoint.hdf5"
    if checkpoint.exists():
        checkpoint.unlink()
    shutil.rmtree(f"{out}.running", ignore_errors=True)


def run_with_oom_retry(main) -> None:
    """
    Run `main()`, restarting the process with `floor(0.8 n_batch)` on an out-of-memory failure,
    or with the same batch when a sampler-pool worker died (at most `MAX_POOL_RESTARTS` times).
    An `ExplorationStallError` ("__The Exploration-Stall Watchdog__") restarts the process with
    the stalled stage's checkpoint dropped, at most `MAX_STALL_RESTARTS` times.
    """
    try:
        main()
    except ExplorationStallError as e:
        restarts = int(os.environ.get("PYAUTOLENS_STALL_RESTARTS", "0"))
        if restarts >= MAX_STALL_RESTARTS:
            print(f"EXPLORATION STALL persisted through {restarts} restarts: {e}", flush=True)
            raise
        print(
            f"EXPLORATION STALL: {e} — dropping the stage's checkpoint and restarting fresh "
            f"(restart {restarts + 1}/{MAX_STALL_RESTARTS})",
            flush=True,
        )
        _fresh_restart_stalled_stage(e.output_path)
        os.environ["PYAUTOLENS_STALL_RESTARTS"] = str(restarts + 1)
        _restart()
    except Exception as e:
        if type(e).__name__ == "BrokenProcessPool":
            restarts = int(os.environ.get("PYAUTOLENS_POOL_RESTARTS", "0"))
            if restarts >= MAX_POOL_RESTARTS:
                raise
            os.environ["PYAUTOLENS_POOL_RESTARTS"] = str(restarts + 1)
            print(f"SAMPLER POOL WORKER DIED ({e}): restart {restarts + 1}/{MAX_POOL_RESTARTS}", flush=True)
            _restart()

        message = str(e).lower()
        if not any(marker in message for marker in OOM_MARKERS):
            raise

        old = n_batch()
        new = int(old * 0.8)
        if new < 1:
            sys.exit(f"Failed: out of memory at n_batch={old}, cannot lower it further.")
        print(f"OUT OF MEMORY at n_batch={old}: restarting with n_batch={new}", flush=True)
        os.environ["PYAUTOLENS_N_BATCH"] = str(new)
        _restart()
