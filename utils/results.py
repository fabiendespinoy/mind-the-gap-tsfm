"""Where a run's predictions live on disk, and the manifest that says what produced them.

    results/<task>/<case>/<model>/<variant>[/L<delimiter>][/seed<seed>]/
        <recording>_<channel>.npz    quantiles (n_windows, n_levels, horizon) + the level grid
        manifest.json

The two optional components are present only where they mean something: a delimiter length for the
tasks that insert one, a seed for the tasks that draw at random.

One function builds that path and both the runner and the scorer call it, so a prediction is
never written to a place the scorer reaches by a different rule. The manifest records the protocol
the run actually used; scoring checks it against the protocol it believes it is reporting, which
is the difference between a mismatched constant being caught and being published.
"""

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import protocol

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
MANIFEST = "manifest.json"


def run_dir(case, model, variant, delimiter=None, seed=None, root=None, task="nowcasting"):
    """The directory holding one run's predictions.

    `seed` is omitted from the path when a task draws nothing at random, so no run claims a seed
    that had no effect on it. `delimiter` is omitted for the tasks that have none; there the axis
    a task sweeps lives in `case`.
    """
    root = RESULTS if root is None else Path(root)
    directory = root / task / case / model / variant
    if delimiter is not None:
        directory = directory / f"L{delimiter}"
    return directory if seed is None else directory / f"seed{seed}"


def prediction_path(directory, stem, channel):
    return Path(directory) / f"{stem}_{channel}.npz"


def save_prediction(directory, stem, channel, quantiles, levels=protocol.LEVELS):
    """Write one (recording, channel) prediction. quantiles: (n_windows, n_levels, horizon)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = prediction_path(directory, stem, channel)
    # Replace rather than truncate, so that a write can never go through a link into another file
    # (predictions were once mapped between runs as hard links).
    path.unlink(missing_ok=True)
    np.savez(path,
             quantiles=np.asarray(quantiles, dtype=np.float32),
             levels=np.asarray(levels, dtype=np.float64))


def load_predictions(directory, keys):
    """{(stem, channel): quantiles} for the given keys, checking the level grid of each file."""
    out = {}
    for stem, channel in keys:
        path = prediction_path(directory, stem, channel)
        with np.load(path) as z:
            if not np.array_equal(z["levels"], protocol.LEVELS):
                raise ValueError(f"{path}: level grid is not the cross-model grid")
            out[(stem, channel)] = z["quantiles"]
    return out


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def protocol_constants(task):
    """The protocol constants a task's runs are pinned to, as recorded in their manifests.

    Each task is pinned to the constants that actually shape its instances, so a manifest carries
    what could have changed its numbers and nothing else. The oracle probe is a nowcasting variant
    and records that task's constants, although its instances are built from its own PERIOD.
    """
    if task == "noise_test":
        return {
            "covariates": protocol.NOISE_COVARIATES,
            "context": protocol.NOISE_CONTEXT,
            "horizon": protocol.NOISE_HORIZON,
            "instances": protocol.NOISE_INSTANCES,
        }
    if task == "xmind":
        # swept at more than one lag, and the horizon is the lag, so like the offset test's it
        # belongs to the case; each run records its own
        return {
            "covariates": 1,
            "context": protocol.OFFSET_CONTEXT,
            "instances": protocol.XMIND_INSTANCES,
        }
    if task == "offset_test":
        # the horizon is the offset, so it belongs to the case rather than to the task; each run
        # records its own alongside the case that fixed it
        return {
            "covariates": 1,
            "context": protocol.OFFSET_CONTEXT,
            "instances": protocol.OFFSET_INSTANCES,
        }
    return {
        "reference_context": protocol.REFERENCE_CONTEXT,
        "current_context": protocol.CURRENT_CONTEXT,
        "stride": protocol.STRIDE,
        "window": protocol.WINDOW,
    }


def write_manifest(directory, *, case, model, variant, delimiter=None, seed=None,
                   task="nowcasting", native_levels=None, **extra):
    """Record what produced this run.

    native_levels  the levels the model emits natively, when they are a subset of the saved grid
                   (TiRex-2 has a nine-quantile head, so eight of the other twelve are interpolated
                   and the four outside 0.1-0.9 are clamped); None means every saved level is
                   native.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "task": task,
        "case": case,
        "model": model,
        "variant": variant,
        "delimiter": delimiter,
        "seed": seed,
        "protocol": protocol_constants(task),
        "levels": protocol.LEVELS.tolist(),
        "native_levels": None if native_levels is None else list(native_levels),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        **extra,
    }
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(directory):
    path = Path(directory) / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def check_protocol(manifest, directory=""):
    """Fail loudly when a run was produced under different protocol constants than we now hold."""
    current = protocol_constants(manifest.get("task", "nowcasting"))
    if manifest["protocol"] != current:
        raise ValueError(f"{directory}: run used {manifest['protocol']}, protocol.py now says {current}")
    if not np.array_equal(np.asarray(manifest["levels"]), protocol.LEVELS):
        raise ValueError(f"{directory}: run used a different level grid")


def is_complete(directory, keys):
    """True when the run finished: a manifest plus every expected prediction file."""
    directory = Path(directory)
    if not (directory / MANIFEST).exists():
        return False
    return all(prediction_path(directory, stem, channel).exists() for stem, channel in keys)
