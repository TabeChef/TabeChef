"""Write ordinary compressed NPZ recordings without stacking episode arrays.

Only a single sample is converted at a time. The input samples remain owned by
its caller; this avoids allocating another full RGB/depth episode at export.
"""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
import zipfile

import numpy as np


def _field_schema(samples, key):
    first = np.asarray(samples[0][key])
    shape, dtype = first.shape, first.dtype
    for index in range(1, len(samples)):
        value = np.asarray(samples[index][key])
        if value.shape != shape:
            raise ValueError(f"Sample field {key!r} changed shape: {shape} to {value.shape}")
        dtype = np.result_type(dtype, value.dtype)
    if dtype.hasobject:
        raise ValueError(f"Sample field {key!r} requires pickle; use numeric or string arrays")
    return (len(samples), *shape), dtype


def write_sample_npz(path, samples, **metadata):
    """Atomically write a standard ``np.savez_compressed`` compatible archive.

    ``samples`` is a nonempty sequence of dictionaries sharing field keys and
    per-field shapes. Variable-width strings are promoted across all samples,
    just as ``np.asarray([row[key] for row in samples])`` would do. Numeric
    fields retain NumPy dtype promotion. No full-episode array is allocated.
    Existing output files are rejected to preserve previous recordings.
    """
    path = Path(path)
    if not samples:
        raise ValueError("Cannot export an empty sample sequence")
    if path.exists():
        raise FileExistsError(f"Recording already exists: {path}")
    # G3 captures taken by the original uploader omit the unsolved force at reset.
    if (str(metadata.get("task", "")) == "gentle_grasp" and len(samples) > 1
            and samples[0].get("step") == 0 and "proxy_pad_force_n" not in samples[0]
            and all("proxy_pad_force_n" in row for row in samples[1:])):
        samples = [dict(samples[0], proxy_pad_force_n=np.full(2, np.nan), proxy_pad_force_valid=False),
                   *(dict(row, proxy_pad_force_valid=True) for row in samples[1:])]
    keys = tuple(samples[0])
    if set(keys) & metadata.keys():
        raise ValueError("Sample fields and metadata keys must not overlap")
    for sample in samples:
        if sample.keys() != samples[0].keys():
            raise ValueError("Sample field keys changed during recording")
    for key in (*keys, *metadata):
        if not isinstance(key, str) or not key or "/" in key or "\\" in key:
            raise ValueError("NPZ field keys must be nonempty flat names")
    schemas = {key: _field_schema(samples, key) for key in keys}
    extras = {key: np.asarray(value) for key, value in metadata.items()}
    if any(value.dtype.hasobject for value in extras.values()):
        raise ValueError("Recording metadata must not require pickle")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(descriptor)
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for key in keys:
                shape, dtype = schemas[key]
                with archive.open(key + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array_header_2_0(member, dict(
                        descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape))
                    for sample in samples:
                        row = np.asarray(sample[key], dtype=dtype)
                        # A sample-sized byte copy also supports noncontiguous
                        # views and Unicode; it never grows with episode length.
                        member.write(row.tobytes(order="C"))
            for key, value in extras.items():
                with archive.open(key + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, value, allow_pickle=False)
        # A hard link publishes the complete file without replacing a recording
        # that another process may have created while this export was running.
        os.link(pending, path)
    finally:
        Path(pending).unlink(missing_ok=True)
