"""Lossless collection archives and lightweight host-wall performance counters."""
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path
import time
import zipfile

import numpy as np


class PerformanceCounters:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter()-start
            self.calls[name] += 1

    def summary(self):
        return {name: dict(wall_seconds=seconds, calls=self.calls[name])
                for name, seconds in self.seconds.items()}


def write_archive(path, arrays, *, compression_level=1):
    """NumPy-compatible ZIP; fast lossless compression, no pickled objects."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=compression_level, allowZip64=True) as archive:
        for key, value in arrays.items():
            array = np.asanyarray(value)
            if array.dtype.hasobject:
                raise ValueError(f"Object dtype forbidden in collection archive: {key}")
            with archive.open(key+".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)


def resolve_training_archive(episode_path, data):
    """A replay archive references its sibling training file; old episodes are standalone."""
    if "training_data_filename" not in data:
        return None
    name = str(data["training_data_filename"])
    if Path(name).name != name:
        raise ValueError("Training archive must be a sibling file")
    return np.load(Path(episode_path).parent/name, allow_pickle=False)
