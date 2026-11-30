"""Start a script with Isaac Sim's own USD before any pxr imports.

The kitless usd-exchange wheel bundles a newer USD ABI. Kit's native plugins
must instead load the USD build shipped in the matching Isaac Sim cache.
This wrapper only changes the child process, never the Conda activation hooks.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import sysconfig


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/run_newtonbench_kit.py SCRIPT [SCRIPT_ARGS...]")
    sim_root = Path(os.environ["NEWTONBENCH_RTX"]) / "isaacsim"
    candidates = sorted((sim_root / "extscache").glob("omni.usd.libs-*"))
    candidates = [path for path in candidates if (path / "pxr").is_dir()]
    if not candidates:
        # Kit may already have fetched the matching runtime for this installed
        # Isaac Sim. Restrict discovery to its own IsaacLab 3.0 runtime cache.
        runtime_cache = sim_root / "kit/data/Kit/IsaacLab/3.0/exts"
        candidates = sorted({path.resolve() for path in runtime_cache.glob("*/omni.usd.libs-*")
                             if (path / "pxr").is_dir()})
    if len(candidates) != 1:
        raise SystemExit("Install the matching isaacsim[extscache] extra first; expected one cached omni.usd.libs build")
    usd_root = candidates[0]
    environment = dict(os.environ)
    repo = Path(__file__).resolve().parents[1]
    # ROS/CUDA toolkit search paths must not enter the Kit process. Torch's
    # own wheels and Kit retain their library RPATHs.
    environment["PYTHONPATH"] = os.pathsep.join((str(usd_root), str(sim_root.parent), str(repo)))
    environment["LD_LIBRARY_PATH"] = os.pathsep.join((
        str(usd_root / "bin"), str(sim_root / "kit"), str(Path(sys.prefix) / "lib"),
    ))
    environment["PYTHONNOUSERSITE"] = "1"
    environment.setdefault("HEADLESS", "1")
    environment["NEWTONBENCH_USD_PROFILE"] = "isaacsim-kit"
    print(f"KIT_USD_PROFILE {usd_root}", flush=True)
    os.execve(sys.executable, [sys.executable, *sys.argv[1:]], environment)


if __name__ == "__main__":
    main()
