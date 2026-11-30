"""Own the optional local CuRobo process for a robot planning session."""

import atexit
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.parse import urlsplit
from uuid import uuid4


def service_command(root, env):
    """Launch the planner installed for this project."""
    runtime = root
    planner = runtime.parent / "planner/.venv/bin/python"
    server = runtime / "scripts/curobo_server.py"
    if not planner.is_file() or not server.is_file():
        raise FileNotFoundError("CuRobo planner or server is missing. Run ./install.sh first.")
    return [str(planner), "-u", str(server)]


class CuroboServiceProcess:
    def __init__(self, url, robot_yaml, dt, *, timeout=180.0):
        self.url = url
        self.robot_yaml = str(robot_yaml)
        self.dt = dt
        self.timeout = timeout
        self.process = None
        self.log = None
        atexit.register(self.close)

    def _healthy(self):
        from websockets.sync.client import connect

        request_id = str(uuid4())
        with connect(self.url, open_timeout=1, close_timeout=1) as ws:
            ws.send(json.dumps(dict(version=1, request_id=request_id, op="health")))
            result = json.loads(ws.recv(timeout=2))
        if (result.get("version") != 1 or result.get("request_id") != request_id
                or result.get("ok") is not True
                or result.get("joint_names") != [f"panda_joint{i}" for i in range(1, 8)]
                or abs(float(result.get("dt", 0)) - self.dt) > 1e-9):
            raise RuntimeError("Existing CuRobo service has incompatible protocol, joints or dt")
        robot_yaml = result.get("planning_settings", {}).get("robot_yaml")
        local = urlsplit(self.url).hostname in ("localhost", "127.0.0.1", "::1")
        if local and robot_yaml is not None and Path(robot_yaml).resolve() != Path(self.robot_yaml).resolve():
            raise RuntimeError("Existing CuRobo service uses a different robot collision configuration")

    def ensure_started(self):
        address = urlsplit(self.url)
        if address.scheme != "ws" or address.hostname not in ("localhost", "127.0.0.1", "::1"):
            # Remote services are owned by their remote host.
            self._healthy()
            return
        port = address.port or 80
        try:
            with socket.create_connection((address.hostname, port), timeout=1):
                pass
        except OSError:
            pass
        else:
            self._healthy()
            return
        root = Path(__file__).resolve().parents[2]
        log_path = Path(os.environ.get("NEWTONBENCH_EPISODE_DIR", root / "outputs")) / f"curobo_service_{os.getpid()}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        env = os.environ.copy()
        # The planning subprocess loads its own Torch/CUDA libraries.
        for key in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        command = service_command(root, env)
        command += ["--device", env.get("NEWTONBENCH_CUROBO_DEVICE", "cuda:0"), "--host", address.hostname, "--port", str(port),
                    "--robot-yaml", self.robot_yaml, "--dt", str(self.dt)]
        try:
            self.process = subprocess.Popen(
                command,
                cwd=root, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(f"Starting CuRobo service (pid={self.process.pid}), log: {log_path}", flush=True)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"CuRobo startup exited with {self.process.returncode}; see {log_path}")
                try:
                    self._healthy()
                    return
                except (OSError, TimeoutError):
                    time.sleep(0.25)
            raise TimeoutError(f"CuRobo startup timed out; see {log_path}")
        except BaseException:
            self.close()
            raise

    def close(self):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            except ProcessLookupError:
                process.wait()
        if self.log is not None:
            self.log.close()
            self.log = None
