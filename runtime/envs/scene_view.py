"""Shared wide kitchen view for static previews and recorded replays."""

import json
from math import isfinite
from pathlib import Path
import re

KITCHEN_EYE = (1.8, -2.2, 1.2)
KITCHEN_LOOK_AT = (0.2, 0.35, 0.12)
KITCHEN_RESOLUTION = (960, 720)
KITCHEN_FOCAL_LENGTH = 18.14756
KITCHEN_DOME_INTENSITY = 3000.
KITCHEN_DOME_COLOR = (0.75, 0.75, 0.75)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RENDER_CONFIG = ROOT / "config/collection_render.json"
ENVIRONMENTS = ("floor", "tabletop", "kitchen", "kitchen_refined", "kitchen_refined_wood")


def cuda_device(value):
    if not isinstance(value, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", value):
        raise ValueError("The collection render profile requires a CUDA device (e.g. cuda:0)")
    return f"cuda:{int(value.partition(':')[2] or 0)}"


def _merge_profile(default, overrides):
    unknown = overrides.keys() - default.keys()
    if unknown:
        raise ValueError(f"Unknown render configuration keys: {', '.join(sorted(unknown))}")
    result = dict(default)
    for key, value in overrides.items():
        if isinstance(default[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a JSON object")
            result[key] = _merge_profile(default[key], value)
        else:
            result[key] = value
    return result


def _number(value, name, minimum):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < minimum):
        raise ValueError(f"{name} must be a finite number >= {minimum}")


def _vector(value, name, size):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} needs {size} components")
    for component in value:
        _number(component, name, -float("inf"))


def load_render_profile(path=None, *, snapshot=None, device=None, environment=None):
    """Resolve a partial JSON profile to a self-contained recording snapshot."""
    default = json.loads(DEFAULT_RENDER_CONFIG.read_text())
    base = Path(path).expanduser().resolve() if path else DEFAULT_RENDER_CONFIG
    overrides = json.loads(base.read_text()) if path else (snapshot or {})
    if not isinstance(overrides, dict):
        raise ValueError("Render configuration must be a JSON object")
    overrides = {k: v for k, v in overrides.items() if k != "air_fryer"}
    profile = _merge_profile(default, overrides)
    profile["device"] = cuda_device(device if device is not None else profile["device"])
    if environment is not None:
        profile["environment"] = environment
    if profile["environment"] not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {profile['environment']}")
    light = profile["lighting"]
    for key in ("dome_intensity", "key_intensity"):
        _number(light[key], key, 0.)
    _vector(light["dome_color"], "dome_color", 3)
    if any(not 0 <= value <= 1 for value in light["dome_color"]):
        raise ValueError("dome_color channels must be in [0, 1]")
    _vector(light["key_rotation_deg"], "key_rotation_deg", 3)
    camera = profile["camera"]
    width, height = camera["resolution"] if isinstance(camera["resolution"], (list, tuple)) and len(camera["resolution"]) == 2 else (None, None)
    if any(type(value) is not int or value < 128 or value % 2 for value in (width, height)):
        raise ValueError("camera resolution requires two even integer dimensions >= 128")
    _number(camera["focal_length_mm"], "focal_length_mm", 1.)
    if (camera["eye"] is None) != (camera["look_at"] is None):
        raise ValueError("camera eye and look_at must be set together")
    if camera["eye"] is not None:
        _vector(camera["eye"], "eye", 3)
        _vector(camera["look_at"], "look_at", 3)
        if list(camera["eye"]) == list(camera["look_at"]):
            raise ValueError("eye and look_at must differ")
    video = profile["video"]
    if type(video["stride"]) is not int or video["stride"] < 1:
        raise ValueError("video stride must be a positive integer")
    _number(video["speed"], "video speed", .001)
    return profile


def apply_collection_lighting(stage, settings):
    from pxr import Gf, UsdGeom, UsdLux

    light = stage.GetPrimAtPath("/World/Light")
    if light and light.IsA(UsdLux.DomeLight):
        dome = UsdLux.DomeLight(light)
    else:
        dome = UsdLux.DomeLight.Define(stage, "/World/CollectionDome")
    dome.CreateIntensityAttr(settings["dome_intensity"])
    dome.CreateColorAttr(Gf.Vec3f(*settings["dome_color"]))
    key = UsdLux.DistantLight.Define(stage, "/World/CollectionKey")
    key.CreateIntensityAttr(settings["key_intensity"])
    key.CreateAngleAttr(25.)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*settings["key_rotation_deg"]))


def kit_device_args(device):
    index = cuda_device(device).split(":")[-1]
    return f"--/telemetry/enableAnonymousData=false --/telemetry/enableAnonymousAppName=false --/telemetry/enableSentry=false --/exts/omni.kit.window.viewport/showContextMenu=false --/app/extensions/registryEnabled=false --/app/extensions/syncRegistryOnStartup=false --/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus={index},"
