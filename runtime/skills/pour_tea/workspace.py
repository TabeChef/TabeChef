"""Calibrated tabletop layout for the PourTea asset set."""

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("NEWTONBENCH_POUR_TEA_ASSETS", ROOT / "assets")).expanduser().resolve()
EMBODIMENT = ASSETS / "embodiments/franka/banana/franka_xensews_skill_active_surface.usda"


@dataclass(frozen=True)
class Tabletop:
    table_height_m: float = .75
    table_size_m: tuple[float, float, float] = (.75, 1.50, .025)
    table_center_xy: tuple[float, float] = (.555, 0.)
    robot_base_position: tuple[float, float, float] = (0., 0., -.12)
    robot_stand_size_xy: tuple[float, float] = (.24, .28)
    background_usd: str = "scenes/refined_kitchen/scene.usda"
    background_position: tuple[float, float, float] = (-2.6, 2., -.75)
    background_rotation_xyzw: tuple[float, float, float, float] = (0., 0., 0., 1.)
    background_scale: tuple[float, float, float] = (1., 1., 1.)


WORKSPACE = Tabletop()
