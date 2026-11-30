"""Object-space guides for the fluid preview and the contact-driven robot task."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq

from .liquid_service_scene import (
    BOWL_POSITION, BOWL_SCALE, CUP_POSITION, CUP_YAW_DEG, KETTLE_CAVITY, KETTLE_CENTER, KETTLE_LIP_SLOPE,
    KETTLE_OUTLET, LIQUIDS, Pose, cooker_hinge, initial_particles, spout_profile,
)

CUP_SERVING_ML = 105.


@dataclass(frozen=True)
class Motion:
    name: str
    duration: float
    actor: str | None = None
    target: tuple[float, float, float] | None = None
    pivot: np.ndarray | None = None
    axis: tuple[float, float, float] | np.ndarray | None = None
    angle: float = 0.
    upright: bool = False
    offset: np.ndarray | None = None

    def pose(self, start, fraction):
        blend = fraction * fraction * (3 - 2 * fraction)
        if self.target is not None:
            return start.translated(start.position + blend * (np.asarray(self.target) - start.position))
        if self.offset is not None:
            return start.translated(start.position + blend * self.offset)
        pivot = start.position if self.pivot is None else self.pivot
        radians = math.radians(self.angle)
        if self.upright:
            up = start.rotation.apply([0., 0., 1.])
            radians = math.atan2(np.dot(self.axis, np.cross(up, [0., 0., 1.])), up[2])
        return start.turned(pivot, self.axis, radians * blend)


def kettle_hold_volume(tilt, head=0.):
    """Hydrostatic volume below the low edge of the tilted, slanted mouth."""
    s, c = np.sin(tilt), np.cos(tilt)
    lip_x, _, lip_z = KETTLE_OUTLET
    _, aperture_rx, _ = spout_profile(lip_z)
    lip_height = s * lip_x + c * lip_z - aperture_rx * (s + KETTLE_LIP_SLOPE * c)
    z = np.linspace(KETTLE_CAVITY[0, 0], KETTLE_CAVITY[-1, 0], 256)
    radius = np.interp(z, KETTLE_CAVITY[:, 0], KETTLE_CAVITY[:, 1])
    x = ((lip_height + head - c * z) / s - KETTLE_CENTER[0]) / radius
    x = np.clip(x, -1., 1.)
    area = radius**2 * (np.pi / 2 + np.arcsin(x) + x * np.sqrt(1. - x**2))
    return float(np.trapezoid(area, z) * 1e6)


def tea_angles(initial_ml):
    lo, hi = np.deg2rad([15., 62.])
    ready = brentq(lambda angle: kettle_hold_volume(angle) - initial_ml, lo, hi)
    # Keep several millimetres of pressure head at the serving volume so
    # shallow outflow remains resolved over multiple fluid samples.
    final = brentq(lambda angle: kettle_hold_volume(angle, .0075) - initial_ml + CUP_SERVING_ML, lo, hi)
    return float(np.rad2deg(ready) - 1.5), float(np.rad2deg(final))


def workflow(task, assets, liquid=None):
    if task == "scoop_soup":
        pivot, axis, limit = cooker_hinge(assets["cooker"].open())
        cooker = assets["cooker"].pose()
        ladle = assets["ladle"]
        pivot, axis = cooker.apply(pivot), cooker.rotation.apply(axis)
        return [
            Motion("settle_cooked_soup", .3),
            Motion("open_lid", 1.2, "lid", pivot=pivot, axis=axis, angle=limit),
            Motion("lift_ladle", .8, "ladle", (*ladle.position[:2], .24)),
            Motion("orient_ladle", .65, "ladle", axis=(0, 0, 1), angle=-ladle.yaw_deg),
            Motion("angle_ladle_for_entry", .5, "ladle", axis=(0, 1, 0), angle=-35.),
            Motion("move_to_pot", 1., "ladle", (.663, .075, .24)),
            Motion("dip_ladle", .8, "ladle", (.663, .075, .124)),
            Motion("stir_left", .55, "ladle", (.646, .096, .124)),
            Motion("stir_back", .55, "ladle", (.653, .135, .124)),
            Motion("stir_right", .55, "ladle", (.673, .111, .124)),
            Motion("draw_ladle_through_soup", .65, "ladle", (.663, .075, .124)),
            Motion("submerge_ladle_rim", .6, "ladle", (.653, .110, .109)),
            Motion("fill_ladle", .45),
            Motion("scoop_and_lift", .9, "ladle", (.653, .110, .238)),
            Motion("level_ladle", .65, "ladle", axis=(0, 1, 0), angle=35.),
            Motion("carry_to_bowl", 1.3, "ladle", (.504, -.18, .145)),
            Motion("empty_ladle", .85, "ladle", axis=(1, 0, 0), angle=100.),
            Motion("settle_in_bowl", .8),
        ]
    water = LIQUIDS[task] if liquid is None else liquid
    initial_ml = len(initial_particles(water)) * water.spacing**3 * 1e6
    ready, pouring = tea_angles(initial_ml)
    # Keep the lowest edge itself over the cup while the kettle tilts.
    aperture_x = spout_profile(KETTLE_OUTLET[2])[1]
    low_edge = KETTLE_OUTLET - [aperture_x, 0., KETTLE_LIP_SLOPE * aperture_x]
    kettle = assets["kettle"].pose()
    tilt_axis = kettle.rotation.apply([0., 1., 0.])
    cup_center = RECEIVERS["pour_tea"][0]
    high_lip = cup_center + kettle.rotation.apply([.020, 0., .158])
    low_lip = cup_center + kettle.rotation.apply([.020, 0., .097])
    return [
        Motion("settle_water", .3),
        Motion("lift_kettle", .9, "kettle", (*kettle.position[:2], .085)),
        Motion("move_spout_above_cup", 1.2, "kettle", tuple(high_lip - kettle.rotation.apply(low_edge))),
        Motion("tilt_kettle", 2.0, "kettle", pivot=high_lip, axis=tilt_axis, angle=-ready),
        Motion("lower_spout", .8, "kettle", offset=low_lip - high_lip),
        Motion("meter_pour", 4.5, "kettle", pivot=low_lip, axis=tilt_axis, angle=ready - pouring),
        Motion("hold_metered_pour", 10.0),
        Motion("stop_pour", .75, "kettle", pivot=low_lip, axis=tilt_axis, angle=pouring - ready),
        Motion("raise_spout", .8, "kettle", offset=high_lip - low_lip),
        Motion("return_upright", 1.2, "kettle", pivot=high_lip, axis=tilt_axis, upright=True),
        Motion("settle_in_cup", .6),
    ]


RECEIVERS = {
    "scoop_soup": (np.asarray(BOWL_POSITION), BOWL_SCALE * np.array([.0203, .035, .050, .065, .077]),
                   BOWL_SCALE * np.array([.055, .071, .079, .084, .090])),
    "pour_tea": (Pose.at(CUP_POSITION, CUP_YAW_DEG).apply([-.004, -.0002, 0.]),
                 [.0078, .010, .020, .035, .050, .0548],
                 [.020, .024, .030, .0353, .0377, .0375]),
}


def receiver_contains(task, points):
    center, heights, radii = RECEIVERS[task]
    local = points - center
    z = local[:, 2]
    return ((z >= heights[0]) & (z <= heights[-1])
            & (np.linalg.norm(local[:, :2], axis=1) <= np.interp(z, heights, radii)))


def receiver_volume(task, points, spacing):
    return float(receiver_contains(task, points).sum() * spacing ** 3 * 1e6)
