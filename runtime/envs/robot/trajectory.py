"""Quintic drive-target transitions with zero endpoint velocity/acceleration."""

import math
import torch


def quintic_positions(start, goal, count, dt):
    count = max(2, int(count))
    alpha = torch.linspace(0, 1, count, device=start.device, dtype=start.dtype)
    duration = (count - 1) * dt
    position_scale = alpha**3 * (10 - 15 * alpha + 6 * alpha**2)
    velocity_scale = 30 * alpha**2 * (1 - alpha) ** 2 / duration
    delta = goal - start
    return start + position_scale[:, None] * delta, velocity_scale[:, None] * delta


def motor_target_bridge(start, goal, dt, minimum_duration):
    distance = float((goal - start).abs().max())
    duration = max(
        minimum_duration,
        1.875 * distance / 0.1,
        math.sqrt(5.774 * distance / 0.3),
        (60 * distance / 3) ** (1 / 3),
    )
    count = max(2, math.ceil(duration / dt) + 1)
    position, velocity = quintic_positions(start, goal, count, dt)
    return position, velocity
