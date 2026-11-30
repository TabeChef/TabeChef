"""One action vocabulary for planned motion and feedback control.

A skill yields actions and receives observations via ``send``. Only move
advances physics. Pose/gripper actions are expanded by task.move into tick
commands; contact skills produce those same commands without a second runtime.
"""

from dataclasses import dataclass, field
from typing import Any
import math


@dataclass
class Action:
    action: str
    target_pose: Any = None
    target_gripper_pos: float | None = None
    args: dict = field(default_factory=dict)

    def __init__(self, action, target_pose=None, target_gripper_pos=None, **args):
        if action in ("open", "close"):
            target_gripper_pos = (
                (1.0 if action == "open" else 0.0)
                if target_gripper_pos is None
                else target_gripper_pos
            )
            action = "gripper"
        if action not in ("move", "gripper", "all", "tick", "observe"):
            raise ValueError(f"Unknown action {action!r}")
        if action in ("move", "all") and target_pose is None:
            raise ValueError("Motion requires target_pose")
        if action in ("gripper", "all") and target_gripper_pos is None:
            raise ValueError("Gripper action requires target_gripper_pos")
        if action in ("gripper", "all") and (
            not math.isfinite(target_gripper_pos) or not 0 <= target_gripper_pos <= 1
        ):
            raise ValueError("Gripper percentage must be finite in [0, 1]")
        self.action, self.target_pose = action, target_pose
        self.target_gripper_pos, self.args = target_gripper_pos, args
