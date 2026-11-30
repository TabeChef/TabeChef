"""Keep the dataset collector focused on whole workflows and independent skills."""

import argparse
import json

from .utils.paths import PROJECT_ROOT


SPLITS = ("train", "validation", "generalization")
GENTLE_POSE_MODES = ("fixed", "xy", "yaw", "xy_yaw")


def load_collection_config(skill):
    if skill not in ("blind_explore_grasp", "gentle_grasp", "stable_lift_hold"):
        raise ValueError(f"Task {skill!r} does not have a collection skill")
    return json.loads(
        (PROJECT_ROOT / "task_config" / (skill + ".json")).read_text(encoding="utf-8")
    )


STAGE_DIAGNOSTIC_OPTIONS = (
    "--air-fryer-stage", "--air-fryer-retrieve", "--air-fryer-stage-state",
    "--banana-subtask", "--banana-stage-state", "--banana-stage-dir",
    "--coffee-extract-stage-only", "--coffee-resume-stage", "--coffee-stage-state",
)


def whole_episode_args(argv):
    parser = argparse.ArgumentParser(prog="collect_data.py", add_help=False, allow_abbrev=False)
    parser.add_argument("--subtask", type=int)
    # Older full-workflow commands use --subtask 0.
    options, remaining = parser.parse_known_args(argv)
    flags = {arg.split("=", 1)[0] for arg in remaining}
    if (options.subtask not in (None, 0) or flags.intersection(STAGE_DIAGNOSTIC_OPTIONS)
            or {"--task", "--stage"}.issubset(flags)):
        parser.error("Long-horizon subtask collection has been retired. Collect the full workflow with --task.")
    return remaining
