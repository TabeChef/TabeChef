"""Registry for the six NewtonBench tasks. Importing it does not launch a simulator."""

from typing import NamedTuple


def __getattr__(name):
    if name in ("BaseTask", "BaseTaskCfg"):
        from . import _base_task

        return getattr(_base_task, name)
    raise AttributeError(name)


class TaskSpec(NamedTuple):
    module: str
    entrypoint: str
    mode: str


TASKS = {
    "banana_mpm_franka": TaskSpec("envs.banana_mpm_franka", "Task", "online_mpm"),
    "scoop_soup": TaskSpec("envs.scoop_soup.record_scoop_soup", "record_scoop_soup", "assembled_replay_fresh_xense"),
    "open_box": TaskSpec("envs.skill_task.open_box", "Task", "online_hinge"),
    "pour_tea": TaskSpec("envs.skill_task.pour_tea_collection", "collect_pour_tea", "online_pbf"),
    "gentle_grasp": TaskSpec("envs.skill_task.gentle_grasp", "Task", "online_vbd_cup"),
    "clean_bowl": TaskSpec("envs.skill_task.clean_bowl", "Task", "online_vbd_sponge"),
}


def task_module(name):
    return TASKS[name].module
