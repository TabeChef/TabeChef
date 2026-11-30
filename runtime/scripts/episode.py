"""Run a task through the checked step and final-check lifecycle."""


class EpisodeStopped(RuntimeError):
    """A failed step check cancels the remaining synchronous task sequence."""


def run_episode(task, *, execute=None, on_step=None, final_check=None):
    """Install checks around move's ticks; tasks remain ordinary Python calls."""
    from envs.utils.skill import SkillFailure
    from envs.utils.motion import MotionError

    if getattr(task, "_step_observer", None) is not None:
        raise RuntimeError("An episode is already running on this task")

    def checked_step(observation):
        proceed = task.step_check(observation)
        observation = task._get_observations()
        if on_step is not None:
            on_step(observation)
        if not proceed:
            raise EpisodeStopped()

    task._step_observer = checked_step
    try:
        completed = (task.play_once if execute is None else execute)()
        if completed is False:
            task.failures.add("execution_incomplete")
    except EpisodeStopped:
        pass
    except (SkillFailure, MotionError) as exc:
        task.failures.add(str(exc))
    except Exception:
        task.failures.add("execution_error")
        raise
    finally:
        task._step_observer = None
        check = task.final_check if final_check is None else final_check
        success = check(task._get_observations()) and not task.failures
    return success


