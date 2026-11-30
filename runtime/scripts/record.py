"""Record a registered NewtonBench task with its configured solver and sensors."""
import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np


RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))
from envs import TASKS


def sample(task, name):
    robot = task._robot_manager
    frames = task._xense_manager.frames
    row = dict(
        step=task.step_count, phase=task.phase, joint_pos=robot.get_qpos()[0].cpu().numpy().copy(),
        robot_root_pose_wxyz=robot.get_root_pose().tolist(),
        actor_pose_wxyz=np.asarray([a.get_pose().tolist() for a in task._actor_manager.actors.values()]),
        rgb=np.stack([f["rgb"] for f in frames]), depth_mm=np.stack([f["depth_mm"] for f in frames]),
        force=np.stack([f["force"] for f in frames]), metrics_json=json.dumps(getattr(task, "metrics", {})),
    )
    if name == "banana_mpm_franka":
        points, groups = task.particle_state()
        row.update(
            banana_particle_q=points, banana_group=groups, banana_grasp_group=task.pick_group,
            banana_pad_load_n=task.pick.pad_loads.copy() if task.pick is not None else np.zeros(2),
            banana_pad_depth_m=task.pick.pad_depth.copy() if task.pick is not None else np.zeros(2),
            banana_gel_pose_xyzw=task._xense_manager.gel_poses_xyzw().detach().cpu().numpy().copy(),
            banana_bowl_impulse_ns=np.asarray([p.bowl_normal_impulse for p in task.pieces] + [0.]*(4-len(task.pieces))),
        )
        return row
    row.update(
        workflow_stage=getattr(task, "workflow_stage", name),
        joint_target_pos=robot.robot.data.joint_pos_target.torch[0].cpu().numpy().copy(),
        ee_pose_wxyz=np.asarray(robot.get_ee_pose().tolist()),
        gel_poses_xyzw=task._xense_manager.last_gel_poses_xyzw.copy(),
    )
    if name == "gentle_grasp":
        nodes = task.prism.nodes().copy()
        if not np.isfinite(nodes).all():
            raise RuntimeError("Non-finite VBD grasp nodes")
        row.update(soft_node_pos_w=nodes, proxy_pad_force_valid=bool(task._force_rows),
                   proxy_pad_force_n=np.asarray(task._force_rows[-1][2:] if task._force_rows else [np.nan, np.nan]))
    elif name == "clean_bowl":
        row.update(soft_node_pos_w=task.sponge.nodes().copy(), ink_opacity=task.ink.opacity.copy())
    else:
        row["box_q"] = task.box.data.joint_pos.torch[0].cpu().numpy().copy()
    return row


def configure(args):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from envs.sensors.xense import XenseTactileCfg, create_xense_bundle

    cup = args.task == "gentle_grasp"
    sponge = args.task == "clean_bowl"
    hz = 30 if cup else 120
    sensor = XenseTactileCfg(target_actor=None, device=args.device, visualize=False)
    bundle = create_xense_bundle(sensor)
    solver = MJWarpSolverCfg(integrator="implicitfast")
    if cup or sponge:
        from envs.actor.physics import CoupledSoftBodyCfg
        solver = CoupledSoftBodyCfg()
    if cup:
        from envs.collection_tasks import load_collection_config
        from envs.utils.collection import collection_asset_path
        from envs.actor.assets import asset_properties
        collection = load_collection_config("gentle_grasp")
        entry = collection["objects"][args.object]
        material = asset_properties(collection_asset_path(collection, args.object))["material_prior"]
        solver.soft_contact_mu = float(material.get("dynamic_friction", material.get("friction_coefficient", 0.68)))
        for key, value in entry.get("shell_physics", {}).items():
            setattr(solver, key, value)
    cfg = SimulationCfg(dt=1/hz, device=args.device, visualizer_cfgs=[],
                        physics=NewtonCfg(solver_cfg=solver, num_substeps=64 if cup else 10 if sponge else 8))
    if cup:
        cfg.physics.collision_decimation = entry.get("collision_decimation", cfg.physics.collision_decimation)
    return cfg, sensor, bundle


def run_robot(args, root):
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationContext
    from envs.environment import environment_preset
    from scripts.sample_archive import write_sample_npz

    cup = args.task == "gentle_grasp"
    banana = args.task == "banana_mpm_franka"
    sponge = args.task == "clean_bowl"
    cfg, sensor, bundle = configure(args)
    stride = 2 if cup else 4
    report = dict(task=args.task, seed=args.seed, success=False, error=None, attachment=False,
                  device=cfg.device, physics="newton_mjwarp_vbd" if cup or sponge else "newton_mjwarp")
    if banana:
        report["physics"] = "newton_mjwarp_and_implicit_mpm"
    else:
        report.update(collection_kind="skill", skill_id=args.task)
    rows = []
    task = None
    try:
        with launch_simulation(cfg, args):
            from scripts.episode import run_episode
            module = importlib.import_module(TASKS[args.task].module)
            options = dict(seed=args.seed, sim=cfg, xense=sensor)
            if cup:
                options.update(split="validation", negative_control=False, object_asset=args.object,
                               adapter_end_effector=True, force_audit=False, pose_mode=args.gentle_pose)
            elif sponge:
                options["stain_region"] = "curve"
            elif args.task == "open_box":
                options.update(xy_jitter_mm=0., yaw_jitter_deg=0.)
            tc = module.TaskCfg(**options)
            if not banana:
                tc.environment = environment_preset("kitchen_refined")
            if args.server_url:
                tc.robot.curobo_server_url = args.server_url
            cfg = tc.sim
            task = module.Task(tc, sim=SimulationContext(cfg), xense_bundle=bundle)
            if args.task == "open_box":
                task._xense_manager.set_target_actor("box_lid")
            task.reset()
            if cup:
                task.metadata["actual_target_reset_pose_wxyz"] = task._actor_manager.actors["target"].get_pose().tolist()
            elif sponge:
                task.metadata["position_randomization"] = dict(actor="bowl", seed=args.seed,
                    nominal_m=list(tc.scene.bowl.init_state.pos), offset_m=[0., 0., 0.],
                    actual_reset_m=task._actor_manager.actors["bowl"].get_pose().p.tolist())
            elif args.task == "open_box":
                task._xense_manager.set_target_actor(task.lid.cfg.name)
            physics = cfg.physics
            report.update(dt=cfg.dt, fps=1./(cfg.dt*stride), environment=tc.environment.to_dict(),
                physics_configuration=dict(solver=type(physics.solver_cfg).__name__, substeps=physics.num_substeps,
                    collision_decimation=physics.collision_decimation, **{k:getattr(physics.solver_cfg,k,None)
                    for k in ("use_mujoco_contacts","cone","impratio","soft_proxy_mode","soft_proxy_relaxation","rigid_native_contacts")}),
                device_actual=str(task.device), embodiment=Path(tc.robot.robot.spawn.usd_path).resolve().relative_to(root).as_posix(),
                body_names=list(task._robot_manager.robot.body_names), object_asset=getattr(tc,"object_asset",""),
                collection_configuration=getattr(tc,"collection_config",None), stain_region="curve")

            def on_step(_):
                if task.step_count > 60000:
                    raise RuntimeError("Task recording step budget exceeded")
                if task.step_count % stride == 0:
                    rows.append(sample(task, args.task))
                if task.step_count % 300 == 0:
                    print("TASK_STEP", args.task, task.step_count, task.phase, flush=True)

            rows.append(sample(task, args.task))
            try:
                report["success"] = bool(run_episode(task, on_step=on_step))
            finally:
                if rows[-1]["step"] == task.step_count:
                    if not banana:
                        rows[-1] = sample(task, args.task)
                else:
                    rows.append(sample(task, args.task))
            if cup:
                report["collection"] = task.collection_summary()
            elif sponge:
                report.update(stain_count=task.stain["spot_count"], remaining_opacity=task.ink.opacity.tolist())
            elif args.task == "open_box":
                report["final_open_deg"] = task.angle_deg()
            report["tactile_finite"] = all(np.isfinite(r["depth_mm"]).all() and np.isfinite(r["force"]).all() for r in rows)
            report["peak_depth_mm"] = np.maximum.reduce([r["depth_mm"].max(axis=(1,2)) for r in rows]).tolist()
            if cup:
                report["both_tactile_pads_observed"] = min(report["peak_depth_mm"]) > .001
                report["success"] &= report["tactile_finite"] and report["both_tactile_pads_observed"]
    except Exception as exc:
        report.update(success=False, error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if task is not None:
            if cup:
                task.metadata["solver_force_guard"] = task.force_audit_summary()
            report.update(metadata=task.metadata, steps=task.step_count, failures=sorted(task.failures),
                          actor_names=list(task._actor_manager.actors), joint_names=list(task._robot_manager.robot.joint_names),
                          full_episode=task.metadata.get("full_episode", True), execution_scope=task.metadata.get("execution_scope","full_task"))
        report["framecount"] = len(rows)
        if rows:
            try:
                write_sample_npz(args.output,rows,task=np.asarray(args.task),seed=np.asarray(args.seed),
                                 actor_names=np.asarray(report["actor_names"]),joint_names=np.asarray(report["joint_names"]),
                                 dt=np.asarray(cfg.dt),fps=np.asarray(report["fps"]))
            except Exception as exc:
                report.update(success=False, archive_error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str)+"\n")
        if task is not None:
            task.close()
    return report


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--task", required=True, choices=TASKS)
    name = selector.parse_known_args()[0].task
    parser = argparse.ArgumentParser(parents=[selector], description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--object", choices=["G3_paper_cup"], default="G3_paper_cup")
    parser.add_argument("--gentle-pose", choices=["yaw"], default="yaw")
    parser.add_argument("--server-url")
    parser.add_argument("--replay-dir", type=Path)
    if name in ("scoop_soup","pour_tea"):
        parser.add_argument("--device", default="cuda:0")
    else:
        from isaaclab.app import add_launcher_args
        add_launcher_args(parser)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a new episode path")
    if name == "pour_tea":
        spec = TASKS[name]
        collect_pour_tea = getattr(importlib.import_module(spec.module), spec.entrypoint)
        if args.seed != 0:
            parser.error("The calibrated pouring scene uses seed 0")
        report = collect_pour_tea(args.output, args.seed, args.device)
    elif name == "scoop_soup":
        spec = TASKS[name]
        record_scoop_soup = getattr(importlib.import_module(spec.module), spec.entrypoint)
        report = record_scoop_soup(args.replay_dir, args.output, device=args.device)
    else:
        report = run_robot(args, RUNTIME)
    print("TASK_PASS" if report["success"] else "TASK_FAIL", name, flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
