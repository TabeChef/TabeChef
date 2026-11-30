"""Reconstruct the recorded MPM domains and check replayed fruit contact geometry."""
import numpy as np


def replay_fruit(task, data, index, metadata, report, finger_hulls):
    from envs.actor.banana_mpm import Piece

    positions = data["banana_particle_q"][index]
    labels = data["banana_group"][index]
    if len(task.pieces) != int(labels.max()) + 1:
        task.pieces = []
        for group in np.unique(labels):
            ids = np.flatnonzero(labels == group)
            local = positions[ids]-task.origin
            task.pieces.append(Piece(ids, local, np.zeros_like(local), str(task.device)))
    for piece in task.pieces:
        piece.state.particle_q.assign(positions[piece.ids]-task.origin)
    replay_positions, replay_labels = task.particle_state()
    if not np.array_equal(replay_labels, labels):
        raise ValueError("Replayed fruit partition differs from the recorded frame")
    report["max_particle_error_m"] = max(report.get("max_particle_error_m", 0.0),
                                         float(np.abs(replay_positions - positions).max()))
    grasp = None
    if "banana_grasp_group" in data and "banana_gel_pose_xyzw" in data:
        grasp = (int(data["banana_grasp_group"][index]), data["banana_gel_pose_xyzw"][index],
                 metadata["pad_size_m"],
                 data["banana_pad_depth_m"][index] if "banana_pad_depth_m" in data else None)
    task.update_fruit_surface(int(data["step"][index]), replay_positions, grasp)
    if task.uses_tacmind_surface and grasp is not None and grasp[0] >= 0:
        report["max_raw_skin_housing_intrusion_m"] = max(
            report.get("max_raw_skin_housing_intrusion_m", 0.), task.fruit_surface.housing_depth)

    if (task.uses_tacmind_surface and grasp is not None and grasp[0] >= 0 and
            data["phase"][index] in ("lift_slice", "carry_slice", "lower_slice")):
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation
        from envs.banana_grasp_geometry import finger_geometry_from_task
        group = int(data["banana_grasp_group"][index])
        mesh = task.fruit_surface.parts[group][0]
        skin = np.asarray(mesh.GetPointsAttr().Get())
        center = task._robot_manager.get_gripper_center_pose()
        in_hand = (skin-center.p) @ center.R
        if finger_hulls is None:
            fingers = finger_geometry_from_task(task)
            finger_hulls = [ConvexHull(f.vertices).equations for f in fingers]
        size = np.asarray(metadata["pad_size_m"])
        for side, pad in enumerate(data["banana_gel_pose_xyzw"][index]):
            local = (skin-pad[:3]) @ Rotation.from_quat(pad[3:]).as_matrix()
            active = (np.abs(local[:,:2]) <= size/2).all(axis=1)
            indent = float(local[active,2].max(initial=0.))
            report["max_skin_pad_indent_m"] = max(report.get("max_skin_pad_indent_m",0.),indent)
            joint = list(task._robot_manager.robot.joint_names).index(f"panda_finger_joint{side+1}")
            rigid = in_hand[~active].copy()
            rigid[:,1] -= (1 if side == 0 else -1)*data["joint_pos"][index,joint]
            hull = finger_hulls[side]
            if len(rigid):
                intrusion = float(-(rigid @ hull[:,:3].T + hull[:,3]).max(axis=1).min())
                report["max_skin_housing_intrusion_m"] = max(
                    report.get("max_skin_housing_intrusion_m",0.), intrusion)

    return finger_hulls
