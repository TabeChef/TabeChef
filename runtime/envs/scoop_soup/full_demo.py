"""Assemble and optionally record the ScoopSoup demonstration."""

import argparse
import json
import os
from pathlib import Path
import sys

import newton
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation, Slerp
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.franka_home import ARM_HOME_RAD
from envs.liquid_service_scene import BOWL_POSITION, Pose, scene_assets, source_mesh
from scripts.build_liquid_service_scenes import _surface_mesh, _usd_matrix
from skills.scoop_soup.pickup import SCENE, pose_of, write_replay
from skills.scoop_soup.serve import Frames
from skills.scoop_soup.stir import StirWorkspace

FPS = 15
FRONT_EYE = (1.71, 0., 1.19)
FRONT_TARGET = (.44, 0., .31)
FRONT_FOV = 50.
LADLE = "/World/ladle"
LID = "/World/cooker/Source/part_04"
FLUID = "/World/LiquidSurface"
BOWL = "/World/bowl"
PHASES = {
    "open": "打开锅盖",
    "reset": "机械臂回正",
    "pickup": "拿起汤勺",
    "stir": "搅拌米汤",
    "serve": "舀汤入碗",
    "place": "放下汤勺",
}


def samples(stage):
    frames = stage.GetEndTimeCode() - stage.GetStartTimeCode()
    count = round(frames / stage.GetTimeCodesPerSecond() * FPS)
    return np.linspace(stage.GetStartTimeCode(), stage.GetEndTimeCode(), count + 1)


def pose_at(stage, path, time):
    matrix = np.asarray(UsdGeom.XformCache(Usd.TimeCode(time)).GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
    return Pose(matrix[3,:3], Rotation.from_matrix(matrix[:3,:3].T))


def interpolate(start, end, seconds):
    count = round(seconds*FPS)
    rotation = Slerp([0.,1.], Rotation.concatenate([start.rotation,end.rotation]))
    for t in np.linspace(0.,1.,count+1)[1:]:
        u=t*t*(3.-2.*t)
        yield Pose(start.position+u*(end.position-start.position),rotation(u))


def joint_pose(planner, rows):
    planner.env.state.body_q.assign(rows)
    q = planner.env.model.state()
    newton.eval_ik(planner.env.model, planner.env.state, q.joint_q, q.joint_qd)
    values = q.joint_q.numpy()[planner.env.q_slots].astype(float)
    arm = (values[:7] + np.pi) % (2*np.pi) - np.pi
    values[:7] = np.where(arm < planner.lower-.01, arm+2*np.pi, arm)
    return values


def sampled_bodies(env, stage, time):
    cache = UsdGeom.XformCache(Usd.TimeCode(time))
    body = env.state.body_q.numpy().copy()
    for i, label in enumerate(env.model.body_label):
        path = "/World/Franka/Source" + label.removeprefix("/panda") if label.startswith("/panda/") else LADLE
        matrix = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
        body[i] = [*matrix[3,:3], *Rotation.from_matrix(matrix[:3,:3].T).as_quat()]
    return body


def check_arm(planner):
    env = planner.env
    env.pipeline.collide(env.state, env.contacts)
    n = int(env.contacts.rigid_contact_count.numpy()[0])
    a = env.contacts.rigid_contact_shape0.numpy()[:n]
    b = env.contacts.rigid_contact_shape1.numpy()[:n]
    return [(env.model.shape_label[x], env.model.shape_label[y]) for x,y in zip(a,b)
            if planner.shapes[x] != planner.shapes[y]]


def bridge_joints(planner, start, end, finger_positions=.024):
    lower, upper = planner.lower, planner.upper
    start, end = np.clip(start, lower, upper), np.clip(end, lower, upper)
    planner.coords[planner.env.q_slots[-2:]] = finger_positions

    def edge(a, b):
        for t in np.linspace(0.,1.,max(3, int(np.ceil(np.max(abs(a-b))/.055)))+1):
            planner.forward(a+t*(b-a))
            if check_arm(planner):
                return False
        return True

    if edge(start,end):
        return [start,end]
    home = np.array(ARM_HOME_RAD)
    for route in ([start,home,end],):
        if all(edge(a,b) for a,b in zip(route,route[1:])):
            return route
    rng = np.random.default_rng(14)
    trees = [([start],[-1]),([end],[-1])]

    def branch(tree, i):
        route = []
        while i >= 0:
            route.append(tree[0][i])
            i = tree[1][i]
        return route[::-1]

    def shortcut(route):
        simplified = [route[0]]
        i = 0
        while i < len(route) - 1:
            j = next(j for j in range(len(route) - 1, i, -1) if edge(route[i], route[j]))
            simplified.append(route[j])
            i = j
        return simplified

    for k in range(400):
        first = k % 2
        a,b = trees[first],trees[1-first]
        target = np.clip((start+end)/2+rng.normal(0.,.85,7),lower+.008,upper-.008)
        pos = np.array(a[0])
        j = int(np.argmin(np.linalg.norm(pos-target,axis=1)))
        delta = target-pos[j]
        reach = pos[j] + delta * min(1., .42/max(1.e-8,np.linalg.norm(delta)))
        if not edge(pos[j],reach):
            continue
        a[0].append(reach)
        a[1].append(j)
        i = int(np.argmin(np.linalg.norm(np.asarray(b[0])-reach,axis=1)))
        if edge(reach,b[0][i]):
            left = branch(a,len(a[0])-1)
            right = branch(b,i)
            return shortcut(left+right[::-1] if first==0 else right+left[::-1])
    raise RuntimeError("No collision-free route between the requested arm poses.")


def fluid_attrs(stage):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(FLUID))
    return (mesh.GetPointsAttr(),mesh.GetFaceVertexIndicesAttr(),mesh.GetFaceVertexCountsAttr(),mesh.GetNormalsAttr())


def bake_stage(output, env, frames, lids, fluids):
    layer = output/"timeline_surfaces.usdc"
    surface_stage = Usd.Stage.CreateNew(str(layer.resolve()))
    surface_stage.SetTimeCodesPerSecond(FPS)
    surface_stage.SetFramesPerSecond(FPS)
    surface_stage.OverridePrim("/World")
    lid = UsdGeom.Xformable(UsdGeom.Xform.Define(surface_stage,LID)).AddTransformOp()
    soup = _surface_mesh(surface_stage, "scoop_soup", (.88,.76,.54))
    for i, (lid_matrix, (attrs,time)) in enumerate(zip(lids,fluids)):
        lid.Set(lid_matrix,i)
        for dst,src in zip(soup,attrs):
            v = src.Get(Usd.TimeCode(time))
            dst.Set(v,i)
            if i == 0:
                dst.Set(v)
        if i == 0:
            lid.Set(lid_matrix)
    surface_stage.GetRootLayer().Save()
    scene = output/"scene.usda"
    write_replay(scene, env, frames, fps=FPS, extra_layers=(layer,), bowl_position=env.bowl_position)
    stage = Usd.Stage.Open(str(scene.resolve()))
    set_front_camera(stage)
    stage.GetRootLayer().Save()
    return scene


def set_front_camera(stage):
    cam = UsdGeom.Camera.Define(stage,"/World/FrontCamera")
    view = Gf.Matrix4d(1.).SetLookAt(Gf.Vec3d(*FRONT_EYE),Gf.Vec3d(*FRONT_TARGET),Gf.Vec3d(0.,0.,1.))
    cam.MakeMatrixXform().Set(view.GetInverse())
    aperture = cam.GetHorizontalApertureAttr().Get()
    cam.CreateVerticalApertureAttr(aperture * .75).Set(aperture * .75)
    cam.CreateFocalLengthAttr().Set(aperture / (2 * np.tan(np.deg2rad(FRONT_FOV / 2))))


def build(output, opening_folder="pull_lid", serving_folder="serve", ladle_rest=None, stirring_folder="stir_gpu"):
    source = {}
    for phase,folder in (("open",opening_folder),("stir",stirring_folder),("serve",serving_folder)):
        path = SCENE.parent/folder/"scene.usda"
        source[phase] = Usd.Stage.Open(str(path))
        if not source[phase] or source[phase].GetCompositionErrors():
            raise RuntimeError(f"Missing or incomplete source replay: {path}")
    bowl_center = np.asarray(UsdGeom.Xformable(source["serve"].GetPrimAtPath(BOWL)).GetLocalTransformation())[3, :3]
    bowl_offset = bowl_center[:2] - np.asarray(BOWL_POSITION[:2])
    env = StirWorkspace(bowl_offset_xy=bowl_offset)
    planner = Frames(env)
    spoon_asset = scene_assets("scoop_soup")["ladle"]
    rest = spoon_asset.pose()
    if ladle_rest is not None:
        x, y, yaw = ladle_rest
        rest = Pose.at((x, y, rest.position[2]), yaw)
    spoon_vertices = source_mesh(spoon_asset.open(),"part_00/model").convex_hull.vertices
    initial_soup = (fluid_attrs(source["stir"]),0.)
    final_soup = (fluid_attrs(source["serve"]),source["serve"].GetEndTimeCode())
    held_lid = UsdGeom.Xformable(source["open"].GetPrimAtPath(LID)).GetLocalTransformation(
        Usd.TimeCode(source["open"].GetEndTimeCode()))
    frame_rows, lids, fluids, sections = [], [], [], []
    collisions = {}

    def add(rows, soup=initial_soup, lid=held_lid, pairs=(), phase=None):
        if pairs:
            collisions.setdefault(phase,[]).append((len(frame_rows),pairs[0]))
        frame_rows.append(rows)
        lids.append(lid)
        fluids.append(soup)

    def section(name, start):
        sections.append({"phase":name,"label":PHASES[name],"start_frame":start,"end_frame":len(frame_rows)-1})
        print(f"{name}: {len(frame_rows)-start} frames",flush=True)

    for time in samples(source["open"]):
        matrix = UsdGeom.Xformable(source["open"].GetPrimAtPath(LID)).GetLocalTransformation(Usd.TimeCode(time))
        rows = sampled_bodies(env, source["open"], time)
        if ladle_rest is not None:
            rows[env.ladle] = np.r_[rest.position, rest.rotation.as_quat()]
        if np.any(bowl_offset):
            env.state.body_q.assign(rows)
            if any("bowl" in pair for pair in check_arm(planner)):
                raise RuntimeError(f"Arm contacts the shifted bowl in the opening replay at source frame {time:g}.")
        add(rows,lid=matrix)
    section("open",0)
    open_end = joint_pose(planner,frame_rows[-1])
    reset_env = StirWorkspace(bowl_offset_xy=bowl_offset, resting_ladle=rest)
    reset_planner = Frames(reset_env)
    home = np.asarray(ARM_HOME_RAD)
    home_route = bridge_joints(reset_planner, open_end[:7], home, finger_positions=open_end[-2:])
    start = len(frame_rows)
    for a, b in zip(home_route, home_route[1:]):
        count = max(12, round(np.max(abs(b - a)) * 20))
        for t in np.linspace(0., 1., count + 1)[1:]:
            u = t*t*(3. - 2.*t)
            reset_planner.forward(a + u*(b - a))
            if check_arm(reset_planner):
                raise RuntimeError("Arm contacts the workspace while returning to its ready pose.")
            rows = reset_env.state.body_q.numpy().copy()
            rows[env.ladle] = np.r_[rest.position, rest.rotation.as_quat()]
            add(rows)
    reset_hold_frames = round(.6 * FPS)
    for _ in range(reset_hold_frames):
        add(frame_rows[-1])
    section("reset", start)
    serve_begin = sampled_bodies(env,source["serve"],0.)
    # Plan the stir backward from the serving arm branch so the join shares
    # the same wrist solution and the same grip on the end of the handle.
    planner.joints = joint_pose(planner,serve_begin)[:7]
    stir_times = samples(source["stir"])
    stirred = [planner.add(pose_at(source["stir"],LADLE,time)) for time in stir_times[::-1]][::-1]
    stir_start = stirred[0][1]
    planner.center_posture = ladle_rest is not None
    raised = rest.translated(rest.position+[0.,0.,.27])
    overhead = stir_start.translated(stir_start.position+[0.,0.,.065])
    transfer = [
        *interpolate(stir_start,overhead,.65),
        *interpolate(overhead,raised,2.1),
        *interpolate(raised,rest,1.5),
    ]
    backwards = [planner.add(pose) for pose in transfer]
    grasp = backwards[-1]
    grasp_joints = planner.joints.copy()
    hover = rest.translated(rest.position+[0.,0.,.145])
    planner.coords[env.q_slots[-2:]] = .024
    grasp_approach = [planner.add(pose) for pose in interpolate(rest,hover,1.1)][::-1]
    hover_joints = planner.joints.copy()
    route = bridge_joints(reset_planner, home, hover_joints)
    start = len(frame_rows)

    def resting(rows):
        rows = rows.copy()
        rows[env.ladle] = np.r_[rest.position,rest.rotation.as_quat()]
        return rows

    for a,b in zip(route,route[1:]):
        count = max(12,round(np.max(abs(b-a))*16))
        for t in np.linspace(0.,1.,count+1)[1:]:
            u = t*t*(3.-2.*t)
            planner.coords[env.q_slots[-2:]]=open_end[-2:]+u*(.024-open_end[-2:]) if a is route[0] else .024
            planner.forward(a+u*(b-a))
            add(resting(env.state.body_q.numpy()),pairs=check_arm(planner),phase="pickup")
    for rows,_,pairs in grasp_approach:
        add(resting(rows),pairs=pairs,phase="pickup")
    for t in np.linspace(0.,1.,9)[1:]:
        planner.coords[env.q_slots[-2:]] = .024+t*(.013-.024)
        planner.forward(grasp_joints)
        add(resting(env.state.body_q.numpy()),pairs=check_arm(planner),phase="pickup")
    for rows,pose,pairs in backwards[::-1]:
        if pose.apply(spoon_vertices)[:,2].min() < -.001:
            raise RuntimeError("Held ladle crossed the worktop during pickup")
        add(rows,pairs=pairs,phase="pickup")
    section("pickup",start)

    start = len(frame_rows)
    stir_fluid = fluid_attrs(source["stir"])
    for (rows,_,pairs),time in zip(stirred,stir_times):
        add(rows,soup=(stir_fluid,time),pairs=pairs,phase="stir")
    section("stir",start)

    start = len(frame_rows)
    serve_fluid = fluid_attrs(source["serve"])
    for time in samples(source["serve"]):
        add(sampled_bodies(env,source["serve"],time),soup=(serve_fluid,time))
    section("serve",start)

    start = len(frame_rows)
    planner.coords[env.q_slots[-2:]] = .013
    last_joints = joint_pose(planner,frame_rows[-1])[:7]
    planner.joints = np.clip(last_joints,planner.lower+.005001,planner.upper-.005001)
    bowl_pose = pose_of(frame_rows[-1][env.ladle])
    high_bowl = bowl_pose.translated(bowl_pose.position+[0.,0.,.055])
    for a,b,t in ((bowl_pose,high_bowl,.65),(high_bowl,raised,2.05),(raised,rest,1.5)):
        for pose in interpolate(a,b,t):
            rows,actual,pairs = planner.add(pose)
            if actual.apply(spoon_vertices)[:,2].min() < -.001:
                raise RuntimeError("Held ladle crossed the worktop during placement")
            add(rows,final_soup,pairs=pairs,phase="place")
    down_joints = planner.joints.copy()
    for t in np.linspace(0.,1.,10)[1:]:
        planner.coords[env.q_slots[-2:]] = .013+t*(.024-.013)
        planner.forward(down_joints)
        add(resting(env.state.body_q.numpy()),final_soup,pairs=check_arm(planner),phase="place")
    for pose in interpolate(rest,hover,1.1):
        rows,_,pairs = planner.add(pose)
        add(resting(rows),final_soup,pairs=pairs,phase="place")
    for _ in range(12):
        add(frame_rows[-1],final_soup)
    section("place",start)

    joins = []
    for section_row in sections[1:]:
        i=section_row["start_frame"]
        a,b=frame_rows[i-1],frame_rows[i]
        joins.append({
            "phase":section_row["phase"],
            "ladle_jump_mm":float(np.linalg.norm(a[env.ladle,:3]-b[env.ladle,:3])*1000),
            "hand_jump_mm":float(np.linalg.norm(a[env.hand,:3]-b[env.hand,:3])*1000),
        })
    print("Phase joins:",joins,flush=True)
    if collisions:
        print("Collision candidates:",{k:(len(v),v[0]) for k,v in collisions.items()},flush=True)
    if any(max(item["ladle_jump_mm"],item["hand_jump_mm"])>30. for item in joins):
        raise RuntimeError("A phase join has a discontinuous actor pose.")
    output.mkdir(parents=True,exist_ok=True)
    scene = bake_stage(output,env,frame_rows,lids,fluids)
    report = {"fps":FPS,"frame_count":len(frame_rows),"sections":sections,"joins":joins,
              "collision_candidate_frames":{k:len(v) for k,v in collisions.items()},
              "first_contact_candidates":{k:v[0] for k,v in collisions.items()},
              "grasp":"Kinematic acquisition, rigid held ladle, kinematic release",
              "source_paths_relative_to": "timeline directory",
              "opening_source":os.path.relpath(SCENE.parent/opening_folder, output),
              "stirring_source":os.path.relpath(SCENE.parent/stirring_folder, output),
              "serving_source":os.path.relpath(SCENE.parent/serving_folder, output),
              "bowl_center_m":env.bowl_position.tolist(), "bowl_offset_xy_mm":(bowl_offset*1000.).tolist(),
              "ladle_rest_position_m":rest.position.tolist(),
              "ladle_rest_yaw_deg":float(rest.rotation.as_euler("xyz", degrees=True)[2]),
              "reset_hold_s":reset_hold_frames / FPS,
              "reset_route_segments":len(home_route) - 1,
              "liquid":"GPU PBF stir replay followed by geometric-volume serving replay",
              "front_camera_position_m":list(FRONT_EYE),"front_camera_target_m":list(FRONT_TARGET),
              "front_fov_deg":FRONT_FOV}
    (output/"timeline.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    return scene, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=SCENE.parent/"full_workflow")
    parser.add_argument("--opening-folder",
                        help="Opening replay folder relative to the demo output, or an absolute path.")
    parser.add_argument("--stirring-folder", default="stir_gpu")
    parser.add_argument("--serving-folder", default="serve",
                        help="Serving replay folder relative to the demo output, or an absolute path.")
    parser.add_argument("--ladle-rest", type=float, nargs=3, metavar=("X_M", "Y_M", "YAW_DEG"),
                        help="Set the tabletop ladle pose for pickup and placement.")
    args = parser.parse_args()
    open_source = args.opening_folder or "pull_lid"
    build(args.output, opening_folder=open_source, serving_folder=args.serving_folder,
          ladle_rest=args.ladle_rest, stirring_folder=args.stirring_folder)

if __name__ == "__main__":
    main()
