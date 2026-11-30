"""Record genuine XenseWS FEM observations on the consolidated ScoopSoup replay."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.sensors.pose_capture import ReplayTarget, XenseForPoses
from skills.scoop_soup.pickup import SCENE

TARGETS = {"lid_handle": "/World/cooker/Source/part_04/mesh_lid_handle",
           "ladle": "/World/ladle/Source/part_00/model"}
LID_PHASES = ("open", "reset")


def xyzw(cache, prim):
    transform = np.asarray(cache.GetLocalToWorldTransform(prim))
    return np.r_[transform[3, :3], Rotation.from_matrix(transform[:3, :3].T).as_quat()]


def capture(folder, output, device, stride=1, limit=None, frame_range=None):
    folder, output = Path(folder), Path(output)
    stage=Usd.Stage.Open(str((folder/"scene.usda").resolve()))
    if not stage or stage.GetCompositionErrors():
        raise RuntimeError("Cannot open the ScoopSoup timeline")
    sections=json.loads((folder/"timeline.json").read_text())["sections"]
    gels={p.GetParent().GetName():p for p in stage.Traverse() if p.GetName()=="GelSurface"
          and p.GetPath().HasPrefix("/World/Franka")}
    prims={name:stage.GetPrimAtPath(path) for name,path in TARGETS.items()}
    targets={name:ReplayTarget.from_prim(prim) for name,prim in prims.items()}
    bridge=XenseForPoses(targets,"lid_handle",device)
    pads=[gels[name] for name in bridge.cfg.finger_body_names]
    sensor=bridge.manager
    metadata=dict(sensor.audit_metadata(), sampling_device=str(sensor.device))
    keys=("rgb","depth_mm","flow_mm","force","resultant_force_local_n")
    data={key:[] for key in keys}
    frames, names, depths, gel_poses, target_poses=[],[],[],[],[]
    try:
        for section in sections:
            actor="lid_handle" if section["phase"] in LID_PHASES else "ladle"
            start, end = section["start_frame"], section["end_frame"]
            if frame_range is not None:
                start, end = max(start, frame_range[0]), min(end, frame_range[1])
            for index in range(start, end+1, stride):
                cache=UsdGeom.XformCache(Usd.TimeCode(index))
                target_pose=xyzw(cache,prims[actor])
                poses=np.asarray([xyzw(cache,p) for p in pads])
                observed=bridge.sample(actor,target_pose,poses)
                for key in keys:
                    data[key].append(np.stack([pad[key] for pad in observed]))
                frames.append(index)
                names.append(actor)
                depths.append(sensor.last_sample_depth.copy())
                gel_poses.append(poses)
                target_poses.append(target_pose)
                if len(frames)%50==0:
                    print("Xense samples:",len(frames),flush=True)
                if limit is not None and len(frames)>=limit:
                    break
            if limit is not None and len(frames)>=limit:
                break
    finally:
        sensor.close()
    if not frames:
        raise ValueError("No replay frames matched the requested range.")
    arrays={k:np.stack(v) for k,v in data.items()}
    arrays.update(source_frame=np.asarray(frames),target_actor=np.asarray(names),
                  sample_depth_mm=np.stack(depths),gel_pose_xyzw=np.stack(gel_poses),
                  target_pose_xyzw=np.stack(target_poses))
    if not all(np.isfinite(arrays[k]).all() for k in ("depth_mm","flow_mm","force")):
        raise RuntimeError("Xense returned a non-finite sample")
    peak=arrays["depth_mm"].reshape(len(frames),2,-1).max(axis=-1)
    metrics={**metadata,"mode":"Xense SDK FEM on recorded gel and object poses",
             "input_scene":str(folder/"scene.usda"),"samples":len(frames),"stride":stride,
             "source_fps":stage.GetTimeCodesPerSecond(),"peak_depth_mm":peak.max(axis=0).tolist(),
             "bilateral_indentation_samples":int((peak>.02).all(axis=1).sum()),
             "per_target":{name:{"samples":int(np.count_nonzero(arrays["target_actor"]==name)),
                 "peak_depth_mm":peak[arrays["target_actor"]==name].max(axis=0).tolist()}
                 for name in set(names)}}
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**arrays)
    output.with_suffix(".json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(metrics,indent=2,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=SCENE.parent/"full_workflow")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cpu",help="Device for gel raycasts; the SDK owns its FEM backend.")
    parser.add_argument("--stride",type=int,default=3)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--frame-range", type=int, nargs=2, metavar=("START", "END"),
                        help="Capture the inclusive range of source frames.")
    args=parser.parse_args()
    if args.stride<1 or (args.limit is not None and args.limit<1):
        parser.error("stride and limit must be positive")
    if args.frame_range is not None and not 0 <= args.frame_range[0] <= args.frame_range[1]:
        parser.error("--frame-range must contain ordered, non-negative frame numbers")
    capture(args.folder, args.output or args.folder/"xense_tactile.npz", args.device, args.stride,
            args.limit, args.frame_range)
