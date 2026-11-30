# TabeChef: Tactile Benchmark for Robotic Deformable and Fluid Manipulation in Kitchen Tasks

Fangyuan Shi, Baijun Chen and Qiwei Wu

Hong Kong University of Science and Technology (GZ)

## Project Overview

These demonstrations come from TabeChef, a benchmark for long-horizon robotic manipulation with tactile sensing. This release brings together two long-horizon kitchen tasks and four short skills.

Each demonstration pairs a scene view with observations from the Franka’s left and right fingertips. The `demos/` folder contains one reference video per task.

### Install

On an internet-connected Ubuntu x86-64 machine with a working NVIDIA RTX driver, Vulkan, EGL and a CUDA 12.8-compatible GPU, run these commands from the project directory.

```sh
./install.sh
./collect --list
```

The installer uses uv to create the simulation environment in `.venv/` and the cuRobo planning environment in `planner/.venv/`. It downloads the matching Isaac Sim 6.1 renderer to `.rtx/` from NVIDIA and checks the package hashes. If uv is missing, the installer installs a project-local copy. All installation steps run as the current user. The display driver and Ubuntu libraries are provided by the host.

The source directory contains the six tasks, their scene and sensor assets, the compiled cuRobo 0.7.7 extension wheel and six reference videos. Python environments, renderer binaries, downloads and simulation caches are created locally during installation or use. When moving an installed project, omit `.venv/`, `planner/.venv/`, `.rtx/`, `.runtime/` and generated `runs/`. Run `./install.sh` at the new location.

## Long-Horizon Tasks

### Cutting a Banana and Placing It in a Bowl

In `banana_mpm_franka`, the Franka lifts a knife from its rack, cuts the banana three times and returns the knife. It then grasps the rim of a bowl inside a box, moves the bowl into serving position and picks up and releases each of the four pieces into it.

Newton’s MuJoCo solver advances the arm, knife, box and bowl. Its implicit material point method (MPM) advances the deformable fruit. The blade defines each cut interface, and the task checks that the material links across all three interfaces have broken. Coupling is one-way from measured rigid-body poses to the fruit. Each transfer must show load on both finger pads, bounded slip during lift and sustained support from the bowl after release. [Watch the three-view rollout](demos/banana_mpm_franka.mp4).

### Opening a Pot, Stirring Porridge, and Serving It

In `scoop_soup`, the Franka opens a hinged lid, stirs the porridge with a ladle and serves it into a bowl. The default collector serves to a target volume. The serving stage also supports a five-spoonful exercise through its own `--five-scoop-seed` option. The first four portions are full working scoops, and the fifth target is sampled between one-quarter and three-quarters of a scoop.

The default `--soup-mode stages` recomputes three stages. Contact opens the passive lid. During stirring, the moving ladle drives viscous particles in a one-way Warp position-based fluids (PBF) simulation. During serving, a mass-conserving geometric model tracks how much porridge the ladle picks up, delivers, retains and spills in transit. The collector joins the stages with kinematic ladle transitions, reconstructs the arm joints and samples both fingertips along that timeline.

Use `--soup-mode replay` to load the bundled timeline and generate fresh fingertip observations. The default saves its new stage results in `open_lid/`, `stir/` and `serve/`. Both modes label the final timeline assembly as replay in `attempt.json`. [Watch the three-view rollout](demos/scoop_soup.mp4).

## Short-Horizon Skills

### Gently Grasping a Paper Cup

In `gentle_grasp`, the Franka grasps a G3 paper cup (asset `G3_paper_cup`) at a sampled yaw angle, lifts it at least 5 cm and holds it for two seconds. Newton’s MuJoCo solver advances the arm, while vertex block descent (VBD) resolves deformation of the thin cup shell. A successful grasp maintains bilateral contact, limits cup compression to 20% and keeps the load on each pad at or below 0.6 N during closing, lifting and holding. [Watch the G3 paper cup grasp at −2.58° yaw](demos/gentle_grasp.mp4).

### Wiping a Bowl

In `clean_bowl`, the Franka uses a deformable sponge to remove three stains from a fixed bowl. Newton couples its MuJoCo rigid-body solver to a tetrahedral VBD sponge through contact proxies. A stain fades according to local pressure and contact duration. The remaining stain opacity guides the next wipe. Success requires clearing all three stains within the attempt and press limits, keeping sponge slip below 15 mm and preserving positive sponge element volumes. The right pad recorded zero peak indentation in the reference rollout. [Watch the three-view rollout](demos/clean_bowl.mp4).

### Pouring Tea

In `pour_tea`, the Franka grips a kettle by its handle and pours 105 ± 10 mL into a cup. Each collection runs Newton’s MuJoCo rigid-body solver and a new Warp PBF particle simulation. Contact on both pads enables bounded compliant forces at the handle. The kettle walls and spout guide the particles through one-way solid-to-fluid coupling. The controller uses the received volume and fluid still in flight to decide when to tilt back. The task checks that received particles crossed the spout and that at most 5 mL ended up near the table. The packaged collector uses calibrated starting poses at seed 0. [Watch the three-view rollout](demos/pour_tea.mp4).

### Opening a Box

In `open_box`, the Franka probes the lid edge, opens a small gap, then changes its contact point to swing the lid open. cuRobo plans the arm motion. Newton’s MuJoCo solver models the fixed box base and the rigid lid on a passive hinge, so the lid turns under contact with the fingers. The collector checks the measured hinge opening and the required grasp points, and records both tactile views. [Watch the three-view rollout](demos/open_box.mp4).

## Collect and render

After accepting the included NVIDIA terms, set the EULA flag for Kit. Pick the physical GPU with `CUDA_VISIBLE_DEVICES`. Within that selection, the first GPU is `cuda:0`.

```sh
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES=0

# One new pouring episode, including its three-view MP4
./collect pour_tea --video --output runs/pour-001

# Two selected tasks, physics and tactile data only
./collect open_box clean_bowl --output runs/skills-001

# One episode and one three-view video for each of the six tasks
./collect all --seed 0 --video --output runs/six-001
```

Each explicit output directory must be new. Omit `--output` to allocate one automatically. `gentle_grasp` collects both G3 paper cup poses by default. Use `./collect gentle_grasp --seed 0` for −2.58° yaw or `./collect gentle_grasp --seed 4` for +3.59° yaw. The calibrated soup and pouring scenes use seed 0. The first run compiles kernels and shaders. Runtime caches and temporary files default to `.runtime/`. Set `NEWTONBENCH_STATE` to another writable directory to place simulation and rendering caches there.

For an existing recording, keep its episode JSON, NPZ and any adjacent soup timeline together. When rendering a moved soup recording, the renderer binds its recorded fluid surface to the packaged robot scene. Use these commands to render it and verify the result.

```sh
episode=runs/pour-001/pour_tea/seed-0/episode.npz
./runtime/render "$episode" runs/renders/pour-review.mp4
.venv/bin/python runtime/scripts/verify_episode.py "$episode"
.venv/bin/python runtime/scripts/verify_video.py "$episode" runs/renders/pour-review.mp4
```

The renderer opens a separate Kit process, selects recorded steps and combines the scene view on the left with the corresponding left and right fingertip images on the right. `--stride 1` requests every recorded sample. The default stride is task-specific. The render JSON records the selected steps or source indices and the encoded frame rate. Physics duration follows the saved step numbers and simulation time step.

## Data and code

Each run writes `TASK/seed-N/episode.npz`, `episode.json`, `collector.log` and `attempt.json`. Successful collection runs the independent checks in `runtime/scripts/verify_episode.py` and writes `physics.json`. With `--video`, the same folder receives `episode.mp4`, `episode.render.json`, `episode.kit.log` and the independently decoded `episode.video.json`. A failed attempt keeps its available diagnostics and returns a nonzero exit status.

`collect` selects the task and starts `runtime/scripts/record.py`. All six tasks are registered in `runtime/envs/__init__.py`. The banana task in `runtime/envs/banana_mpm_franka.py` shares the robot manager, BaseTask lifecycle, Xense sensor, episode recorder and rigid-state renderer with the other robot tasks. Its own controller and MPM model supply fruit fracture and serving dynamics. The three planned skills live in `runtime/envs/skill_task/`. The liquid implementations live in `runtime/skills/pour_tea/`, `runtime/skills/scoop_soup/` and `runtime/envs/scoop_soup/`. `runtime/render` selects the matching recorded-state renderer.

## Licenses and sources

Isaac Sim and its RTX extensions are downloaded directly from NVIDIA during installation. Use them under the applicable NVIDIA terms. Third-party redistribution of the included Xense SDK requires express permission. See the [NVIDIA terms](licenses/NVIDIA-Omniverse.txt) and [Xense license](runtime/third_party/xensews_sensor/LICENSE.txt).

The project provides no single redistribution license covering all components. NVIDIA Isaac assets, SimReady assets, TacMind geometry and project-authored collision and material adaptations retain their respective source notices. The soup props carry CC BY 4.0 and the Marble012 table textures carry CC0. Consult the source manifests next to the assets, the [CuRobo software license](runtime/third_party/curobo/LICENSE) and [CuRobo asset license](runtime/third_party/curobo/LICENSE_ASSETS). The installed FFmpeg encoder and decoder report GPL version 3 or later and include libx264. See the [GPL text](licenses/FFmpeg-GPL-3.txt). Installed dependencies retain their component notices.

## Acknowledgments

We thank Xense Robotics for supporting the Xense SDK. We are grateful to Daolin Ma, Jin Liu, and Yiming Wang of Xense Robotics for their support of this project.
