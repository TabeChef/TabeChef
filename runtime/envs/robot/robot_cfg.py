"""Robot configuration without TacEx gripper/tactile extensions."""

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG
from ..franka_home import ARM_HOME_RAD, FINGER_HOME_M
from ..utils.paths import ASSETS_ROOT


@configclass
class RobotCfg:
    robot: ArticulationCfg | None = None
    # Offset from panda_hand to the grasp target frame used by the migrated
    # Franka/XenseWS assembly. The sensor frame is read from USD GelSurface;
    # XenseTactileCfg.gel_offsets can explicitly override it.
    gripper_offset: float = 0.1128
    gripper_max_qpos: float = 0.039
    curobo_yaml: str | None = None
    curobo_enabled: bool = True
    # ``local`` loads CuRobo in the Isaac Lab process.  ``websocket`` keeps
    # CuRobo in a separate planning process.
    # Project-local CuRobo uses the current newtonbench Python by default;
    # config/curobo_service.json controls the planning subprocess.
    curobo_backend: str = "websocket"
    # None lets RobotManager reserve an available localhost port at startup.
    curobo_server_url: str | None = None
    curobo_timeout: float = 120.0
    curobo_autostart: bool = True
    curobo_startup_timeout: float = 180.0
    # Pose of the CuRobo base in the Isaac articulation-root frame (wxyz in
    # this project's Pose API).  The native Franka asset uses the same frame.
    curobo_base_offset: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    curobo_time_dilation_factor: float = 0.35
    curobo_transition_time_s: float = 0.35
    smooth_gripper_motion: bool = True
    # Legacy experimental correction for alternative embodiments. The default
    # native Franka matches the CuRobo URDF and does not need this correction.
    actual_ik_calibration: bool = False


def create_franka_robot() -> RobotCfg:
    # Native Franka with only the Xense demo's sensor geometry on its fingers.
    xense_usd = str(ASSETS_ROOT / "embodiments" / "franka" / "franka_xensews_sdk.usda")
    robot = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FRANKA_PANDA_HIGH_PD_CFG.spawn.replace(
            usd_path=xense_usd, variants={"Physics": "physx", "Colliders": "primitives"}
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                **{f"panda_joint{i}": value for i, value in enumerate(ARM_HOME_RAD, 1)},
                "panda_finger_joint.*": FINGER_HOME_M,
            }
        ),
    )
    # A single position-driven leader and the native Newton mimic follower.
    # Gains are in N/m and N s/m. A 1 mm error supplies 7.5 N, bounded at 20 N.
    robot.actuators["panda_hand"].stiffness = 7500.0
    robot.actuators["panda_hand"].damping = 173.0
    robot.actuators["panda_hand"].joint_effort_limit = 20.0
    robot.actuators["panda_finger2_passive"].stiffness = 0.0
    robot.actuators["panda_finger2_passive"].damping = 0.0
    robot.actuators["panda_arm"].stiffness = 400.0
    robot.actuators["panda_arm"].damping = 80.0
    robot.actuators["panda_arm"].joint_effort_limit = {
        "panda_joint[1-4]": 87.0,
        "panda_joint[5-7]": 12.0,
    }
    return RobotCfg(robot=robot)
