# awm_env_cfg.py
# Isaac Lab config for AWM robot
# Clean SPDRBOT-style configuration

import os
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

# -----------------------------------------------------------------------------
#  Robot USD CONFIG
# -----------------------------------------------------------------------------

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
USD_PATH = os.path.join(WORKSPACE_ROOT, "custom_assets", "awm.usd")

AWM_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.05),
        joint_pos={
            "wheel_F_L": 0.0,
            "wheel_F_R": 0.0,
            "wheel_B_R": 0.0,
            "wheel_B_L": 0.0,
            "leg_F_L": 0.0,
            "leg_F_R": 0.0,
            "leg_B_L": 0.0,
            "leg_B_R": 0.0,
        },
    ),
    actuators={
        # Wheels: velocity control
        "wheel_drive": ImplicitActuatorCfg(
            joint_names_expr=["wheel_.*"],
            effort_limit=20000.0,
            velocity_limit=100.0,
            stiffness=0.0,
            damping=20000.0,
        ),

        # Legs: position control
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["leg_.*"],
            effort_limit=5000.0,
            velocity_limit=10.0,
            stiffness=5000.0,
            damping=50.0,
        ),
    },
)

# -----------------------------------------------------------------------------
#  EVENTS
# -----------------------------------------------------------------------------

@configclass
class EventCfg:
    """Randomization events (kept small for now)."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.9, 0.9),
            "dynamic_friction_range": (0.9, 0.9),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

# -----------------------------------------------------------------------------
#  MAIN ENV CONFIG
# -----------------------------------------------------------------------------

@configclass
class AwmEnvCfg(DirectRLEnvCfg):
    # ------------------
    # Env Basics
    # ------------------
    episode_length_s = 10.0
    decimation = 2                 # env step every 2 sim steps
    action_space = 2               # [wheel_throttle, leg_cmd]
    observation_space = 5
    state_space = 0
    action_scale = 1.0

    # ------------------
    # Simulation
    # ------------------
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        ),
    )

    # ------------------
    # Terrain (flat)
    # ------------------
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        ),
        debug_vis=False,
    )

    # ------------------
    # Scene
    # ------------------
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=50,
        env_spacing=3.0,
        replicate_physics=True,
    )

    # ------------------
    # Events
    # ------------------
    events: EventCfg = EventCfg()

    # ------------------
    # Robot (matches AWM_ROBOT_CFG)
    # ------------------
    robot_cfg: ArticulationCfg = AWM_ROBOT_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # ------------------
    # Joint name lists used by AwmEnv
    # ------------------
    # These MUST match the DOF names in your awm.usd
    throttle_dof_name = [
        "wheel_F_L",
        "wheel_F_R",
        "wheel_B_R",
        "wheel_B_L",
    ]

    leg_dof_name = [
        "leg_F_L",
        "leg_F_R",
        "leg_B_L",
        "leg_B_R",
    ]

    # ------------------
    # Task Parameters
    # ------------------
    goal_distance = 5.0
    goal_radius = 0.25

    # ------------------
    # Reward scales
    # ------------------
    lin_vel_reward_scale = 2.0
    progress_reward_scale = 4.0
    action_smoothness_penalty = -0.01
