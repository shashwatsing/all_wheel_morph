# awm/tasks/awm_env_cfg.py

from isaaclab.utils import configclass
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.assets import ArticulationCfg
import os
import isaaclab.sim as sim_utils 
from isaaclab.actuators import ImplicitActuatorCfg

# USD location
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
USD_PATH = os.path.join(WORKSPACE_ROOT, "custom_assets", "awm.usd")

# Robot config
AWM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=USD_PATH),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.05),
        joint_pos={
            "wheel_F_L": 0.0,
            "wheel_F_R": 0.0,
            "wheel_B_R": 0.0,
            "wheel_B_L": 0.0,
        }
    ),
    actuators={
        "wheel_drive": ImplicitActuatorCfg(
            joint_names_expr=["wheel_.*"],
            stiffness=0.0,
            damping=20000.0,
            effort_limit=20000.0,
            velocity_limit=100.0,
        )
    }
)

@configclass
class AwmEnvCfg(DirectRLEnvCfg):
    decimation = 1
    action_space = 1   # throttle only
    observation_space = 4  # wheel joint positions
    state_space = 0

    episode_length_s = 20.0

    sim: SimulationCfg = SimulationCfg(dt=1/60.0)

    robot_cfg: ArticulationCfg = AWM_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    throttle_dof_name = [
        "wheel_F_L",
        "wheel_F_R",
        "wheel_B_R",
        "wheel_B_L"
    ]

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=5.0,
        replicate_physics=True,
    )
