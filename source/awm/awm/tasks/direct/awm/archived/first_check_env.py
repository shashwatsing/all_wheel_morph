# awm/tasks/awm_env.py

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
import isaaclab.sim as sim_utils

from .awm_env_cfg import AwmEnvCfg

class AwmEnv(DirectRLEnv):

    cfg: AwmEnvCfg

    def __init__(self, cfg: AwmEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._wheel_ids, _ = self.robot.find_joints(self.cfg.throttle_dof_name)

    def _setup_scene(self):
        # ground
        spawn_ground_plane("/World/ground", GroundPlaneCfg())

        # robot
        self.robot = Articulation(self.cfg.robot_cfg)
        self.scene.clone_environments(False)

        self.scene.articulations["robot"] = self.robot

        # light
        light_cfg = sim_utils.DomeLightCfg(intensity=3000.0)
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions):
        throttle = actions[:, 0:1] # shape [N,1]
        wheel_cmd = throttle.repeat(1, 4) * 20.0  # scale to rad/s
        self._wheel_cmd = wheel_cmd

    def _apply_action(self):
        self.robot.set_joint_velocity_target(self._wheel_cmd, joint_ids=self._wheel_ids)

    def _get_observations(self):
        # return wheel joint positions
        jpos = self.robot.data.joint_pos[:, self._wheel_ids]
        return {"policy": jpos}

    def _get_rewards(self):
        # no reward
        return torch.zeros((self.num_envs,), device=self.device)

    def _get_dones(self):
        # never done
        return torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device), \
               torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        # no special reset
        pass
