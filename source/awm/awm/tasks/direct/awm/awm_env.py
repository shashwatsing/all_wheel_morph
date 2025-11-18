# awm/tasks/direct/awm/awm_env.py

from __future__ import annotations

from collections.abc import Sequence
import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
import isaaclab.sim as sim_utils

from .awm_env_cfg import AwmEnvCfg


class AwmEnv(DirectRLEnv):
    """AWM Direct RL env (flat, single goal, shared legs).

    Action: a = [throttle, leg_cmd]
        a[0] -> forward wheel velocity for all 4 wheels
        a[1] -> single leg position command applied to all leg joints

    Goal: single point in +x direction at distance cfg.goal_distance.
    Reward: progress toward goal + small bonus when reaching goal.
    """

    cfg: AwmEnvCfg

    # Tuning constants
    _max_wheel_speed = 20.0          # rad/s
    _leg_offset = 0.05               # [rad or m] offset around default
    _alive_bonus = 0.01              # per step
    _progress_scale = 1.0
    _goal_bonus = 10.0

    def __init__(self, cfg: AwmEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Find joint indices
        self._wheel_ids, _ = self.robot.find_joints(self.cfg.throttle_dof_name)
        self._leg_ids, _ = self.robot.find_joints(self.cfg.leg_dof_name)

        assert len(self._wheel_ids) == 4, f"Expected 4 wheel DOFs, got {len(self._wheel_ids)}"
        print(self._leg_ids)
        assert len(self._leg_ids) >= 1, "Expected at least 1 leg DOF"

        # Cache joint/state tensors
        self.jpos = self.robot.data.joint_pos
        self.jvel = self.robot.data.joint_vel

        # Buffers
        self._wheel_cmd = torch.zeros((self.num_envs, 4), device=self.device)
        self._leg_cmd = torch.zeros((self.num_envs, 1), device=self.device)

        # Goal position per env (x,y)
        self._goal_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self._goal_dist = torch.zeros((self.num_envs,), device=self.device)
        self._prev_goal_dist = torch.zeros((self.num_envs,), device=self.device)

        # For progress reward
        self._prev_root_xy = torch.zeros((self.num_envs, 2), device=self.device)

    # ---------------- Scene ----------------
    def _setup_scene(self):
        # Flat ground
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                size=(100.0, 100.0),
                color=(0.2, 0.2, 0.2),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    restitution=0.0,
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                ),
            ),
        )

        # Robot
        self.robot = Articulation(self.cfg.robot_cfg)

        # Clone envs
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # Register
        self.scene.articulations["robot"] = self.robot

        # Light
        light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ---------------- Actions ----------------
    def _pre_physics_step(self, actions: torch.Tensor):
        # actions: [N,2] in [-1,1]
        a = torch.clamp(actions, -1.0, 1.0)

        throttle = a[:, 0:1]        # [N,1]
        leg_raw = a[:, 1:1+1]       # [N,1]

        # Wheels: same velocity on all 4 joints
        wheel_cmd = throttle.repeat(1, 4) * self._max_wheel_speed
        self._wheel_cmd = wheel_cmd

        # Legs: single position command around default
        # We'll compute actual joint targets in _apply_action
        self._leg_cmd = leg_raw

    def _apply_action(self):
        # Wheels: velocity target
        self.robot.set_joint_velocity_target(self._wheel_cmd, joint_ids=self._wheel_ids)

        # Legs: position target = default +/- offset * leg_cmd
        # Grab default joint positions for leg DOFs
        default_leg_pos = self.robot.data.default_joint_pos[:, self._leg_ids]   # [N, n_legs]
        # Broadcast leg_cmd to all leg joints
        leg_offset = self._leg_cmd * self._leg_offset
        leg_targets = default_leg_pos + leg_offset
        self.robot.set_joint_position_target(leg_targets, joint_ids=self._leg_ids)

    # ---------------- Observations ----------------
    def _get_observations(self):
        root_xy = self.robot.data.root_pos_w[:, :2]

        # Dist to goal
        self._prev_goal_dist = self._goal_dist.clone()
        diff = self._goal_xy - root_xy
        self._goal_dist = torch.norm(diff, dim=-1)

        # Forward body-frame velocity
        vxb = self.robot.data.root_lin_vel_b[:, 0]

        # Average wheel speed (absolute)
        wheel_vel = self.jvel[:, self._wheel_ids]
        mean_wheel_speed = torch.mean(wheel_vel, dim=1)

        # Mean leg position (current)
        leg_pos = self.jpos[:, self._leg_ids]
        mean_leg_pos = torch.mean(leg_pos, dim=1)

        # Simple 5-D obs:
        # [distance_to_goal, vxb, mean_wheel_speed, mean_leg_pos, leg_cmd]
        obs = torch.stack(
            [
                self._goal_dist,
                vxb,
                mean_wheel_speed,
                mean_leg_pos,
                self._leg_cmd.squeeze(-1),
            ],
            dim=1,
        )

        if torch.any(obs.isnan()):
            raise ValueError("NaN in observations")

        return {"policy": obs}

    # ---------------- Rewards ----------------
    def _get_rewards(self) -> torch.Tensor:
        # Progress = previous dist - current dist (positive when moving toward goal)
        progress = self._prev_goal_dist - self._goal_dist

        # Alive bonus each step
        reward = self._alive_bonus + self._progress_scale * progress

        # Goal bonus when inside radius
        reached = self._goal_dist < self.cfg.goal_radius
        reward = reward + reached.float() * self._goal_bonus

        if torch.any(reward.isnan()):
            raise ValueError("NaN in rewards")

        return reward

    # ---------------- Dones ----------------
    def _get_dones(self):
        reached = self._goal_dist < self.cfg.goal_radius
        time_out = self.episode_length_buf >= self.max_episode_length
        # terminated = success; truncated = time-out without success
        terminated = reached
        truncated = time_out & (~reached)
        return terminated, truncated

    # ---------------- Reset ----------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        n = len(env_ids)
        env_orig = self.scene.env_origins[env_ids]

        # Root state: put robot slightly above ground, facing +x
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += env_orig  # move to env origin
        # Start a bit left of the goal
        root_state[:, 0] -= 0.5
        root_state[:, 1] = env_orig[:, 1]

        # Heading along +x (quat = [w,x,y,z] = [1,0,0,0])
        root_state[:, 3] = 1.0
        root_state[:, 4] = 0.0
        root_state[:, 5] = 0.0
        root_state[:, 6] = 0.0

        # Joints to defaults
        jpos = self.robot.data.default_joint_pos[env_ids]
        jvel = self.robot.data.default_joint_vel[env_ids]

        # Write to sim
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(jpos, jvel, None, env_ids)

        # Set single goal in +x at distance cfg.goal_distance
        goal_xy = torch.zeros((n, 2), device=self.device)
        goal_xy[:, 0] = env_orig[:, 0] + self.cfg.goal_distance
        goal_xy[:, 1] = env_orig[:, 1]
        self._goal_xy[env_ids] = goal_xy

        # Init distances
        root_xy = self.robot.data.root_pos_w[:, :2]
        diff = self._goal_xy - root_xy
        self._goal_dist = torch.norm(diff, dim=-1)
        self._prev_goal_dist = self._goal_dist.clone()

        # Reset commands
        self._wheel_cmd[env_ids] = 0.0
        self._leg_cmd[env_ids] = 0.0
