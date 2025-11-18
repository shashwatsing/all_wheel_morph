HYDRA_FULL_ERROR=1 python scripts/skrl/train.py --task=Template-Awm-Direct-v0 --num_env=10

python scripts/skrl/play.py --task Template-Awm-Direct-v0 --num_envs 1 --checkpoint /home/shashwat/awm_1/awm/logs/skrl/cartpole_direct/2025-11-13_17-11-13_ppo_torch/checkpoints/agent_4800.pt