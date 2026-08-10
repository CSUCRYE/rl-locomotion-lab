"""Sanity checks, not a training benchmark: confirm the environments and the
PPO save/load round-trip actually work on this machine before sinking hours
into a real training run. Each test trains for a handful of steps at most.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


def test_cartpole_env_is_gymnasium_api_compliant():
    env = gym.make("CartPole-v1")
    check_env(env.unwrapped, warn=True)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_mujoco_hopper_env_resets_and_steps():
    # doubles as a check that MuJoCo's native bindings actually run here,
    # not just that the Python package imported
    env = gym.make("Hopper-v5")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(obs)
    assert isinstance(reward, (int, float, np.floating))
    env.close()


def test_ppo_predicts_a_valid_action_before_any_training():
    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, seed=0)
    obs, _ = env.reset(seed=0)
    action, _ = model.predict(obs, deterministic=True)
    assert env.action_space.contains(int(action))


def test_ppo_save_load_round_trip_keeps_behavior(tmp_path):
    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, seed=0)
    model.learn(total_timesteps=64)  # just exercising the interface, not a real training run

    save_path = tmp_path / "smoke_test_model.zip"
    model.save(save_path)
    reloaded = PPO.load(save_path)

    obs, _ = env.reset(seed=0)
    original_action, _ = model.predict(obs, deterministic=True)
    reloaded_action, _ = reloaded.predict(obs, deterministic=True)
    assert int(original_action) == int(reloaded_action)
