"""Load a trained model, run evaluation episodes, and optionally record video.

Usage:
    python evaluate.py --model models/ppo-Hopper-v5-final.zip --env Hopper-v5 --episodes 5
    python evaluate.py --model models/ppo-Hopper-v5-final.zip --env Hopper-v5 --record
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

VIDEOS_DIR = Path(__file__).parent / "videos"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="path to a saved .zip model")
    parser.add_argument("--env", required=True, help="Gymnasium environment id")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--record", action="store_true", help="save an mp4 of the evaluation episodes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = PPO.load(args.model)

    if args.record:
        VIDEOS_DIR.mkdir(exist_ok=True)
        env = gym.make(args.env, render_mode="rgb_array")
        env = gym.wrappers.RecordVideo(
            env, video_folder=str(VIDEOS_DIR), name_prefix=Path(args.model).stem,
            episode_trigger=lambda ep: True,
        )
    else:
        env = gym.make(args.env)

    rewards = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        total_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
        rewards.append(total_reward)
        print(f"episode {ep}: reward={total_reward:.1f}")

    env.close()
    print(f"\nmean reward over {args.episodes} episodes: {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")
    if args.record:
        print(f"videos saved under {VIDEOS_DIR}/")


if __name__ == "__main__":
    main()
