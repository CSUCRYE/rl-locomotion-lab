"""Train a PPO policy on a Gymnasium environment and save the result.

Usage:
    python train.py --env CartPole-v1 --timesteps 100000
    python train.py --env Hopper-v5 --timesteps 1000000 --wandb

Start with CartPole-v1 (seconds to train, no MuJoCo physics involved) to
confirm the training loop actually works end to end, then move to a MuJoCo
continuous-control task like Hopper-v5 or HalfCheetah-v5 for the real result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

MODELS_DIR = Path(__file__).parent / "models"
RUNS_DIR = Path(__file__).parent / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="CartPole-v1", help="Gymnasium environment id")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--n-envs", type=int, default=4, help="parallel envs for faster rollout collection")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="log training curves to Weights & Biases")
    parser.add_argument("--eval-freq", type=int, default=5_000, help="timesteps between evaluation rollouts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)

    run_name = f"ppo-{args.env}"
    if args.wandb:
        import wandb

        wandb.init(project="rl-locomotion-lab", name=run_name, config=vars(args), sync_tensorboard=True)

    train_env = make_vec_env(args.env, n_envs=args.n_envs, seed=args.seed)
    eval_env = gym.make(args.env)

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        seed=args.seed,
        tensorboard_log=str(RUNS_DIR / run_name) if args.wandb else None,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(MODELS_DIR / f"{run_name}-best"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
    )

    model.learn(total_timesteps=args.timesteps, callback=eval_callback, progress_bar=True)

    final_path = MODELS_DIR / f"{run_name}-final.zip"
    model.save(final_path)
    print(f"\nSaved final model to {final_path}")
    print(f"Best model (by eval reward) saved under {MODELS_DIR / f'{run_name}-best'}/")

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
