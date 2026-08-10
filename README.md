# RL Locomotion Lab

**[English](README.md)** | [中文](README.zh-CN.md)

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-4%20passing-2ea44f)
![License](https://img.shields.io/badge/license-All%20Rights%20Reserved-lightgrey)

Foundations project: train a PPO policy to control a simulated robot (MuJoCo
continuous-control benchmarks) with [Gymnasium](https://gymnasium.farama.org/)
and [stable-baselines3](https://stable-baselines3.readthedocs.io/), starting
from a random policy and ending with one that can actually hop forward.

My other repos ([weekend-getaway](https://github.com/CSUCRYE/weekend-getaway),
[AutoBridge-CAD](https://github.com/CSUCRYE/AutoBridge-CAD)) all orchestrate
a pre-trained LLM through an API. No gradient ever gets computed on my own
machine in those. This one does: the policy network starts randomly
initialized and gets optimized locally, purely from a reward signal coming
out of the simulator.

It's not trying to be novel. Gymnasium + MuJoCo + PPO is a combination
thousands of people have run before. The point was to get real hands-on
time with the training loop, watch a reward curve for once, and see what it
actually looks like when training is working versus when it isn't, before
building something more original on top of it (see "What's next").

## What's in here

- `train.py` — trains PPO on any Gymnasium environment id, with periodic
  evaluation and best-checkpoint saving.
- `evaluate.py` — loads a saved policy, runs evaluation episodes, and can
  record video.
- `tests/test_env_smoke.py` — sanity checks (env creation, PPO
  predict/save/load round-trip) that run in a couple seconds, so a broken
  setup fails immediately instead of an hour into training.

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest   # confirms MuJoCo's native bindings actually run on this machine
```

**Step 1: confirm the loop works.** No real physics, done in seconds.

```bash
python train.py --env CartPole-v1 --timesteps 50000
python evaluate.py --model models/ppo-CartPole-v1-final.zip --env CartPole-v1 --record
```

**Step 2: the real result.** Continuous control, takes longer.

```bash
python train.py --env Hopper-v5 --timesteps 200000 --wandb
python evaluate.py --model models/ppo-Hopper-v5-final.zip --env Hopper-v5 --record
```

`--wandb` streams training curves to [Weights & Biases](https://wandb.ai)
(free tier); drop it to just watch the stdout table instead. `models/`,
`videos/`, and `runs/` are gitignored, so the training artifacts below are
surfaced as a GIF and numbers rather than committed binaries.

On macOS you may see harmless `objc[...]: Class ... is implemented in both
...cv2... and ...pygame...` warnings when recording video. That's opencv
and pygame both bundling their own copy of SDL2. It doesn't affect the
output.

## Results

<p align="center">
  <img src="docs/hopper-demo.gif" alt="Trained Hopper policy hopping forward" width="320">
</p>

<p align="center"><em>Trained policy, Hopper-v5, 200k timesteps.</em></p>

- **Training curve**: [wandb run](https://wandb.ai/2617283-university-of-dundee/rl-locomotion-lab/runs/ogvcl4p5).
  Eval reward opens around 92, actually drops to ~58-60 between 20k and
  40k timesteps (the policy briefly got worse before it got better, a
  normal part of on-policy training and not a bug), then climbs steadily
  from 45k timesteps onward, passing 500 around 160k and settling around
  938-940 for the final 15k timesteps.
- **Held-out evaluation**: 5 deterministic episodes after training,
  mean reward 1098.2 ± 31.1. The low spread across episodes is what tells
  you the policy converged on a consistent gait instead of getting lucky
  once.
- **CartPole sanity check** (before touching MuJoCo at all): 5 episodes,
  mean reward 489.4 out of a possible 500, most of them hitting the cap.
  This is what confirmed the training loop itself was correct before
  spending time on the harder environment.
- Nothing broke during this run. The smoke tests (`pytest`) catching a
  missing dependency (`stable-baselines3[extra]` for the progress bar)
  before the real training run started is exactly why they're there.

## What's next

Stage 1 of a two-stage plan aimed at embodied AI / robotics work. Stage 2
puts a simulated inspection robot in an environment built from
AutoBridge-CAD's generated bridge geometry, with a trained vision model
detecting surface defects on it: perception and control in the same
project, tied to an actual civil-engineering application instead of a
generic benchmark. This repo is the ground floor: get the training loop,
evaluation, and reward-curve literacy solid before adding vision and a
custom environment on top.

## License

All rights reserved, see [LICENSE](LICENSE). Public for portfolio purposes
only, not open source.
