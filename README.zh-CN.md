# RL Locomotion Lab

[English](README.md) | **[中文](README.zh-CN.md)**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-4%20passing-2ea44f)
![License](https://img.shields.io/badge/license-All%20Rights%20Reserved-lightgrey)

基础项目：用 [Gymnasium](https://gymnasium.farama.org/) 和
[stable-baselines3](https://stable-baselines3.readthedocs.io/) 训练一个 PPO
策略去控制仿真机器人（MuJoCo 连续控制基准任务），从一个随机初始化、完全不会动
的策略开始，训练到能真的往前跳。

我另外两个仓库（[weekend-getaway](https://github.com/CSUCRYE/weekend-getaway)、
[AutoBridge-CAD](https://github.com/CSUCRYE/AutoBridge-CAD)）都是通过 API
调用一个已经训练好的 LLM，整个过程里没有一次梯度是在我自己的电脑上算出来的。
这个项目不一样：策略网络从随机初始化的权重开始，完全靠仿真环境给的奖励信号，
在本地做梯度更新训练出来。

这个项目本身不追求原创——Gymnasium + MuJoCo + PPO 这个组合已经有成千上万人
跑过了。它的意义是让我真正上手走一遍训练循环，第一次亲眼看着奖励曲线涨起来，
搞清楚"训练在正常进行"和"训练出问题了"实际长什么样——再在这个基础上做更有
辨识度的东西（见下面"接下来做什么"）。

## 项目里有什么

- `train.py` —— 在任意 Gymnasium 环境上训练 PPO，训练过程中定期评估，
  自动保存历史最佳模型。
- `evaluate.py` —— 加载存好的模型，跑评估回合，可以选择录制视频。
- `tests/test_env_smoke.py` —— 几秒钟就能跑完的冒烟测试（环境能不能建、
  PPO 存档读档是否一致），目的是让环境配置问题在跑之前就暴露出来，
  而不是训练了一个小时才发现搭建有问题。

## 快速开始

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest   # 确认 MuJoCo 的原生绑定在这台机器上真的能跑
```

**第一步：确认训练循环本身没问题**（不涉及真实物理引擎，几秒钟就跑完）：

```bash
python train.py --env CartPole-v1 --timesteps 50000
python evaluate.py --model models/ppo-CartPole-v1-final.zip --env CartPole-v1 --record
```

**第二步：真正的结果**（连续控制任务，耗时更久）：

```bash
python train.py --env Hopper-v5 --timesteps 200000 --wandb
python evaluate.py --model models/ppo-Hopper-v5-final.zip --env Hopper-v5 --record
```

`--wandb` 会把训练曲线实时同步到 [Weights & Biases](https://wandb.ai)（免费版
够用）；不加这个参数就只在终端里看数据表格。`models/`、`videos/`、`runs/`
都已经 gitignore，所以下面"结果"部分展示的是一张 GIF 和具体数字，而不是把
训练产物这些二进制文件直接提交进版本控制。

macOS 上录视频的时候可能会看到 `objc[...]: Class ... is implemented in both
...cv2... and ...pygame...` 这类警告，这是 opencv 和 pygame 各自带了一份
SDL2 导致的，不影响实际输出。

## 结果

<p align="center">
  <img src="docs/hopper-demo.gif" alt="训练好的 Hopper 策略往前跳" width="320">
</p>

<p align="center"><em>训练好的策略，Hopper-v5，20万步。</em></p>

- **训练曲线**：[wandb 记录](https://wandb.ai/2617283-university-of-dundee/rl-locomotion-lab/runs/ogvcl4p5)。
  评估奖励一开始在92左右，在2万到4万步之间其实是往下跌到58-60的（策略先变差
  了一段才变好，这是同策略训练里的正常现象，不是出了bug），然后从4.5万步开始
  稳定爬升，16万步左右超过500，最后1.5万步稳定在938-940附近。
- **训练完的独立评估**：训练结束后跑了5个确定性回合，平均奖励 1098.2 ± 31.1。
  几个回合之间波动很小，说明策略是真的收敛到了一个稳定的跳跃姿态，不是偶尔
  运气好。
- **CartPole 前置检查**（换到 MuJoCo 之前先做的）：5个回合，平均奖励 489.4
  （满分500），大多数回合都跑到了封顶分数。这一步是在花时间跑更难的环境之前，
  先确认训练循环本身是对的。
- 这次跑的过程中没出什么状况。冒烟测试（`pytest`）在正式训练开始之前就
  抓到了一个缺失的依赖（`progress_bar` 需要 `stable-baselines3[extra]`），
  这正是写这些测试的意义所在。

## 接下来做什么

这是两阶段计划里的第一阶段，目标是往具身智能/机器人方向走。第二阶段会做一个
仿真里的巡检机器人，场景用 AutoBridge-CAD 生成的桥梁三维模型搭，再配一个
训练出来的视觉模型去检测结构表面的缺陷——感知和控制放进同一个项目里，
对应的是一个真实的土木工程应用场景，而不是一个泛用的基准任务。这个仓库是
打地基的部分：先把训练循环、评估、看懂奖励曲线这些基本功做扎实，再往上加
视觉和自定义环境。

## License

保留所有权利，详见 [LICENSE](LICENSE)。本仓库公开仅用于作品展示，不是开源
项目，未经许可不得复制、修改或再分发其中的代码。
