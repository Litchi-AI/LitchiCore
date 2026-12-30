<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/litchicore-dark.svg">
    <img src=".github/assets/litchicore.png" width="30" align="absmiddle" alt="">
  </picture> LitchiCore
</h1>

<p align="center"><strong>A task-oriented simulator for physical AI.</strong></p>

<p align="center"><a href="https://www.litchibot.com/">Litchi AI Team</a></p>

<p align="center">
  <a href="https://litchi-ai.github.io/LitchiCore/#overview"><img src=".github/assets/LitchiCore.gif" width="720" alt="A robot peels a lychee. The camera pulls back to reveal nine simulations running side by side."></a>
</p>

**How do you teach a robot to peel a lychee without crushing it?**

In LitchiCore, the task determines which interactions to model and what to measure. For a lychee, that means tracking where the rind splits, how the tear spreads, and how the force on each fingertip changes as the rind gives way.

Our goal is to simulate **more tasks** with **greater physical fidelity**. We combine existing physics solvers across tasks, build new ones for interactions they can’t capture, and refine the models through continuous development.

## TODO

- [ ] **[LitchiSim](LitchiSim/README.md)** — Update simulation with a control pipeline for real robots transfer.
- [ ] **LitchiMimic** — Coming soon
- [ ] **LitchiHarness** — Coming soon

## Inside the gallery

<p align="center">
  <a href="https://litchi-ai.github.io/LitchiCore/#gallery"><img src=".github/assets/gallery-84.webp" width="100%" alt="84 simulations playing together in a grid of 12 columns and 7 rows."></a>
</p>

## Solver Scaling

The totals come from the [demo registry](LitchiSim/demos/README.md) and [solver library](LitchiSim/src/litchisim/engine/backend/custom/docs). The curve counts [demos in integration order](LitchiSim/gallery/solver_usage.csv) that first use a solver in their default configuration. A demo that introduces several solvers counts once.

<p align="center">
  <img src=".github/assets/solver-scaling.svg" width="100%" alt="Current demo and solver totals and the cumulative number of demos that introduce a solver.">
</p>

## 📣 Call for Tasks

**If you could bring any real world task to simulation, what would it be?**

Untangling headphones without yanking the plug? Picking a ripe strawberry without bruising it? Tell us about a problem you’re stuck on or an idea you’ve always wanted to try. **We’d love to build a demo with you.** Once it’s ready, we’ll open-source the code right here in this repository.

One sentence is enough. No code needed. A photo or a short first-person video is welcome, too. We’ll respond to every request as soon as we can.

[![Share your task on GitHub](.github/assets/share-task.svg)](https://github.com/Litchi-AI/LitchiCore/issues/new?body=%3C!--%20What%20would%20you%20like%20to%20see%20a%20robot%20do%3F%20A%20sentence%20is%20enough.%0A%0AIf%20you%20like%2C%20tell%20us%20what%20makes%20the%20task%20tricky%20or%20what%20success%20looks%20like.%20You%20can%20also%20add%20a%20photo%20or%20short%20first-person%20video%20you%20have%20permission%20to%20share.%20--%3E)

> **One idea to get you started**
>
> Here’s how I roll out dough. Could you simulate how it spreads under the rolling pin and stays thinner when I lift it?

<p align="center">
  <a href="https://litchi-ai.github.io/LitchiCore/#dough"><img src=".github/assets/dough-rolling-ego.webp" width="448" alt="Watch a first-person video of someone rolling out dough with both hands."></a>
</p>

## Citation

⭐ If you like Litchi or have used it, please [**give us a star**](https://github.com/Litchi-AI/LitchiCore). It means a lot to our team!

If you use [LitchiCore](https://arxiv.org/abs/2612.40699) or [Litchi](https://arxiv.org/abs/2612.38163) in your research, please cite the corresponding paper.

```bibtex
@misc{zhong2026litchicoretaskorientedphysicsengine,
  title         = {{LitchiCore: A Task-Oriented Physics Engine for Real-to-Sim-to-Real Robot Learning}},
  author        = {Jiankun Zhong and Kexu Li and Tianyu Xin and Wanqi Zhong and
                   Jiakang Jin and Fanghao Li and Chuyang Ye and Zhuoran Li and
                   Chenfeng Fu and Haoxi Ran and Haozhe Lou and Jun-Hai Yong and
                   Bin Wang and Yiming Li},
  year          = {2026},
  eprint        = {2612.40699},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.40699}
}
```

```bibtex
@misc{zhong2026litchimultiscaleagenticsimulator,
  title         = {{Litchi: A Multiscale Agentic Simulator for Physical AI}},
  author        = {Wanqi Zhong and Tianyu Xin and Jiankun Zhong and Haoran Liao and
                   Heyang Yu and Haomin Li and Mingkang Zhang and Xiaobiao Du and Jie Tan and
                   Yiming Wang and Haotian Shen and Bo Peng and Zizhuo Wang and
                   Weitao Xiong and Kexu Li and Zhenyi Yang and Zhenyu Yang and
                   Jiakang Jin and Chi Wan and Liyi Luo and Yongliang Shi and Haoxi Ran and
                   Xiaoyu Tian and Haozhe Lou and Yiming Li},
  year          = {2026},
  eprint        = {2612.38163},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.38163}
}
```
