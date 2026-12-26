"""Small, bounded GPU PPO trainer with optional feedback demonstrations."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .run import episode, resolve, task_args
from .runtime import Env


def _mlp(width, out):
    return nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, out))


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.network = _mlp(env.obs_dim, env.action_dim)
        self.register_buffer("mean", torch.zeros(env.obs_dim))
        self.register_buffer("scale", torch.ones(env.obs_dim))

    def features(self, obs):
        return ((obs-self.mean)/self.scale).clamp(-6, 6)

    def forward(self, obs):
        return self.network(self.features(obs)).tanh()


def load_policy(path, env):
    data = torch.load(path, map_location=env.device, weights_only=True)
    if data["task"] != env.runtime.task:
        raise ValueError("Policy belongs to a different task")
    actor = Actor(env).to(env.device)
    actor.load_state_dict(data["actor"])
    return actor.eval()


def imitate(env, actor, rounds, steps, seed):
    """Dataset aggregation. Only the student is used for policy evaluation."""
    opt = torch.optim.AdamW(actor.parameters(), lr=.002, fused=True)
    data = []
    for i in range(rounds):
        with torch.no_grad():
            x = env.reset(seed=seed+i)
            batch = []
            for _ in range(env.horizon):
                target = env.expert()
                batch.append((x, target))
                if i == 0:
                    action = target + .045 * torch.randn_like(target)
                else:
                    mix = torch.rand((x.shape[0], 1), device=x.device)
                    action = torch.where(mix < .28, target, actor(x)) + .025*torch.randn_like(target)
                x = env.step(action)[0]
            data.extend(batch)
            states, targets = [torch.cat(v) for v in zip(*data)]
            if i == 0:
                actor.mean.copy_(states.mean(0))
                actor.scale.copy_(states.std(0).clamp_min(.025))
        for _ in range(steps):
            idx = torch.randint(len(states), (1024,), device=x.device)
            loss = (actor(states.index_select(0, idx))-targets.index_select(0, idx)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return None if rounds == 0 else float(loss.detach())


def train(args):
    torch.manual_seed(args.seed)
    env = Env(args.task, args.num_envs, args.device, args.seed,
              graph=not args.no_graph, spread=args.spread, params=args.params)
    device = env.device
    actor = Actor(env).to(device)
    critic = _mlp(env.obs_dim, 1).to(device)
    warmup = imitate(env, actor, args.dagger, args.supervised_steps, args.seed)
    opt = torch.optim.AdamW([{"params": actor.parameters(), "lr": args.lr},
                             {"params": critic.parameters(), "lr": .001}], fused=True)
    x = env.reset(seed=args.seed + 101)
    history = []
    gamma, lam = .99, .95

    def value(obs):
        return critic(actor.features(obs)).squeeze(-1)

    def logp(a, mu):
        # The policy samples a Gaussian. The actuator saturates its inputs in Env.step.
        return (-.5*((a-mu)/args.sigma).square()).sum(-1)

    for _ in range(args.updates):
        with torch.no_grad():
            rollout = []
            for _ in range(args.steps):
                mu = actor(x)
                a = mu + args.sigma*torch.randn_like(mu)
                nxt, reward, term, trunc, info = env.step(a)
                # Bootstrap time limits from the pre-reset observation, never across episodes.
                delta = reward + gamma*(~term)*value(info["final_observation"]) - value(x)
                rollout.append((x, a, logp(a, mu), delta, ~(term|trunc), reward, info["success"]))
                x = nxt
            state, action, old, delta, cont, rewards, wins = [torch.stack(v) for v in zip(*rollout)]
            adv = torch.zeros_like(delta)
            carry = torch.zeros_like(delta[0])
            for t in reversed(range(args.steps)):
                carry = delta[t] + gamma*lam*cont[t]*carry
                adv[t] = carry
            returns = (adv+value(state)).flatten()
            adv = ((adv-adv.mean())/adv.std(unbiased=False).clamp_min(1.e-6)).flatten()
            state, action, old = state.flatten(0, 1), action.flatten(0, 1), old.flatten()
        for _ in range(args.epochs):
            for j in torch.randperm(len(state), device=device).split(1024):
                b = state.index_select(0, j)
                ratio = (logp(action[j], actor(b)) - old[j]).clamp(-15., 15.).exp()
                pg = -torch.minimum(ratio*adv[j], ratio.clamp(.8, 1.2)*adv[j]).mean()
                vf = (value(b)-returns[j]).square().mean()
                loss = pg + .5*vf
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .8)
                opt.step()
        history.append(torch.stack([rewards.mean(), wins.float().sum(), pg.detach(), vf.detach()]))
    measures = torch.stack(history)
    if not torch.isfinite(measures).all() or not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise FloatingPointError("Diverged")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "policy.pt"
    torch.save(dict(task=args.task, actor=actor.state_dict(), critic=critic.state_dict()), path)
    # Evaluation uses a different seed and the weights reloaded from disk.
    env.reset(seed=args.seed + 10007)
    evaluation, _ = episode(env, load_policy(path, env))
    report = dict(task=args.task, seed=args.seed, spread=args.spread, params=args.params, worlds=args.num_envs,
                  dagger_rounds=args.dagger, supervised_steps=args.supervised_steps*args.dagger,
                  imitation_mse=warmup, ppo_steps=args.steps*args.updates*args.num_envs,
                  updates=args.updates, epochs=args.epochs, sigma=args.sigma, lr=args.lr,
                  metrics=["reward_per_step", "success_events", "actor_loss", "value_mse"],
                  history=measures.tolist(), eval_seed=args.seed+10007, evaluation=evaluation)
    (args.output/"training.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(args.task, "evaluation", evaluation["successes"], "/", args.num_envs, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task_args(p)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--dagger", type=int, default=3, help="Set zero for unassisted PPO")
    p.add_argument("--supervised-steps", type=int, default=320)
    p.add_argument("--sigma", type=float, default=.065)
    p.add_argument("--lr", type=float, default=2.e-5)
    args = p.parse_args()
    resolve(args)
    if min(args.num_envs, args.steps, args.epochs, args.updates, args.supervised_steps) < 1 \
            or args.dagger < 0 or not (0 < args.sigma and 0 < args.lr):
        p.error("Invalid training sizes or noise scale")
    train(args)


if __name__ == "__main__":
    main()
