"""SimulationRuntime and a CUDA-graph vector interface sharing one transition."""
from importlib import import_module
from pathlib import Path

import torch
import yaml

from .parameters import overrides

TASKS = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())


class Runtime:
    physics_dt = 1 / 30

    def __init__(self, task, num_envs, device="cuda:0", seed=1, spread=1.0, params=None):
        self.task, self.num_envs = task, num_envs
        self.device = torch.device(device)
        if self.device.type != "cuda" or num_envs < 1 or not 0 <= spread <= 1:
            raise ValueError("Require CUDA, positive num_envs and spread in [0, 1]")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.spread = spread
        self.params = dict(params or {})
        self._overrides = overrides(task, self.params, self.device)
        module, self.action_dim, self.horizon = TASKS[task]
        self.module = import_module(f".{module}", __package__)
        self.scene = self.module.Scene(task, num_envs, str(self.device))
        if (self.action_dim, self.horizon) != (self.scene.action_dim, self.scene.horizon):
            raise ValueError(f"Inconsistent task configuration for {task}")
        self.action = torch.zeros((num_envs, self.action_dim), device=self.device)
        self._all = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._lanes = torch.arange(num_envs, device=self.device)[:, None] * 73856093
        self._channels = torch.arange(16, device=self.device)[None, :] * 19349663
        self.seed = torch.full((num_envs,), int(seed), dtype=torch.long, device=self.device)
        self.episode = torch.full_like(self.seed, -1)
        self.age = torch.zeros_like(self.episode)
        self.potential = torch.zeros(num_envs, device=self.device)
        self.reset()

    def _reset(self, mask):
        # A lane's randomized sequence is independent of reset timing in all other lanes.
        self.episode.add_(mask)
        x = (self._lanes + self._channels + self.episode[:, None] * 83492791
             + self.seed[:, None] * 32452843) & 0x7fffffff
        for _ in range(2):
            x = ((x ^ (x >> 16)) * 0x45d9f3b) & 0x7fffffff
        u = (x ^ (x >> 16)).float() * (1.0 / 2147483648)
        u = .5 + self.spread * (u - .5)
        if self._overrides is not None:
            u = torch.where(*self._overrides, u)
        self.scene.reset(mask, u)
        self.age.masked_fill_(mask, 0)
        self.action.masked_fill_(mask[:, None], 0)
        self.potential.copy_(torch.where(mask, self.scene.evaluate()[0], self.potential))

    @torch.no_grad()
    def reset(self, env_ids=None, *, seed=None):
        mask = self._all
        if env_ids is not None:
            mask = torch.zeros_like(self._all).index_fill_(0, env_ids, True)
        if seed is not None:
            self.seed.masked_fill_(mask, int(seed))
            self.episode.masked_fill_(mask, -1)
        self._reset(mask)
        self.refresh()
        for name in ("reward", "success", "failure", "timeout"):
            blank = torch.zeros_like(self.potential if name == "reward" else mask)
            setattr(self, name, torch.where(mask, blank, getattr(self, name, blank)))

    def refresh(self):
        self.obs = torch.cat([self.scene.observe(), (self.age / self.horizon)[:, None]], dim=1)

    def step(self):
        self.scene.step(self.action)
        self.age.add_(1)
        p, ok, fail = self.scene.evaluate()
        self.failure = fail
        self.success = ok & ~fail
        self.timeout = (self.age >= self.horizon) & ~(ok | fail)
        self.reward = (4 * (p - self.potential) + 5 * self.success.float()
                       - 2 * fail.float() - .003 - .001 * self.action.square().mean(dim=1))
        self.potential.copy_(p)

    def _buffers(self):
        return {**{f"scene.{k}": v for k, v in self.scene.state.items()},
                **{k: getattr(self, k) for k in ("seed", "episode", "age", "action", "potential")}}

    def state_dict(self):
        return dict(task=self.task, spread=self.spread, params=self.params.copy(),
                    tensors={k: v.clone() for k, v in self._buffers().items()})

    def load_state_dict(self, state):
        buffers = self._buffers()
        if (state["task"] != self.task or state["spread"] != self.spread
                or state["params"] != self.params or state["tensors"].keys() != buffers.keys()
                or any(v.shape != state["tensors"][k].shape for k, v in buffers.items())):
            raise ValueError("Checkpoint task, distribution or batch mismatch")
        for k, v in buffers.items():
            v.copy_(state["tensors"][k])
        self.refresh()

    def render(self, mode=None):
        if mode == "state":
            return {k: v[0].clone() for k, v in self.scene.state.items()}
        return None

    def close(self):
        pass


class Env:
    """Auto-reset by default. Output tensors belong to the caller, including after replay."""

    def __init__(self, task, num_envs=1, device="cuda:0", seed=1, *,
                 graph=True, auto_reset=True, spread=1.0, params=None):
        self.runtime = r = Runtime(task, num_envs, device, seed, spread, params)
        self.auto_reset = auto_reset
        self.num_envs, self.device = num_envs, r.device
        self.action_dim, self.obs_dim, self.horizon = r.action_dim, r.obs.shape[1], r.horizon
        self.graph = None
        if graph:
            self._capture()

    def _advance(self):
        r = self.runtime
        r.step()
        r.refresh()
        terminal = r.obs
        done = r.success | r.failure
        if self.auto_reset:
            r._reset(done | r.timeout)
            r.refresh()
        return r.obs, r.reward, done, r.timeout, r.success, r.failure, terminal

    @torch.no_grad()
    def _capture(self):
        with torch.cuda.device(self.device):
            r = self.runtime
            saved = r.state_dict()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._advance()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._result = self._advance()
            r.load_state_dict(saved)

    def reset(self, env_ids=None, *, seed=None):
        self.runtime.reset(env_ids, seed=seed)
        return self.runtime.obs.clone()

    @torch.no_grad()
    def expert(self):
        return self.runtime.scene.expert().clamp(-1, 1)

    @torch.no_grad()
    def step(self, action):
        r = self.runtime
        if action.shape != r.action.shape or action.device != self.device or action.dtype != torch.float32:
            raise ValueError(f"Expected float32 action {tuple(r.action.shape)} on {self.device}")
        torch.clamp(action, -1, 1, out=r.action)
        if self.graph is None:
            result = self._advance()
        else:
            self.graph.replay()
            result = self._result
        obs, rew, done, timeout, success, fail, terminal = (v.clone() for v in result)
        r.obs, r.reward, r.success, r.failure, r.timeout = obs, rew, success, fail, timeout
        return obs, rew, done, timeout, dict(success=success, failure=fail, final_observation=terminal)
