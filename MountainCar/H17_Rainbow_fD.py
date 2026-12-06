# -*- coding: utf-8 -*-
"""H17. Rainbow + fD  ·  MountainCar   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Rainbow  →  Rainbow + fD
바뀐 것   : 시연 영구 보관 + pretrain + margin loss J_E + L2
게임     : MountainCar-v0 
실행     : python MountainCar/H17_Rainbow_fD.py --seed 10          (결과: runs/Rainbow_fD_MountainCar/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
           갱신 블록 update_step()은 pretrain과 for j 에서 함께 쓰므로 episode 반복 앞에 정의한다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Rainbow + fD   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : Dueling + Noisy + distributional network p_i(s, a, ξ; θ) on the support z_i   ◀
    Q(s, a; θ) = Σ_i z_i p_i(s, a; θ),  p_i = softmax_i(V_i + A_{a,i} − mean_a' A_{a',i})
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : Rainbow parameters + ε_D, λ_E (margin loss), margin, λ_2 (L2)   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Initialize an n-step deque of length n   ◀
for k = 1, pretrain_steps do: update the network on demonstrations only   (update block below)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        a_t ← argmax_a Q(s_t, a, ξ; θ)   (exploration by noise, no ε-greedy)   ◀
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s_t ← s_{t+1}
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α   ◀
                w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)   ◀
                Project the target distribution with γ^k   (Double: a* ← argmax_a Q(s_{+k}, a; θ))   ◀
                    T z_i ← clip(G + γ^k (1 − d) z_i, V_min, V_max), then distribute p_i(s_{+k}, a*; θ_targ) to m_l, m_u
                Reset gradient dθ ← 0
                Take a gradient descent step on (1/|B|) Σ_j w_j ℓ_j + λ_E J_E + λ_2 ‖θ‖²,  ‖∇θ‖ ≤ 10   ◀
                    J_E = max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E) on demonstration samples,  l(a_E, a) = margin if a ≠ a_E else 0,  Q = Σ_i z_i p_i
                p_j ← ℓ_j + ε_p + ε_D [j is a demonstration]   ◀
                Resample the noise ξ of Q(·; θ) and Q(·; θ_targ)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
            end for
        end if
    end for
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "Rainbow_fD_MountainCar"
ENV_ID = "MountainCar-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=500000, warmup=2000, hidden=128, lr=0.0005,
    gamma=0.99, batch_size=128, buffer_size=100000, target_update=500,
    eps_start=1.0, eps_end=0.05, eps_decay_steps=100000, eval_interval=10000,
    eval_episodes=10, per_alpha=0.6, per_beta0=0.4, n_step=3,
    atoms=51, v_min=-100.0, v_max=0.0, demo_episodes=10,
    demo_variant='x_start', pretrain_steps=1000, eps_demo=1.0, margin=0.8,
    lambda_e=1.0, l2=1e-05,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# Replay memory D  (terminated만 종료로 저장, disc = γ^k = bootstrap 할인)
# ======================================================================
class ReplayBuffer:
    def __init__(self, obs_space, act_shape, act_dtype, size, gamma, seed):
        obs_shape, obs_dtype = obs_space.shape, np.float32
        self.obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((size, *act_shape), dtype=act_dtype)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.disc = np.full(size, gamma, dtype=np.float32)
        self.demo = np.zeros(size, dtype=bool)
        self.max_size, self.ptr, self.size, self.n_demo = size, 0, 0, 0
        self.rng = np.random.default_rng(seed)

    def store(self, obs, act, rew, next_obs, done, disc, demo=False):
        if demo:                                  # 시연은 앞쪽 [0, n_demo)에 영구 보관
            i = self.n_demo
            self.n_demo += 1
            self.ptr = self.n_demo
        else:
            i = self.ptr
            self.ptr = self.ptr + 1 if self.ptr + 1 < self.max_size else self.n_demo
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.disc[i], self.demo[i] = next_obs, done, disc, demo
        self.size = min(self.size + 1, self.max_size)
        self._on_store(i)

    def _on_store(self, i):
        pass

    def _batch(self, idx):
        return dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx], next_obs=self.next_obs[idx],
                    done=self.done[idx], disc=self.disc[idx], demo=self.demo[idx], idx=idx,
                    weights=np.ones(len(idx), dtype=np.float32))

    def sample(self, batch_size, beta=None):
        return self._batch(self.rng.integers(0, self.size, size=batch_size))

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    """비례 우선순위 P(j) = p_j^α / Σ_i p_i^α (sum/min tree). 새 transition은 p_max."""

    def __init__(self, *args, alpha=0.6, eps_prior=1e-6, eps_demo=0.0):
        super().__init__(*args)
        self.alpha, self.eps_prior, self.eps_demo, self.max_prio = alpha, eps_prior, eps_demo, 1.0
        self.tn = 1
        while self.tn < self.max_size:
            self.tn *= 2
        self.sum_tree = np.zeros(2 * self.tn)
        self.min_tree = np.full(2 * self.tn, np.inf)

    def _set(self, i, value):
        j = i + self.tn
        self.sum_tree[j] = self.min_tree[j] = value
        j //= 2
        while j >= 1:
            self.sum_tree[j] = self.sum_tree[2 * j] + self.sum_tree[2 * j + 1]
            self.min_tree[j] = min(self.min_tree[2 * j], self.min_tree[2 * j + 1])
            j //= 2

    def _on_store(self, i):
        self._set(i, self.max_prio ** self.alpha)

    def _find(self, mass):
        j = 1
        while j < self.tn:
            if mass <= self.sum_tree[2 * j]:
                j = 2 * j
            else:
                mass -= self.sum_tree[2 * j]
                j = 2 * j + 1
        return min(j - self.tn, self.size - 1)

    def sample(self, batch_size, beta=0.4):
        total = self.sum_tree[1]
        seg = total / batch_size
        idx = np.array([self._find((k + self.rng.random()) * seg) for k in range(batch_size)])
        p = self.sum_tree[idx + self.tn] / total
        p_min = self.min_tree[1] / total
        out = self._batch(idx)
        out["weights"] = ((p * self.size) ** (-beta) / (p_min * self.size) ** (-beta)).astype(np.float32)
        return out

    def update_priorities(self, idx, prios):
        prios = np.asarray(prios, dtype=np.float64) + self.eps_prior + self.eps_demo * self.demo[idx]
        for i, p in zip(idx, prios):
            self._set(int(i), float(p) ** self.alpha)
        self.max_prio = max(self.max_prio, float(prios.max()))


def pop_n_step(n_deque, n_step, gamma, flush):
    """n-step deque에서 (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k)를 꺼낸다.
    flush=True(episode 끝: 종료든 절단이든)면 남은 꼬리를 모두 꺼내 다음 episode와 섞이지 않게 한다."""
    def make():
        G, k = 0.0, 0
        for (_, _, r, s2, d) in n_deque:
            G += (gamma ** k) * r
            k += 1
            last_s2, last_d = s2, d
            if d or k >= n_step:
                break
        return n_deque[0][0], n_deque[0][1], G, last_s2, last_d, gamma ** k
    out = []
    if len(n_deque) >= n_step:
        out.append(make())
        n_deque.popleft()
    while flush and n_deque:
        out.append(make())
        n_deque.popleft()
    return out


# ======================================================================
# 신경망 정의 (의사코드 Input)
# ======================================================================
class NoisyLinear(nn.Module):
    """Factorized Gaussian NoisyNet 층: w = μ_w + σ_w · ε_w."""

    def __init__(self, in_f, out_f, std_init=0.5):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.w_mu = nn.Parameter(torch.empty(out_f, in_f))
        self.w_sigma = nn.Parameter(torch.full((out_f, in_f), std_init / in_f ** 0.5))
        self.b_mu = nn.Parameter(torch.empty(out_f))
        self.b_sigma = nn.Parameter(torch.full((out_f,), std_init / out_f ** 0.5))
        self.register_buffer("w_eps", torch.zeros(out_f, in_f))
        self.register_buffer("b_eps", torch.zeros(out_f))
        bound = 1 / in_f ** 0.5
        self.w_mu.data.uniform_(-bound, bound)
        self.b_mu.data.uniform_(-bound, bound)
        self.reset_noise()

    @staticmethod
    def _f(n):
        x = torch.randn(n)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        e_in, e_out = self._f(self.in_f), self._f(self.out_f)
        self.w_eps.copy_(torch.outer(e_out, e_in))
        self.b_eps.copy_(e_out)

    def forward(self, x):
        return F.linear(x, self.w_mu + self.w_sigma * self.w_eps, self.b_mu + self.b_sigma * self.b_eps)


class QNet(nn.Module):
    """Dueling: Q(s, a) = V(s) + A(s, a) − mean_a A(s, a). 출력 (batch, 행동, atom)."""

    def __init__(self, obs_space, n_actions, hidden, atoms=1):
        super().__init__()
        Linear = NoisyLinear
        self.enc = ObsEncoder(obs_space)
        self.n_actions, self.atoms = n_actions, atoms
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
        self.value = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, atoms))
        self.advantage = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, n_actions * atoms))

    def forward(self, x):
        f = self.feature(self.enc(x))
        v = self.value(f).view(-1, 1, self.atoms)
        a = self.advantage(f).view(-1, self.n_actions, self.atoms)
        return v + a - a.mean(dim=1, keepdim=True)

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


def q_values(net, x, support):
    """C51: Q(s, a) = Σ_i z_i p_i(s, a)."""
    return (F.softmax(net(x), dim=-1) * support).sum(-1)


def generate_demo(n_episodes, seed, variant):
    """MountainCar 규칙 정책: 속도 방향으로 최대 가속. rl01 측정 평균: 이산 x_start −113.2, 연속 v_gt0 92.0."""
    env = make_env()
    demos = []
    for k in range(n_episodes):
        s, _ = env.reset(seed=seed + 20_000 + k)
        while True:
            x, v = float(s[0]), float(s[1])
            if variant == "x_start" and v == 0.0:
                right = x < -np.pi / 6               # 정지 상태면 골짜기 바닥 기준으로 방향
            elif variant in ("x_start", "v_gt0"):
                right = v > 0
            else:
                right = v >= 0
            a = 2 if right else 0                    # 0 왼쪽, 1 가만히, 2 오른쪽
            s2, r, terminated, truncated, _ = env.step(a)
            demos.append((s, a, float(r), s2, float(terminated), terminated or truncated))
            s = s2
            if terminated or truncated:
                break
    env.close()
    return demos


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC] Input  : Dueling + Noisy + distributional network p_i(s, a, ξ; θ) on the support z_i
    atoms, v_min, v_max = cfg["atoms"], cfg["v_min"], cfg["v_max"]
    support = torch.linspace(v_min, v_max, atoms, device=device)
    delta_z = (v_max - v_min) / (atoms - 1)
    q = QNet(env.observation_space, n_actions, cfg["hidden"], atoms).to(device)
    # [PC] Target : Q(s, a; θ_targ),  θ_targ ← θ
    q_targ = QNet(env.observation_space, n_actions, cfg["hidden"], atoms).to(device)
    q_targ.load_state_dict(q.state_dict())
    # [PC] Parameters : Rainbow parameters + ε_D, λ_E (margin loss), margin, λ_2 (L2)
    optimizer = optim.Adam(q.parameters(), lr=cfg["lr"], weight_decay=cfg["l2"])     # λ_2 ‖θ‖²
    gamma, batch_size, warmup = cfg["gamma"], cfg["batch_size"], cfg["warmup"]
    beta = cfg["per_beta0"]
    n_step = cfg["n_step"]
    # [PC] Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1
    memory = PrioritizedReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed,
                                     alpha=cfg["per_alpha"], eps_demo=cfg["eps_demo"])
    # [PC] Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)
    demo_deque = deque()
    for (o, a_, r_, o2, d_, end) in generate_demo(cfg["demo_episodes"], seed, cfg["demo_variant"]):
        demo_deque.append((o, a_, r_, o2, d_))
        for (oo, aa, G, oo2, dd, disc) in pop_n_step(demo_deque, n_step, gamma, flush=end):
            memory.store(oo, aa, G, oo2, dd, disc, demo=True)
    # [PC] total_step ← 0,  policy_update_freq ← C
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    # [PC] Initialize an n-step deque of length n
    n_deque = deque()

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_values(q, to_t([s_obs], device), support).argmax(1).item())

    def update_step(beta):
        """minibatch 갱신 블록 (아래 for j 와 pretrain에서 호출)."""
        nonlocal update_cnt
        # [PC] Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α
        batch = memory.sample(batch_size, beta)
        # [PC] w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)
        w = to_t(batch["weights"], device)
        sb, s2b = to_t(batch["obs"], device), to_t(batch["next_obs"], device)
        ab = to_t(batch["act"], device, torch.long)
        rb, db, discb = to_t(batch["rew"], device), to_t(batch["done"], device), to_t(batch["disc"], device)
        # [PC] Project the target distribution with γ^k   (Double: a* ← argmax_a Q(s_{+k}, a; θ))
        with torch.no_grad():
            q_boot = q_targ
            a_star = q_values(q, s2b, support).argmax(1)                # Double: 행동 선택은 online θ
            p_next = F.softmax(q_boot(s2b), dim=-1)[torch.arange(len(a_star)), a_star]
            tz = (rb[:, None] + (discb * (1 - db))[:, None] * support).clamp(v_min, v_max)
            b = (tz - v_min) / delta_z
            lo, hi = b.floor().long(), b.ceil().long()
            lo[(hi > 0) & (lo == hi)] -= 1
            hi[(lo < atoms - 1) & (lo == hi)] += 1
            m = torch.zeros_like(p_next)
            m.scatter_add_(1, lo, p_next * (hi.float() - b))
            m.scatter_add_(1, hi, p_next * (b - lo.float()))
        log_p = F.log_softmax(q(sb), dim=-1)[torch.arange(len(ab)), ab]
        elementwise = -(m * log_p).sum(1)                 # cross-entropy
        loss = (w * elementwise).mean()
        q_all = q_values(q, sb, support)                       # J_E: 시연 표본에만 large-margin 지도 손실
        margin = cfg["margin"] * (1.0 - F.one_hot(ab, n_actions).float())
        j_e = ((q_all + margin).max(1).values - q_all.gather(1, ab[:, None]).squeeze(1)) * to_t(batch["demo"], device)
        loss = loss + cfg["lambda_e"] * j_e.mean()        # λ_2 ‖θ‖²는 optimizer weight_decay
        # [PC] Reset gradient dθ ← 0
        optimizer.zero_grad()
        # [PC] Take a gradient descent step on (1/|B|) Σ_j w_j ℓ_j + λ_E J_E + λ_2 ‖θ‖²,  ‖∇θ‖ ≤ 10
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        optimizer.step()
        # [PC] p_j ← ℓ_j + ε_p + ε_D [j is a demonstration]
        memory.update_priorities(batch["idx"], elementwise.detach().cpu().numpy())
        # [PC] Resample the noise ξ of Q(·; θ) and Q(·; θ_targ)
        q.reset_noise()
        q_targ.reset_noise()
        update_cnt += 1
        # [PC] if total_step mod C = 0 then
        if update_cnt % policy_update_freq == 0:
            # [PC] θ_targ ← θ   (hard target update)
            q_targ.load_state_dict(q.state_dict())

    # [PC] for k = 1, pretrain_steps do: update the network on demonstrations only   (update block below)
    for _ in range(cfg["pretrain_steps"]):
        update_step(cfg["per_beta0"])

    next_eval = cfg["eval_interval"]
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return, ep_len = False, 0.0, 0
        # [PC] Reset the environment and observe s_1   (seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] a_t ← argmax_a Q(s_t, a, ξ; θ)   (exploration by noise, no ε-greedy)
            a = env.action_space.sample() if total_step < warmup else act_greedy(s)
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC] Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max
            n_deque.append((s, a, float(r), s2, d))
            for (o, aa, G, o2, dd, disc) in pop_n_step(n_deque, n_step, gamma, flush=done):
                memory.store(o, aa, G, o2, dd, disc)
            # [PC] s_t ← s_{t+1}
            s = s2
            # [PC] β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)
            beta = cfg["per_beta0"] + (1.0 - cfg["per_beta0"]) * min(total_step / total_steps, 1.0)
            # [PC] if it is time to update then
            if len(memory) >= batch_size and total_step >= warmup:
                # [PC] for j = 1, (number of updates) do
                for _ in range(1):
                    update_step(beta)

            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

