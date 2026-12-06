# -*- coding: utf-8 -*-
"""H04. DAgger  ·  FrozenLake   (단일 파일: 다른 모듈을 import하지 않음)

계보     : BC (Behavioral Cloning)  →  DAgger
바뀐 것   : 학습 정책이 방문한 상태에 전문가 라벨
게임     : FrozenLake-v1 {'is_slippery': False}
실행     : python FrozenLake/H04_DAgger.py --seed 10          (결과: runs/DAgger_FrozenLake/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — DAgger   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : policy π_θ (same as behavioral cloning)
Parameters : expert episodes N_E, iterations I, episodes per iteration K, mixing β_i = p^i, epochs E, |B|, α   ◀
Expert π*: FrozenLake → optimal policy from value iteration;  MountainCarContinuous → velocity rule (push in the direction of the velocity)
D ← {(s, a*)} from N_E expert episodes
for i = 1, I do   ◀
    Train π_θ on D for E epochs (same loss as behavioral cloning)   ◀
    Run π_i = β_i π* + (1 − β_i) π_θ for K episodes and record the visited states   ◀
    Label every visited state with the expert action a* = π*(s);  D ← D ∪ {(s, a*)}   ◀
end for   ◀
Run π_θ for 100 episodes; the judgment uses their mean return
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


NAME = "DAgger_FrozenLake"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=10, hidden=64, lr=0.001, batch_size=64,
    expert_episodes=5, epochs=50, beta_decay=0.5, episodes_per_iter=5,
    eval_runs=100,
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
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)


class ObsEncoder(nn.Module):
    """이산 관측(칸 번호) → one-hot 벡터."""

    def __init__(self, space):
        super().__init__()
        self.n = int(space.n)
        self.out_dim = self.n

    def forward(self, x):
        return F.one_hot(x.long().view(-1), self.n).float()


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
# 전문가와 정책 (의사코드 Input · Expert)
# ======================================================================
def optimal_policy_fl(env, gamma=0.99, theta=1e-10):
    """의사코드 밖: 전문가 = 모델(P)로 구한 최적 정책 (value iteration)."""
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    V = np.zeros(nS)
    q = lambda s, a: sum(p * (r + gamma * (0.0 if d else V[s2])) for p, s2, r, d in P[s][a])
    while True:
        delta = 0.0
        for s in range(nS):
            v, V[s] = V[s], max(q(s, a) for a in range(nA))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            return np.array([int(np.argmax([q(s, a) for a in range(nA)])) for s in range(nS)])


class Policy(nn.Module):
    def __init__(self, obs_space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.discrete = isinstance(act_space, gym.spaces.Discrete)
        out = int(act_space.n) if self.discrete else int(act_space.shape[0])
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        h = self.body(self.enc(x))
        return h if self.discrete else torch.tanh(h)


# ======================================================================
# train(): 의사코드 순서 (예산 = BC epoch 수 / DAgger 반복 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)

    # [PC] Input  : policy π_θ (same as behavioral cloning)
    pi = Policy(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    # [PC] Parameters : expert episodes N_E, iterations I, episodes per iteration K, mixing β_i = p^i, epochs E, |B|, α
    opt = optim.Adam(pi.parameters(), lr=cfg["lr"])
    B = cfg["batch_size"]

    @torch.no_grad()
    def act_greedy(s_obs):
        out = pi(to_t([s_obs], device))[0]
        return int(out.argmax()) if discrete else out.cpu().numpy().astype(np.float32)

    def loss_of(S, A):
        out = pi(S)
        return F.cross_entropy(out, A.long()) if discrete else ((out - A) ** 2).sum(-1).mean()

    def run_episodes(policy, n, label=False, start_seed=None):
        states, total = [], 0
        for k in range(n):
            s, _ = env.reset(seed=None if start_seed is None else start_seed + k)
            ret, length = 0.0, 0
            while True:
                states.append(s)
                s, r, terminated, truncated, _ = env.step(policy(s))
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return states

    # [PC] Expert π*: FrozenLake → optimal policy from value iteration;  MountainCarContinuous → velocity rule (push in the direction of the velocity)
    pi_star = optimal_policy_fl(env)
    expert = lambda s: int(pi_star[s])
    # [PC] D ← {(s, a*)} from N_E expert episodes
    S = run_episodes(expert, cfg["expert_episodes"], start_seed=seed + 20_000)
    A = [expert(s) for s in S]
    # [PC] for i = 1, I do
    for i in range(1, total_steps + 1):
        # [PC] Train π_θ on D for E epochs (same loss as behavioral cloning)
        St, At = to_t(S, device), to_t(np.asarray(A), device)
        for _ in range(cfg["epochs"]):
            for idx in np.array_split(rng.permutation(len(S)), max(len(S) // B, 1)):
                idx = torch.as_tensor(idx, device=device)
                loss = loss_of(St[idx], At[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        # [PC] Run π_i = β_i π* + (1 − β_i) π_θ for K episodes and record the visited states
        beta = cfg["beta_decay"] ** i
        mixed = lambda s: expert(s) if rng.random() < beta else act_greedy(s)
        visited = run_episodes(mixed, cfg["episodes_per_iter"], label=True)
        # [PC] Label every visited state with the expert action a* = π*(s);  D ← D ∪ {(s, a*)}
        S += visited
        A += [expert(s) for s in visited]
        print(f"[iter {i}] dataset={len(S)} beta={beta:.3f} loss={float(loss):.5f}", flush=True)
    # [PC] Run π_θ for 100 episodes; the judgment uses their mean return
    run_episodes(act_greedy, cfg["eval_runs"], label=True, start_seed=seed + 10_000)
    env.close()
    torch.save(pi.state_dict(), os.path.join(out_dir, "model.pt"))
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

