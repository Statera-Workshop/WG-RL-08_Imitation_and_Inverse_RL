# -*- coding: utf-8 -*-
"""H06. MCE IRL  ·  FrozenLake   (단일 파일: 다른 모듈을 import하지 않음)

계보     : MaxEnt IRL  →  MCE IRL
바뀐 것   : 인과 엔트로피 (soft value iteration)
게임     : FrozenLake-v1 {'is_slippery': False} 
실행     : python FrozenLake/H06_MCE_IRL.py --seed 10          (결과: runs/MCE_IRL_FrozenLake/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MCE IRL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : MDP model p (FrozenLake env.unwrapped.P), one-hot state features f(s), expert demonstrations D_E
Parameters : discount γ, learning rate η, iterations K   ◀
μ_E ← discounted state visitation of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)   ◀
for k = 1, K do
    Soft value iteration: Q(s, a) = r_θ(s) + γ Σ_{s'} p(s' | s, a) V(s'),  V(s) = log Σ_a exp Q(s, a),  π(a | s) = exp(Q(s, a) − V(s))   ◀
    Discounted visitation under π: μ_θ = Σ_t γ^t D_t,  D_{t+1}(s') = Σ_{s, a} D_t(s) π(a | s) p(s' | s, a)   ◀
    θ ← θ + η (μ_E − μ_θ)
end for
Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes
"""

import argparse
import csv
import heapq
import json
import os
import random
import time
from collections import defaultdict, deque

import numpy as np
import gymnasium as gym


NAME = "MCE_IRL_FrozenLake"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=200, eta=0.1, horizon=20, gamma=0.95,
    soft_iters=500, visit_steps=100, expert_episodes=5, baseline_trajectories=1000,
    l1=0.01, eval_runs=100,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 성공 판정, 결과 기록
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def is_success(terminated, reward):
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 알고리즘(밴딧, 탐색, DP, 예측)의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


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
# train(): 의사코드 순서 (예산 = 반복 수 K)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)

    # [PC] Input  : MDP model p (FrozenLake env.unwrapped.P), one-hot state features f(s), expert demonstrations D_E
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    Pm = np.zeros((nS, nA, nS))                   # p(s' | s, a)
    terminal = np.zeros(nS)
    for s in range(nS):
        for a in range(nA):
            for p, s2, r, d in P[s][a]:
                Pm[s, a, s2] += p
                terminal[s2] = max(terminal[s2], float(d))
    feat = np.eye(nS)                             # one-hot features; reward on the arrived state

    def greedy_policy(reward, gamma=0.99, iters=1000):
        V = np.zeros(nS)
        for _ in range(iters):
            Q = Pm @ (reward + gamma * (1 - terminal) * V)
            V = Q.max(1)
        return Q.argmax(1)

    def rollout(policy_fn, start_seed):
        s, _ = env.reset(seed=start_seed)
        arrived = []
        while True:
            s, r, terminated, truncated, _ = env.step(policy_fn(s))
            arrived.append(s)
            if terminated or truncated:
                return arrived, terminated, r

    true_r = np.zeros(nS)
    true_r[nS - 1] = 1.0                          # 전문가 정책을 만들 때만 쓰는 실제 보상 (목표 칸)
    pi_star = greedy_policy(true_r)
    demos = [rollout(lambda s: int(pi_star[s]), seed + 20_000 + k)[0] for k in range(cfg["expert_episodes"])]
    # [PC] Parameters : discount γ, learning rate η, iterations K
    eta, K = cfg["eta"], budget
    gamma = cfg["gamma"]
    # [PC] μ_E ← discounted state visitation of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)
    mu_E = np.mean([sum(gamma ** t * feat[s] for t, s in enumerate(traj)) for traj in demos], axis=0)
    theta = np.zeros(nS)
    start = np.zeros(nS)
    start[0] = 1.0
    # [PC] for k = 1, K do
    for k in range(1, K + 1):
        r_th = feat @ theta
        # [PC] Soft value iteration: Q(s, a) = r_θ(s) + γ Σ_{s'} p(s' | s, a) V(s'),  V(s) = log Σ_a exp Q(s, a),  π(a | s) = exp(Q(s, a) − V(s))
        V = np.zeros(nS)
        for _ in range(cfg["soft_iters"]):
            Q = Pm @ (r_th + gamma * (1 - terminal) * V)
            V_new = np.logaddexp.reduce(Q, axis=1)
            if np.max(np.abs(V_new - V)) < 1e-8:
                V = V_new
                break
            V = V_new
        pi = np.exp(Q - V[:, None])
        # [PC] Discounted visitation under π: μ_θ = Σ_t γ^t D_t,  D_{t+1}(s') = Σ_{s, a} D_t(s) π(a | s) p(s' | s, a)
        D, mu = start.copy(), np.zeros(nS)
        for t in range(cfg["visit_steps"]):
            arrive = np.einsum("s,sa,sat->t", D, pi, Pm)
            mu += gamma ** t * arrive
            D = arrive * (1 - terminal)
        # [PC] θ ← θ + η (μ_E − μ_θ)
        theta += eta * (mu_E - mu)
    # [PC] Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes
    r_learned = feat @ theta
    r_plan = r_learned - r_learned[terminal == 0].max()   # 보상은 상수 차이까지만 정해짐: 비종료 상태 ≤ 0 (제자리 반복 이득 제거)
    policy = greedy_policy(r_plan)
    total = 0
    for i in range(cfg["eval_runs"]):
        arrived, terminated, r = rollout(lambda s: int(policy[s]), seed + 10_000 + i)
        total += len(arrived)
        rec.episode(total, float(r), len(arrived), is_success(terminated, r))
    side = int(round(nS ** 0.5))
    print("learned reward:\n" + np.array2string((feat @ theta).reshape(side, side), precision=2), flush=True)
    np.save(os.path.join(out_dir, "reward.npy"), feat @ theta)
    env.close()
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="number of IRL iterations (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

