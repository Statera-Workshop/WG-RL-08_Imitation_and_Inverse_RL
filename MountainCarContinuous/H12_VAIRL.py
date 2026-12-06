# -*- coding: utf-8 -*-
"""H12. VAIRL  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : AIRL  →  VAIRL
바뀐 것   : AIRL + 정보 병목
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/H12_VAIRL.py --seed 10          (결과: runs/VAIRL_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — VAIRL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + discriminator learning rate, discriminator steps K_D, bottleneck I_c, dual step α_β   ◀
D_E ← expert demonstrations (velocity rule)   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    Update the AIRL discriminator with g(s) computed from a stochastic encoder z ~ E(z | s) for K_D steps:   ◀
        minimize BCE + β (mean KL(E(z | s) ‖ N(0, I)) − I_c),  β ← max(0, β + α_β (KL − I_c))
    r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t);  then GAE: Â_t, R̂_t;  π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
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
from torch.distributions import Categorical, Normal, kl_divergence


NAME = "VAIRL_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=1000000, hidden=64, lr_actor=0.0003, lr_critic=0.001,
    gamma=0.99, entropy_weight=0.01, eval_interval=20000, eval_episodes=10,
    rollout_len=2048, epochs=10, minibatch=64, clip=0.2,
    gae_lambda=0.95, demo_episodes=10, hidden_disc=64, lr_disc=0.0003,
    disc_steps=5, disc_batch=256, info_constraint=0.5, beta_step=0.001,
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
# 신경망 정의 (의사코드 Input): actor π(a|s;θ), critic V(s;φ)
# ======================================================================
class Actor(nn.Module):
    """연속 행동: Gaussian(평균 = 신경망 출력, 학습되는 log σ). 실행 때 행동 범위로 clip."""

    def __init__(self, obs_space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        out = int(act_space.shape[0])
        self.log_std = nn.Parameter(torch.zeros(out))
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))

    def dist(self, x):
        h = self.body(self.enc(x))
        return Normal(h, self.log_std.exp().expand_as(h))

    def log_prob(self, d, a):
        return d.log_prob(a).sum(-1)

    def entropy(self, d):
        return d.entropy().sum(-1)


class Critic(nn.Module):
    def __init__(self, obs_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.body(self.enc(x)).squeeze(-1)


def compute_returns(rew, term, end, v, v_next, gamma, lam=None):
    """역방향 계산. 종료(term)면 0, episode 절단·rollout 끝(end)이면 V(s')로 bootstrap.
    lam=None: n-step 반환 R_t (A2C) / lam 값: GAE (PPO)."""
    T = len(rew)
    adv, ret = np.zeros(T, np.float32), np.zeros(T, np.float32)
    nxt_adv, nxt_ret = 0.0, 0.0
    for t in reversed(range(T)):
        cut = end[t] or t == T - 1
        boot = (1.0 - term[t]) * v_next[t]
        if lam is None:
            nxt_ret = rew[t] + gamma * (boot if cut else nxt_ret)
            ret[t], adv[t] = nxt_ret, nxt_ret - v[t]
        else:
            delta = rew[t] + gamma * boot - v[t]
            nxt_adv = delta + (0.0 if cut else gamma * lam * nxt_adv)
            adv[t], ret[t] = nxt_adv, nxt_adv + v[t]
    return adv, ret


class Discriminator(nn.Module):
    """AIRL 판별기: f(s, a, s') = g(s) + γ h(s') − h(s),  logit = f − log π(a | s)."""

    def __init__(self, obs_space, act_dim, hidden, gamma, z_dim=16):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        o, self.gamma = self.enc.out_dim, gamma
        mlp = lambda i, out: nn.Sequential(nn.Linear(i, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
        self.g_encoder, self.g_head, self.h = mlp(o, 2 * z_dim), nn.Linear(z_dim, 1), mlp(o, 1)

    @staticmethod
    def bottleneck(stats, sample):
        mu, log_std = stats.chunk(2, -1)
        log_std = log_std.clamp(-5, 2)
        z = mu + log_std.exp() * torch.randn_like(mu) if sample else mu
        kl = 0.5 * (mu ** 2 + (2 * log_std).exp() - 2 * log_std - 1).sum(-1)
        return z, kl

    def logits(self, s, a, s2, done, logp, sample=True):
        """반환: (logit, KL). KL은 정보 병목이 없으면 0."""
        x, x2 = self.enc(s), self.enc(s2)
        kl = torch.zeros(len(s), device=s.device)
        z, kl = self.bottleneck(self.g_encoder(x), sample)
        f = self.g_head(z).squeeze(-1) + self.gamma * (1 - done) * self.h(x2).squeeze(-1) - self.h(x).squeeze(-1)
        return f - logp, kl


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
            a = np.array([1.0 if right else -1.0], dtype=np.float32)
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
    act_dtype = torch.float32
    to_env = lambda a: np.clip(a, env.action_space.low, env.action_space.high).astype(np.float32)

    # [PC] Input  : actor π(a | s; θ), critic V(s; φ)
    actor = Actor(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    critic = Critic(env.observation_space, cfg["hidden"]).to(device)
    # [PC] Parameters : PPO parameters + discriminator learning rate, discriminator steps K_D, bottleneck I_c, dual step α_β
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_critic = optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    gamma, beta_h = cfg["gamma"], cfg["entropy_weight"]

    def step_opt(opt, net, loss):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

    @torch.no_grad()
    def act_greedy(s_obs):
        d = actor.dist(to_t([s_obs], device))
        return to_env(d.mean[0].cpu().numpy())

    next_eval = cfg["eval_interval"]
    L, K, mb, eps_clip, lam = cfg["rollout_len"], cfg["epochs"], cfg["minibatch"], cfg["clip"], cfg["gae_lambda"]
    # [PC] D_E ← expert demonstrations (velocity rule)
    demos = generate_demo(cfg["demo_episodes"], seed, "v_gt0")
    dm_s, dm_s2 = to_t([x[0] for x in demos], device), to_t([x[3] for x in demos], device)
    dm_a, dm_d = to_t(np.asarray([x[1] for x in demos]), device), to_t([x[4] for x in demos], device)
    disc = Discriminator(env.observation_space, int(env.action_space.shape[0]), cfg["hidden_disc"], gamma).to(device)
    opt_disc = optim.Adam(disc.parameters(), lr=cfg["lr_disc"])
    beta_ib = 0.0                                 # 정보 병목 β (VAIL·VAIRL)
    # [PC] Initialize the rollout storage (s, a, r, s', d)
    rollout = []                                  # (s, a, r, s', terminated, episode_end)
    # [PC] total_step ← 0
    total_step = 0
    s, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0
    rng = np.random.default_rng(seed)
    # [PC] while total_step < num_steps do
    while total_step < total_steps:
        # [PC] for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        for _ in range(L):
            # [PC] Sample a_t ~ π(· | s_t; θ)
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC] Execute a_t, observe r_t, s_{t+1}, d_t and store them
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            done = terminated or truncated
            rollout.append((s, a, float(r), s2, float(terminated), done))
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            s = s2
            # [PC] if the episode ended then reset the environment
            if done:
                rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
                s, _ = env.reset()
                ep_return, ep_len = 0.0, 0
            if total_step >= next_eval:
                rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
                next_eval += cfg["eval_interval"]
        os_, as_, rs, s2s, ts, es = zip(*rollout)
        sb, s2b, ab = to_t(os_, device), to_t(s2s, device), to_t(np.asarray(as_), device, act_dtype)
        with torch.no_grad():
            logp_old = actor.log_prob(actor.dist(sb), ab)
        # [PC] Update the AIRL discriminator with g(s) computed from a stochastic encoder z ~ E(z | s) for K_D steps:
        db_ = to_t(ts, device)
        for _ in range(cfg["disc_steps"]):
            ei = torch.as_tensor(rng.integers(0, len(dm_s), cfg["disc_batch"]), device=device)
            pi_ = torch.as_tensor(rng.integers(0, len(sb), cfg["disc_batch"]), device=device)
            with torch.no_grad():
                lp_e = actor.log_prob(actor.dist(dm_s[ei]), dm_a[ei])
            le, kl_e = disc.logits(dm_s[ei], dm_a[ei], dm_s2[ei], dm_d[ei], lp_e)
            lpol, kl_p = disc.logits(sb[pi_], ab[pi_], s2b[pi_], db_[pi_], logp_old[pi_])
            loss_d = F.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + \
                F.binary_cross_entropy_with_logits(lpol, torch.zeros_like(lpol))
            kl_mean = 0.5 * (kl_e.mean() + kl_p.mean())
            loss_d = loss_d + beta_ib * (kl_mean - cfg["info_constraint"])
            beta_ib = max(0.0, beta_ib + cfg["beta_step"] * (float(kl_mean) - cfg["info_constraint"]))
            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()
        # [PC] r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t);  then GAE: Â_t, R̂_t;  π_old ← π_θ
        with torch.no_grad():
            v, v2 = critic(sb).cpu().numpy(), critic(s2b).cpu().numpy()
            rs = disc.logits(sb, ab, s2b, to_t(ts, device), logp_old, sample=False)[0].cpu().numpy()             # f − log π
        adv, ret = compute_returns(rs, ts, es, v, v2, gamma, lam)
        adv, ret = to_t(adv, device), to_t(ret, device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # [PC] for epoch = 1, K do, for each random minibatch B of the rollout
        for _ in range(K):
            for idx in np.array_split(rng.permutation(len(rollout)), max(len(rollout) // mb, 1)):
                idx = torch.as_tensor(idx, device=device)
                d = actor.dist(sb[idx])
                # [PC] Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
                ratio = (actor.log_prob(d, ab[idx]) - logp_old[idx]).exp()
                surr = torch.min(ratio * adv[idx], ratio.clamp(1 - eps_clip, 1 + eps_clip) * adv[idx])
                step_opt(opt_actor, actor, -surr.mean() - beta_h * actor.entropy(d).mean())
                # [PC] Update the critic on mean (R̂_t − V(s_t; φ))²
                step_opt(opt_critic, critic, ((critic(sb[idx]) - ret[idx]) ** 2).mean())
        # [PC] end for;  clear the rollout storage
        rollout = []
    env.close()
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

