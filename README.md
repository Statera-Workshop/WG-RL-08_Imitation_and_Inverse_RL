# WG-RL-08 Imitation_and_Inverse_RL

> Reinforcement-learning working group (Statera-Workshop) · Book:  · Environments: FrozenLake, MountainCar, MountainCarContinuous

Behavioral cloning, DAgger, inverse RL, adversarial imitation and learning from demonstrations.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| H01 | Behavioral Cloning | - → supervised learning on expert (s, a) | [FrozenLake](FrozenLake/H01_BC.py)<br>[MountainCarContinuous](MountainCarContinuous/H01_BC.py) | Done | H-03, H-11 | V30 06_01 |
| H02 | BC with Q-filter (DDPG) | F09 → demo memory + λ_PG·PG + λ_BC·BC(Q-filter) | [MountainCarContinuous](MountainCarContinuous/H02_BC_Q_filter.py) | Done | H-03.52.1, F(Gym)-06 | V30 06_06 |
| H03 | BC with TD3 | H02 (F10) → TD3 + behavior-cloning term | [MountainCarContinuous](MountainCarContinuous/H03_BC_TD3.py) | Done | H-03.53.2 | V30 06_06 |
| H04 | DAgger | H01 → expert labels on states visited by the learner | [FrozenLake](FrozenLake/H04_DAgger.py)<br>[MountainCarContinuous](MountainCarContinuous/H04_DAgger.py) | Done | H-06, H-12 | V30 06_02 |
| H05 | MaxEnt IRL | - → maximum-entropy reward inference | [FrozenLake](FrozenLake/H05_MaxEnt_IRL.py) | Done | H-05, H-13 | V30 06_03 |
| H06 | MCE IRL | H05 → maximum causal entropy | [FrozenLake](FrozenLake/H06_MCE_IRL.py) | Done | H-14 | V30 06_03 |
| H07 | Relative-Entropy IRL | H05 → model-free, relative to a baseline policy | [FrozenLake](FrozenLake/H07_RelEnt_IRL.py) | Done | H-15 | V30 06_03 |
| H08 | GAIL | H01 → adversarial imitation, discriminator as reward | [MountainCarContinuous](MountainCarContinuous/H08_GAIL.py) | Done | H-07, H-16 | V30 06_04 |
| H09 | AIRL | H08 → disentangled reward discriminator | [MountainCarContinuous](MountainCarContinuous/H09_AIRL.py) | Done | H-17 | V30 06_04 |
| H10 | EAIRL | H09 → AIRL with empowerment regularization | planned: MountainCarCont | Planned | H-18 | V30 06_04 |
| H11 | VAIL | H08 → variational information bottleneck in the discriminator | [MountainCarContinuous](MountainCarContinuous/H11_VAIL.py) | Done | H-19 | V30 06_04 |
| H12 | VAIRL | H09 → AIRL + variational bottleneck | [MountainCarContinuous](MountainCarContinuous/H12_VAIRL.py) | Done | H-20 | V30 06_04 |
| H13 | SQIL | E04 / F12 → soft Q-learning with reward 1 for demonstrations | [MountainCar](MountainCar/H13_SQIL.py) | Done | H-21 | V30 06_04 |
| H14 | DDPGfD | F15 → permanent demonstrations + pretraining + L2 + λ3 priorities | [MountainCarContinuous](MountainCarContinuous/H14_DDPGfD.py) | Done | H-04.55.2, H-23, F(Gym)-07 | V30 06_06 |
| H15 | TD3fD | F10 → TD3 + demonstration components | [MountainCarContinuous](MountainCarContinuous/H15_TD3fD.py) | Done | H-24 | V30 06_06 |
| H16 | DQfD | E15 → demonstrations + pretraining + margin loss + L2 | [MountainCar](MountainCar/H16_DQN_fD.py) | Done | H-25 | V30 06_06 |
| H17 | Rainbow from Demonstrations | E14 → Rainbow + demonstration components | [MountainCar](MountainCar/H17_Rainbow_fD.py) | Done | H-26 | V30 06_06 |
| H18 | Goal-Conditioned Imitation | H01 → goal input + hindsight relabeling | planned: FrozenLake | Planned | H-08 | V30 06_05 |

16 of 18 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| AIRL_MountainCarContinuous | 5 | 0/5 | - | -79.049 | - |
| BC_FrozenLake | 5 | 5/5 | 99 | 1.000 | - |
| BC_MountainCarContinuous | 5 | 5/5 | 99 | 92.249 | - |
| BC_Q_filter_MountainCarContinuous | 5 | 5/5 | 99 | 92.498 | - |
| BC_TD3_MountainCarContinuous | 5 | 5/5 | 99 | 91.697 | - |
| DAgger_FrozenLake | 5 | 5/5 | 99 | 1.000 | - |
| DAgger_MountainCarContinuous | 5 | 5/5 | 99 | 92.078 | - |
| DDPGfD_MountainCarContinuous | 5 | 5/5 | 101 | 93.020 | - |
| DQN_fD_MountainCar | 5 | 0/5 | - | -126.450 | - |
| GAIL_MountainCarContinuous | 5 | 0/5 | - | -70.725 | - |
| MCE_IRL_FrozenLake | 5 | 5/5 | 99 | 1.000 | - |
| MaxEnt_IRL_FrozenLake | 5 | 5/5 | 99 | 1.000 | - |
| Rainbow_fD_MountainCar | 5 | 5/5 | 541 | -115.682 | - |
| RelEnt_IRL_FrozenLake | 5 | 5/5 | 99 | 1.000 | - |
| SQIL_MountainCar | 5 | 0/5 | - | -196.334 | - |
| TD3fD_MountainCarContinuous | 5 | 5/5 | 107 | 42.677 | - |
| VAIL_MountainCarContinuous | 5 | 0/5 | - | -83.562 | - |
| VAIRL_MountainCarContinuous | 5 | 0/5 | - | -83.099 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-08_Imitation_and_Inverse_RL
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### H01 Behavioral Cloning

Parent: - · Change: supervised learning on expert (s, a)

```text
Input  : policy π_θ (Categorical for discrete actions, deterministic tanh output for continuous actions)
Parameters : expert episodes N_E, epochs E, minibatch size |B|, learning rate α
Expert π*: FrozenLake → optimal policy from value iteration;  MountainCarContinuous → velocity rule (push in the direction of the velocity)
D ← {(s, a*)} from N_E expert episodes
for epoch = 1, E do
    for each minibatch B ⊂ D do
        L ← cross-entropy(π_θ(· | s), a*)  (discrete)   or   ‖π_θ(s) − a*‖²  (continuous)
        θ ← θ − α ∇_θ L
    end for
end for
Run π_θ for 100 episodes; the judgment uses their mean return
```

### H02 BC with Q-filter (DDPG)

Parent: F09 · Change: demo memory + λ_PG·PG + λ_BC·BC(Q-filter)

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : α_θ, α_φ, τ, γ, |B|, λ_PG, λ_BC, demo batch size |B_D|   ◀
Initialize replay memory D to capacity N
Initialize the demo memory D_demo with demonstrations (s, a, r, s', d)   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                Sample a demo minibatch B_D = {(s_D, a_D)} from D_demo   ◀
                y ← r + γ (1 − d) Q(s', μ(s'; θ_targ); φ_targ)
                Reset gradients dθ, dφ ← 0
                Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²
                Update the actor by a gradient descent step on λ_PG L_PG + λ_BC L_BC   ◀
                    L_PG = − (1/|B|) Σ Q(s, μ(s; θ); φ)
                    L_BC = (1/N_f) Σ ‖μ(s_D; θ) − a_D‖² · 1[Q(s_D, a_D; φ) > Q(s_D, μ(s_D; θ); φ)]   (Q-filter, N_f = kept samples)
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
            end for
        end if
    end for
end for
```

### H03 BC with TD3

Parent: H02 (F10) · Change: TD3 + behavior-cloning term

```text
Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)   ◀
Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i   ◀
Parameters : TD3 parameters + BC weight α_BC, demo batch size |B_D|   ◀
Initialize replay memory D to capacity N
Initialize the demo memory D_demo with expert demonstrations   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Exploration noise ε ~ N(0, σ_explore)   (Gaussian)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + ε, a_low, a_high)   ◀
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                Sample a demo minibatch B_D = {(s_D, a_D)} from D_demo   ◀
                ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)   ◀
                Reset gradients dθ, dφ_1, dφ_2 ← 0   ◀
                Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2   ◀
                if total_step mod d = 0 then   ◀
                    Update the actor on − λ mean Q_1(s, μ(s; θ)) + mean ‖μ(s_D; θ) − a_D‖²,   λ = α_BC / mean |Q_1(s, μ(s))|   ◀
                    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
                end if   ◀
            end for
        end if
    end for
end for
```

### H04 DAgger

Parent: H01 · Change: expert labels on states visited by the learner

```text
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
```

### H05 MaxEnt IRL

Parent: - · Change: maximum-entropy reward inference

```text
Input  : MDP model p (FrozenLake env.unwrapped.P), one-hot state features f(s), expert demonstrations D_E
Parameters : horizon T, learning rate η, iterations K
μ_E ← mean state-visitation counts of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)
for k = 1, K do
    Backward pass (log domain): Q_t(s, a) = r_θ(s) + log Σ_{s'} p(s' | s, a) Z_{t+1}(s'),  Z_t(s) = Σ_a exp Q_t(s, a),  π_t(a | s) = exp Q_t(s, a) / Z_t(s)
    Forward pass: D_0 = start distribution,  D_{t+1}(s') = Σ_{s, a} D_t(s) π_t(a | s) p(s' | s, a),   μ_θ = Σ_t D_t
    θ ← θ + η (μ_E − μ_θ)
end for
Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes
```

### H06 MCE IRL

Parent: H05 · Change: maximum causal entropy

```text
Input  : MDP model p (FrozenLake env.unwrapped.P), one-hot state features f(s), expert demonstrations D_E
Parameters : discount γ, learning rate η, iterations K   ◀
μ_E ← discounted state visitation of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)   ◀
for k = 1, K do
    Soft value iteration: Q(s, a) = r_θ(s) + γ Σ_{s'} p(s' | s, a) V(s'),  V(s) = log Σ_a exp Q(s, a),  π(a | s) = exp(Q(s, a) − V(s))   ◀
    Discounted visitation under π: μ_θ = Σ_t γ^t D_t,  D_{t+1}(s') = Σ_{s, a} D_t(s) π(a | s) p(s' | s, a)   ◀
    θ ← θ + η (μ_E − μ_θ)
end for
Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes
```

### H07 Relative-Entropy IRL

Parent: H05 · Change: model-free, relative to a baseline policy

```text
Input  : one-hot state features f(s), expert demonstrations D_E, trajectories of a baseline policy (no model needed for learning)   ◀
Parameters : number of baseline trajectories N, learning rate η, L1 weight λ, iterations K   ◀
f_E ← mean feature counts of D_E;  sample N trajectories τ_i with the uniform random policy;  θ ← 0   ◀
for k = 1, K do
    w_i ∝ exp(θᵀ f(τ_i))   (importance weights; the uniform baseline policy cancels)   ◀
    f̂_θ ← Σ_i w_i f(τ_i)   ◀
    θ ← θ + η (f_E − f̂_θ − λ sign(θ))   ◀
end for
Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes
```

### H08 GAIL

Parent: H01 · Change: adversarial imitation, discriminator as reward

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + discriminator learning rate, discriminator steps K_D   ◀
D_E ← expert demonstrations (velocity rule)   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    Update the discriminator D(s, a) for K_D steps: maximize mean_{D_E} log D + mean_{rollout} log(1 − D)   ◀
    r_t ← −log(1 − D(s_t, a_t));  then GAE: Â_t, R̂_t;  π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
```

### H09 AIRL

Parent: H08 · Change: disentangled reward discriminator

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + discriminator learning rate, discriminator steps K_D   ◀
D_E ← expert demonstrations (velocity rule)   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    Update the discriminator for K_D steps (same objective) with D = exp(f) / (exp(f) + π(a | s)),   ◀
        f(s, a, s') = g(s) + γ h(s') − h(s)
    r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t);  then GAE: Â_t, R̂_t;  π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
```

### H11 VAIL

Parent: H08 · Change: variational information bottleneck in the discriminator

```text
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
    Update encoder E(z | s, a) and D(z) for K_D steps: minimize BCE + β (mean KL(E(z | s, a) ‖ N(0, I)) − I_c),   ◀
        then β ← max(0, β + α_β (KL − I_c))   (variational information bottleneck)
    r_t ← −log(1 − D(μ_E(s_t, a_t)));  then GAE: Â_t, R̂_t;  π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
```

### H12 VAIRL

Parent: H09 · Change: AIRL + variational bottleneck

```text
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
```

### H13 SQIL

Parent: E04 / F12 · Change: soft Q-learning with reward 1 for demonstrations

```text
Input  : soft Q-network Q(s, a; θ);  policy π(a | s) ∝ exp(Q(s, a) / α)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : temperature α, γ, batch |B| (half demonstrations, half agent), learning rate   ◀
Initialize D_demo with expert transitions (reward set to 1) and an empty agent buffer D_agent   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        Sample a_t ~ softmax(Q(s_t, ·; θ) / α)   ◀
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, 0, s_{t+1}, d_t) in D_agent   (the environment reward is replaced by 0)   ◀
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample |B|/2 transitions from D_demo and |B|/2 from D_agent   ◀
                y ← r + γ (1 − d) α log Σ_a' exp(Q(s', a'; θ_targ) / α)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
            end for
        end if
    end for
end for
```

### H14 DDPGfD

Parent: F15 · Change: permanent demonstrations + pretraining + L2 + λ3 priorities

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p, ε_D, λ_2 (L2), λ_3 (actor priority)   ◀
Initialize prioritized replay memory D to capacity N and an n-step deque of length n   ◀
Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for k = 1, pretrain_steps do: update the networks on demonstrations only   (update block below)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s ← s'
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i   ◀
                y ← G + γ^k (1 − d) Q(s_{+k}, μ(s_{+k}; θ_targ); φ_targ)   ◀
                Reset gradients dθ, dφ ← 0
                Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)² + λ_2 ‖φ‖²   ◀
                Update the actor on − (1/|B|) Σ_j w_j Q(s_j, μ(s_j; θ); φ) + λ_2 ‖θ‖²   ◀
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
                p_j ← δ_j² + λ_3 Q(s_j, μ(s_j; θ); φ)² + ε_p + ε_D [j is a demonstration]   ◀
            end for
        end if
    end for
end for
```

### H15 TD3fD

Parent: F10 · Change: TD3 + demonstration components

```text
Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)   ◀
Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i   ◀
Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p, ε_D, λ_2 (L2), λ_3 (actor priority)   ◀
Initialize prioritized replay memory D to capacity N and an n-step deque of length n   ◀
Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Exploration noise ε ~ N(0, σ_explore)   (Gaussian)   ◀
for k = 1, pretrain_steps do: update the networks on demonstrations only   (update block below)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + ε, a_low, a_high)   ◀
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s ← s'
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i   ◀
                ã ← clip(μ(s_{+k}; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← G + γ^k (1 − d) min_i Q_i(s_{+k}, ã; φ_targ,i)   ◀
                Reset gradients dθ, dφ_1, dφ_2 ← 0   ◀
                Update both critics on (1/|B|) Σ_j w_j (Q_i(s_j, a_j; φ_i) − y_j)² + λ_2 ‖φ_i‖²   ◀
                if total_step mod d = 0 then   ◀
                    Update the actor on − (1/|B|) Σ_j w_j Q_1(s_j, μ(s_j; θ); φ_1) + λ_2 ‖θ‖²   ◀
                    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
                end if   ◀
                p_j ← δ_j² + λ_3 Q(s_j, μ(s_j; θ); φ)² + ε_p + ε_D [j is a demonstration]   ◀
            end for
        end if
    end for
end for
```

### H16 DQfD

Parent: E15 · Change: demonstrations + pretraining + margin loss + L2

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, n, α_p, β_0, ε_p, ε_D, λ_E (margin loss), margin, λ_2 (L2)   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
Initialize an n-step deque of length n   ◀
for k = 1, pretrain_steps do: update the network on demonstrations only   (update block below)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s_t ← s_{t+1}
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α   ◀
                w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)   ◀
                y ← G + γ^k (1 − d) max_a' Q(s_{+k}, a'; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (1/|B|) Σ_j w_j (y_j − Q(s_j, a_j; θ))² + λ_E J_E + λ_2 ‖θ‖²   ◀
                    J_E = max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E) on demonstration samples,  l(a_E, a) = margin if a ≠ a_E else 0
                p_j ← ℓ_j + ε_p + ε_D [j is a demonstration]   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### H17 Rainbow from Demonstrations

Parent: E14 · Change: Rainbow + demonstration components

```text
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
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
