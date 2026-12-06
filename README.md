# WG-RL-08 Imitation_and_Inverse_RL

> Reinforcement-learning working group (Statera-Workshop) · Book:  · Environments: MountainCar, MountainCarContinuous

Behavioral cloning, DAgger, inverse RL, adversarial imitation and learning from demonstrations.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| H01 | Behavioral Cloning | - → supervised learning on expert (s, a) | planned: FrozenLake, MountainCarCont | Planned | H-03, H-11 | V30 06_01 |
| H02 | BC with Q-filter (DDPG) | F09 → demo memory + λ_PG·PG + λ_BC·BC(Q-filter) | [MountainCarContinuous](MountainCarContinuous/H02_BC_Q_filter.py) | Done | H-03.52.1, F(Gym)-06 | V30 06_06 |
| H03 | BC with TD3 | H02 (F10) → TD3 + behavior-cloning term | planned: MountainCarCont | Planned | H-03.53.2 | V30 06_06 |
| H04 | DAgger | H01 → expert labels on states visited by the learner | planned: FrozenLake, MountainCarCont | Planned | H-06, H-12 | V30 06_02 |
| H05 | MaxEnt IRL | - → maximum-entropy reward inference | planned: FrozenLake | Planned | H-05, H-13 | V30 06_03 |
| H06 | MCE IRL | H05 → maximum causal entropy | planned: FrozenLake | Planned | H-14 | V30 06_03 |
| H07 | Relative-Entropy IRL | H05 → model-free, relative to a baseline policy | planned: FrozenLake | Planned | H-15 | V30 06_03 |
| H08 | GAIL | H01 → adversarial imitation, discriminator as reward | planned: FrozenLake, MountainCarCont | Planned | H-07, H-16 | V30 06_04 |
| H09 | AIRL | H08 → disentangled reward discriminator | planned: MountainCarCont | Planned | H-17 | V30 06_04 |
| H10 | EAIRL | H09 → AIRL with empowerment regularization | planned: MountainCarCont | Planned | H-18 | V30 06_04 |
| H11 | VAIL | H08 → variational information bottleneck in the discriminator | planned: MountainCarCont | Planned | H-19 | V30 06_04 |
| H12 | VAIRL | H09 → AIRL + variational bottleneck | planned: MountainCarCont | Planned | H-20 | V30 06_04 |
| H13 | SQIL | E04 / F12 → soft Q-learning with reward 1 for demonstrations | planned: MountainCar, MountainCarCont | Planned | H-21 | V30 06_04 |
| H14 | DDPGfD | F15 → permanent demonstrations + pretraining + L2 + λ3 priorities | [MountainCarContinuous](MountainCarContinuous/H14_DDPGfD.py) | Done | H-04.55.2, H-23, F(Gym)-07 | V30 06_06 |
| H15 | TD3fD | F10 → TD3 + demonstration components | [MountainCarContinuous](MountainCarContinuous/H15_TD3fD.py) | Done | H-24 | V30 06_06 |
| H16 | DQfD | E15 → demonstrations + pretraining + margin loss + L2 | [MountainCar](MountainCar/H16_DQN_fD.py) | Done | H-25 | V30 06_06 |
| H17 | Rainbow from Demonstrations | E14 → Rainbow + demonstration components | [MountainCar](MountainCar/H17_Rainbow_fD.py) | Done | H-26 | V30 06_06 |
| H18 | Goal-Conditioned Imitation | H01 → goal input + hindsight relabeling | planned: FrozenLake | Planned | H-08 | V30 06_05 |

5 of 18 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| BC_Q_filter_MountainCarContinuous | 5 | 5/5 | 99 | 92.498 | - |
| DDPGfD_MountainCarContinuous | 5 | 5/5 | 101 | 93.020 | - |
| DQN_fD_MountainCar | 5 | 0/5 | - | -126.450 | - |
| Rainbow_fD_MountainCar | 5 | 5/5 | 541 | -115.682 | - |
| TD3fD_MountainCarContinuous | 5 | 5/5 | 107 | 42.677 | - |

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
