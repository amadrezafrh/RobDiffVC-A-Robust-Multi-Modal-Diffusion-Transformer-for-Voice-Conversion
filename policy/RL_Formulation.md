## Problem: Dynamic Classifier-Free Guidance (CFG) Scheduling

We formulate per‑step CFG strength selection during diffusion sampling as a finite‑horizon Markov Decision Process (MDP).

## MDP Definition

- **Time horizon**: \(T = N_{steps}\) (e.g., 16–64 diffusion steps).
- **State space** \(\mathcal{S}\): per‑step summary features derived from the conditional and unconditional velocity predictions.
- **Action space** \(\mathcal{A}\): per‑path CFG strengths chosen from discrete bins at each step.
- **Transition** \(P\): deterministic advance of the ODE state by one solver step given the chosen strengths.
- **Reward** \(R\): episode‑end scalar combining speaker similarity objectives (primary) with optional intelligibility proxies (secondary).
- **Discount** \(\gamma\): 1.0 (episodic, reward at terminal step).

## State (Observation) \(s_t\)

At step \(t \in \{0,\dots,T-1\}\), we compute velocity predictions with stacked conditional/unconditional passes:

- \(v_c\): conditional velocity
- \(v_{u}^{(k)}\): unconditional velocity for path \(k \in \{1,\dots,K\}\)

We expose compact, numerically stable summaries per batch/time/channel:

- **Progress**: \(t/T\)
- **Conditional stats**: \(\mathrm{mean}(v_c),\ \|v_c\|_2\)
- **Unconditional stats** (for each path \(k\)):
  - \(\mathrm{mean}(v_{u}^{(k)}),\ \|v_{u}^{(k)}\|_2\)

Optional extensions (kept off by default):
- Differences: \(\mathrm{mean}(|v_c - v_{u}^{(k)}|),\ \|v_c - v_{u}^{(k)}\|_2\)
- Current state energy summaries of \(x_t\) (mean/std) to detect instability.

This yields a low‑dimensional observation vector stable across utterances and models.

## Action \(a_t\)

We have \(K\) unconditional paths (e.g., K=2). At each step we select strengths \(a_t = (\alpha_t^{(1)}, \dots, \alpha_t^{(K)})\) from discrete bins:

- **Action space**: MultiDiscrete of length \(K\) with bins \(\mathcal{B} = \{b_1,\dots,b_M\}\) (e.g., \(\{0.0, 0.2, 0.4, 0.6, 0.8\}\)).
- **Constraint** (optional): \(\sum_k \alpha_t^{(k)} \leq S_{max}\) (e.g., 1.2), enforced by proportional rescaling.

## Transition (ODE Step)

Given strengths \(\alpha_t^{(k)}\), we combine velocities per generalized CFG:
\[
\tilde v_t \;=\; \left(1 + \sum_{k=1}^{K} \alpha_t^{(k)}\right) v_c \;-
\sum_{k=1}^{K} \alpha_t^{(k)} v_{u}^{(k)}.
\]
Then advance the sampler state with the chosen solver (Euler/Midpoint/RK4):
\[ x_{t+1} = x_t + \Delta t\; f(t, x_t) \quad \text{with} \quad f(t, x_t)=\tilde v_t. \]
All forwards are executed under no‑grad to avoid graph accumulation.

## Episode Initialization and Termination

- Construct prompt+source features (units, mel, optional ECAPA) and masks.
- Initialize \(x_0 \sim \mathcal{N}(0, I)\) and time grid \(\{t_i\}_{i=0}^T\).
- After \(T\) steps, inject prompt frames and decode mel with the vocoder to a waveform.

## Reward \(R\)

Terminal reward combines primary speaker objectives with optional intelligibility/quality proxies:
\[
R = w_{pr} \cdot \mathrm{sim}(\text{prompt}, \text{result})
\; + \; w_{src} \cdot \big(1 - \mathrm{sim}(\text{source}, \text{result})\big)
\; - \; w_{wer} \cdot \mathrm{WER}(\text{source}, \text{result})
\; + \; w_{f0} \cdot \rho_{f0}(\text{source}, \text{result}).
\]
- \(\mathrm{sim}\): ECAPA cosine similarity.
- \(\mathrm{WER}\): ASR transcription WER (optional).
- \(\rho_{f0}\): F0 correlation on voiced frames (optional).
- Clamp to \([R_{min}, R_{max}]\) for stability.

By default we emphasize speaker objectives (set weights in `configs/rl.yaml`). A simpler alternative is \(R = \mathrm{sim}(pr,res) - \mathrm{sim}(src,res)\).

## Policy & Learning

- **Algorithm**: PPO (on‑policy), with MultiDiscrete actions.
- **Policy**: MLP over the observation vector; outputs categorical distributions per path.
- **Rollouts**: horizon \(T\) per episode; `n_steps` controls PPO rollout length.
- **No gradients** through the acoustic model or vocoder; learning only in the RL policy.

## Baselines & Ablations

- Static schedules: constant strengths; front‑loaded, back‑loaded, linear anneal.
- Greedy/local heuristics: schedule based on velocity alignment metrics per step.
- Number of paths \(K\): increase to explore additional unconditional drops.

## Metrics (Evaluation)

- Speaker similarity: \(\mathrm{sim}(pr,res),\ \mathrm{sim}(src,res)\)
- Intelligibility: WER (ASR), optional ASR confidence.
- Prosody: F0 correlation and RMSE on voiced frames.
- No‑reference quality: (optional) DNSMOS/UTMOS/MOSNet if needed.

## Practical Notes

- **Memory**: all model calls under `torch.no_grad()`. Sequence length capped by `max_seconds`.
- **Device**: single device specified at `rl.train.device` used uniformly for model, env, and vocoder.
- **Logging**: SB3 stdout/CSV logs under `outputs/rl/sb3/`; save audio to `outputs/rl/tmp_full.wav` at episode end; optional per‑episode info includes speaker sims and reward.
- **Reproducibility**: set `rl.train.seed`; save `sb3.zip` and config snapshot.

## Configuration Hooks

- `rl.action.bins`, `rl.action.max_total` → action discretization & cap.
- `rl.sampler.steps`, `rl.sampler.max_seconds` → compute/memory trade‑off.
- `rl.unconditional_paths` → which modalities to drop for each path.
- `rl.reward.*` → weights and clamps.
- `rl.train.*` → PPO device, timesteps, rollout steps, batch size.

## Future Extensions

- Continuous actions (Box) with tanh/Beta squashing.
- Learnable action priors conditioned on progress \(t/T\).
- Multi‑objective scalarization and/or Pareto selection.
- Curriculum over steps (start with smaller \(T\), grow). 