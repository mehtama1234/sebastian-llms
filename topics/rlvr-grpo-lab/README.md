# Project 2 — From-Scratch RLVR / GRPO & Real Test-Time Scaling Lab

A self-contained, pure-NumPy implementation of **Reinforcement Learning with Verifiable Rewards (RLVR)** — covering **GRPO**, **Dr. GRPO**, **DAPO**, the **Schulman $k_3$ KL estimator**, **reward-hacking diagnostics**, and a **zero-oracle-leakage Test-Time Scaling (TTS) & Verifier Stack** with real accuracy-vs-compute Pareto frontiers.

## Why This Lane Exists

In [`topics/llm-developments-2026/`](../llm-developments-2026/), verifier and meta-verifier concepts are illustrated with simulated near-oracle attempts. This lab complements those notes (and [`blog/deepseek/deepseek-illustrated.html`](../../blog/deepseek/deepseek-illustrated.html)) with a **real verifiable execution substrate**, **exact analytical backpropagation** through a compact autoregressive neural policy, and **zero coin-flip cheating** in test-time scaling.

## Mathematical Core

### 1. Group-Relative Advantage Estimation
Given a prompt $x$ and a group of $G$ rollouts $\{y_i\}_{i=1}^G$ with verifiable rewards $\{r_i\}_{i=1}^G$:
- **Standard GRPO**:
  $$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \varepsilon}$$
  with per-sequence length normalization $\frac{1}{|y_i|}$.
- **Dr. GRPO** (removes difficulty std-division bias and response-length bias):
  $$A_i = r_i - \text{mean}(r)$$
  with constant denominator $\frac{1}{L_{\max}}$ per sequence.
- **DAPO**:
  - **Clip-Higher** asymmetric clipping: $\text{clip}(\rho_{i,t}, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ with $\epsilon_{\text{high}} > \epsilon_{\text{low}}$ (e.g., `0.2` vs `0.28`) to prevent entropy collapse.
  - **Token-level loss**: $\frac{1}{\sum_i |y_i|} \sum_{i,t} \ell_{i,t}$.
  - **Dynamic sampling**: filters out zero-variance groups ($\text{std}(r) = 0$) that contribute zero policy gradient signal.
  - **Overlong reward shaping**: soft linear penalty as sequence length approaches $L_{\max}$.

### 2. Schulman $k_3$ Unbiased Non-Negative KL Penalty
For $\Delta = \log \pi_{\text{ref}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$:
$$\text{KL}_{k_3}(\pi_\theta \| \pi_{\text{ref}}) = e^{\Delta} - \Delta - 1 \ge 0, \qquad \frac{\partial \text{KL}_{k_3}}{\partial \log \pi_\theta} = 1 - e^{\Delta}$$

### 3. Reward Hacking Diagnostics
`CountdownEnv` exposes both a strict verifiable exact-match reward (`reward_mode="verifiable"`, $r \in \{0, 1\}$) and an un-gated shaped proxy reward (`reward_mode="proxy_hacking"`). Training under `proxy_hacking` genuinely drives proxy reward and response length upward while exact-match accuracy collapses, triggering `RewardHackingDetector`.

### 4. Real Test-Time Scaling & Zero-Oracle-Leakage Verifier Stack
- **`extract_candidate_features`** inspects only structural/execution validity, operand coverage, token log-probs, entropy, and repetition — **never reading `problem.target`** (verified by unit tests).
- **`CalibratedVerifier`**: L2-regularized logistic regression + post-hoc temperature scaling fitted strictly on held-out `val` rollouts, reporting **ECE** and **Brier score**.
- **`MetaVerifier`**: audits `CalibratedVerifier` scores for overconfident invalid syntax, structural RPN errors, high-entropy overconfidence, and consensus disagreement, triggering adaptive resampling.
- **Strategies**: `greedy`, `majority_vote`, `verifier_best_of_n`, `meta_verifier_guided`, and `budget_forcing_refine`, evaluated on held-out `test` problems to produce exact non-dominated **Pareto frontiers** (JSON + Markdown).

## Quickstart

```bash
cd topics/rlvr-grpo-lab/code
pytest -q
PYTHONPATH=src python -m rlvr_grpo_lab.cli demo
```

See [`code/README.md`](code/README.md) for full module layout and CLI options.
