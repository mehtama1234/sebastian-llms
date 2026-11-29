from __future__ import annotations

import numpy as np

from rlvr_grpo_lab.env import CountdownEnv
from rlvr_grpo_lab.policy import AdamOptimizer, AutoregressivePolicy, encode_step_features


def test_policy_probabilities_entropy_and_clone_independence() -> None:
    env = CountdownEnv(num_operands=3, n_train=10, n_val=4, n_test=4, seed=11)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=24, seed=11)

    feat = encode_step_features(env.train_problems[0], [], env.vocab, max_len=6)
    _, log_probs, probs = policy.forward_step(feat)

    assert np.isclose(np.sum(probs), 1.0, atol=1e-12)
    assert np.allclose(np.exp(log_probs), probs, atol=1e-12)

    entropy = float(-np.sum(probs * log_probs))
    assert 0.0 <= entropy <= np.log(env.vocab.vocab_size) + 1e-12

    cloned = policy.clone()
    cloned.params["W1"] += 1.5
    assert not np.allclose(policy.params["W1"], cloned.params["W1"])


def test_policy_analytical_gradients_match_finite_differences() -> None:
    env = CountdownEnv(num_operands=3, n_train=8, n_val=4, n_test=4, seed=19)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=12, seed=19)
    rng = np.random.default_rng(19)

    rollouts = []
    for prob in env.train_problems[:3]:
        rollouts.extend(policy.sample_group(prob, group_size=2, max_len=6, rng=rng))

    lp, ent, mask, cache = policy.evaluate_rollouts(rollouts, max_len=6)

    # Arbitrary smooth scalar objective L = sum(a * log_probs + b * entropies)
    w_lp = rng.normal(size=lp.shape) * mask
    w_ent = rng.normal(size=ent.shape) * mask

    def loss_fn() -> float:
        lp_i, ent_i, _, _ = policy.evaluate_rollouts(rollouts, max_len=6)
        return float(np.sum(w_lp * lp_i + w_ent * ent_i))

    analytic_grads = policy.backward_from_token_grads(cache, w_lp, w_ent)

    eps = 1e-6
    for name, param in policy.params.items():
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(param[idx])
            param[idx] = orig + eps
            l_plus = loss_fn()
            param[idx] = orig - eps
            l_minus = loss_fn()
            param[idx] = orig
            num_grad[idx] = (l_plus - l_minus) / (2.0 * eps)
            it.iternext()

        rel_err = np.linalg.norm(analytic_grads[name] - num_grad) / (
            np.linalg.norm(analytic_grads[name]) + np.linalg.norm(num_grad) + 1e-12
        )
        assert rel_err < 1e-5, f"Gradient mismatch for {name}: rel_err={rel_err}"


def test_adam_decreases_supervised_nll() -> None:
    env = CountdownEnv(num_operands=3, n_train=12, n_val=4, n_test=4, seed=23)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=24, seed=23)
    opt = AdamOptimizer(policy, lr=2e-2, max_grad_norm=2.0)

    # Build gold rollouts from problem solutions
    from rlvr_grpo_lab.policy import Rollout

    gold_rollouts: list[Rollout] = []
    for prob in env.train_problems[:8]:
        feats = []
        prefix: list[int] = []
        for tid in prob.solution_rpn:
            feats.append(encode_step_features(prob, prefix, env.vocab, max_len=6))
            prefix.append(int(tid))
        gold_rollouts.append(
            Rollout(
                problem=prob,
                token_ids=prob.solution_rpn,
                old_log_probs=tuple(0.0 for _ in prob.solution_rpn),
                entropies=tuple(0.0 for _ in prob.solution_rpn),
                features=np.stack(feats, axis=0),
                length=len(prob.solution_rpn),
            )
        )

    def eval_nll() -> float:
        lp, _, mask, _ = policy.evaluate_rollouts(gold_rollouts, max_len=6)
        return float(-np.sum(lp * mask) / np.sum(mask))

    nll_before = eval_nll()
    for _ in range(35):
        lp, _, mask, cache = policy.evaluate_rollouts(gold_rollouts, max_len=6)
        d_lp = -mask / np.sum(mask)
        grads = policy.backward_from_token_grads(cache, d_lp)
        opt.step(grads)
    nll_after = eval_nll()

    assert nll_after < nll_before * 0.5
