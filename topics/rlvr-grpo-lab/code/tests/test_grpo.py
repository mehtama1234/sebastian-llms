from __future__ import annotations

import numpy as np

from rlvr_grpo_lab.env import CountdownEnv
from rlvr_grpo_lab.grpo import (
    GRPOConfig,
    GRPOTrainer,
    apply_overlong_shaping,
    compute_group_advantages,
    compute_grpo_loss_and_grads,
    schulman_k3_kl,
)
from rlvr_grpo_lab.policy import AutoregressivePolicy


def test_group_advantages_grpo_vs_dr_grpo_vs_dapo() -> None:
    rewards = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    adv_grpo = compute_group_advantages(rewards, algorithm="grpo")
    adv_dr = compute_group_advantages(rewards, algorithm="dr_grpo")
    adv_dapo = compute_group_advantages(rewards, algorithm="dapo")

    # Dr. GRPO does NOT divide by std(r)
    assert np.allclose(adv_dr, rewards - 0.25)
    assert np.allclose(adv_grpo, adv_dapo)
    assert not np.allclose(adv_grpo, adv_dr)
    assert np.isclose(np.mean(adv_grpo), 0.0, atol=1e-12)

    # Zero-variance group yields all zeros
    same = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    assert np.allclose(compute_group_advantages(same, algorithm="grpo"), 0.0)
    assert np.allclose(compute_group_advantages(same, algorithm="dr_grpo"), 0.0)


def test_schulman_k3_kl_non_negativity_and_gradient() -> None:
    lp = np.array([-0.5, -1.2, -2.5, -0.1], dtype=np.float64)
    ref_lp = np.array([-0.5, -0.8, -1.0, -1.5], dtype=np.float64)

    kl, d_kl = schulman_k3_kl(lp, ref_lp)
    assert np.all(kl >= -1e-15)
    assert np.isclose(kl[0], 0.0, atol=1e-15)
    assert np.isclose(d_kl[0], 0.0, atol=1e-15)

    # Finite-difference check on d(kl)/d(lp)
    eps = 1e-6
    num_d = (schulman_k3_kl(lp + eps, ref_lp)[0] - schulman_k3_kl(lp - eps, ref_lp)[0]) / (2.0 * eps)
    assert np.allclose(d_kl, num_d, rtol=1e-6, atol=1e-7)


def test_asymmetric_clipping_and_length_normalization_variants() -> None:
    # Single token where ratio = 1.25 > 1 + 0.20 (clipped under symmetric 0.2)
    # but < 1 + 0.28 (UNCLIPPED under DAPO clip_high=0.28!)
    old_lp = np.array([[-1.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    lp = np.array([[-1.0 + np.log(1.25), -1.0], [-1.0 + np.log(1.25), 0.0]], dtype=np.float64)
    ref_lp = old_lp.copy()
    adv = np.array([1.0, 1.0], dtype=np.float64)
    mask = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    cfg_sym = GRPOConfig(algorithm="grpo", clip_low=0.2, clip_high=0.2, kl_coef=0.0, entropy_coef=0.0, max_len=4)
    cfg_dapo = GRPOConfig(algorithm="dapo", clip_low=0.2, clip_high=0.28, kl_coef=0.0, entropy_coef=0.0, max_len=4)
    cfg_dr = GRPOConfig(algorithm="dr_grpo", clip_low=0.2, clip_high=0.28, kl_coef=0.0, entropy_coef=0.0, max_len=4)

    loss_sym, d_sym, _, info_sym = compute_grpo_loss_and_grads(lp, old_lp, ref_lp, adv, mask, cfg_sym)
    loss_dapo, d_dapo, _, info_dapo = compute_grpo_loss_and_grads(lp, old_lp, ref_lp, adv, mask, cfg_dapo)
    loss_dr, d_dr, _, _ = compute_grpo_loss_and_grads(lp, old_lp, ref_lp, adv, mask, cfg_dr)

    # Under symmetric clip_high=0.2, ratio 1.25 with A>0 is clipped -> zero grad on token (0,0)
    assert info_sym["clip_fraction"] > 0.0
    assert np.isclose(d_sym[0, 0], 0.0)
    # Under DAPO clip_high=0.28, ratio 1.25 is unclipped -> non-zero grad!
    assert info_dapo["clip_fraction"] == 0.0
    assert d_dapo[0, 0] < 0.0
    # Normalization differs between dapo (1/total_tokens = 1/3) and dr_grpo (1/(max_len*n_seqs) = 1/8)
    assert not np.isclose(loss_dapo, loss_dr)
    assert not np.isclose(d_dapo[0, 0], d_dr[0, 0])


def test_grpo_loss_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(31)
    b, t = 4, 5
    old_lp = -rng.uniform(0.5, 2.0, size=(b, t))
    # Perturb slightly away from exact clip boundaries so derivative is well-defined
    lp = old_lp + rng.uniform(-0.12, 0.12, size=(b, t))
    ref_lp = old_lp + rng.uniform(-0.2, 0.2, size=(b, t))
    adv = np.array([1.2, -0.8, 0.5, -0.9], dtype=np.float64)
    mask = np.array(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0],
        ],
        dtype=np.float64,
    )
    ent = rng.uniform(0.3, 1.5, size=(b, t))

    for algo in ("grpo", "dr_grpo", "dapo"):
        cfg = GRPOConfig(
            algorithm=algo,  # type: ignore[arg-type]
            clip_low=0.2,
            clip_high=0.28,
            kl_coef=0.05,
            entropy_coef=0.02,
            max_len=t,
        )
        _, d_lp, d_ent, _ = compute_grpo_loss_and_grads(lp, old_lp, ref_lp, adv, mask, cfg, entropies=ent)
        assert d_ent is not None

        eps = 1e-6
        num_d_lp = np.zeros_like(lp)
        for i in range(b):
            for j in range(t):
                lp_p = lp.copy()
                lp_m = lp.copy()
                lp_p[i, j] += eps
                lp_m[i, j] -= eps
                l_p = compute_grpo_loss_and_grads(lp_p, old_lp, ref_lp, adv, mask, cfg, entropies=ent)[0]
                l_m = compute_grpo_loss_and_grads(lp_m, old_lp, ref_lp, adv, mask, cfg, entropies=ent)[0]
                num_d_lp[i, j] = (l_p - l_m) / (2.0 * eps)

        rel_err = np.linalg.norm(d_lp - num_d_lp) / (np.linalg.norm(d_lp) + np.linalg.norm(num_d_lp) + 1e-12)
        assert rel_err < 1e-5, f"Finite-diff mismatch for {algo}: rel_err={rel_err}"


def test_overlong_shaping_penalizes_long_responses() -> None:
    rewards = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    lengths = np.array([4.0, 7.0, 8.0], dtype=np.float64)
    shaped = apply_overlong_shaping(rewards, lengths, max_len=8, buffer=2, penalty_coef=0.4)
    assert np.isclose(shaped[0], 1.0)
    assert np.isclose(shaped[1], 0.8)
    assert np.isclose(shaped[2], 0.6)


def test_end_to_end_grpo_training_improves_exact_accuracy_and_detects_reward_hacking() -> None:
    from rlvr_grpo_lab.policy import sft_warm_start

    env = CountdownEnv(num_operands=3, n_train=24, n_val=10, n_test=10, seed=42)

    # 1) Verifiable RLVR training improves exact accuracy after brief cold-start SFT on train split
    policy_verif = AutoregressivePolicy(env.vocab, hidden_dim=32, seed=42)
    sft_warm_start(policy_verif, env.train_problems[:8], max_len=6, steps=8, lr=1.5e-2)
    cfg_verif = GRPOConfig(
        algorithm="dapo",
        group_size=8,
        clip_low=0.2,
        clip_high=0.28,
        dynamic_sampling=True,
        kl_coef=0.02,
        entropy_coef=0.01,
        learning_rate=1.2e-2,
        batch_prompts=8,
        steps=24,
        max_len=6,
        seed=42,
    )
    trainer_verif = GRPOTrainer(env=env, policy=policy_verif, config=cfg_verif)
    res_verif = trainer_verif.train()
    early_acc = float(np.mean([m.mean_true_accuracy for m in res_verif.history[:4]]))
    late_acc = float(np.mean([m.mean_true_accuracy for m in res_verif.history[-4:]]))
    assert late_acc > early_acc + 0.05, (
        f"Expected verifiable RLVR to improve accuracy ({early_acc:.3f} -> {late_acc:.3f})"
    )

    # 2) Proxy-hacking training triggers RewardHackingDetector
    policy_hack = AutoregressivePolicy(env.vocab, hidden_dim=32, seed=42)
    sft_warm_start(policy_hack, env.train_problems[:8], max_len=8, steps=8, lr=1.5e-2)
    cfg_hack = GRPOConfig(
        algorithm="grpo",
        group_size=8,
        clip_low=0.2,
        clip_high=0.2,
        kl_coef=0.005,
        entropy_coef=0.0,
        learning_rate=1.5e-2,
        batch_prompts=8,
        steps=24,
        max_len=8,
        reward_mode="proxy_hacking",
        seed=42,
    )
    trainer_hack = GRPOTrainer(env=env, policy=policy_hack, config=cfg_hack)
    res_hack = trainer_hack.train()
    assert res_hack.hacking_report.hacking_detected is True
    assert res_hack.hacking_report.proxy_gain > 0.05


def test_schulman_k3_kl_small_delta_no_cancellation() -> None:
    deltas = np.array([1e-8, -1e-8, 1e-12, 0.0], dtype=np.float64)
    lp = np.full_like(deltas, -1.25)
    ref_lp = lp + deltas

    kl, d_kl = schulman_k3_kl(lp, ref_lp)
    assert np.all(np.isfinite(kl))
    assert np.all(kl >= 0.0), f"Expected strict non-negativity, got {kl}"
    assert kl[0] > 0.0 and np.isclose(kl[0], 0.5e-16, rtol=1e-4)
    assert kl[1] > 0.0 and np.isclose(kl[1], 0.5e-16, rtol=1e-4)
    assert kl[3] == 0.0
    assert np.allclose(d_kl, -np.expm1(deltas), rtol=1e-12, atol=1e-15)
    assert d_kl[3] == 0.0


def test_dynamic_sampling_skip_step_logs_positive_entropy() -> None:
    env = CountdownEnv(num_operands=3, n_train=12, n_val=4, n_test=4, seed=19)
    policy = AutoregressivePolicy(env.vocab, hidden_dim=16, seed=19)
    # group_size=1 guarantees std == 0.0 for every group, so dynamic_sampling skips all groups.
    cfg = GRPOConfig(
        algorithm="dapo",
        group_size=1,
        dynamic_sampling=True,
        batch_prompts=4,
        steps=4,
        max_len=6,
        seed=19,
    )
    trainer = GRPOTrainer(env=env, policy=policy, config=cfg)
    result = trainer.train()

    assert len(result.history) == 4
    for m in result.history:
        assert m.active_groups == 0
        assert m.zero_var_group_fraction == 1.0
        assert m.policy_entropy > 0.5, f"Expected real policy entropy on skip step, got {m.policy_entropy}"
    assert result.hacking_report.entropy_collapsed is False
    assert result.hacking_report.hacking_detected is False

