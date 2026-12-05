from __future__ import annotations

import argparse
from pathlib import Path

from rlvr_grpo_lab.env import CountdownEnv, PythonSynthEnv
from rlvr_grpo_lab.grpo import GRPOConfig, GRPOTrainer
from rlvr_grpo_lab.pareto import (
    render_pareto_markdown,
    run_tts_pareto_sweep,
    write_pareto_reports,
)
from rlvr_grpo_lab.policy import AutoregressivePolicy, sft_warm_start
from rlvr_grpo_lab.tts import MetaVerifier, fit_verifier_on_validation


def _cmd_train(args: argparse.Namespace) -> int:
    env = CountdownEnv(
        num_operands=3,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )
    algorithms: list[tuple[str, GRPOConfig]] = [
        (
            "GRPO (verifiable)",
            GRPOConfig(
                algorithm="grpo",
                group_size=args.group_size,
                clip_low=0.2,
                clip_high=0.2,
                kl_coef=0.04,
                learning_rate=1.0e-2,
                steps=args.steps,
                seed=args.seed,
            ),
        ),
        (
            "Dr. GRPO (verifiable)",
            GRPOConfig(
                algorithm="dr_grpo",
                group_size=args.group_size,
                clip_low=0.2,
                clip_high=0.2,
                kl_coef=0.04,
                learning_rate=1.0e-2,
                steps=args.steps,
                seed=args.seed,
            ),
        ),
        (
            "DAPO (verifiable, clip-high + dyn-sample)",
            GRPOConfig(
                algorithm="dapo",
                group_size=args.group_size,
                clip_low=0.2,
                clip_high=0.28,
                dynamic_sampling=True,
                kl_coef=0.02,
                learning_rate=1.0e-2,
                steps=args.steps,
                seed=args.seed,
            ),
        ),
        (
            "GRPO (proxy_hacking demo)",
            GRPOConfig(
                algorithm="grpo",
                group_size=args.group_size,
                clip_low=0.2,
                clip_high=0.2,
                kl_coef=0.005,
                entropy_coef=0.0,
                learning_rate=1.5e-2,
                reward_mode="proxy_hacking",
                steps=args.steps,
                seed=args.seed,
            ),
        ),
    ]

    print("=== RLVR / GRPO / Dr. GRPO / DAPO Training Comparison ===")
    print(
        f"{'Variant':<42} | {'StartAcc':>8} | {'EndAcc':>6} | {'ValAcc':>6} | "
        f"{'MeanLen':>7} | {'KL':>6} | {'Hacking?':>8}"
    )
    print("-" * 102)
    for label, cfg in algorithms:
        policy = AutoregressivePolicy(env.vocab, hidden_dim=32, seed=args.seed)
        sft_warm_start(policy, env.train_problems[:8], max_len=cfg.max_len, steps=6, lr=1.5e-2)
        trainer = GRPOTrainer(env=env, policy=policy, config=cfg)
        result = trainer.train()
        start_acc = result.history[0].mean_true_accuracy if result.history else 0.0
        end_acc = result.history[-1].mean_true_accuracy if result.history else 0.0
        end_len = result.history[-1].mean_response_len if result.history else 0.0
        end_kl = result.history[-1].kl_drift if result.history else 0.0
        hack = "YES" if result.hacking_report.hacking_detected else "no"
        print(
            f"{label:<42} | {start_acc:>8.3f} | {end_acc:>6.3f} | {result.val_exact_accuracy:>6.3f} | "
            f"{end_len:>7.2f} | {end_kl:>6.3f} | {hack:>8}"
        )
    return 0


def _cmd_tts(args: argparse.Namespace) -> int:
    env = CountdownEnv(
        num_operands=3,
        n_train=36,
        n_val=16,
        n_test=20,
        seed=args.seed,
    )
    policy = AutoregressivePolicy(env.vocab, hidden_dim=32, seed=args.seed)
    sft_warm_start(policy, env.train_problems[:8], max_len=8, steps=6, lr=1.5e-2)
    cfg = GRPOConfig(
        algorithm="dapo",
        group_size=8,
        clip_low=0.2,
        clip_high=0.28,
        dynamic_sampling=True,
        kl_coef=0.03,
        learning_rate=1.0e-2,
        steps=args.train_steps,
        seed=args.seed,
    )
    GRPOTrainer(env=env, policy=policy, config=cfg).train()

    verifier, cal_report = fit_verifier_on_validation(
        env=env,
        policy=policy,
        samples_per_problem=8,
        seed=args.seed + 100,
    )
    report = run_tts_pareto_sweep(
        policy=policy,
        env=env,
        verifier=verifier,
        calibration_report=cal_report,
        meta_verifier=MetaVerifier(),
        budgets=(2, 4, 8),
        refine_budgets=((24, 2), (40, 4)),
        seed=args.seed + 200,
    )
    print(render_pareto_markdown(report))
    if args.out_dir:
        json_path, md_path = write_pareto_reports(report, Path(args.out_dir))
        print(f"Wrote Pareto reports: {json_path} and {md_path}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    print("=== Project 2: From-Scratch RLVR / GRPO & Real Test-Time Scaling Lab ===")
    train_ns = argparse.Namespace(
        n_train=32,
        n_val=12,
        n_test=16,
        group_size=6,
        steps=args.steps,
        seed=args.seed,
    )
    _cmd_train(train_ns)

    print("\n=== PythonSynthEnv Verifiable Execution Oracle Check ===")
    py_env = PythonSynthEnv()
    sample_task = py_env.train_tasks[0]  # clamp
    good_code = "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"
    bad_code = "import os\ndef clamp(x, lo, hi):\n    return x\n"
    good_res = py_env.verify(sample_task, good_code)
    bad_res = py_env.verify(sample_task, bad_code)
    print(
        f"Task `{sample_task.func_name}`: good exact_match={good_res.exact_match} "
        f"(hidden {good_res.metadata['hidden_passed']}/{good_res.metadata['hidden_total']}), "
        f"unsafe_import rejected={not bad_res.valid} ({bad_res.error})"
    )

    print("")
    tts_ns = argparse.Namespace(
        train_steps=args.steps,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    return _cmd_tts(tts_ns)


def _cmd_harness_ablation(args: argparse.Namespace) -> int:
    from rlvr_grpo_lab.harness_ablation import (
        render_ablation_markdown,
        run_four_way_grpo_ablation,
        write_ablation_reports,
    )

    report = run_four_way_grpo_ablation(
        seed=args.seed,
        refutation_seed=args.refutation_seed,
        steps=args.steps,
        group_size=args.group_size,
    )
    print(render_ablation_markdown(report))
    if args.out_dir:
        json_path, md_path = write_ablation_reports(report, Path(args.out_dir))
        print(
            f"Wrote harness ablation reports: {json_path} and {md_path} "
            f"(sha256={report['report_digest']})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlvr-grpo-lab",
        description="From-scratch RLVR / GRPO / Dr. GRPO / DAPO & real Test-Time Scaling lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Compare GRPO, Dr. GRPO, DAPO, and proxy-hacking.")
    p_train.add_argument("--steps", type=int, default=20)
    p_train.add_argument("--group-size", type=int, default=8)
    p_train.add_argument("--n-train", type=int, default=36)
    p_train.add_argument("--n-val", type=int, default=12)
    p_train.add_argument("--n-test", type=int, default=16)
    p_train.add_argument("--seed", type=int, default=42)

    p_tts = sub.add_parser("tts", help="Run real Test-Time Scaling sweep and Pareto report.")
    p_tts.add_argument("--train-steps", type=int, default=18)
    p_tts.add_argument("--seed", type=int, default=42)
    p_tts.add_argument("--out-dir", type=str, default=None)

    p_demo = sub.add_parser("demo", help="Run fast end-to-end RLVR + TTS demo on CPU.")
    p_demo.add_argument("--steps", type=int, default=14)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--out-dir", type=str, default=None)

    p_ablation = sub.add_parser(
        "harness-ablation",
        help="Run 4-way Harness-in-the-Loop PyTorch GRPO ablation & cross-harness transfer.",
    )
    p_ablation.add_argument("--seed", type=int, default=42)
    p_ablation.add_argument("--refutation-seed", type=int, default=1337)
    p_ablation.add_argument("--steps", type=int, default=28)
    p_ablation.add_argument("--group-size", type=int, default=6)
    p_ablation.add_argument("--out-dir", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "tts":
        return _cmd_tts(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "harness-ablation":
        return _cmd_harness_ablation(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
