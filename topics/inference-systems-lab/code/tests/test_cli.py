"""CLI tests for inference_systems_lab.cli."""

from __future__ import annotations

import json
from pathlib import Path

from inference_systems_lab.cli import main
from inference_systems_lab.radix_cache import generate_coding_agent_workload


def test_cli_roofline_subcommand(tmp_path: Path) -> None:
    json_out = tmp_path / "roofline.json"
    md_out = tmp_path / "roofline.md"
    rc = main(
        [
            "roofline",
            "--hw",
            "h100_sxm",
            "--seq-len",
            "2048",
            "--gemm-dim",
            "128",
            "--repeats",
            "2",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["hardware"]["name"] == "H100 SXM"
    assert len(data["roofline_models"]) == 4
    assert len(data["gemv_vs_gemm"]) == 4
    assert "Roofline & KV-Cache Analysis" in md_out.read_text(encoding="utf-8")


def test_cli_radix_subcommand_default_and_trace_file(tmp_path: Path) -> None:
    json_out = tmp_path / "radix.json"
    rc = main(["radix", "--sessions", "3", "--turns", "4", "--json-out", str(json_out)])
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["prefix_stable"]["prefix_hit_rate"] > data["prefix_breaking"]["prefix_hit_rate"]

    # Replay from external Contract 2 JSON trace file
    traces = generate_coding_agent_workload(num_sessions=2, turns_per_session=3, layout_mode="prefix_stable", seed=9)
    trace_file = tmp_path / "agent_traces.json"
    trace_file.write_text(json.dumps([t.to_dict() for t in traces]), encoding="utf-8")
    replay_out = tmp_path / "replay.json"
    rc2 = main(["radix", "--trace-file", str(trace_file), "--json-out", str(replay_out)])
    assert rc2 == 0
    replay_data = json.loads(replay_out.read_text(encoding="utf-8"))
    assert replay_data["report"]["prefix_hit_rate"] > 0.5


def test_cli_speculative_and_demo_subcommands(tmp_path: Path) -> None:
    spec_out = tmp_path / "spec.json"
    rc = main(["speculative", "--vocab-size", "5", "--k", "2", "--samples", "3000", "--json-out", str(spec_out)])
    assert rc == 0
    spec_data = json.loads(spec_out.read_text(encoding="utf-8"))
    assert spec_data["standard_draft_equivalence"]["max_single_step_marginal_error"] < 1e-12
    assert spec_data["mtp_draft_equivalence"]["max_single_step_marginal_error"] < 1e-12

    demo_out = tmp_path / "demo.json"
    demo_md = tmp_path / "demo.md"
    rc_demo = main(["demo", "--json-out", str(demo_out), "--md-out", str(demo_md)])
    assert rc_demo == 0
    demo_data = json.loads(demo_out.read_text(encoding="utf-8"))
    assert set(demo_data.keys()) == {"roofline", "radix", "speculative"}
    assert "Inference & Serving Systems Lab" in demo_md.read_text(encoding="utf-8")
