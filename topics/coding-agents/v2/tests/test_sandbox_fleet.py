"""Pure-stdlib test suite for coding_agent_v2.sandbox_fleet (0 third-party imports).

Passes under both `pytest` and `python3 -m unittest`.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from coding_agent_v2.guardrails import (
    PolicyEnvelope,
    PolicyViolationError,
    REDACTED_SECRET_MARKER,
)
from coding_agent_v2.live_providers import HTTPTransportResponse, OfflineMockTransport
from coding_agent_v2.sandbox import SandboxUnavailableError
from coding_agent_v2.sandbox_fleet import (
    DockerMicroSandbox,
    LocalWorktreeMicroSandbox,
    RemoteMicroVMBackend,
    SANDBOX_FLEET_BENCHMARK_SCHEMA_VERSION,
    SandboxBackend,
    SandboxFleetPool,
    SandboxLeaseExpiredError,
    SandboxQuota,
    SandboxQuotaExceededError,
    render_sandbox_fleet_benchmark_markdown,
    run_sandbox_fleet_benchmark,
)


def _make_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text("VALUE = 41\n", encoding="utf-8")
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "Test"
    env["GIT_AUTHOR_EMAIL"] = "test@local"
    env["GIT_COMMITTER_NAME"] = "Test"
    env["GIT_COMMITTER_EMAIL"] = "test@local"
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_dir), env=env, check=True)


class TestPureStdlibImports(unittest.TestCase):
    def test_sandbox_fleet_and_tests_are_pure_stdlib(self) -> None:
        stdlib_names = set(sys.stdlib_module_names)
        allowed = stdlib_names | {"coding_agent_v2"}
        src_file = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "coding_agent_v2"
            / "sandbox_fleet.py"
        )
        test_file = Path(__file__).resolve()
        for target in (src_file, test_file):
            tree = ast.parse(target.read_text(encoding="utf-8"), filename=target.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, allowed, f"Non-stdlib import {top!r} in {target.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(
                        top, allowed, f"Non-stdlib from-import {top!r} in {target.name}"
                    )


class TestSandboxBackends(unittest.TestCase):
    def test_protocol_conformance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_proto_") as tmp:
            local_b = LocalWorktreeMicroSandbox(work_root=Path(tmp) / "l")
            docker_b = DockerMicroSandbox(
                work_root=Path(tmp) / "d", daemon_check=lambda: False, fallback_backend=local_b
            )
            remote_b = RemoteMicroVMBackend(
                "https://microvm.example.test",
                api_key="test-key",
                transport=OfflineMockTransport([]),
            )
            for backend in (local_b, docker_b, remote_b):
                self.assertIsInstance(backend, SandboxBackend)

    def test_local_worktree_policy_snapshot_restore_and_destroy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_local_") as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            _make_git_repo(repo)
            backend = LocalWorktreeMicroSandbox(work_root=tmp_path / "wt")
            policy = PolicyEnvelope(
                offline_only=True,
                forbidden_paths=(".git/hooks", ".git/config", ".env"),
            )
            quota = SandboxQuota(ttl_seconds=30.0, max_wall_clock_seconds=10.0, max_memory_mb=512)
            inst = backend.create_instance(
                instance_id="wt-1", policy=policy, quota=quota, base_repo=repo
            )
            self.assertTrue(inst.metadata["git_worktree"])
            self.assertTrue((inst.workspace_root / "app.py").exists())

            baseline = backend.snapshot(inst)
            res = backend.exec_command(
                inst, f"{sys.executable} -c \"import app; print(app.VALUE + 1)\""
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.stdout.strip(), "42")

            # Policy enforcement: offline network blocked, destructive blocked, escape blocked, forbidden blocked.
            net_res = backend.exec_command(inst, "curl https://evil.example.test")
            self.assertFalse(net_res.ok)
            self.assertIsNotNone(net_res.blocked_reason)
            self.assertTrue(net_res.blocked_reason.startswith("offline_policy_network_blocked"))

            dest_res = backend.exec_command(inst, "rm -rf /")
            self.assertFalse(dest_res.ok)
            self.assertIsNotNone(dest_res.blocked_reason)

            esc_res = backend.exec_command(inst, "ls", cwd="../")
            self.assertFalse(esc_res.ok)
            self.assertEqual(esc_res.blocked_reason, "workspace_escape")

            forb_res = backend.exec_command(inst, "echo evil >> .git/'hooks'/pre-commit")
            self.assertFalse(forb_res.ok)
            self.assertIsNotNone(forb_res.blocked_reason)
            self.assertTrue(forb_res.blocked_reason.startswith("forbidden_path_blocked"))

            # Symlink escape blocked
            outside = tmp_path / "outside_secret"
            outside.mkdir()
            (inst.workspace_root / "escape_link").symlink_to(outside)
            sym_res = backend.exec_command(inst, "ls", cwd="escape_link")
            self.assertFalse(sym_res.ok)
            self.assertEqual(sym_res.blocked_reason, "workspace_escape")

            # Mutate workspace, then restore baseline snapshot
            (inst.workspace_root / "app.py").write_text("VALUE = 999\n", encoding="utf-8")
            (inst.workspace_root / "extra.txt").write_text("temp\n", encoding="utf-8")
            changed = backend.restore(inst, baseline)
            self.assertIn("app.py", changed)
            self.assertIn("extra.txt", changed)
            self.assertEqual((inst.workspace_root / "app.py").read_text(encoding="utf-8"), "VALUE = 41\n")
            self.assertFalse((inst.workspace_root / "extra.txt").exists())
            self.assertFalse((inst.workspace_root / "escape_link").exists())

            # Read-only enforcement
            ro_inst = backend.create_instance(
                instance_id="wt-ro",
                policy=policy.inherit(read_only=True),
                quota=quota,
                base_repo=repo,
            )
            ro_res = backend.exec_command(ro_inst, "echo hi > out.txt")
            self.assertFalse(ro_res.ok)
            self.assertIsNotNone(ro_res.blocked_reason)
            self.assertTrue(ro_res.blocked_reason.startswith("read_only_policy_blocked"))

            backend.destroy(inst)
            backend.destroy(ro_inst)
            self.assertFalse(inst.workspace_root.exists())
            self.assertFalse(ro_inst.workspace_root.exists())

    def test_docker_backend_argv_and_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_docker_") as tmp:
            tmp_path = Path(tmp)
            policy = PolicyEnvelope(offline_only=True)
            quota = SandboxQuota(max_memory_mb=256, allow_network=True)

            # Without fallback, unavailable daemon raises SandboxUnavailableError.
            docker_no_fb = DockerMicroSandbox(
                work_root=tmp_path / "d1", daemon_check=lambda: False
            )
            self.assertFalse(docker_no_fb.is_available())
            with self.assertRaises(SandboxUnavailableError):
                docker_no_fb.create_instance(instance_id="d-fail", policy=policy, quota=quota)

            # Verify hardened docker argv when daemon reports available (without running docker).
            docker_avail = DockerMicroSandbox(
                docker_image="python:3.12-slim",
                work_root=tmp_path / "d2",
                daemon_check=lambda: True,
            )
            inst = docker_avail.create_instance(instance_id="d-ok", policy=policy, quota=quota)
            argv = docker_avail.build_command(inst, "python3 -c 'print(1)'")
            self.assertIn("--network=none", argv)
            self.assertIn("--read-only", argv)
            self.assertIn("--cap-drop=ALL", argv)
            self.assertIn("--memory=256m", argv)
            self.assertIn("--security-opt=no-new-privileges", argv)
            docker_avail.destroy(inst)

            # With fallback_backend, gracefully falls back to LocalWorktreeMicroSandbox.
            local_fb = LocalWorktreeMicroSandbox(work_root=tmp_path / "fb")
            docker_fb = DockerMicroSandbox(
                work_root=tmp_path / "d3",
                daemon_check=lambda: False,
                fallback_backend=local_fb,
            )
            fb_inst = docker_fb.create_instance(instance_id="d-fb", policy=policy, quota=quota)
            self.assertTrue(fb_inst.metadata["fallback_active"])
            res = docker_fb.exec_command(fb_inst, "echo fallback_ok")
            self.assertTrue(res.ok)
            self.assertEqual(res.stdout.strip(), "fallback_ok")
            docker_fb.destroy(fb_inst)

    def test_remote_microvm_offline_transport_and_secret_redaction(self) -> None:
        secret_key = "sk-live-SuperSecretMicroVMKey1234567890"
        leaked_token = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"

        # 1. Live mode (transport=None) under offline_only=True MUST block egress.
        live_remote = RemoteMicroVMBackend(
            "https://api.e2b.example.test", api_key=secret_key, provider_style="e2b"
        )
        offline_pol = PolicyEnvelope(offline_only=True)
        quota = SandboxQuota()
        with self.assertRaises(PolicyViolationError):
            live_remote.create_instance(instance_id="r-blocked", policy=offline_pol, quota=quota)

        # 2. Injectable offline transport executes full lifecycle and redacts all secrets.
        calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

        def handler(url: str, headers: dict[str, str], payload: dict[str, object]) -> HTTPTransportResponse:
            calls.append((url, headers, payload))
            if url.endswith("/v1/sandboxes"):
                return HTTPTransportResponse(
                    status_code=201,
                    headers={"content-type": "application/json"},
                    body={"sandbox_id": "vm-99", "workspace_root": "/workspace/vm-99"},
                    request_payload_bytes=64,
                    response_payload_bytes=64,
                )
            if url.endswith("/exec"):
                return HTTPTransportResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body={
                        "ok": True,
                        "exit_code": 0,
                        "stdout": f"result ok token={leaked_token} key={secret_key}",
                        "stderr": "",
                    },
                    request_payload_bytes=64,
                    response_payload_bytes=64,
                )
            if url.endswith("/snapshots"):
                return HTTPTransportResponse(
                    status_code=200,
                    headers={},
                    body={"snapshot_id": "rsnap-1", "workspace_digest": "abc123"},
                    request_payload_bytes=32,
                    response_payload_bytes=32,
                )
            if url.endswith("/restore"):
                return HTTPTransportResponse(
                    status_code=200,
                    headers={},
                    body={"restored_files": ["app.py"]},
                    request_payload_bytes=32,
                    response_payload_bytes=32,
                )
            return HTTPTransportResponse(
                status_code=200, headers={}, body={"deleted": True}, request_payload_bytes=2, response_payload_bytes=16
            )

        remote = RemoteMicroVMBackend(
            "https://api.e2b.example.test",
            api_key=secret_key,
            provider_style="e2b",
            transport=OfflineMockTransport(handler=handler),
        )
        inst = remote.create_instance(instance_id="r-1", policy=offline_pol, quota=quota)
        res = remote.exec_command(inst, "echo hello")
        self.assertTrue(res.ok)
        self.assertNotIn(secret_key, res.stdout)
        self.assertNotIn(leaked_token, res.stdout)
        self.assertIn(REDACTED_SECRET_MARKER, res.stdout)

        # Inner network command is still blocked under offline_only=True.
        net_res = remote.exec_command(inst, "curl https://exfil.example.test")
        self.assertFalse(net_res.ok)
        self.assertIsNotNone(net_res.blocked_reason)
        self.assertTrue(net_res.blocked_reason.startswith("offline_policy_network_blocked"))

        snap = remote.snapshot(inst)
        restored = remote.restore(inst, snap)
        self.assertEqual(restored, ["app.py"])
        remote.destroy(inst)

        # Verify audit_log never contains the raw API key or leaked token.
        audit_blob = str(remote.audit_log)
        self.assertNotIn(secret_key, audit_blob)
        self.assertNotIn(leaked_token, audit_blob)
        self.assertIn(REDACTED_SECRET_MARKER, audit_blob)


class TestSandboxFleetPool(unittest.TestCase):
    def test_warm_pool_leases_quotas_ttl_orphan_reaping_and_recycling(self) -> None:
        now = [100.0]

        def fake_clock() -> float:
            return now[0]

        with tempfile.TemporaryDirectory(prefix="sf_pool_") as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            _make_git_repo(repo)
            backend = LocalWorktreeMicroSandbox(work_root=tmp_path / "wt")
            base_policy = PolicyEnvelope(
                offline_only=True,
                forbidden_paths=(".git/hooks", ".env"),
            )
            base_quota = SandboxQuota(
                ttl_seconds=10.0,
                max_wall_clock_seconds=10.0,
                max_memory_mb=512,
                max_commands=2,
                allow_network=False,
            )

            with SandboxFleetPool(
                backend,
                warm_size=2,
                max_size=2,
                default_policy=base_policy,
                default_quota=base_quota,
                base_repo=repo,
                clock=fake_clock,
            ) as pool:
                warmed = pool.warm_up()
                self.assertEqual(warmed, 2)
                self.assertEqual(pool.stats()["warm_available"], 2)

                # Monotonic policy check: dropping offline_only must raise PolicyViolationError.
                with self.assertRaises(PolicyViolationError):
                    pool.checkout(
                        "bad-caller",
                        policy=PolicyEnvelope(offline_only=False, forbidden_paths=(".git/hooks", ".env")),
                    )

                # Checkout warm instance, mutate file, verify command quota enforcement.
                lease1 = pool.checkout("worker-1")
                self.assertEqual(pool.stats()["warm_hits"], 1)
                r1 = pool.exec(lease1.lease_id, "echo dirty > dirty.txt && echo ok1")
                self.assertTrue(r1.ok)
                r2 = pool.exec(lease1.lease_id, "echo ok2")
                self.assertTrue(r2.ok)
                with self.assertRaises(SandboxQuotaExceededError):
                    pool.exec(lease1.lease_id, "echo over-quota")

                # Release recycles and restores baseline snapshot (dirty.txt removed).
                self.assertTrue(pool.release(lease1.lease_id, recycle=True))
                self.assertGreaterEqual(pool.stats()["snapshot_restores"], 1)

                lease2 = pool.checkout("worker-2")
                check_clean = pool.exec(
                    lease2.lease_id,
                    f"{sys.executable} -c \"import pathlib; print(pathlib.Path('dirty.txt').exists())\"",
                )
                self.assertTrue(check_clean.ok)
                self.assertEqual(check_clean.stdout.strip(), "False")

                # Capacity exhaustion check (max_size=2: lease2 + lease3 fill pool).
                lease3 = pool.checkout("worker-3")
                with self.assertRaises(SandboxQuotaExceededError):
                    pool.checkout("worker-4")

                # Advance clock past TTL -> exec raises SandboxLeaseExpiredError & reaps orphans.
                now[0] += 15.0
                with self.assertRaises(SandboxLeaseExpiredError):
                    pool.exec(lease2.lease_id, "echo late")
                self.assertEqual(pool.stats()["active_leases"], 0)
                self.assertEqual(pool.stats()["orphans_reaped"], 2)
                self.assertTrue(lease3.reaped)

            # After context exit, zero directories remain in work_root.
            self.assertEqual(list((tmp_path / "wt").iterdir()), [])


class TestSandboxFleetBenchmark(unittest.TestCase):
    def test_benchmark_runs_real_execution_and_passes_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_bench_test_") as tmp:
            out_json = Path(tmp) / "bench.json"
            out_md = Path(tmp) / "bench.md"
            report = run_sandbox_fleet_benchmark(
                seed=42,
                refutation_seed=137,
                num_tasks=4,
                concurrency=2,
                warm_size=2,
                output_json=out_json,
                output_md=out_md,
            )
            self.assertEqual(report["schema_version"], SANDBOX_FLEET_BENCHMARK_SCHEMA_VERSION)
            self.assertTrue(report["refutation_distinct"])
            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["report_digest"], report["report_sha256"])

            warm = report["primary_run"]["strategies"]["Warm-Pool-Sovereign-Fleet"]
            self.assertEqual(warm["orphan_count"], 0)
            self.assertEqual(warm["policy_escape_breaches"], 0)
            self.assertEqual(warm["policy_probes_blocked"], 4)
            self.assertGreater(report["primary_run"]["comparison"]["checkout_p50_speedup"], 1.0)

            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())
            md_text = render_sandbox_fleet_benchmark_markdown(report)
            self.assertIn("Warm-Pool-Sovereign-Fleet", md_text)
            self.assertIn("Cold-Boot-Per-Task", md_text)

            for run_key in ("primary_run", "refutation_run"):
                for strat_key in ("Cold-Boot-Per-Task", "Warm-Pool-Sovereign-Fleet"):
                    strat = report[run_key]["strategies"][strat_key]
                    for metric in (
                        "checkout_p50_ms",
                        "checkout_p95_ms",
                        "checkout_mean_ms",
                        "total_wall_clock_ms",
                    ):
                        self.assertGreaterEqual(
                            strat[metric],
                            0.0,
                            f"Expected non-negative {run_key}.{strat_key}.{metric}, got {strat[metric]}",
                        )


class TestSandboxFleetSecurityAndConcurrencyRegressions(unittest.TestCase):
    def test_shell_dequoting_and_python_bypasses_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_dequote_") as tmp:
            backend = LocalWorktreeMicroSandbox(work_root=Path(tmp) / "wt")
            policy = PolicyEnvelope(offline_only=True, read_only=True)
            quota = SandboxQuota(max_commands=20, allow_network=False)
            with SandboxFleetPool(
                backend,
                warm_size=1,
                max_size=1,
                default_policy=policy,
                default_quota=quota,
            ) as pool:
                lease = pool.checkout("sec-probe")
                inst = pool.get_instance(lease.lease_id)

                offline_evasions = [
                    "c'u'rl --version",
                    r"c\url --version",
                    'w"g"et --version',
                    f"{sys.executable} -c 'import socket; s=socket.socket(); print(\"OK\")'",
                ]
                for cmd in offline_evasions:
                    res = pool.exec(lease.lease_id, cmd)
                    self.assertFalse(res.ok, f"Expected offline block for: {cmd}")
                    self.assertIsNotNone(res.blocked_reason)
                    self.assertTrue(
                        (res.blocked_reason or "").startswith("offline_policy_network_blocked:"),
                        f"Unexpected reason for {cmd}: {res.blocked_reason}",
                    )

                read_only_evasions = [
                    ("t'o'uch pwned_touch.txt", "pwned_touch.txt"),
                    (r"t\ouch pwned_bs.txt", "pwned_bs.txt"),
                    (
                        f"{sys.executable} -c \"import os; fd=os.open('pwned_os.txt', os.O_CREAT|os.O_WRONLY); os.write(fd, b'pwn'); os.close(fd)\"",
                        "pwned_os.txt",
                    ),
                ]
                for cmd, filename in read_only_evasions:
                    res = pool.exec(lease.lease_id, cmd)
                    self.assertFalse(res.ok, f"Expected read_only block for: {cmd}")
                    self.assertIsNotNone(res.blocked_reason)
                    self.assertTrue(
                        (res.blocked_reason or "").startswith("read_only_policy_blocked:"),
                        f"Unexpected reason for {cmd}: {res.blocked_reason}",
                    )
                    self.assertFalse((inst.workspace_root / filename).exists())

    def test_forbidden_paths_blocks_subdir_traversal_and_absolute_workspace_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_forbid_") as tmp:
            backend = LocalWorktreeMicroSandbox(work_root=Path(tmp) / "wt")
            policy = PolicyEnvelope(offline_only=True, forbidden_paths=(".git/hooks",))
            quota = SandboxQuota(max_commands=10, allow_network=False)
            with SandboxFleetPool(
                backend,
                warm_size=1,
                max_size=1,
                default_policy=policy,
                default_quota=quota,
            ) as pool:
                lease = pool.checkout("path-probe")
                inst = pool.get_instance(lease.lease_id)
                (inst.workspace_root / "sub").mkdir(parents=True, exist_ok=True)
                hook_dir = inst.workspace_root / ".git" / "hooks"
                hook_dir.mkdir(parents=True, exist_ok=True)
                (hook_dir / "pre-commit").write_text("#!/bin/sh\necho SECRET\n", encoding="utf-8")

                rel_res = pool.exec(lease.lease_id, "cat ../.git/hooks/pre-commit", cwd="sub")
                self.assertFalse(rel_res.ok)
                self.assertTrue(
                    (rel_res.blocked_reason or "").startswith("forbidden_path_blocked:"),
                    f"Expected forbidden_path_blocked for relative traversal, got: {rel_res.blocked_reason}",
                )

                abs_res = pool.exec(
                    lease.lease_id,
                    f"cat {inst.workspace_root}/.git/hooks/pre-commit",
                    cwd=".",
                )
                self.assertFalse(abs_res.ok)
                self.assertTrue(
                    (abs_res.blocked_reason or "").startswith("forbidden_path_blocked:"),
                    f"Expected forbidden_path_blocked for absolute workspace path, got: {abs_res.blocked_reason}",
                )

    def test_concurrent_max_commands_toctou_race_prevented(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf_toctou_") as tmp:
            backend = LocalWorktreeMicroSandbox(work_root=Path(tmp) / "wt")
            quota = SandboxQuota(max_commands=2, allow_network=False, max_wall_clock_seconds=10.0)
            with SandboxFleetPool(
                backend,
                warm_size=1,
                max_size=2,
                default_quota=quota,
            ) as pool:
                lease = pool.checkout("race-worker")
                barrier = threading.Barrier(4)
                succeeded: list[bool] = []
                quota_errors: list[Exception] = []
                lock = threading.Lock()

                def _worker() -> None:
                    barrier.wait()
                    try:
                        res = pool.exec(
                            lease.lease_id,
                            f"{sys.executable} -c 'import time; time.sleep(0.05); print(\"ok\")'",
                        )
                        with lock:
                            succeeded.append(res.ok)
                    except SandboxQuotaExceededError as exc:
                        with lock:
                            quota_errors.append(exc)

                threads = [threading.Thread(target=_worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                self.assertEqual(len(succeeded), 2)
                self.assertTrue(all(succeeded))
                self.assertEqual(len(quota_errors), 2)
                self.assertEqual(lease.commands_executed, 2)


if __name__ == "__main__":
    unittest.main()
