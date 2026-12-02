from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_final_benchmark import (
    QWEN_ADAPTER_PATH,
    RESOURCE_FIELDS,
    SENSENOVA_RAY_JOB_SCRIPT,
    SENSENOVA_RUN_SCRIPT,
    TB_PROJECT_NAME,
    build_benchmark_spec,
    collect_tensorboard_events,
    compare_benchmark_pair,
    ensure_clean_repo,
    parse_cli_args,
    validate_tmpdir,
)


SCRIPT_PATH = Path(__file__).with_name("run_final_benchmark.py")


def test_validate_tmpdir_rejects_tmp_and_accepts_workspace_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    with pytest.raises(ValueError, match="TMPDIR"):
        validate_tmpdir(None)
    with pytest.raises(ValueError, match="outside /tmp"):
        validate_tmpdir("/tmp")
    with pytest.raises(ValueError, match="outside /tmp"):
        validate_tmpdir("/tmp/nested-benchmark")

    valid_dir = tmp_path / "custom_tmp"
    resolved = validate_tmpdir(valid_dir)
    assert resolved == valid_dir.resolve()
    assert resolved.is_dir()


def test_ensure_clean_repo_checks_git_status_and_returns_head(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True, env=git_env)
    tracked = repo / "README.md"
    tracked.write_text("clean state\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial"], check=True, capture_output=True, env=git_env)

    head_sha = ensure_clean_repo(repo)
    assert len(head_sha) == 40

    # 未跟踪文件触发拒绝
    untracked = repo / "dirty.txt"
    untracked.write_text("untracked\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uncommitted changes"):
        ensure_clean_repo(repo)
    untracked.unlink()
    assert ensure_clean_repo(repo) == head_sha

    # 已跟踪文件改动触发拒绝
    tracked.write_text("modified state\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uncommitted changes"):
        ensure_clean_repo(repo)


def test_sensenova_command_and_env_generation(tmp_path: Path) -> None:
    args = parse_cli_args(
        [
            "run",
            "--repo",
            str(tmp_path / "Relax"),
            "--model-family",
            "sensenova",
            "--mode",
            "cache-on",
            "--model-path",
            str(tmp_path / "SenseNova-U1.5-8B-MoT"),
            "--data-dir",
            str(tmp_path / "magicbrush-128"),
            "--output",
            str(tmp_path / "out-sensenova-on"),
            "--steps",
            "96",
            "--gpus",
            "2",
            "--gpus-per-node",
            "2",
            "--global-batch-size",
            "4",
            "--max-cache-bytes",
            "12884901888",
            "--lr-warmup-iters",
            "10",
            "--stage-metrics",
        ]
    )
    spec = build_benchmark_spec(args, tmp_path / "work_tmp")

    assert spec["command"] == [
        "bash",
        SENSENOVA_RAY_JOB_SCRIPT,
        SENSENOVA_RUN_SCRIPT,
        "--fsdp-load-wave-size",
        "1",
        "--use-tensorboard",
        "--tb-project-name",
        TB_PROJECT_NAME,
        "--tb-experiment-name",
        "out-sensenova-on",
        "--lr-warmup-iters",
        "10",
    ]
    env = spec["env"]
    assert env["RELAX_SKIP_CLUSTER_CLEANUP"] == "1"
    assert env["RAY_NO_WAIT"] == "1"
    assert env["CONDITION_CACHE_ENABLED"] == "1"
    assert env["CONDITION_CACHE_MAX_BYTES"] == "12884901888"
    assert env["CONDITION_STAGE_METRICS"] == "1"
    assert env["PREFIX_GRADIENT_CHECKPOINTING"] == "1"
    assert spec["i2i_sft_config"]["condition_cache_enabled"] is True
    assert spec["i2i_sft_config"]["condition_stage_metrics"] is True
    assert spec["i2i_sft_config"]["prefix_gradient_checkpointing"] is True
    assert spec["steps_per_epoch"] == 32


def test_qwen_image_edit_direct_ray_submit_and_config_generation(tmp_path: Path) -> None:
    # 验证直接传参（自动路由至 run 子命令）与 Qwen-Image-Edit 完整命令构造。
    args = parse_cli_args(
        [
            "--repo",
            str(tmp_path / "Relax"),
            "--model-family",
            "qwen_image_edit",
            "--mode",
            "cache-off",
            "--model-path",
            str(tmp_path / "Qwen-Image-Edit-2509"),
            "--data-dir",
            str(tmp_path / "magicbrush-128"),
            "--output",
            str(tmp_path / "out-qwen-off"),
            "--steps",
            "64",
            "--gpus",
            "2",
            "--gpus-per-node",
            "2",
            "--global-batch-size",
            "4",
            "--max-cache-entries",
            "128",
            "--max-cache-bytes",
            "2147483648",
            "--fixed-pixels-tiers",
            "262144,1048576",
            "--deterministic-attention",
            "--save-checkpoint",
        ]
    )
    spec = build_benchmark_spec(args, tmp_path / "work_tmp")
    cmd = spec["command"]

    assert cmd[:4] == ["ray", "job", "submit", "--no-wait"]
    assert "--model-adapter-path" in cmd
    adapter_idx = cmd.index("--model-adapter-path")
    assert cmd[adapter_idx + 1] == QWEN_ADAPTER_PATH
    assert "--use-tensorboard" in cmd
    assert "--fsdp-load-wave-size" in cmd
    assert "--save" in cmd

    runtime_env_idx = cmd.index("--runtime-env-json")
    runtime_env = json.loads(cmd[runtime_env_idx + 1])
    assert runtime_env["env_vars"]["RAY_OVERRIDE_JOB_RUNTIME_ENV"] == "1"
    assert "PYTHONPATH" not in runtime_env["env_vars"]
    sep_idx = cmd.index("--")
    assert cmd[sep_idx + 1] == "env"
    assert cmd[sep_idx + 2].startswith("PYTHONPATH=")

    cfg_idx = cmd.index("--i2i-sft-config")
    i2i_cfg = json.loads(cmd[cfg_idx + 1])
    assert i2i_cfg["condition_cache_enabled"] is False
    assert i2i_cfg["condition_cache_max_entries"] == 128
    assert i2i_cfg["condition_cache_max_bytes"] == 2147483648
    assert i2i_cfg["condition_stage_metrics"] is False
    assert i2i_cfg["transformer_gradient_checkpointing"] is True
    assert i2i_cfg["deterministic_attention"] is True
    assert i2i_cfg["fixed_pixels_tiers"] == [262144, 1048576]

    # 非法组合校验
    bad_args = parse_cli_args(
        [
            "run",
            "--repo",
            str(tmp_path / "Relax"),
            "--model-family",
            "qwen_image_edit",
            "--mode",
            "cache-on",
            "--model-path",
            str(tmp_path / "model"),
            "--data-dir",
            str(tmp_path / "data"),
            "--output",
            str(tmp_path / "bad"),
            "--dp-tier-rank-rotation",
        ]
    )
    with pytest.raises(ValueError, match="dp_tier_micro_balance"):
        build_benchmark_spec(bad_args, tmp_path / "work_tmp")


def _write_mock_run(
    run_dir: Path,
    *,
    mode: str,
    commit: str,
    step_times: list[float],
    peak_alloc_bytes: int,
    peak_reserved_bytes: int,
    nvidia_peak_mib: int,
    include_cache_logs: bool,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    tb_dir = run_dir / "tensorboard"
    tb_dir.mkdir()
    writer = EventFileWriter(str(tb_dir))
    for idx, sec in enumerate(step_times, start=1):
        values = [
            Summary.Value(tag="train/loss", simple_value=float(1.5 / idx)),
            Summary.Value(tag="train/grad_norm", simple_value=float(0.25 + 0.01 * idx)),
            Summary.Value(tag="train/lr", simple_value=1e-4),
            Summary.Value(tag="perf/train_seconds", simple_value=float(sec)),
            Summary.Value(tag="perf/peak_allocated_bytes", simple_value=float(peak_alloc_bytes)),
            Summary.Value(tag="perf/peak_reserved_bytes", simple_value=float(peak_reserved_bytes)),
            Summary.Value(tag="perf/stage/prompt_encode_ms", simple_value=50.0 if mode == "cache-on" else 220.0),
        ]
        writer.add_event(Event(wall_time=1800000000.0 + idx, step=idx, summary=Summary(value=values)))
    writer.close()

    (run_dir / "base-commit.txt").write_text(commit + "\n", encoding="utf-8")
    (run_dir / "status.txt").write_text("SUCCEEDED\n", encoding="utf-8")
    (run_dir / "walltime.json").write_text(
        json.dumps({"submit_epoch": 1799999985.0, "finish_epoch": 1800000120.0}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "model_family": "qwen_image_edit",
                "mode": mode,
                "steps": len(step_times),
                "steps_per_epoch": 4,
                "global_batch_size": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with (run_dir / "resources.csv").open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=RESOURCE_FIELDS)
        csv_writer.writeheader()
        for gpu_idx in (0, 1):
            csv_writer.writerow(
                {
                    "time": 1800000010.0,
                    "gpu": gpu_idx,
                    "memory_used_mib": nvidia_peak_mib - gpu_idx * 10,
                    "utilization_pct": 95,
                    "host_used_bytes": 16 * 1024**3,
                    "host_available_bytes": 48 * 1024**3,
                    "ray_worker_rss_kib": 4 * 1024**2,
                    "shm_used_bytes": 2 * 1024**2,
                    "experiments_disk_used_bytes": 10 * 1024**3,
                }
            )

    if include_cache_logs:
        rank0_stats = {
            "requests": 24,
            "lookups": 24,
            "local_hits": 14,
            "local_misses": 10,
            "effective_reuses": 12,
            "group_forced_online": 2,
            "inserts": 10,
            "evictions": 0,
            "oversized_skips": 0,
            "version_invalidations": 0,
            "peak_entries": 10,
            "peak_charged_bytes": 268435456,
            "entries": 0,
            "charged_bytes": 0,
            "skipped_prompt_encodes": 12,
            "skipped_ref_vae_encodes": 12,
            "skipped_target_vae_encodes": 12,
        }
        rank1_stats = {
            **rank0_stats,
            "local_hits": 13,
            "local_misses": 11,
            "group_forced_online": 1,
            "peak_charged_bytes": 285212672,
        }
        stage_stats = {
            "steps": 12,
            "stage_timings_mean_ms": {"prompt_encode_ms": 50.0},
            "encode_calls": {"prompt_encode": 12},
            "transfer_bytes": {"ref_vae_pixels": 62914560},
            "feature_bytes_max": {"prompt_embeds_bytes": 1533952},
            "peak_allocated_bytes": peak_alloc_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "cpu_peak_rss_bytes": 4 * 1024**3,
        }
        (run_dir / "job.log").write_text(
            f"INFO i2i condition stage tracker rank=0 stats={stage_stats!r}\n"
            f"INFO i2i condition stage tracker rank=1 stats={stage_stats!r}\n"
            f"INFO i2i condition cache rank=0 stats={rank0_stats!r}\n"
            f"INFO i2i condition cache rank=1 stats={rank1_stats!r}\n",
            encoding="utf-8",
        )
    else:
        (run_dir / "job.log").write_text("INFO training completed without cache\n", encoding="utf-8")


def test_summarize_subcommand_compares_simulated_pair(tmp_path: Path) -> None:
    commit = "a" * 40
    off_dir = tmp_path / "cache-off"
    on_dir = tmp_path / "cache-on"

    # 3 个 epoch * 每 epoch 4 步 = 12 步；第 1 个 epoch 在线构建，第 3 个 epoch 稳态加速
    off_times = [12.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    on_times = [12.4, 10.2, 10.2, 10.2, 8.5, 8.5, 8.5, 8.5, 8.0, 8.0, 8.0, 8.0]

    _write_mock_run(
        off_dir,
        mode="cache-off",
        commit=commit,
        step_times=off_times,
        peak_alloc_bytes=20 * 1024**3,
        peak_reserved_bytes=22 * 1024**3,
        nvidia_peak_mib=24000,
        include_cache_logs=False,
    )
    _write_mock_run(
        on_dir,
        mode="cache-on",
        commit=commit,
        step_times=on_times,
        peak_alloc_bytes=20 * 1024**3 + 256 * 1024**2,
        peak_reserved_bytes=22 * 1024**3 + 256 * 1024**2,
        nvidia_peak_mib=24110,
        include_cache_logs=True,
    )

    out_json = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "summarize",
            "--cache-off",
            str(off_dir),
            "--cache-on",
            str(on_dir),
            "--output",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert json.loads(proc.stdout) == report

    assert report["base_commit"] == commit
    assert report["step_parity"]["train/loss"]["steps"] == 12
    assert report["step_parity"]["train/loss"]["identical_steps"] == 12
    assert report["step_parity"]["train/loss"]["max_abs_diff"] == 0.0
    assert report["step_parity"]["train/grad_norm"]["identical_steps"] == 12

    perf = report["performance"]
    assert perf["steady_epoch"] == "epoch3"
    assert perf["cache_off_steady_step_seconds"] == pytest.approx(10.0)
    assert perf["cache_on_steady_step_seconds"] == pytest.approx(8.0)
    assert perf["cache_off_launch_to_first_step_seconds"] == pytest.approx(16.0)
    assert perf["cache_off_job_wall_seconds"] == pytest.approx(135.0)
    # 10.0 / 8.0 - 1 = +25.0%
    assert perf["steady_throughput_gain_pct"] == pytest.approx(25.0)
    assert perf["steady_step_time_reduction_pct"] == pytest.approx(20.0)
    assert perf["total_train_time_reduction_pct"] == pytest.approx((1.0 - sum(on_times) / sum(off_times)) * 100.0)
    assert perf["break_even_samples_estimate"] == 2

    cache_agg = report["cache_stats"]["aggregate"]
    assert cache_agg["requests"] == 48
    assert cache_agg["local_hits"] == 27
    assert cache_agg["local_misses"] == 21
    assert cache_agg["effective_reuses"] == 24
    assert cache_agg["online_fallbacks"] == 24
    assert cache_agg["group_forced_online"] == 3
    assert cache_agg["peak_charged_bytes_max"] == 285212672
    assert cache_agg["skipped_totals"]["skipped_prompt_encodes"] == 24

    mem = report["memory_comparison"]
    assert mem["peak_allocated_delta_mib"] == pytest.approx(256.0)
    assert mem["nvidia_smi_peak_delta_mib"] == 110
    assert report["runs"]["cache_on"]["extra_scalars"]["perf/stage/prompt_encode_ms"]["steady_mean"] == pytest.approx(
        50.0
    )
    assert report["runs"]["cache_on"]["stage_tracker"]["enabled_or_logged"] is True
    assert report["runs"]["cache_on"]["stage_tracker"]["per_rank"]["0"]["feature_bytes_max"] == {
        "prompt_embeds_bytes": 1533952
    }

    # 提交 SHA 不一致时报错拒绝对比
    (on_dir / "base-commit.txt").write_text("b" * 40 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Commit mismatch"):
        compare_benchmark_pair(off_dir, on_dir)


def test_collect_tensorboard_events_isolates_job_scope_and_log_path(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tb_src = repo / "tensorboard_log" / "relax" / "exp1"
    tb_src.mkdir(parents=True)
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()

    start_epoch = time.time()
    ev_file = tb_src / "events.out.tfevents.12345.host"
    ev_file.write_bytes(b"mock-event-bytes")

    copied = collect_tensorboard_events(out_dir, repo, start_epoch, search_roots=(repo / "tensorboard_log",))
    assert len(copied) == 1
    assert copied[0].read_bytes() == b"mock-event-bytes"

    # 连续运行或共享目录下仅复制指定 job_id 的事件文件，忽略其他并发目录
    custom_work = tmp_path / "custom_ray_cwd"
    other_dir = custom_work / "tensorboard_log" / TB_PROJECT_NAME / "job-cache-off"
    target_dir = custom_work / "tensorboard_log" / TB_PROJECT_NAME / "job-cache-on"
    other_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    (other_dir / "events.out.tfevents.111.host").write_bytes(b"other-job-bytes")
    (target_dir / "events.out.tfevents.222.host").write_bytes(b"target-job-bytes")

    scoped_out = tmp_path / "scoped_out"
    scoped_out.mkdir()
    log_text = f"INFO Saving tensorboard log to tensorboard_log/{TB_PROJECT_NAME}/job-cache-on.\n"
    scoped_copied = collect_tensorboard_events(
        scoped_out,
        repo,
        start_epoch,
        job_id="job-cache-on",
        job_log_text=log_text,
        search_roots=(custom_work / "tensorboard_log",),
    )
    assert len(scoped_copied) == 1
    assert scoped_copied[0].read_bytes() == b"target-job-bytes"


def test_compare_benchmark_pair_rejects_nan_and_nonzero_against_zero_ref(tmp_path: Path) -> None:
    commit = "c" * 40
    off_dir = tmp_path / "zero-off"
    on_dir = tmp_path / "zero-on"
    times = [5.0, 5.0, 5.0, 5.0]
    _write_mock_run(
        off_dir,
        mode="cache-off",
        commit=commit,
        step_times=times,
        peak_alloc_bytes=1024,
        peak_reserved_bytes=2048,
        nvidia_peak_mib=100,
        include_cache_logs=False,
    )
    _write_mock_run(
        on_dir,
        mode="cache-on",
        commit=commit,
        step_times=times,
        peak_alloc_bytes=1024,
        peak_reserved_bytes=2048,
        nvidia_peak_mib=100,
        include_cache_logs=False,
    )

    # 将 cache-off 第 1 步 loss 改为 0.0，cache-on 第 1 步 loss 改为 0.005（小于 0.01 仍须判定为不满足零参考要求）
    for d in (off_dir / "tensorboard", on_dir / "tensorboard"):
        for f in d.glob("events.out.tfevents*"):
            f.unlink()

    def _rewrite_events(tb_dir: Path, first_loss: float) -> None:
        w = EventFileWriter(str(tb_dir))
        for step in range(1, 5):
            vals = [
                Summary.Value(tag="train/loss", simple_value=first_loss if step == 1 else 1.0),
                Summary.Value(tag="train/grad_norm", simple_value=0.5),
                Summary.Value(tag="perf/train_seconds", simple_value=5.0),
            ]
            w.add_event(Event(wall_time=1800000000.0 + step, step=step, summary=Summary(value=vals)))
        w.close()

    _rewrite_events(off_dir / "tensorboard", 0.0)
    _rewrite_events(on_dir / "tensorboard", 0.005)
    report = compare_benchmark_pair(off_dir, on_dir)
    assert report["step_parity"]["train/loss"]["zero_ref_violations"] == 1
    assert report["step_parity"]["train/loss"]["within_1pct_tolerance"] is False
    assert report["step_parity"]["train/loss"]["max_rel_diff"] is None

    # 出现 NaN 时立即抛出 ValueError
    for f in (on_dir / "tensorboard").glob("events.out.tfevents*"):
        f.unlink()
    _rewrite_events(on_dir / "tensorboard", float("nan"))
    with pytest.raises(ValueError, match="Non-finite scalar value"):
        compare_benchmark_pair(off_dir, on_dir)
