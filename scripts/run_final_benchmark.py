from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psutil
from ray.job_submission import JobStatus, JobSubmissionClient
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


MODEL_FAMILIES = ("sensenova", "qwen_image_edit")
MODES = ("cache-off", "cache-on")
TRAINABLE_MODES = ("lora", "full")
DEFAULT_CACHE_MAX_BYTES = {
    "sensenova": 12 * 1024**3,
    "qwen_image_edit": 2 * 1024**3,
}
QWEN_ADAPTER_PATH = "relax.models.qwen_image.sft_adapter.QwenImageEditSFTAdapter"
SENSENOVA_RAY_JOB_SCRIPT = "scripts/entrypoint/ray-job.sh"
SENSENOVA_RUN_SCRIPT = "scripts/training/diffusion/run-sensenova-i2i-sft-fixed-tiers-8xgpu.sh"
TB_PROJECT_NAME = "task17-final-benchmark"
TB_LOG_DIR_RE = re.compile(r"Saving tensorboard log to ([^\r\n]+?)\.(?:\s|$)")
RESOURCE_FIELDS = (
    "time",
    "gpu",
    "memory_used_mib",
    "utilization_pct",
    "host_used_bytes",
    "host_available_bytes",
    "ray_worker_rss_kib",
    "shm_used_bytes",
    "experiments_disk_used_bytes",
)
CACHE_LINE_RE = re.compile(r"i2i condition cache rank=(\d+) stats=(\{.*\})")
STAGE_TRACKER_LINE_RE = re.compile(r"i2i condition stage tracker rank=(\d+) stats=(\{.*\})")
CORE_SCALAR_TAGS = {
    "train/loss",
    "train/grad_norm",
    "train/lr",
    "train/step",
    "perf/train_seconds",
    "perf/data_wait_seconds",
    "perf/peak_allocated_bytes",
    "perf/peak_reserved_bytes",
}


def validate_tmpdir(tmpdir: str | Path | None = None) -> Path:
    raw = str(tmpdir) if tmpdir is not None else os.environ.get("TMPDIR", "")
    if not raw.strip():
        raise ValueError("TMPDIR must be explicitly set to a workspace directory outside /tmp")
    resolved = Path(raw).resolve()
    tmp_root = Path("/tmp").resolve()
    if resolved == tmp_root or tmp_root in resolved.parents:
        raise ValueError(f"TMPDIR must point outside /tmp, got {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def ensure_clean_repo(repo: Path) -> str:
    resolved_repo = repo.resolve()
    status = subprocess.check_output(["git", "-C", str(resolved_repo), "status", "--porcelain"], text=True)
    if status.strip():
        raise ValueError(f"Repository working tree at {resolved_repo} has uncommitted changes:\n{status}")
    head = subprocess.check_output(["git", "-C", str(resolved_repo), "rev-parse", "HEAD"], text=True).strip()
    if not head:
        raise ValueError(f"Unable to resolve HEAD commit for {resolved_repo}")
    return head


def parse_tiers(raw: str) -> list[int] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    tiers = [int(item.strip()) for item in stripped.split(",") if item.strip()]
    if not tiers or any(val <= 0 for val in tiers):
        raise ValueError(f"fixed_pixels_tiers must contain positive integers, got {raw!r}")
    return tiers


def build_i2i_sft_config(
    *,
    model_family: str,
    data_dir: Path,
    dataset_size: int,
    max_pixels: int,
    conditioning_images: int,
    attention_implementation: str,
    deterministic_attention: bool,
    fixed_pixels_tiers: str,
    seed: int,
    image_prefetch_depth: int,
    image_prefetch_workers: int,
    dp_tier_micro_balance: bool,
    dp_tier_rank_rotation: bool,
    cache_enabled: bool,
    max_cache_entries: int,
    max_cache_bytes: int,
    stage_metrics: bool,
    prefix_gradient_checkpointing: bool,
    transformer_gradient_checkpointing: bool,
) -> dict[str, Any]:
    if model_family not in MODEL_FAMILIES:
        raise ValueError(f"Unsupported model_family: {model_family!r}")
    if dataset_size <= 0 or max_pixels <= 0 or conditioning_images <= 0:
        raise ValueError("dataset_size, max_pixels and conditioning_images must be positive")
    if image_prefetch_depth < 0 or image_prefetch_workers <= 0:
        raise ValueError("image_prefetch_depth must be nonnegative and image_prefetch_workers positive")
    if dp_tier_rank_rotation and not dp_tier_micro_balance:
        raise ValueError("dp_tier_rank_rotation requires dp_tier_micro_balance")
    if max_cache_entries <= 0 or max_cache_bytes <= 0:
        raise ValueError("max_cache_entries and max_cache_bytes must be positive")

    config: dict[str, Any] = {
        "data_root": str(data_dir),
        "dataset_size": int(dataset_size),
        "max_pixels": int(max_pixels),
        "conditioning_images": int(conditioning_images),
        "attention_implementation": str(attention_implementation),
        "deterministic_attention": bool(deterministic_attention),
        "fixed_pixels_tiers": parse_tiers(fixed_pixels_tiers),
        "seed": int(seed),
        "image_prefetch_depth": int(image_prefetch_depth),
        "image_prefetch_workers": int(image_prefetch_workers),
        "condition_cache_enabled": bool(cache_enabled),
        "condition_cache_max_entries": int(max_cache_entries),
        "condition_cache_max_bytes": int(max_cache_bytes),
        "condition_stage_metrics": bool(stage_metrics),
    }
    if dp_tier_micro_balance:
        config["dp_tier_micro_balance"] = True
    if dp_tier_rank_rotation:
        config["dp_tier_rank_rotation"] = True
    if model_family == "sensenova":
        config["prefix_gradient_checkpointing"] = bool(prefix_gradient_checkpointing)
    else:
        config["transformer_gradient_checkpointing"] = bool(transformer_gradient_checkpointing)
    return config


def build_benchmark_spec(args: argparse.Namespace, tmpdir: Path) -> dict[str, Any]:
    if args.model_family not in MODEL_FAMILIES:
        raise ValueError(f"Unsupported model_family: {args.model_family!r}")
    if args.mode not in MODES:
        raise ValueError(f"Unsupported mode: {args.mode!r}")
    if args.trainable_mode not in TRAINABLE_MODES:
        raise ValueError(f"Unsupported trainable_mode: {args.trainable_mode!r}")
    if args.gpus <= 0 or args.gpus_per_node <= 0 or args.gpus % args.gpus_per_node != 0:
        raise ValueError("gpus must be a positive multiple of gpus_per_node")
    if args.global_batch_size <= 0 or args.global_batch_size % args.gpus != 0:
        raise ValueError("global_batch_size must be positive and divisible by gpus")
    if args.steps <= 0:
        raise ValueError("steps must be positive")

    repo = args.repo.resolve()
    model_path = args.model_path.resolve()
    data_dir = args.data_dir.resolve()
    metadata_path = args.metadata_path.resolve() if args.metadata_path is not None else (data_dir / "train.json")
    output_dir = args.output.resolve()
    megatron_path = args.megatron_path.resolve()
    job_id = args.job_id if args.job_id else output_dir.name

    cache_enabled = args.mode == "cache-on"
    max_cache_bytes = (
        int(args.max_cache_bytes) if args.max_cache_bytes is not None else DEFAULT_CACHE_MAX_BYTES[args.model_family]
    )
    effective_lora_rank = 0 if args.trainable_mode == "full" else int(args.lora_rank)
    if args.trainable_mode == "lora" and effective_lora_rank <= 0:
        raise ValueError("lora_rank must be positive when trainable_mode is lora")
    effective_lr = float(args.lr) if args.lr is not None else (1e-6 if args.trainable_mode == "full" else 1e-4)

    i2i_config = build_i2i_sft_config(
        model_family=args.model_family,
        data_dir=data_dir,
        dataset_size=args.dataset_size,
        max_pixels=args.max_pixels,
        conditioning_images=args.conditioning_images,
        attention_implementation=args.attention_implementation,
        deterministic_attention=args.deterministic_attention,
        fixed_pixels_tiers=args.fixed_pixels_tiers,
        seed=args.seed,
        image_prefetch_depth=args.image_prefetch_depth,
        image_prefetch_workers=args.image_prefetch_workers,
        dp_tier_micro_balance=args.dp_tier_micro_balance,
        dp_tier_rank_rotation=args.dp_tier_rank_rotation,
        cache_enabled=cache_enabled,
        max_cache_entries=args.max_cache_entries,
        max_cache_bytes=max_cache_bytes,
        stage_metrics=args.stage_metrics,
        prefix_gradient_checkpointing=bool(args.prefix_gradient_checkpointing),
        transformer_gradient_checkpointing=bool(args.transformer_gradient_checkpointing),
    )

    driver_pythonpath = f"{repo}:{megatron_path}"
    tensorboard_dir = output_dir / "tensorboard"
    save_interval = int(args.save_interval) if args.save_interval is not None else int(args.steps)

    env_overrides: dict[str, str] = {
        "RELAX_SKIP_CLUSTER_CLEANUP": "1",
        "RAY_NO_WAIT": "1",
        "CONDITION_CACHE_ENABLED": "1" if cache_enabled else "0",
        "CONDITION_CACHE_MAX_ENTRIES": str(args.max_cache_entries),
        "CONDITION_CACHE_MAX_BYTES": str(max_cache_bytes),
        "CONDITION_STAGE_METRICS": "1" if args.stage_metrics else "0",
        "MODEL_PATH": str(model_path),
        "DATA_ROOT": str(data_dir),
        "METADATA_PATH": str(metadata_path),
        "DATASET_SIZE": str(args.dataset_size),
        "MODE": args.trainable_mode,
        "GPUS": str(args.gpus),
        "GPUS_PER_NODE": str(args.gpus_per_node),
        "GLOBAL_BATCH_SIZE": str(args.global_batch_size),
        "STEPS": str(args.steps),
        "SEED": str(args.seed),
        "MAX_PIXELS": str(args.max_pixels),
        "FIXED_PIXELS_TIERS": args.fixed_pixels_tiers,
        "CONDITIONING_IMAGES": str(args.conditioning_images),
        "ATTENTION_IMPLEMENTATION": args.attention_implementation,
        "DETERMINISTIC_ATTENTION": "1" if args.deterministic_attention else "0",
        "IMAGE_PREFETCH_DEPTH": str(args.image_prefetch_depth),
        "IMAGE_PREFETCH_WORKERS": str(args.image_prefetch_workers),
        "IMAGE_DP_TIER_MICRO_BALANCE": "1" if args.dp_tier_micro_balance else "0",
        "IMAGE_DP_TIER_RANK_ROTATION": "1" if args.dp_tier_rank_rotation else "0",
        "LORA_RANK": str(effective_lora_rank),
        "LR": str(effective_lr),
        "LR_WARMUP_ITERS": str(args.lr_warmup_iters),
        "JOB_ID": job_id,
        "RAY_DASHBOARD_ADDRESS": args.address,
        "DRIVER_PYTHONPATH": driver_pythonpath,
        "TENSORBOARD_DIR": str(tensorboard_dir),
        "TMPDIR": str(tmpdir),
        "TZ": "Asia/Shanghai",
    }
    if args.save_checkpoint:
        env_overrides["SAVE_DIR"] = str(output_dir / "checkpoints")
        env_overrides["SAVE_INTERVAL"] = str(save_interval)

    if args.model_family == "sensenova":
        env_overrides["PREFIX_GRADIENT_CHECKPOINTING"] = "1" if args.prefix_gradient_checkpointing else "0"
        command = [
            "bash",
            SENSENOVA_RAY_JOB_SCRIPT,
            SENSENOVA_RUN_SCRIPT,
            "--fsdp-load-wave-size",
            "1",
            "--use-tensorboard",
            "--tb-project-name",
            TB_PROJECT_NAME,
            "--tb-experiment-name",
            job_id,
            "--lr-warmup-iters",
            str(args.lr_warmup_iters),
        ]
    else:
        env_overrides["TRANSFORMER_GRADIENT_CHECKPOINTING"] = "1" if args.transformer_gradient_checkpointing else "0"
        runtime_env = {
            "worker_process_setup_hook": "relax.utils.logging_utils.install_asyncio_noise_filter",
            "env_vars": {
                "PYTHONUNBUFFERED": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "RAY_OVERRIDE_JOB_RUNTIME_ENV": "1",
                "TENSORBOARD_DIR": str(tensorboard_dir),
                "TMPDIR": str(tmpdir),
                "TZ": "Asia/Shanghai",
                "CONDITION_CACHE_ENABLED": env_overrides["CONDITION_CACHE_ENABLED"],
                "CONDITION_CACHE_MAX_ENTRIES": env_overrides["CONDITION_CACHE_MAX_ENTRIES"],
                "CONDITION_CACHE_MAX_BYTES": env_overrides["CONDITION_CACHE_MAX_BYTES"],
                "CONDITION_STAGE_METRICS": env_overrides["CONDITION_STAGE_METRICS"],
            },
        }
        extra_cli: list[str] = []
        if args.save_checkpoint:
            extra_cli.extend(["--save", str(output_dir / "checkpoints"), "--save-interval", str(save_interval)])
        command = [
            "ray",
            "job",
            "submit",
            "--no-wait",
            "--address",
            args.address,
            "--submission-id",
            job_id,
            "--runtime-env-json",
            json.dumps(runtime_env),
            "--",
            "env",
            f"PYTHONPATH={driver_pythonpath}",
            "python3",
            "-m",
            "relax.entrypoints.train",
            "--train-backend",
            "fsdp",
            "--loss-type",
            "sft",
            "--generation-task",
            "i2i",
            "--model-adapter-path",
            QWEN_ADAPTER_PATH,
            "--model-path",
            str(model_path),
            "--prompt-data",
            str(metadata_path),
            "--i2i-sft-config",
            json.dumps(i2i_config),
            "--resource",
            json.dumps({"actor": [1, int(args.gpus)], "sft": [1, 0]}),
            "--actor-num-nodes",
            str(args.gpus // args.gpus_per_node),
            "--actor-num-gpus-per-node",
            str(args.gpus_per_node),
            "--num-gpus-per-node",
            str(args.gpus_per_node),
            "--fsdp-trainable-mode",
            args.trainable_mode,
            "--fsdp-master-dtype",
            "fp32",
            "--lora-rank",
            str(effective_lora_rank),
            "--lora-alpha",
            str(effective_lora_rank),
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            str(args.global_batch_size),
            "--rollout-batch-size",
            str(args.global_batch_size),
            "--n-samples-per-prompt",
            "1",
            "--num-rollout",
            str(args.steps),
            "--seed",
            str(args.seed),
            "--lr",
            str(effective_lr),
            "--lr-warmup-iters",
            str(args.lr_warmup_iters),
            "--weight-decay",
            "0.01",
            "--adam-beta1",
            "0.9",
            "--adam-beta2",
            "0.999",
            "--adam-eps",
            "1e-8",
            "--clip-grad",
            "1.0",
            "--fsdp-load-wave-size",
            "1",
            "--use-tensorboard",
            "--tb-project-name",
            TB_PROJECT_NAME,
            "--tb-experiment-name",
            job_id,
            *extra_cli,
        ]

    steps_per_epoch = math.ceil(args.dataset_size / args.global_batch_size)
    return {
        "model_family": args.model_family,
        "mode": args.mode,
        "job_id": job_id,
        "repo": str(repo),
        "model_path": str(model_path),
        "data_dir": str(data_dir),
        "metadata_path": str(metadata_path),
        "output_dir": str(output_dir),
        "dataset_size": int(args.dataset_size),
        "global_batch_size": int(args.global_batch_size),
        "steps": int(args.steps),
        "steps_per_epoch": int(steps_per_epoch),
        "gpus": int(args.gpus),
        "gpus_per_node": int(args.gpus_per_node),
        "trainable_mode": args.trainable_mode,
        "lora_rank": effective_lora_rank,
        "lr": effective_lr,
        "stage_metrics": bool(args.stage_metrics),
        "i2i_sft_config": i2i_config,
        "env": env_overrides,
        "command": command,
    }


def _sample_resources_once(directory: Path) -> list[dict[str, Any]]:
    gpu_output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    host = psutil.virtual_memory()
    rss = sum(
        proc.info["memory_info"].rss
        for proc in psutil.process_iter(["cmdline", "memory_info"])
        if proc.info.get("memory_info") is not None and any("ray::" in item for item in (proc.info["cmdline"] or []))
    )
    common = {
        "time": time.time(),
        "host_used_bytes": host.used,
        "host_available_bytes": host.available,
        "ray_worker_rss_kib": rss // 1024,
        "shm_used_bytes": psutil.disk_usage("/dev/shm").used,
        "experiments_disk_used_bytes": psutil.disk_usage(directory).used,
    }
    return [
        {**common, "gpu": int(row[0]), "memory_used_mib": int(row[1]), "utilization_pct": int(row[2])}
        for row in csv.reader(io.StringIO(gpu_output))
        if row
    ]


def _run_resource_monitor(csv_path: Path, interval: float) -> None:
    if interval <= 0:
        raise ValueError("Sampling interval must be positive")
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESOURCE_FIELDS)
        writer.writeheader()
        while True:
            writer.writerows(_sample_resources_once(csv_path.parent))
            stream.flush()
            time.sleep(interval)


def _discover_ray_working_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    for proc in psutil.process_iter(["name", "cmdline", "cwd"], ad_value=None):
        info = proc.info
        cwd = info.get("cwd")
        if not cwd:
            continue
        name = str(info.get("name") or "")
        cmdline = info.get("cmdline") or []
        is_ray = name in {"raylet", "gcs_server"} or any("ray::" in part or "raylet" in part for part in cmdline)
        if is_ray:
            path = Path(cwd)
            if path not in seen:
                seen.add(path)
                dirs.append(path)
    return dirs


def collect_tensorboard_events(
    output_dir: Path,
    repo: Path,
    start_epoch: float,
    *,
    job_id: str | None = None,
    job_log_text: str | None = None,
    search_roots: tuple[Path, ...] | None = None,
) -> list[Path]:
    tb_dest = output_dir / "tensorboard"
    tb_dest.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.rglob("events.out.tfevents*"))
    if existing:
        return existing

    base_dirs = [Path.home(), repo, *_discover_ray_working_dirs()] if search_roots is None else []
    candidates: list[Path] = (
        list(search_roots) if search_roots is not None else [d / "tensorboard_log" for d in base_dirs]
    )

    logged_dirs: list[Path] = []
    if job_log_text:
        for match in TB_LOG_DIR_RE.finditer(job_log_text):
            raw_dir = Path(match.group(1).strip())
            if raw_dir.is_absolute():
                logged_dirs.append(raw_dir)
            else:
                search_bases = base_dirs if base_dirs else [r.parent for r in candidates]
                for base in search_bases:
                    logged_dirs.append(base / raw_dir)

    copied: list[Path] = []
    seen_sources: set[Path] = set()

    def _copy_from_dir(src_dir: Path, rel_root: Path) -> None:
        if not src_dir.is_dir():
            return
        for event_file in sorted(src_dir.rglob("events.out.tfevents*")):
            resolved_src = event_file.resolve()
            if resolved_src in seen_sources:
                continue
            seen_sources.add(resolved_src)
            rel = event_file.relative_to(rel_root)
            target = tb_dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved_src, target)
            copied.append(target)

    for logged_dir in logged_dirs:
        if logged_dir.is_dir():
            _copy_from_dir(logged_dir, logged_dir)
    if copied:
        return copied

    if job_id:
        for root in candidates:
            scoped_dir = root / TB_PROJECT_NAME / job_id
            if scoped_dir.is_dir():
                _copy_from_dir(scoped_dir, root)
        return copied

    for root in candidates:
        if not root.is_dir():
            continue
        for event_file in sorted(root.rglob("events.out.tfevents*")):
            resolved_src = event_file.resolve()
            if resolved_src in seen_sources:
                continue
            seen_sources.add(resolved_src)
            if resolved_src.stat().st_mtime >= start_epoch - 0.05:
                rel = event_file.relative_to(root)
                target = tb_dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved_src, target)
                copied.append(target)
    return copied


def execute_run(args: argparse.Namespace) -> dict[str, Any]:
    tmpdir = validate_tmpdir(args.tmpdir)
    head_commit = ensure_clean_repo(args.repo)
    spec = build_benchmark_spec(args, tmpdir)

    metadata_file = Path(spec["metadata_path"])
    raw_meta = metadata_file.read_bytes()
    rows = json.loads(raw_meta)
    if not isinstance(rows, list) or len(rows) != spec["dataset_size"]:
        raise ValueError(f"Metadata row count in {metadata_file} does not match dataset_size={spec['dataset_size']}")
    spec["base_commit"] = head_commit
    spec["metadata_sha256"] = hashlib.sha256(raw_meta).hexdigest()

    client = JobSubmissionClient(args.address)
    client.list_jobs()

    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "tensorboard").mkdir(parents=True, exist_ok=True)

    (output_dir / "base-commit.txt").write_text(head_commit + "\n", encoding="utf-8")
    (output_dir / "git-status.txt").write_text("", encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "environment.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )
    (output_dir / "nvidia-smi.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True), encoding="utf-8")

    process_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CONDITION_CACHE_", "BASELINE_", "IMAGE_PREFETCH_"))
        and key not in {"SAVE_DIR", "SAVE_INTERVAL", "LOAD_DIR", "RUNTIME_ENV_JSON", "WORKING_DIR"}
    }
    process_env.update(spec["env"])

    start_epoch = time.time()
    (output_dir / "start-time.txt").write_text(
        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%F %T %Z\n"),
        encoding="utf-8",
    )
    monitor = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "_monitor",
            str(output_dir / "resources.csv"),
            "--interval",
            str(args.sample_interval),
        ],
        env=process_env,
    )
    job_id = spec["job_id"]
    job_logs = ""
    submitted = False
    terminal = False
    try:
        with (output_dir / "submit.log").open("w", encoding="utf-8") as submit_stream:
            subprocess.run(
                spec["command"],
                cwd=spec["repo"],
                env=process_env,
                stdout=submit_stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        submitted = True
        while True:
            if monitor.poll() is not None:
                raise RuntimeError(f"Resource monitor exited prematurely with code {monitor.returncode}")
            info = client.get_job_info(job_id)
            (output_dir / "job-status.json").write_text(
                json.dumps(info.dict(), indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            job_logs = client.get_job_logs(job_id)
            (output_dir / "job.log").write_text(job_logs, encoding="utf-8")
            terminal = info.status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED}
            if terminal:
                break
            time.sleep(5.0)
        (output_dir / "status.txt").write_text(info.status.value + "\n", encoding="utf-8")
        collect_tensorboard_events(
            output_dir,
            Path(spec["repo"]),
            start_epoch,
            job_id=job_id,
            job_log_text=job_logs,
        )
        if info.status != JobStatus.SUCCEEDED:
            raise RuntimeError(f"Benchmark job {job_id} finished with status {info.status.value}")
    finally:
        try:
            if submitted and not terminal:
                client.stop_job(job_id)
        finally:
            monitor.terminate()
            monitor.wait()
            end_epoch = time.time()
            (output_dir / "end-time.txt").write_text(
                datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%F %T %Z\n"),
                encoding="utf-8",
            )
            (output_dir / "walltime.json").write_text(
                json.dumps({"submit_epoch": start_epoch, "finish_epoch": end_epoch}, indent=2) + "\n",
                encoding="utf-8",
            )
    return spec


def _read_tensorboard_scalars(run_dir: Path) -> tuple[dict[str, dict[int, float]], float | None]:
    event_files = sorted(run_dir.rglob("events.out.tfevents*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found under {run_dir}")
    scalars_by_tag: dict[str, dict[int, float]] = {}
    first_wall: float | None = None
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            tag_map = scalars_by_tag.setdefault(tag, {})
            for ev in accumulator.Scalars(tag):
                tag_map[int(ev.step)] = float(ev.value)
                if tag == "perf/train_seconds":
                    first_wall = ev.wall_time if first_wall is None else min(first_wall, ev.wall_time)
    return scalars_by_tag, first_wall


def _parse_cache_stats(job_log_path: Path) -> dict[str, Any]:
    per_rank: dict[str, dict[str, Any]] = {}
    if job_log_path.is_file():
        for line in job_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = CACHE_LINE_RE.search(line)
            if match:
                per_rank[match.group(1)] = ast.literal_eval(match.group(2))
    if not per_rank:
        return {"enabled_or_logged": False, "per_rank": {}, "aggregate": None}

    requests = sum(int(s.get("requests", 0)) for s in per_rank.values())
    lookups = sum(int(s.get("lookups", 0)) for s in per_rank.values())
    local_hits = sum(int(s.get("local_hits", 0)) for s in per_rank.values())
    local_misses = sum(
        int(s.get("local_misses", int(s.get("lookups", 0)) - int(s.get("local_hits", 0)))) for s in per_rank.values()
    )
    effective_reuses = sum(int(s.get("effective_reuses", 0)) for s in per_rank.values())
    online_fallbacks = requests - effective_reuses
    group_forced_online = sum(int(s.get("group_forced_online", 0)) for s in per_rank.values())
    inserts = sum(int(s.get("inserts", 0)) for s in per_rank.values())
    evictions = sum(int(s.get("evictions", 0)) for s in per_rank.values())
    oversized_skips = sum(int(s.get("oversized_skips", 0)) for s in per_rank.values())
    version_invalidations = sum(int(s.get("version_invalidations", 0)) for s in per_rank.values())
    peak_entries_max = max(int(s.get("peak_entries", 0)) for s in per_rank.values())
    peak_charged_bytes_max = max(int(s.get("peak_charged_bytes", 0)) for s in per_rank.values())
    entries_at_close_max = max(int(s.get("entries", 0)) for s in per_rank.values())
    charged_bytes_at_close_max = max(int(s.get("charged_bytes", 0)) for s in per_rank.values())

    skipped_keys = sorted({k for s in per_rank.values() for k in s if k.startswith("skipped_")})
    skipped_totals = {key: sum(int(s.get(key, 0)) for s in per_rank.values()) for key in skipped_keys}

    return {
        "enabled_or_logged": True,
        "per_rank": {rank: per_rank[rank] for rank in sorted(per_rank, key=int)},
        "aggregate": {
            "ranks_covered": sorted(int(r) for r in per_rank),
            "requests": requests,
            "lookups": lookups,
            "local_hits": local_hits,
            "local_misses": local_misses,
            "effective_reuses": effective_reuses,
            "online_fallbacks": online_fallbacks,
            "group_forced_online": group_forced_online,
            "inserts": inserts,
            "evictions": evictions,
            "oversized_skips": oversized_skips,
            "version_invalidations": version_invalidations,
            "peak_entries_max": peak_entries_max,
            "peak_charged_bytes_max": peak_charged_bytes_max,
            "peak_charged_mib_max": peak_charged_bytes_max / (1024.0 * 1024.0),
            "entries_at_close_max": entries_at_close_max,
            "charged_bytes_at_close_max": charged_bytes_at_close_max,
            "local_hit_rate": float(local_hits / lookups) if lookups > 0 else 0.0,
            "effective_reuse_rate": float(effective_reuses / requests) if requests > 0 else 0.0,
            "online_fallback_rate": float(online_fallbacks / requests) if requests > 0 else 0.0,
            "skipped_totals": skipped_totals,
        },
    }


def _parse_stage_tracker_stats(job_log_path: Path) -> dict[str, Any]:
    per_rank: dict[str, dict[str, Any]] = {}
    if job_log_path.is_file():
        for line in job_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = STAGE_TRACKER_LINE_RE.search(line)
            if match:
                per_rank[match.group(1)] = ast.literal_eval(match.group(2))
    if not per_rank:
        return {"enabled_or_logged": False, "per_rank": {}}
    return {
        "enabled_or_logged": True,
        "per_rank": {rank: per_rank[rank] for rank in sorted(per_rank, key=int)},
    }


def _parse_resource_csv(csv_path: Path) -> dict[str, Any] | None:
    if not csv_path.is_file():
        return None
    with csv_path.open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None
    gpu_peak: dict[str, int] = {}
    for row in rows:
        gpu_id = str(row["gpu"])
        gpu_peak[gpu_id] = max(gpu_peak.get(gpu_id, 0), int(row["memory_used_mib"]))
    return {
        "samples": len(rows),
        "gpu_peak_used_mib": gpu_peak,
        "nvidia_smi_peak_mib": max(gpu_peak.values()) if gpu_peak else 0,
        "host_peak_used_bytes": max(int(row["host_used_bytes"]) for row in rows),
        "host_min_available_bytes": min(int(row["host_available_bytes"]) for row in rows),
        "ray_worker_peak_rss_kib": max(int(row["ray_worker_rss_kib"]) for row in rows),
        "shm_peak_used_bytes": max(int(row["shm_used_bytes"]) for row in rows),
        "shm_last_used_bytes": int(rows[-1]["shm_used_bytes"]),
    }


def _parse_run_walltime_bounds(run_dir: Path) -> tuple[float | None, float | None]:
    walltime_path = run_dir / "walltime.json"
    if walltime_path.is_file():
        data = json.loads(walltime_path.read_text(encoding="utf-8"))
        sub = data.get("submit_epoch")
        fin = data.get("finish_epoch")
        return (float(sub) if sub is not None else None, float(fin) if fin is not None else None)

    job_status_path = run_dir / "job-status.json"
    if job_status_path.is_file():
        info = json.loads(job_status_path.read_text(encoding="utf-8"))
        start_ms = info.get("start_time")
        end_ms = info.get("end_time")
        start_sec = float(start_ms) / 1000.0 if isinstance(start_ms, (int, float)) and start_ms > 0 else None
        end_sec = float(end_ms) / 1000.0 if isinstance(end_ms, (int, float)) and end_ms > 0 else None
        if start_sec is not None or end_sec is not None:
            return start_sec, end_sec

    tz = ZoneInfo("Asia/Shanghai")

    def _parse_stamp(path: Path) -> float | None:
        if not path.is_file():
            return None
        parts = path.read_text(encoding="utf-8").strip().split()
        if len(parts) < 2:
            return None
        dt = datetime.strptime(f"{parts[0]} {parts[1]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz)
        return dt.timestamp()

    return _parse_stamp(run_dir / "start-time.txt"), _parse_stamp(run_dir / "end-time.txt")


def summarize_single_run(
    run_dir: Path,
    *,
    steps_per_epoch: int | None = None,
    global_batch_size: int | None = None,
) -> dict[str, Any]:
    resolved_dir = run_dir.resolve()
    config_data: dict[str, Any] = {}
    config_path = resolved_dir / "config.json"
    if config_path.is_file():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))

    status = "UNKNOWN"
    status_path = resolved_dir / "status.txt"
    if status_path.is_file():
        status = status_path.read_text(encoding="utf-8").strip()
    if status not in {"SUCCEEDED", "UNKNOWN"}:
        raise ValueError(f"Run {resolved_dir} did not succeed (status={status!r})")

    base_commit = None
    commit_path = resolved_dir / "base-commit.txt"
    if commit_path.is_file():
        base_commit = commit_path.read_text(encoding="utf-8").strip()

    eff_batch_size = int(global_batch_size or config_data.get("global_batch_size") or 4)
    eff_steps_per_epoch = int(steps_per_epoch or config_data.get("steps_per_epoch") or 32)
    if eff_steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive")

    scalars, first_wall = _read_tensorboard_scalars(resolved_dir)
    if "perf/train_seconds" not in scalars or not scalars["perf/train_seconds"]:
        raise ValueError(f"Missing perf/train_seconds scalar in {resolved_dir}")
    start_bound, end_bound = _parse_run_walltime_bounds(resolved_dir)
    launch_to_first_step_seconds = (
        max(0.0, float(first_wall) - start_bound) if first_wall is not None and start_bound is not None else None
    )
    job_wall_seconds = max(0.0, end_bound - start_bound) if start_bound is not None and end_bound is not None else None

    train_seconds_map = scalars["perf/train_seconds"]
    ordered_steps = sorted(train_seconds_map)
    num_epochs = len(ordered_steps) // eff_steps_per_epoch
    if num_epochs == 0:
        raise ValueError(
            f"Run {resolved_dir} recorded {len(ordered_steps)} steps, fewer than steps_per_epoch={eff_steps_per_epoch}"
        )

    epochs: dict[str, dict[str, float]] = {}
    for ep_idx in range(num_epochs):
        ep_steps = ordered_steps[ep_idx * eff_steps_per_epoch : (ep_idx + 1) * eff_steps_per_epoch]
        window = [train_seconds_map[s] for s in ep_steps]
        steady = window[1:] if (ep_idx == 0 and len(window) > 1) else window
        mean_sec = statistics.mean(steady)
        stdev_sec = statistics.stdev(steady) if len(steady) > 1 else 0.0
        epochs[f"epoch{ep_idx + 1}"] = {
            "mean_step_seconds": mean_sec,
            "stdev_step_seconds": stdev_sec,
            "sum_seconds": sum(window),
            "throughput_samples_per_sec": eff_batch_size / mean_sec if mean_sec > 0 else 0.0,
        }

    alloc_map = scalars.get("perf/peak_allocated_bytes", {})
    reserved_map = scalars.get("perf/peak_reserved_bytes", {})
    peak_alloc_max = int(max(alloc_map.values())) if alloc_map else 0
    peak_reserved_max = int(max(reserved_map.values())) if reserved_map else 0

    extra_scalars: dict[str, dict[str, float]] = {}
    steady_start_step = ordered_steps[(num_epochs - 1) * eff_steps_per_epoch]
    for tag, step_vals in sorted(scalars.items()):
        if tag in CORE_SCALAR_TAGS or not step_vals:
            continue
        all_vals = [step_vals[s] for s in sorted(step_vals)]
        steady_vals = [v for s, v in sorted(step_vals.items()) if s >= steady_start_step]
        extra_scalars[tag] = {
            "mean": statistics.mean(all_vals),
            "steady_mean": statistics.mean(steady_vals) if steady_vals else statistics.mean(all_vals),
            "last": all_vals[-1],
        }

    mib = 1024.0 * 1024.0
    gib = 1024.0**3
    resources = _parse_resource_csv(resolved_dir / "resources.csv")
    cache_info = _parse_cache_stats(resolved_dir / "job.log")
    stage_tracker_info = _parse_stage_tracker_stats(resolved_dir / "job.log")

    return {
        "run": resolved_dir.name,
        "path": str(resolved_dir),
        "status": status,
        "base_commit": base_commit,
        "model_family": config_data.get("model_family"),
        "mode": config_data.get("mode"),
        "steps": len(ordered_steps),
        "steps_per_epoch": eff_steps_per_epoch,
        "global_batch_size": eff_batch_size,
        "first_step_wall_time": first_wall,
        "launch_to_first_step_seconds": launch_to_first_step_seconds,
        "first_step_seconds": train_seconds_map[ordered_steps[0]],
        "train_seconds_total": sum(train_seconds_map.values()),
        "job_wall_seconds": job_wall_seconds,
        "epochs": epochs,
        "scalars": scalars,
        "extra_scalars": extra_scalars,
        "memory": {
            "peak_allocated_bytes": peak_alloc_max,
            "peak_allocated_mib": peak_alloc_max / mib,
            "peak_allocated_gib": peak_alloc_max / gib,
            "peak_reserved_bytes": peak_reserved_max,
            "peak_reserved_mib": peak_reserved_max / mib,
            "peak_reserved_gib": peak_reserved_max / gib,
            "resources": resources,
        },
        "cache": cache_info,
        "stage_tracker": stage_tracker_info,
    }


def compare_benchmark_pair(
    cache_off_dir: Path,
    cache_on_dir: Path,
    *,
    steps_per_epoch: int | None = None,
    global_batch_size: int | None = None,
) -> dict[str, Any]:
    off = summarize_single_run(cache_off_dir, steps_per_epoch=steps_per_epoch, global_batch_size=global_batch_size)
    on = summarize_single_run(cache_on_dir, steps_per_epoch=steps_per_epoch, global_batch_size=global_batch_size)

    if off["base_commit"] and on["base_commit"] and off["base_commit"] != on["base_commit"]:
        raise ValueError(
            f"Commit mismatch between cache-off ({off['base_commit']}) and cache-on ({on['base_commit']})"
        )
    if off["steps"] != on["steps"] or off["steps_per_epoch"] != on["steps_per_epoch"]:
        raise ValueError("Step count or steps_per_epoch mismatch between cache-off and cache-on runs")

    step_parity: dict[str, dict[str, Any]] = {}
    for tag in ("train/loss", "train/grad_norm", "train/lr"):
        off_series = off["scalars"].get(tag)
        on_series = on["scalars"].get(tag)
        if tag in ("train/loss", "train/grad_norm"):
            if not off_series or not on_series:
                raise ValueError(f"Missing required training scalar {tag!r}")
        elif not off_series and not on_series:
            continue
        if set(off_series or {}) != set(on_series or {}):
            raise ValueError(f"Logged step indices differ for {tag!r}")
        assert off_series is not None and on_series is not None
        sorted_steps = sorted(off_series)
        abs_diffs: list[float] = []
        rel_diffs: list[float] = []
        zero_ref_violations = 0
        within_tol = True
        for s in sorted_steps:
            ref_val = float(off_series[s])
            cand_val = float(on_series[s])
            if not (math.isfinite(ref_val) and math.isfinite(cand_val)):
                raise ValueError(
                    f"Non-finite scalar value for {tag!r} at step {s}: cache-off={ref_val}, cache-on={cand_val}"
                )
            diff = abs(cand_val - ref_val)
            abs_diffs.append(diff)
            if ref_val == 0.0:
                if cand_val != 0.0:
                    zero_ref_violations += 1
                    within_tol = False
                rel_diffs.append(0.0)
            else:
                rel = diff / abs(ref_val)
                if rel > 0.01:
                    within_tol = False
                rel_diffs.append(rel)
        max_abs = max(abs_diffs)
        max_rel: float | None = None if zero_ref_violations > 0 else max(rel_diffs)
        step_parity[tag] = {
            "steps": len(sorted_steps),
            "identical_steps": sum(d == 0.0 for d in abs_diffs),
            "zero_ref_violations": zero_ref_violations,
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "within_1pct_tolerance": within_tol,
        }

    common_epochs = [ep for ep in off["epochs"] if ep in on["epochs"]]
    if not common_epochs:
        raise ValueError("No complete epochs available for comparison")
    steady_epoch = common_epochs[-1]

    per_epoch_comparison: dict[str, dict[str, float]] = {}
    for ep in common_epochs:
        off_ep = off["epochs"][ep]
        on_ep = on["epochs"][ep]
        gain_pct = (off_ep["mean_step_seconds"] / on_ep["mean_step_seconds"] - 1.0) * 100.0
        reduction_pct = (1.0 - on_ep["mean_step_seconds"] / off_ep["mean_step_seconds"]) * 100.0
        per_epoch_comparison[ep] = {
            "cache_off_mean_step_seconds": off_ep["mean_step_seconds"],
            "cache_on_mean_step_seconds": on_ep["mean_step_seconds"],
            "cache_off_sum_seconds": off_ep["sum_seconds"],
            "cache_on_sum_seconds": on_ep["sum_seconds"],
            "throughput_gain_pct": gain_pct,
            "step_time_reduction_pct": reduction_pct,
        }

    off_steady = off["epochs"][steady_epoch]["mean_step_seconds"]
    on_steady = on["epochs"][steady_epoch]["mean_step_seconds"]
    steady_gain_pct = (off_steady / on_steady - 1.0) * 100.0
    steady_reduction_pct = (1.0 - on_steady / off_steady) * 100.0
    total_reduction_pct = (1.0 - on["train_seconds_total"] / off["train_seconds_total"]) * 100.0

    epoch1_build_cost = on["epochs"]["epoch1"]["sum_seconds"] - off["epochs"]["epoch1"]["sum_seconds"]
    batch_size = off["global_batch_size"]
    steady_saving_per_sample = (off_steady - on_steady) / batch_size
    if epoch1_build_cost <= 0:
        break_even_samples: int | None = 0
    elif steady_saving_per_sample > 0:
        break_even_samples = math.ceil(epoch1_build_cost / steady_saving_per_sample)
    else:
        break_even_samples = None

    mib = 1024.0 * 1024.0
    alloc_delta_bytes = on["memory"]["peak_allocated_bytes"] - off["memory"]["peak_allocated_bytes"]
    reserved_delta_bytes = on["memory"]["peak_reserved_bytes"] - off["memory"]["peak_reserved_bytes"]
    off_res = off["memory"]["resources"]
    on_res = on["memory"]["resources"]
    nvidia_smi_delta_mib = (
        int(on_res["nvidia_smi_peak_mib"]) - int(off_res["nvidia_smi_peak_mib"])
        if off_res is not None and on_res is not None
        else None
    )

    off_clean = {k: v for k, v in off.items() if k != "scalars"}
    on_clean = {k: v for k, v in on.items() if k != "scalars"}

    return {
        "base_commit": on["base_commit"] or off["base_commit"],
        "model_family": on["model_family"] or off["model_family"],
        "steps": off["steps"],
        "steps_per_epoch": off["steps_per_epoch"],
        "global_batch_size": batch_size,
        "step_parity": step_parity,
        "performance": {
            "steady_epoch": steady_epoch,
            "cache_off_steady_step_seconds": off_steady,
            "cache_on_steady_step_seconds": on_steady,
            "steady_throughput_gain_pct": steady_gain_pct,
            "steady_step_time_reduction_pct": steady_reduction_pct,
            "cache_off_first_step_seconds": off["first_step_seconds"],
            "cache_on_first_step_seconds": on["first_step_seconds"],
            "cache_off_launch_to_first_step_seconds": off["launch_to_first_step_seconds"],
            "cache_on_launch_to_first_step_seconds": on["launch_to_first_step_seconds"],
            "epoch1_build_cost_seconds": epoch1_build_cost,
            "steady_saving_per_sample_seconds": steady_saving_per_sample,
            "break_even_samples_estimate": break_even_samples,
            "cache_off_total_train_seconds": off["train_seconds_total"],
            "cache_on_total_train_seconds": on["train_seconds_total"],
            "total_train_time_reduction_pct": total_reduction_pct,
            "cache_off_job_wall_seconds": off["job_wall_seconds"],
            "cache_on_job_wall_seconds": on["job_wall_seconds"],
            "per_epoch": per_epoch_comparison,
        },
        "cache_stats": on["cache"],
        "memory_comparison": {
            "cache_off_peak_allocated_bytes": off["memory"]["peak_allocated_bytes"],
            "cache_on_peak_allocated_bytes": on["memory"]["peak_allocated_bytes"],
            "peak_allocated_delta_bytes": alloc_delta_bytes,
            "peak_allocated_delta_mib": alloc_delta_bytes / mib,
            "cache_off_peak_reserved_bytes": off["memory"]["peak_reserved_bytes"],
            "cache_on_peak_reserved_bytes": on["memory"]["peak_reserved_bytes"],
            "peak_reserved_delta_bytes": reserved_delta_bytes,
            "peak_reserved_delta_mib": reserved_delta_bytes / mib,
            "cache_off_nvidia_smi_peak_mib": off_res["nvidia_smi_peak_mib"] if off_res else None,
            "cache_on_nvidia_smi_peak_mib": on_res["nvidia_smi_peak_mib"] if on_res else None,
            "nvidia_smi_peak_delta_mib": nvidia_smi_delta_mib,
        },
        "runs": {
            "cache_off": off_clean,
            "cache_on": on_clean,
        },
    }


def _add_common_run_arguments(parser: argparse.ArgumentParser, *, include_mode: bool = True) -> None:
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, required=True)
    if include_mode:
        parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model-path", "--model", dest="model_path", type=Path, required=True)
    parser.add_argument("--data-dir", "--data", dest="data_dir", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--gpus-per-node", type=int, default=2)
    parser.add_argument("--global-batch-size", type=int, default=4)
    parser.add_argument("--trainable-mode", choices=TRAINABLE_MODES, default="lora")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-warmup-iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--fixed-pixels-tiers", type=str, default="")
    parser.add_argument("--conditioning-images", type=int, default=1)
    parser.add_argument("--attention-implementation", type=str, default="flash_attention_2")
    parser.add_argument("--deterministic-attention", action="store_true")
    parser.add_argument("--image-prefetch-depth", type=int, default=2)
    parser.add_argument("--image-prefetch-workers", type=int, default=2)
    parser.add_argument("--dp-tier-micro-balance", action="store_true")
    parser.add_argument("--dp-tier-rank-rotation", action="store_true")
    parser.add_argument("--max-cache-entries", type=int, default=256)
    parser.add_argument("--max-cache-bytes", type=int, default=None)
    parser.add_argument("--stage-metrics", action="store_true")
    parser.add_argument("--prefix-gradient-checkpointing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--transformer-gradient-checkpointing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--job-id", type=str, default=None)
    parser.add_argument("--address", type=str, default="http://127.0.0.1:8265")
    parser.add_argument("--megatron-path", type=Path, default=Path("/root/Megatron-LM"))
    parser.add_argument("--sample-interval", type=float, default=5.0)
    parser.add_argument("--tmpdir", type=Path, default=None)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_final_benchmark.py")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    run_parser = subparsers.add_parser("run")
    _add_common_run_arguments(run_parser, include_mode=True)

    pair_parser = subparsers.add_parser("pair")
    _add_common_run_arguments(pair_parser, include_mode=False)

    sum_parser = subparsers.add_parser("summarize")
    sum_parser.add_argument("--cache-off", "--reference", dest="cache_off", type=Path, required=True)
    sum_parser.add_argument("--cache-on", "--candidate", dest="cache_on", type=Path, required=True)
    sum_parser.add_argument("--output", type=Path, default=None)
    sum_parser.add_argument("--steps-per-epoch", type=int, default=None)
    sum_parser.add_argument("--global-batch-size", type=int, default=None)

    mon_parser = subparsers.add_parser("_monitor")
    mon_parser.add_argument("csv_path", type=Path)
    mon_parser.add_argument("--interval", type=float, default=5.0)

    return parser


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    known_subcommands = {"run", "pair", "summarize", "_monitor", "-h", "--help"}
    if raw_argv and raw_argv[0] not in known_subcommands:
        raw_argv = ["run", *raw_argv]
    return build_arg_parser().parse_args(raw_argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_cli_args(argv)
    if args.subcommand == "_monitor":
        _run_resource_monitor(args.csv_path, args.interval)
        return
    if args.subcommand == "run":
        execute_run(args)
        return
    if args.subcommand == "pair":
        root_out = args.output.resolve()
        root_out.mkdir(parents=True, exist_ok=False)
        for mode in MODES:
            mode_args = argparse.Namespace(**vars(args))
            mode_args.subcommand = "run"
            mode_args.mode = mode
            mode_args.output = root_out / mode
            mode_args.job_id = f"{root_out.name}-{mode}"
            execute_run(mode_args)
        report = compare_benchmark_pair(root_out / "cache-off", root_out / "cache-on")
        summary_file = root_out / "comparison_summary.json"
        summary_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if args.subcommand == "summarize":
        report = compare_benchmark_pair(
            args.cache_off,
            args.cache_on,
            steps_per_epoch=args.steps_per_epoch,
            global_batch_size=args.global_batch_size,
        )
        serialized = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
        return


if __name__ == "__main__":
    main()
