from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_tracker import (
    CANONICAL_SCHEMA_IDS,
    QWEN_IMAGE_EDIT_TRACKER_SCHEMA,
    SENSENOVA_TRACKER_SCHEMA,
    ConditionTracker,
    ImageBatchSampler,
    assign_image_batch_positions,
    compute_past_key_values_bytes,
    summarize_baseline_dir,
)


SCRIPT_PATH = Path(__file__).with_name("baseline_tracker.py")
ARCHIVED_QWEN_STATS = Path(
    "/home/xbei/Relax/Relax/output/task17-qwen-experiments-20261120/"
    "qwen-campaign-20261120/qwen-baseline-tracker-r1/baseline_stats"
)
ARCHIVED_SENSENOVA_STATS = Path(
    "/home/xbei/Relax/Relax/output/task17-a100-experiments-20261114/a100-B1-r1-20261114/baseline_stats"
)


def _make_sensenova_rows() -> list[dict[str, object]]:
    return [
        {"prompt": "edit prompt A", "image": "t0.png", "edit_image": ["r0_a.png", "r0_b.png"]},
        {"prompt": "edit prompt B", "image": "t1.png", "edit_image": ["r1.png"]},
        {"prompt": "edit prompt A", "image": "t2.png", "edit_image": ["r0_a.png", "r0_b.png"]},
        {"prompt": "edit prompt C", "image": "t3.png", "edit_image": ["r3.png"]},
        {"prompt": "edit prompt D", "image": "t4.png", "edit_image": ["r4.png"]},
    ]


def test_sensenova_repeat_and_padding_counts_across_epochs(tmp_path: Path) -> None:
    rows = _make_sensenova_rows()
    dataset_size = len(rows)
    global_batch_size = 4
    world_size = 2
    micro_batches = global_batch_size // world_size
    seed = 42
    config = {"max_pixels": 1048576, "fixed_pixels_tiers": None, "seed": seed}
    sampler = ImageBatchSampler(dataset_size, global_batch_size, seed)

    trackers = [
        ConditionTracker(
            rank=r,
            world_size=world_size,
            micro_batches=micro_batches,
            dataset_size=dataset_size,
            output_dir=tmp_path,
            warmup_steps=1,
            seed=seed,
        )
        for r in range(world_size)
    ]

    for step in range(4):
        batch_ids = sampler.batch(step)
        for r in range(world_size):
            tracker = trackers[r]
            tracker.begin_step(step, torch.device("cpu"))
            rank_ids = batch_ids[r::world_size]
            for micro, sample_id in enumerate(rank_ids):
                row = rows[sample_id]
                tracker.begin_micro(
                    micro=micro,
                    sample_id=sample_id,
                    row=row,
                    config=config,
                    training_mode="lora",
                    height=64,
                    width=64,
                )
                edit_list = list(row["edit_image"])
                with tracker.host_stage("ref_image_preprocess_ms"):
                    for img_idx in range(len(edit_list)):
                        pv = torch.zeros((16, 64), dtype=torch.bfloat16)
                        ghw = torch.tensor([[4, 4]], dtype=torch.int64)
                        tracker.record_transfer("ref_pixel_values", pv, image_index=img_idx)
                        tracker.record_transfer("ref_grid_hw", ghw, image_index=img_idx)

                tracker.set_prefix_context(str(row["prompt"]), is_positive=True, think_mode=False)
                input_ids = torch.zeros((1, 12), dtype=torch.int64)
                tracker.record_transfer("prefix_input_ids", input_ids)

                with tracker.gpu_stage("ref_vision_encode_ms"):
                    tracker.record_encode(
                        "ref_vision_encode",
                        num_items=len(edit_list),
                        feature_bytes={"ref_vision_embeds_bytes": len(edit_list) * 1024},
                    )
                with tracker.gpu_stage("prefix_encode_ms"):
                    tracker.record_encode(
                        "prefix_encode",
                        num_items=1,
                        feature_bytes={"past_key_values_bytes": 4096, "indexes_image_bytes": 128},
                    )

                with tracker.host_stage("target_image_preprocess_ms"):
                    latents = torch.zeros((1, 16, 8, 8), dtype=torch.bfloat16)
                    tracker.record_transfer("target_input_latents", latents)

                with tracker.gpu_stage("gen_vision_encode_ms"):
                    tracker.record_encode("gen_vision_encode", num_items=1, eligible=False)
                with tracker.gpu_stage("dit_forward_ms"):
                    pass
                with tracker.gpu_stage("backward_ms"):
                    pass

            with tracker.gpu_stage("optimizer_ms"):
                pass
            tracker.end_step(step, data_wait_seconds=0.002, train_seconds=0.020)

    summaries = [t.save_summary() for t in trackers]
    agg = summarize_baseline_dir(tmp_path)

    assert agg["tracker_schema"] == "sensenova"
    assert agg["sample_stats"]["total_samples"] == 16
    assert agg["sample_stats"]["global_unique_rows"] == 5
    assert agg["sample_stats"]["padding_samples"] == 6
    assert sum(s["sample_stats"]["padding_samples"] for s in summaries) == 6
    assert agg["sample_stats"]["global_repeated_samples"] == 11

    ref_enc = agg["encoding_stats"]["ref_vision_encode"]
    prefix_enc = agg["encoding_stats"]["prefix_encode"]
    gen_enc = agg["encoding_stats"]["gen_vision_encode"]

    assert ref_enc["eligible"] is True
    assert ref_enc["calls"] == 16
    assert ref_enc["global_repeated_calls"] == 12
    all_consumed_ids = [sid for step in range(4) for sid in sampler.batch(step)]
    expected_encoded_images = sum(len(rows[sid]["edit_image"]) for sid in all_consumed_ids)
    assert ref_enc["encoded_images"] == expected_encoded_images

    assert prefix_enc["eligible"] is True
    assert prefix_enc["calls"] == 16
    assert prefix_enc["global_repeated_calls"] == 12

    assert gen_enc["eligible"] is False
    assert gen_enc["calls"] == 16
    assert gen_enc["local_repeated_calls"] == 0
    assert gen_enc["global_repeated_calls"] == 0
    assert len(agg["repeat_evidence"]["global_examples"]) > 0


def test_dp_tier_micro_balance_padding_flags(tmp_path: Path) -> None:
    dataset_size = 5
    global_batch_size = 4
    world_size = 2
    seed = 7
    config = {
        "max_pixels": 1048576,
        "fixed_pixels_tiers": [262144, 1048576],
        "seed": seed,
        "dp_tier_micro_balance": True,
        "dp_tier_rank_rotation": True,
    }
    rows = _make_sensenova_rows()
    sampler = ImageBatchSampler(dataset_size, global_batch_size, seed)
    trackers = [
        ConditionTracker(
            rank=r,
            world_size=world_size,
            micro_batches=global_batch_size // world_size,
            dataset_size=dataset_size,
            output_dir=tmp_path,
            warmup_steps=0,
            seed=seed,
        )
        for r in range(world_size)
    ]

    expected_micro_records: dict[int, list[tuple[int, list[int], list[bool]]]] = {r: [] for r in range(world_size)}
    for step in range(4):
        tagged = sampler.batch_with_padding(step)
        raw_ids = [sid for sid, _ in tagged]
        positions = assign_image_batch_positions(raw_ids, config, step=step, world=world_size)
        for r in range(world_size):
            trackers[r].begin_step(step, torch.device("cpu"))
            rank_positions = positions[r::world_size]
            step_sample_ids: list[int] = []
            step_padding_flags: list[bool] = []
            for micro, pos in enumerate(rank_positions):
                sid, is_pad = tagged[pos]
                step_sample_ids.append(int(sid))
                step_padding_flags.append(bool(is_pad))
                trackers[r].begin_micro(micro, sid, rows[sid], config, "lora", 64, 64)
                assert trackers[r]._current_micro_records[micro]["is_padding"] is bool(is_pad)
            expected_micro_records[r].append((step, step_sample_ids, step_padding_flags))
            trackers[r].end_step(step, 0.001, 0.01)

    for r in range(world_size):
        step_lines = [
            json.loads(line)
            for line in (tmp_path / f"rank_{r}_steps.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(step_lines) == len(expected_micro_records[r])
        for rec, (expected_step, expected_sids, expected_pads) in zip(
            step_lines, expected_micro_records[r], strict=True
        ):
            assert rec["step"] == expected_step
            assert [m["is_padding"] for m in rec["micros"]] == expected_pads
            assert [m["sample_id"] for m in rec["micros"]] == expected_sids

    for t in trackers:
        t.save_summary()
    agg = summarize_baseline_dir(tmp_path)
    assert agg["sample_stats"]["padding_samples"] == 6
    assert sum(t.padding_samples for t in trackers) == 6


def test_qwen_schema_dual_ref_and_vl_h2d_repeat_identity(tmp_path: Path) -> None:
    dual_dir = tmp_path / "qwen_dual"
    dual_prepared = {
        "tracker_keys": {
            "prompt_key": "prompt-dual-0",
            "ref_vl_pixels_key": "vl-pixels-dual-0",
            "ref_vae_image_keys": ["vae-ref-a", "vae-ref-b"],
            "target_image_key": "target-0",
        }
    }
    config = {"max_pixels": 65536, "fixed_pixels_tiers": None, "seed": 42, "conditioning_images": 2}
    trackers = [
        ConditionTracker(
            rank=rank,
            world_size=2,
            micro_batches=1,
            dataset_size=2,
            output_dir=dual_dir,
            warmup_steps=0,
            schema=QWEN_IMAGE_EDIT_TRACKER_SCHEMA,
        )
        for rank in (0, 1)
    ]
    prompt_inputs = torch.ones((1, 24), dtype=torch.int64)
    vl_pixels = torch.ones((16, 64), dtype=torch.bfloat16)
    ref_vae_a = torch.ones((1, 3, 32, 32), dtype=torch.bfloat16)
    ref_vae_b = torch.ones((1, 3, 32, 32), dtype=torch.bfloat16)
    target_pixels = torch.ones((1, 3, 32, 32), dtype=torch.bfloat16)

    for tracker in trackers:
        for step in range(2):
            tracker.begin_step(step, torch.device("cpu"))
            tracker.begin_micro(
                0, tracker.rank, {"_prepared": dual_prepared}, config, "lora", 32, 32, is_padding=False
            )
            tracker.add_host_time("sample_preprocess_ms", 1.5)
            tracker.record_transfer("prompt_text_inputs", prompt_inputs)
            tracker.record_transfer("ref_vl_pixel_values", vl_pixels)
            with tracker.gpu_stage("prompt_encode_ms"):
                tracker.record_encode("prompt_encode", 1, {"prompt_embeds_bytes": 2048})
            for idx, ref_tensor in enumerate((ref_vae_a, ref_vae_b)):
                tracker.record_transfer("ref_vae_pixels", ref_tensor, image_index=idx)
                with tracker.gpu_stage("ref_vae_encode_ms"):
                    tracker.record_encode(
                        "ref_vae_encode",
                        1,
                        {"edit_latents_bytes": 512},
                        key=dual_prepared["tracker_keys"]["ref_vae_image_keys"][idx],
                    )
            tracker.record_transfer("target_pixels", target_pixels)
            with tracker.gpu_stage("target_vae_encode_ms"):
                tracker.record_encode("target_vae_encode", 1, {"target_latents_bytes": 512})
            tracker.end_step(step, 0.001, 0.01)
        rank_summary = tracker.save_summary()
        assert rank_summary["tracker_schema"] == "qwen_image_edit"
        assert rank_summary["encoding_stats"]["prompt_encode"]["repeated_calls"] == 1
        assert rank_summary["encoding_stats"]["ref_vae_encode"]["repeated_calls"] == 2
        assert rank_summary["encoding_stats"]["ref_vae_encode"]["encoded_images"] == 4
        assert rank_summary["feature_tensor_bytes"]["edit_latents_bytes"]["max_bytes"] == 1024

    agg = summarize_baseline_dir(dual_dir)
    assert agg["tracker_schema"] == "qwen_image_edit"
    assert agg["encoding_stats"]["prompt_encode"]["global_repeated_calls"] == 3
    assert agg["encoding_stats"]["ref_vae_encode"]["global_repeated_calls"] == 6
    assert agg["repeat_evidence"]["global_repeat_count"] == 3

    expected_bytes = (dual_dir / "baseline_summary.json").read_bytes()
    subprocess.run([sys.executable, str(SCRIPT_PATH), str(dual_dir)], check=True, capture_output=True)
    assert (dual_dir / "baseline_summary.json").read_bytes() == expected_bytes

    # 同一参考图搭配不同文本指令时，prompt_key 不同而 ref_vl_pixels_key 相同，视觉 H2D 搬运重复须准确统计。
    vl_dir = tmp_path / "qwen_vl_h2d"
    sample_a = {
        "tracker_keys": {
            "prompt_key": "prompt-blue-sky",
            "ref_vl_pixels_key": "shared-vl-pixels",
            "ref_vae_image_keys": ["shared-vae-ref"],
            "target_image_key": "target-a",
        }
    }
    sample_b = {
        "tracker_keys": {
            "prompt_key": "prompt-warm-sunset",
            "ref_vl_pixels_key": "shared-vl-pixels",
            "ref_vae_image_keys": ["shared-vae-ref"],
            "target_image_key": "target-b",
        }
    }
    vl_tracker = ConditionTracker(
        rank=0,
        world_size=1,
        micro_batches=2,
        dataset_size=2,
        output_dir=vl_dir,
        warmup_steps=0,
        schema=QWEN_IMAGE_EDIT_TRACKER_SCHEMA,
    )
    vl_tracker.begin_step(0, torch.device("cpu"))
    for micro, prepared in enumerate((sample_a, sample_b)):
        vl_tracker.begin_micro(micro, micro, {"_prepared": prepared}, config, "lora", 32, 32, is_padding=False)
        vl_tracker.record_transfer("prompt_text_inputs", prompt_inputs)
        vl_tracker.record_transfer("ref_vl_pixel_values", vl_pixels)
        vl_tracker.record_transfer("ref_vae_pixels", ref_vae_a, image_index=0)
        vl_tracker.record_transfer("target_pixels", target_pixels)
    vl_tracker.end_step(0, 0.001, 0.01)
    vl_summary = vl_tracker.save_summary()
    assert vl_summary["transfer_stats"]["prompt_text_inputs"]["repeated_transfer_calls"] == 0
    assert vl_summary["transfer_stats"]["ref_vl_pixel_values"]["repeated_transfer_calls"] == 1
    assert vl_summary["transfer_stats"]["ref_vl_pixel_values"]["repeated_transfer_bytes"] == vl_pixels.nbytes


def test_transfer_bytes_and_feature_sizes_without_retaining_tensors(tmp_path: Path) -> None:
    tracker = ConditionTracker(
        rank=0,
        world_size=1,
        micro_batches=1,
        dataset_size=2,
        output_dir=tmp_path,
        warmup_steps=0,
        seed=42,
    )
    row = {"prompt": "test", "image": "target.png", "edit_image": ["ref.png"]}
    config = {"max_pixels": 1048576, "fixed_pixels_tiers": None, "seed": 42}

    tracker.begin_step(0, torch.device("cpu"))
    tracker.begin_micro(0, 0, row, config, "lora", 64, 64)
    tracker.set_prefix_context("test", is_positive=True, think_mode=False)

    bf16_tensor = torch.ones((32, 64), dtype=torch.bfloat16)
    int64_tensor = torch.ones((1, 20), dtype=torch.int64)
    kv_k = torch.ones((1, 8, 16, 128), dtype=torch.bfloat16)
    kv_v = torch.ones((1, 8, 16, 128), dtype=torch.bfloat16)
    kv_cache = [(kv_k, kv_v)]

    ref_bf16 = weakref.ref(bf16_tensor)
    ref_kv = weakref.ref(kv_k)

    expected_kv_bytes = 2 * (1 * 8 * 16 * 128 * 2)
    assert compute_past_key_values_bytes(kv_cache) == expected_kv_bytes

    tracker.record_transfer("ref_pixel_values", bf16_tensor, image_index=0)
    tracker.record_transfer("prefix_input_ids", int64_tensor)
    tracker.record_encode(
        "prefix_encode",
        num_items=1,
        feature_bytes={"past_key_values_bytes": expected_kv_bytes, "indexes_image_bytes": 384},
    )
    tracker.end_step(0, 0.001, 0.01)

    del bf16_tensor, kv_k, kv_v, kv_cache
    assert ref_bf16() is None
    assert ref_kv() is None


def test_summarize_baseline_dir_integrity_checks(tmp_path: Path) -> None:
    row = {"prompt": "p", "image": "t.png", "edit_image": ["r.png"]}
    config = {"max_pixels": 65536, "fixed_pixels_tiers": None, "seed": 42}

    # 1. 缺失 rank
    missing_dir = tmp_path / "missing_rank"
    t0 = ConditionTracker(
        rank=0, world_size=2, micro_batches=1, dataset_size=2, output_dir=missing_dir, warmup_steps=0, run_id="run-a"
    )
    t0.begin_step(0, torch.device("cpu"))
    t0.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
    t0.end_step(0, 0.001, 0.01)
    t0.save_summary()
    with pytest.raises(ValueError, match=r"missing ranks \[1\]"):
        summarize_baseline_dir(missing_dir)
    partial = summarize_baseline_dir(missing_dir, allow_incomplete=True)
    assert partial["complete"] is False
    assert partial["missing_ranks"] == [1]

    # 2. run_id 不一致
    t1_other = ConditionTracker(
        rank=1, world_size=2, micro_batches=1, dataset_size=2, output_dir=missing_dir, warmup_steps=0, run_id="run-b"
    )
    t1_other.begin_step(0, torch.device("cpu"))
    t1_other.begin_micro(0, 1, row, config, "lora", 64, 64, is_padding=False)
    t1_other.end_step(0, 0.001, 0.01)
    t1_other.save_summary()
    with pytest.raises(ValueError, match="different runs"):
        summarize_baseline_dir(missing_dir, allow_incomplete=True)

    # 3. 跨 rank 步数不匹配
    step_mismatch_dir = tmp_path / "step_mismatch"
    for rank, steps in ((0, [0, 1]), (1, [0])):
        tr = ConditionTracker(
            rank=rank,
            world_size=2,
            micro_batches=1,
            dataset_size=2,
            output_dir=step_mismatch_dir,
            warmup_steps=0,
            run_id="run-c",
        )
        for step in steps:
            tr.begin_step(step, torch.device("cpu"))
            tr.begin_micro(0, rank, row, config, "lora", 64, 64, is_padding=False)
            tr.end_step(step, 0.001, 0.01)
        tr.save_summary()
    with pytest.raises(ValueError, match="step mismatch"):
        summarize_baseline_dir(step_mismatch_dir)

    # 4. 缺失 summary 与 summary.total_steps 不匹配
    no_summary_dir = tmp_path / "missing_summary"
    tr_single = ConditionTracker(
        rank=0,
        world_size=1,
        micro_batches=1,
        dataset_size=1,
        output_dir=no_summary_dir,
        warmup_steps=0,
        run_id="run-d",
    )
    tr_single.begin_step(0, torch.device("cpu"))
    tr_single.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
    tr_single.end_step(0, 0.001, 0.01)
    with pytest.raises(ValueError, match=r"missing rank summaries \[0\]"):
        summarize_baseline_dir(no_summary_dir)
    tr_single.save_summary()
    summary_path = no_summary_dir / "rank_0_summary.json"
    summary_path.write_text(
        summary_path.read_text(encoding="utf-8").replace('"total_steps": 1', '"total_steps": 2'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="summary total_steps mismatch"):
        summarize_baseline_dir(no_summary_dir)

    # 5. expected_step_range 提前中断与不一致
    early_dir = tmp_path / "early_exit"
    for rank in range(2):
        tr = ConditionTracker(
            rank=rank,
            world_size=2,
            micro_batches=1,
            dataset_size=2,
            output_dir=early_dir,
            warmup_steps=0,
            run_id="run-early",
            expected_step_range=(0, 2),
        )
        tr.begin_step(0, torch.device("cpu"))
        tr.begin_micro(0, rank, row, config, "lora", 64, 64, is_padding=False)
        tr.end_step(0, 0.001, 0.01)
        tr.save_summary()
    with pytest.raises(ValueError, match="expected_step_range"):
        summarize_baseline_dir(early_dir)
    partial_early = summarize_baseline_dir(early_dir, allow_incomplete=True)
    assert partial_early["complete"] is False
    assert partial_early["expected_range_mismatches"] == [0, 1]

    # 6. 已存在文件拒绝覆盖
    with pytest.raises(FileExistsError, match="already exist"):
        ConditionTracker(rank=0, world_size=2, micro_batches=1, dataset_size=2, output_dir=early_dir)


def test_summarize_baseline_dir_utf8_truncation_and_corrupted_middle_lines(tmp_path: Path) -> None:
    row = {"prompt": "p", "image": "t.png", "edit_image": ["r.png"]}
    config = {"max_pixels": 65536, "fixed_pixels_tiers": None, "seed": 42}

    # 1. 二进制流式 UTF-8 多字节截断尾行（无换行符）恢复
    utf8_dir = tmp_path / "truncated_utf8"
    tr_utf8 = ConditionTracker(
        rank=0, world_size=1, micro_batches=1, dataset_size=1, output_dir=utf8_dir, warmup_steps=0, run_id="run-utf8"
    )
    transfer_key = "参考图/样本.png"
    for step in (0, 1):
        tr_utf8.begin_step(step, torch.device("cpu"))
        tr_utf8.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
        tr_utf8.record_transfer("ref_pixel_values", torch.ones((1, 4)), key=transfer_key)
        tr_utf8.end_step(step, 0.001, 0.01)
    tr_utf8.save_summary()

    steps_path = utf8_dir / "rank_0_steps.jsonl"
    raw_lines = steps_path.read_bytes().splitlines(keepends=True)
    key_bytes = transfer_key.encode("utf-8")
    key_offset = raw_lines[1].index(key_bytes)
    steps_path.write_bytes(raw_lines[0] + raw_lines[1][: key_offset + 1])

    with pytest.raises(ValueError, match="Truncated trailing record"):
        summarize_baseline_dir(utf8_dir)
    cli_partial = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(utf8_dir), "--allow-incomplete"],
        check=True,
        capture_output=True,
        text=True,
    )
    partial_utf8 = json.loads(cli_partial.stdout)
    assert partial_utf8["complete"] is False
    assert partial_utf8["total_steps"] == 1
    assert partial_utf8["truncated_step_logs"] == {"0": {"file": "rank_0_steps.jsonl", "line": 2}}

    # 2. 带换行符的损坏末行与中间损坏行在 --allow-incomplete 下仍须报错
    for suffix_name, corrupt_tail in (
        ("json_newline", b'{"rank": 0, "step": 1\n'),
        ("utf8_newline", b'{"rank": 0, "key": "\xe5\n'),
    ):
        tail_dir = tmp_path / f"corrupt_{suffix_name}"
        tr_tail = ConditionTracker(
            rank=0,
            world_size=1,
            micro_batches=1,
            dataset_size=1,
            output_dir=tail_dir,
            warmup_steps=0,
            run_id=f"run-{suffix_name}",
        )
        tr_tail.begin_step(0, torch.device("cpu"))
        tr_tail.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
        tr_tail.end_step(0, 0.001, 0.01)
        tr_tail.save_summary()
        tail_file = tail_dir / "rank_0_steps.jsonl"
        tail_file.write_bytes(tail_file.read_bytes() + corrupt_tail)
        with pytest.raises(ValueError, match="Corrupted record"):
            summarize_baseline_dir(tail_dir, allow_incomplete=True)

    mid_dir = tmp_path / "corrupted_middle"
    tr_mid = ConditionTracker(
        rank=0, world_size=1, micro_batches=1, dataset_size=1, output_dir=mid_dir, warmup_steps=0, run_id="run-mid"
    )
    for step in (0, 1):
        tr_mid.begin_step(step, torch.device("cpu"))
        tr_mid.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
        tr_mid.end_step(step, 0.001, 0.01)
    tr_mid.save_summary()
    mid_lines = (mid_dir / "rank_0_steps.jsonl").read_bytes().splitlines(keepends=True)
    (mid_dir / "rank_0_steps.jsonl").write_bytes(mid_lines[0] + b'{"rank": 0, "key": "\xe5"}\n' + mid_lines[1])
    with pytest.raises(ValueError, match="Corrupted record"):
        summarize_baseline_dir(mid_dir, allow_incomplete=True)


def test_p2_untrusted_tracker_schema_rejected_without_dynamic_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = {"prompt": "p", "image": "t.png", "edit_image": ["r.png"]}
    config = {"max_pixels": 65536, "fixed_pixels_tiers": None, "seed": 42}

    untrusted_dir = tmp_path / "untrusted_schema"
    tr = ConditionTracker(
        rank=0,
        world_size=1,
        micro_batches=1,
        dataset_size=1,
        output_dir=untrusted_dir,
        warmup_steps=0,
        schema=SENSENOVA_TRACKER_SCHEMA,
    )
    tr.begin_step(0, torch.device("cpu"))
    tr.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
    tr.end_step(0, 0.001, 0.01)
    tr.save_summary()

    # 将步骤与摘要中的 tracker_schema 篡改为未注册标准库模块路径。
    untrusted_id = "xmlrpc.server.SimpleXMLRPCServer"
    for fname in ("rank_0_steps.jsonl", "rank_0_summary.json"):
        fpath = untrusted_dir / fname
        fpath.write_text(
            fpath.read_text(encoding="utf-8").replace('"sensenova"', f'"{untrusted_id}"'),
            encoding="utf-8",
        )

    sys.modules.pop("xmlrpc.server", None)
    assert "xmlrpc.server" not in sys.modules

    with pytest.raises(ValueError, match="Unsupported tracker_schema") as exc_info:
        summarize_baseline_dir(untrusted_dir)
    assert "xmlrpc.server" not in sys.modules
    for canonical in CANONICAL_SCHEMA_IDS:
        assert canonical in str(exc_info.value)

    # 非字符串 schema 字段同样在解析前拒绝。
    non_str_summary = json.loads((untrusted_dir / "rank_0_summary.json").read_text(encoding="utf-8"))
    non_str_summary["tracker_schema"] = 12345
    (untrusted_dir / "rank_0_summary.json").write_text(json.dumps(non_str_summary), encoding="utf-8")
    step_obj = json.loads((untrusted_dir / "rank_0_steps.jsonl").read_text(encoding="utf-8"))
    step_obj["tracker_schema"] = "sensenova"
    (untrusted_dir / "rank_0_steps.jsonl").write_text(json.dumps(step_obj) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported tracker_schema"):
        summarize_baseline_dir(untrusted_dir)

    # 混杂两种不同规范 schema（sensenova 与 qwen_image_edit）必须报错。
    mixed_dir = tmp_path / "mixed_schemas"
    tr0 = ConditionTracker(
        rank=0,
        world_size=2,
        micro_batches=1,
        dataset_size=2,
        output_dir=mixed_dir,
        warmup_steps=0,
        schema=SENSENOVA_TRACKER_SCHEMA,
    )
    tr0.begin_step(0, torch.device("cpu"))
    tr0.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
    tr0.end_step(0, 0.001, 0.01)
    tr0.save_summary()

    qwen_prepared = {
        "tracker_keys": {
            "prompt_key": "pk",
            "ref_vl_pixels_key": "vk",
            "ref_vae_image_keys": ["rk"],
            "target_image_key": "tk",
        }
    }
    tr1 = ConditionTracker(
        rank=1,
        world_size=2,
        micro_batches=1,
        dataset_size=2,
        output_dir=mixed_dir,
        warmup_steps=0,
        schema=QWEN_IMAGE_EDIT_TRACKER_SCHEMA,
    )
    tr1.begin_step(0, torch.device("cpu"))
    tr1.begin_micro(0, 1, {"_prepared": qwen_prepared}, config, "lora", 64, 64, is_padding=False)
    tr1.end_step(0, 0.001, 0.01)
    tr1.save_summary()

    with pytest.raises(ValueError, match="Baseline files use different tracker schemas"):
        summarize_baseline_dir(mixed_dir)

    # 原子替换失败时清理临时文件
    clean_dir = tmp_path / "atomic_fail"
    tr_clean = ConditionTracker(
        rank=0, world_size=1, micro_batches=1, dataset_size=1, output_dir=clean_dir, warmup_steps=0
    )
    tr_clean.begin_step(0, torch.device("cpu"))
    tr_clean.begin_micro(0, 0, row, config, "lora", 64, 64, is_padding=False)
    tr_clean.end_step(0, 0.001, 0.01)
    tr_clean.save_summary()
    monkeypatch.setattr(os, "replace", lambda _s, _d: (_ for _ in ()).throw(OSError("replace boom")))
    with pytest.raises(OSError, match="replace boom"):
        summarize_baseline_dir(clean_dir)
    assert list(clean_dir.glob("*.tmp*")) == []


@pytest.mark.parametrize(
    ("archive_dir", "expected_schema"),
    [
        (ARCHIVED_QWEN_STATS, "qwen_image_edit"),
        (ARCHIVED_SENSENOVA_STATS, None),
    ],
)
def test_archived_baseline_logs_reproduce_summary(
    tmp_path: Path, archive_dir: Path, expected_schema: str | None
) -> None:
    if not archive_dir.is_dir():
        pytest.skip(f"Archived baseline directory not present: {archive_dir}")

    work_dir = tmp_path / archive_dir.parent.name
    work_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(archive_dir.glob("rank_*_steps.jsonl")):
        shutil.copy2(src, work_dir / src.name)
    for src in sorted(archive_dir.glob("rank_*_summary.json")):
        shutil.copy2(src, work_dir / src.name)

    subprocess.run([sys.executable, str(SCRIPT_PATH), str(work_dir)], check=True, capture_output=True, text=True)

    generated_path = work_dir / "baseline_summary.json"
    assert generated_path.is_file()
    generated = json.loads(generated_path.read_text(encoding="utf-8"))
    archived = json.loads((archive_dir / "baseline_summary.json").read_text(encoding="utf-8"))

    assert generated.get("tracker_schema") == expected_schema
    assert generated["sample_stats"] == archived["sample_stats"]
    assert generated["transfer_stats"] == archived["transfer_stats"]
    assert generated["stage_timings_ms"] == archived["stage_timings_ms"]
    assert generated["feature_tensor_bytes"] == archived["feature_tensor_bytes"]

    assert set(generated["encoding_stats"]) == set(archived["encoding_stats"])
    legacy_cache_keys = {"cache_lookups", "cache_hits", "cache_misses", "cache_hit_rate"}
    for kind, gen_enc in generated["encoding_stats"].items():
        arch_enc = {k: v for k, v in archived["encoding_stats"][kind].items() if k not in legacy_cache_keys}
        assert gen_enc == arch_enc


def test_cache_summary_resume_range_and_gpu_peak_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"prompt": "p", "image": "t.png", "edit_image": ["r.png"]}
    config = {"max_pixels": 65536, "fixed_pixels_tiers": None, "seed": 42}

    # 1. condition_cache_summary 与 resume expected_step_range
    cache_dir = tmp_path / "cache_resume"
    for rank, local_hits, forced_online in ((0, 3, 1), (1, 2, 0)):
        tr = ConditionTracker(
            rank=rank,
            world_size=2,
            micro_batches=1,
            dataset_size=2,
            output_dir=cache_dir,
            warmup_steps=0,
            run_id="cache-resume-run",
            expected_step_range=(2, 4),
        )
        for step in (2, 3):
            tr.begin_step(step, torch.device("cpu"))
            tr.begin_micro(0, rank, row, config, "lora", 64, 64, is_padding=False)
            tr.condition_cache_stats = {
                "requests": 4,
                "lookups": 4,
                "local_hits": local_hits,
                "effective_reuses": 2,
                "group_forced_online": forced_online,
            }
            tr.end_step(step, 0.001, 0.01)
        tr.save_summary()

    agg = summarize_baseline_dir(cache_dir)
    assert agg["complete"] is True
    assert agg["expected_step_range"] == [2, 4]
    assert agg["condition_cache_summary"] == {
        "ranks_covered": [0, 1],
        "requests": 8,
        "lookups": 8,
        "local_hits": 5,
        "effective_reuses": 4,
        "group_forced_online": 1,
        "local_hit_rate": 5 / 8,
        "effective_reuse_rate": 4 / 8,
    }

    # 2. CUDA 峰值显存与历史最大值保留
    mem_dir = tmp_path / "gpu_mem"
    tr_mem = ConditionTracker(
        rank=0, world_size=1, micro_batches=1, dataset_size=2, output_dir=mem_dir, warmup_steps=0
    )
    tr_mem._cuda_available = True
    state = {"alloc": 5000, "reserved": 8000}
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: state["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d=None: state["reserved"])
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda _d=None: state.update(alloc=0, reserved=0),
    )

    cuda_dev = torch.device("cuda", 0)
    tr_mem.begin_step(0, cuda_dev)
    state.update(alloc=3000, reserved=6000)
    assert tr_mem.consume_step_memory(cuda_dev) == (5000, 8000)
    tr_mem.end_step(0, 0.001, 0.01)

    tr_mem.begin_step(1, cuda_dev)
    state.update(alloc=7000, reserved=9000)
    assert tr_mem.consume_step_memory(cuda_dev) == (7000, 9000)
    tr_mem.end_step(1, 0.001, 0.01)

    mem_summary = tr_mem.save_summary()
    assert mem_summary["memory_stats"]["step_peak_allocated_max_bytes"] == 7000
    assert mem_summary["memory_stats"]["step_peak_allocated_mean_bytes"] == 5000.0
    assert mem_summary["memory_stats"]["lifetime_peak_allocated_bytes"] == 7000
    assert mem_summary["memory_stats"]["lifetime_peak_reserved_bytes"] == 9000
