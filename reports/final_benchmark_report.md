# 最终提交（14b976a）双模型负载对照报告

[材料说明](../README.md) · [4090 训练报告](real_training_report.md) · [A100 实验计划](a100_experiment_plan.md) · [A100 实验报告](a100_training_report.md) · [Qwen A100 实验报告](qwen_training_report.md) · [PR 正文](https://github.com/redai-studio/Relax/pull/571)

本报告记录 2026-12-02 至 2026-12-03（Asia/Shanghai）在 `2 × NVIDIA A100-SXM4-80GB` 服务器上基于 PR 分支 `feat/frozen-conditioning-cache` 最终提交 `14b976abe0baf070e228414b9ab440fa0635165f`（`14b976a`）执行的双 GPU 单元测试以及 SenseNova、Qwen-Image-Edit 两种完整规模模型的 96 步（3 个 epoch）`cache-off` 与 `cache-on` 负载对照结果。

## 1. 环境与版本

| 项目 | 内容 |
| --- | --- |
| 机器与拓扑 | 单台 Ubuntu 22.04.3 LTS 服务器，`2 × NVIDIA A100-SXM4-80GB`（每张 `81920 MiB`，拓扑 `PHB`），驱动 `550.127.05`，主机物理内存 `101206011904` bytes（`94.26 GiB`） |
| SenseNova 容器环境 | 固定镜像 `relaxrl:task17`（ID `9b42d559b0e6`，对应 `ghcr.io/redai-studio/relaxrl@sha256:cd431e1094646c347aa97bc9cb8c5ac8315d4e72b0b6321f1cafd1ae12e680c6`），Python `3.12.3`、`torch 2.11.0+cu129`、`transformers 5.12.1`、`flash-attn 2.7.4.post1`、`ray 2.58.0`；完整依赖列表见 [sensenova/cache-on/environment.txt](../raw/task17-final-benchmark-14b976a-20261203/sensenova/cache-on/environment.txt) |
| Qwen 容器环境 | 固定镜像 `relaxrl:task17-qwen`（ID `728f53049933`，基于同一官方基础镜像按 ABI 约束安装 `transformers==5.16.0`、`tokenizers==0.23.2` 并应用 `docker/patch/sglang/v0.5.17-transformers5-compat.patch`），`diffusers 0.37.0`、`peft 0.20.0`；完整依赖列表见 [qwen_image_edit/cache-on/environment.txt](../raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/cache-on/environment.txt) |
| 受测代码版本 | 本地通过 `git bundle` 直接导入并检出干净的 `feat/frozen-conditioning-cache` 提交 `14b976abe0baf070e228414b9ab440fa0635165f`（`git status --porcelain` 为空，见各运行目录 `base-commit.txt` 与 `git-status.txt`） |
| 对照与汇总工具 | [run_final_benchmark.py](../scripts/run_final_benchmark.py) |
| 模型与数据 | `sensenova/SenseNova-U1.5-8B-MoT` revision `a2462cc1b549bace2c0896143bbbcbb3fa217c76`；`Qwen/Qwen-Image-Edit-2509` revision `d3968ef930e841f4c73640fb8afa3b306a78167e`；`osunlp/MagicBrush` revision `6c254560879df7851233ea0fd2ae2a62764d0ef2` 前 128 行子集（`train.json` SHA256 `3311ec0f682a80447ef1ac0f0f8567062269c944bbe9dcae488fc6b2c882def9`） |

## 2. 双 GPU 单元测试与 CPU 加载内存测量

在容器 `relaxrl:task17-qwen` 内执行双 GPU 通信检查 [check_gpu.py](../scripts/check_gpu.py)、材料工具单元测试（[test_final_benchmark.py](../scripts/test_final_benchmark.py)、[test_baseline_tracker.py](../scripts/test_baseline_tracker.py)）以及提交 `14b976a` 的单/双 GPU 缓存与 FSDP2 单元测试：

```bash
TMPDIR=/qwen/tmp PYTHONPATH=/root/Relax python -m pytest \
    /root/Relax/tests/models/test_qwen_image_edit_sft.py \
    /root/Relax/tests/gpux4/models/test_qwen_image_edit_sft.py \
    /root/Relax/tests/gpux4/backends/fsdp/test_sft_condition_cache.py \
    -v -rs --tb=short \
    --basetemp=/qwen/tmp/pytest-gpu \
    --junitxml=/experiments/final-14b976a-20261202/gpu-tests/pr571-2gpu.xml
```

全部 6 项 GPU 单元测试通过、0 项跳过，耗时 `124.67 s`；原始记录位于 [pr571-2gpu.xml](../raw/task17-final-benchmark-14b976a-20261203/gpu-tests/pr571-2gpu.xml) 与 [pr571-2gpu.log](../raw/task17-final-benchmark-14b976a-20261203/gpu-tests/pr571-2gpu.log)：

| 测试用例 | 结果 |
| --- | --- |
| `tests/models/test_qwen_image_edit_sft.py::test_qwen_single_gpu_fsdp_cache_and_checkpoint[full]` | PASSED |
| `tests/models/test_qwen_image_edit_sft.py::test_qwen_single_gpu_fsdp_cache_and_checkpoint[lora]` | PASSED |
| `tests/models/test_qwen_image_edit_sft.py::test_qwen_flash_attention_outputs_gradients_determinism` | PASSED |
| `tests/gpux4/models/test_qwen_image_edit_sft.py::test_qwen_two_gpu_fsdp_cache_gradients_rng_and_checkpoint[full]` | PASSED |
| `tests/gpux4/models/test_qwen_image_edit_sft.py::test_qwen_two_gpu_fsdp_cache_gradients_rng_and_checkpoint[lora]` | PASSED |
| `tests/gpux4/backends/fsdp/test_sft_condition_cache.py::test_sensenova_fsdp_cache_switching_gradients_and_rng` | PASSED |

单进程调用 `QwenImageEditSFTAdapter.load_train_model` 在 CPU 上加载完整 `Qwen/Qwen-Image-Edit-2509` 权重的进程内存记录（[qwen-load-rss.log](../raw/task17-final-benchmark-14b976a-20261203/gpu-tests/qwen-load-rss.log)）显示，`safetensors` 按需文件页面映射下加载完成后的进程 `VmRSS` 为 `1317584 kB`（`1.26 GiB`，其中 `RssAnon` `763856 kB`、`RssFile` `553728 kB`）。

## 3. SenseNova 完整规模 96 步负载对照

在容器 `relaxrl:task17` 内启动单节点 Ray head 后执行 `run_final_benchmark.py pair`（LoRA rank 32，`global_batch_size=4`，96 步即 3 个 epoch，每个 rank 缓存预算 `12 GiB` 即 `12884901888` bytes，开启 `--stage-metrics`）：

```bash
PYTHONPATH=/root/Relax:/root/Megatron-LM python /work/materials/scripts/run_final_benchmark.py pair \
    --repo /root/Relax \
    --model-family sensenova \
    --model-path /models/SenseNova-U1.5-8B-MoT \
    --data-dir /data/magicbrush-128 \
    --output /experiments/final-14b976a-20261202/sensenova \
    --steps 96 --gpus 2 --gpus-per-node 2 --global-batch-size 4 \
    --max-cache-bytes 12884901888 --stage-metrics --tmpdir /work/tmp
```

两组运行状态均为 `SUCCEEDED`，完整对比报告保存于 [sensenova/comparison_summary.json](../raw/task17-final-benchmark-14b976a-20261203/sensenova/comparison_summary.json)（原始运行目录为 [sensenova/cache-off](../raw/task17-final-benchmark-14b976a-20261203/sensenova/cache-off/job.log) 与 [sensenova/cache-on](../raw/task17-final-benchmark-14b976a-20261203/sensenova/cache-on/job.log)）：

| 指标 | `cache-off` | `cache-on` | 变化 / 收益 |
| --- | --- | --- | --- |
| 提交至首步完成（冷启动） | `348.45 s` | `221.34 s` | — |
| 首步训练耗时 | `24.80 s` | `24.96 s` | — |
| 第 1 个 epoch 单步均值（排除首步） | `21.8385 s` | `22.0470 s` | 构建差值 `+6.63 s`（约 `14` 个样本回本） |
| 第 2 个 epoch 单步均值 | `21.9899 s` | `20.2610 s` | 吞吐提升 `+8.53%`（单步耗时减少 `7.86%`） |
| 第 3 个 epoch 单步均值（稳态） | `21.8966 s` | `19.9096 s` | **稳态吞吐提升 `+9.98%`**（单步耗时减少 `9.07%`） |
| 96 步累计训练耗时 | `2106.16 s` | `1993.88 s` | **减少 `5.33%`** |
| 作业总挂钟耗时 | `2491.56 s` | `2253.12 s` | **减少 `9.57%`** |
| 每步 `perf/condition_encode_calls`（稳态均值） | `8.00` | `5.25` | 96 步总条件编码调用由 `768` 次减至 `596` 次 |
| 每步 `perf/condition_transfer_bytes`（稳态均值） | `14.75 MiB` | `9.58 MiB` | 96 步总条件搬运由 `1415.61 MiB` 减至 `1079.00 MiB` |
| `perf/stage/prefix_encode_ms`（稳态均值） | `6859.64 ms` | `5429.78 ms`（全程均值） | 96 步每个 rank 累计减少约 `138.3 s` |
| PyTorch 已分配显存峰值 | `33.40 GiB` | `35.58 GiB` | `+2228.33 MiB` |
| `nvidia-smi` 显存峰值 | `38932 MiB` | `39014 MiB` | `+82 MiB` |

缓存计数与有界预算统计（两个 rank 各 `192` 次请求、合计 `384` 次）：
- 本地命中次数：rank 0 为 `68` 次，rank 1 为 `69` 次（稳态第 3 个 epoch 单步增量 `condition_cache/local_hit_rate` 均值为 `53.91%`）。
- 跨 rank 共同复用次数：两个 rank 各 `43` 次、合计 `86` 次（稳态第 3 个 epoch 单步增量 `condition_cache/effective_reuse_rate` 均值为 `34.38%`），累计跳过 `86` 次参考图编码与 `86` 次条件前缀编码。
- 有界淘汰与容量控制：rank 0 与 rank 1 的缓存峰值计费字节分别为 `12846170112` 与 `12846268416` bytes（均低于 `12884901888` bytes 即 `12 GiB` 上限），最多保存 `86` 个条目，分别执行 `42` 次与 `37` 次 LRU 淘汰，`oversized_skips=0`，`version_invalidations=0`；训练结束时 `/dev/shm` 占用维持在 `960 KiB`。

## 4. Qwen-Image-Edit 完整规模 96 步负载对照

在容器 `relaxrl:task17-qwen` 内启动单节点 Ray head 后执行 `run_final_benchmark.py pair`（LoRA rank 32，`global_batch_size=4`，96 步即 3 个 epoch，每个 rank 缓存预算 `2 GiB` 即 `2147483648` bytes，开启 `--stage-metrics`）：

```bash
PYTHONPATH=/root/Relax:/root/Megatron-LM python /work/materials/scripts/run_final_benchmark.py pair \
    --repo /root/Relax \
    --model-family qwen_image_edit \
    --model-path /models/Qwen-Image-Edit-2509 \
    --data-dir /data/magicbrush-128 \
    --output /experiments/final-14b976a-20261203/qwen_image_edit \
    --steps 96 --gpus 2 --gpus-per-node 2 --global-batch-size 4 \
    --max-cache-bytes 2147483648 --stage-metrics --tmpdir /qwen/tmp
```

两组运行状态均为 `SUCCEEDED`，完整对比报告保存于 [qwen_image_edit/comparison_summary.json](../raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/comparison_summary.json)（原始运行目录为 [qwen_image_edit/cache-off](../raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/cache-off/job.log) 与 [qwen_image_edit/cache-on](../raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/cache-on/job.log)）：

| 指标 | `cache-off` | `cache-on` | 变化 / 收益 |
| --- | --- | --- | --- |
| 提交至首步完成（冷启动） | `383.47 s` | `207.21 s` | — |
| 首步训练耗时 | `33.97 s` | `31.55 s` | — |
| 第 1 个 epoch 单步均值（排除首步） | `27.1055 s` | `25.8006 s` | 构建差值 `−42.87 s`（回本样本估算 `0`） |
| 第 2 个 epoch 单步均值 | `26.9398 s` | `24.4393 s` | 吞吐提升 `+10.23%`（单步耗时减少 `9.28%`） |
| 第 3 个 epoch 单步均值（稳态） | `26.9160 s` | `23.7173 s` | **稳态吞吐提升 `+13.49%`**（单步耗时减少 `11.88%`） |
| 96 步累计训练耗时 | `2597.63 s` | `2372.38 s` | **减少 `8.67%`** |
| 作业总挂钟耗时 | `3006.62 s` | `2605.76 s` | **减少 `13.33%`** |
| 每步 `perf/condition_encode_calls`（稳态均值） | `12.00` | `5.25` | 96 步总条件编码调用由 `1152` 次减至 `798` 次 |
| 每步 `perf/condition_transfer_bytes`（稳态均值） | `62.09 MiB` | `27.17 MiB` | 96 步总条件搬运由 `5961.02 MiB` 减至 `4129.25 MiB` |
| `perf/stage/prompt_encode_ms`（稳态均值） | `3661.59 ms` | `2223.40 ms` | 单步稳态减少 `1438.19 ms` |
| `perf/stage/ref_vae_encode_ms` / `target_vae_encode_ms`（稳态均值） | `197.87 ms` / `197.68 ms` | `125.70 ms` / `125.15 ms` | 单步稳态合计减少 `144.70 ms` |
| PyTorch 已分配显存峰值 | `34.42 GiB` | `34.68 GiB` | `+269.53 MiB` |
| `nvidia-smi` 显存峰值 | `37310 MiB` | `37640 MiB` | `+330 MiB` |

缓存计数与有界预算统计（两个 rank 各 `192` 次请求、合计 `384` 次）：
- 本地命中次数：rank 0 为 `84` 次（写入 `108` 个条目），rank 1 为 `82` 次（写入 `110` 个条目），稳态第 3 个 epoch 单步增量 `condition_cache/local_hit_rate` 均值为 `73.44%`。
- 跨 rank 共同复用次数：两个 rank 各 `59` 次、合计 `118` 次（稳态第 3 个 epoch 单步增量 `condition_cache/effective_reuse_rate` 均值为 `56.25%`），累计跳过 `118` 次 `prompt_encode`、`118` 次 `ref_vae_encode` 与 `118` 次 `target_vae_encode`。
- 容量与资源占用：在 `2 GiB` 上限下，rank 0 与 rank 1 的峰值计费字节分别为 `279579648` bytes（`266.63 MiB`）与 `284837888` bytes（`271.64 MiB`），`evictions=0`，`oversized_skips=0`，`version_invalidations=0`；训练结束时 `/dev/shm` 恢复至 `1.04 MiB`，两个容器移除后两张 GPU 显存均恢复至 `14 MiB`。

## 5. 归档清单与复跑校验

本批最终提交对照的全部 62 份文件及其 SHA256 清单 [remote-sha256.txt](../raw/task17-final-benchmark-14b976a-20261203/remote-sha256.txt) 打包为 Release 附件 `task17-final-14b976a-raw-20261203.tar.zst`（SHA256 `013286c8c38e65001fa64ef08a6f0bf4ebf4e104692d65b0afeb8cb59f8e889e`）。解压至材料分支根目录 `raw/` 后，可通过以下命令重新从原始日志与 TensorBoard 事件复算两份汇总报告：

```bash
python scripts/run_final_benchmark.py summarize \
    --cache-off raw/task17-final-benchmark-14b976a-20261203/sensenova/cache-off \
    --cache-on raw/task17-final-benchmark-14b976a-20261203/sensenova/cache-on

python scripts/run_final_benchmark.py summarize \
    --cache-off raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/cache-off \
    --cache-on raw/task17-final-benchmark-14b976a-20261203/qwen_image_edit/cache-on
```
