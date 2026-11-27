# SeeRead

低光场景文本定位与识别。项目分别复现 Seeing 检测和 Reading 识别，再通过轮廓裁剪连接两个模块。

| 基线 | 本地记录 | 论文 |
|---|---:|---:|
| See，LATeD500 历史最佳 P / R / F1 | 66.23 / 54.41 / 59.74% | 82.6 / 57.0 / 67.1% |
| Read，LSTR Test CER（LoRA） | 49.49% | 52.84% |
| Read，LSTR Test CER（Self-DACE + LoRA） | 49.52% | 50.02% |

评测协议与复现差异见 [v5 实验记录](docs/04_v5_alignment.md)。数据和运行入口见 [数据协议](docs/02_dataset_protocol.md) 与 [目录导航](docs/01_research_design.md)。历史指标见 [SeeRead 仪表盘](http://100.88.81.10:5092/charts)。

服务器上的 SwanLab 备份位于 `/home/gyf/experiment_hub/backups/seeread-swanlab-20261127/`，内含实验数据库、曲线数据、图表布局、对比指标及服务配置。用同目录的 `SHA256SUMS` 校验 `swanlab.tar.gz`。

## 权重与 HF 备份

Git 中的 [R2/R4 增量权重](weights/reading/README.md) 可用于推理。完整训练检查点的路径和 SHA-256 见 [权重清单](weights/SHA256SUMS)。完整归档见 [私有 Hugging Face 仓库](https://huggingface.co/gyf111/SeeRead-Checkpoints/tree/d7ffa2955beb31493eec385e6dd327b9c74b095e)，包含 24 个权重和配套实验记录。

| 优先备份 | 文件（仓库相对路径） |
|---|---|
| See 历史最佳 | `results/v5/detection/LATeD_height005_official_train1000_20261027/last.pt` |
| See 新结构三阶段 | `results/v5/detection/{SynthText,MLT17,LATeD}_stable_resume_20261104/last.pt` |
| See 原始续训起点 | `results/v5/detection/SynthText_final_scm_fp32proj_20261102/healthy_step148200.pt` |
| Read 与整图链路 | `results/v5/reading/{R2str_lora,R4str_joint}/best.pt`、`results/v5/fusion/read_connector_lora_20261025/best.pt`、`results/v5/detection/LATeD_balanced_ce_20261026/best.pt` |

上传建议保留仓库相对路径，并配套保存对应的配置、provenance、评测报告和冻结运行时代码（`results/v5/runtime/`）。人工转写及审核快照另作私有备份。下载到仓库根目录后校验所需文件，例如：

```bash
file=results/v5/detection/LATeD_height005_official_train1000_20261027/last.pt
hf download "$HF_REPO" "$file" --revision "$HF_REVISION" --local-dir .
rg -F "  $file" weights/SHA256SUMS | sha256sum -c -
```

`HF_REPO` 为备份仓库 ID，`HF_REVISION` 为对应提交。冻结评测用原配置和对应权重，续训需保留完整 checkpoint。

## 本地运行

具备 NVIDIA Container Toolkit 时，从项目根目录构建：

```bash
cp -n .env.example .env
docker compose build seeread
docker build -f Dockerfile.v5 -t seeread:v5 .
```

历史 v5 容器使用 `PYTORCH_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`，相关实验按配置挂载 `/opt/dscnet`、`/opt/self-dace`。
v5 使用 `tools/v5_*.py`、`configs/v5/` 与 `experiments/autoresearch/v5/`。真实数据、输出和运行时快照位于本地 `data/`、`results/`。
