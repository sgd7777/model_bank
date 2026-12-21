# AutoDL 部署与内网迁移

当前方案用固定权重做本地推理和 RAG 实验。Qwen3-30B-A3B、BGE-M3 和 BGE-reranker-v2-m3 的权重已下载并完成公开资料冒烟检查。开发和测试人天的两棵决策树已实现训练与推断接口，正式训练和业务精度评估仍待人工核验数据。本轮使用现有权重，无微调环节。

硬件、驱动、CUDA、Torch、依赖锁和权重清单统一见[运行环境与模型配置](runtime.md)。单份需求抽取与完整训练见[实验手册](../docs/experiment-guide.md)。

## 目录与复核命令

| 用途 | 路径 |
| --- | --- |
| PyCharm 本地项目 | `D:\model_to_gzb` |
| 远程项目 | `/root/autodl-tmp/model_to_gzb` |
| 远程项目解释器 | `/root/autodl-tmp/model_to_gzb/.venv-autodl/bin/python` |
| 基础解释器 | `/root/miniconda3/bin/python3` |
| 三个模型的共同父目录 | `/root/autodl-tmp/model_weights` |
| 服务器依赖包 | `/root/autodl-tmp/wheelhouse312` |

项目虚拟环境继承基础解释器的 CUDA 版 Torch。服务器已完成一次依赖安装，`pip check` 通过。日常更新代码后，先在服务器执行以下检查，无需反复安装。

```bash
cd /root/autodl-tmp/model_to_gzb
export MODEL_WEIGHTS_ROOT=/root/autodl-tmp/model_weights
export WHEEL_DIR=/root/autodl-tmp/wheelhouse312
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi
.venv-autodl/bin/python -c 'import sys, torch; print(sys.version); print("torch", torch.__version__, "torch.version.cuda", torch.version.cuda); print("CUDA available", torch.cuda.is_available()); print("CUDA device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
.venv-autodl/bin/python -m pip check
.venv-autodl/bin/python deploy/scripts/check_wheels.py --dir "$WHEEL_DIR"
.venv-autodl/bin/python run.py research doctor
```

`doctor` 检查权重文件结构和已安装包的版本。`smoke` 使用一份已授权的脱敏文档片段，验证 Qwen 生成、BGE 向量和重排均可调用。业务效果使用独立的人工标注和人天数据评估。

```bash
.venv-autodl/bin/python run.py research smoke --document /path/to/approved-document.md
```

在 PyCharm 的 SSH 解释器中选上表的项目解释器，工作目录设为远程项目根目录。SFTP 仅同步代码与配置。排除 `.idea`、`.git`、`.venv*`、`训练文档`、原始资料、索引、模型、标签、实验输出及私有配置，关闭删除远端多余文件的选项。请单独交接获准用于目标环境的数据。

## 新环境安装与补缺

在已准备相同基础镜像的机器上运行。`--offline` 是默认模式。脚本优先采用 `WHEEL_DIR`，否则查找现有服务器目录，再回落到项目的 `deploy/outputs/linux312`。缺包、平台或哈希不符会停止安装。安装时继承镜像内的 Torch，模型权重由独立目录提供。

```bash
cd /root/autodl-tmp/model_to_gzb
export WHEEL_DIR=/root/autodl-tmp/wheelhouse312
export MODEL_WEIGHTS_ROOT=/root/autodl-tmp/model_weights
bash deploy/scripts/setup_autodl.sh --offline
```

仅在允许访问软件包索引的 Linux x86_64 Python 3.12 机器上，可以将最后一行换成以下命令。脚本根据 [哈希锁](../requirements-linux312.txt) 补齐缺失的 wheel，再从本机目录安装，不解析其他依赖。如只准备环境，可追加 `--prepare-only` 跳过显卡及权重目录检查。

```bash
bash deploy/scripts/setup_autodl.sh --online
```

脚本使用 `--system-site-packages` 创建 `.venv-autodl`，并在虚拟环境中重装锁定版本。它会列出镜像已有的 `pip check` 冲突，遇到新增冲突则停止。随后核对包版本、安装路径、Qwen3 MoE 和 XLM-R 类能否导入。训练适配器的额外依赖见 [requirements-lora.txt](../requirements-lora.txt)，不在本次推理环境内。

## 验证和更新依赖包

[requirements-autodl.txt](../requirements-autodl.txt) 列出直接依赖。[check_wheels.py](scripts/check_wheels.py) 按 Linux 和 Python 3.12.3 环境标记递归解析 wheel 元数据，对照文件名、Python 版本、平台、依赖约束和 SHA-256。此次锁包含 31 个安装包，基础镜像单独提供 Torch 及其 CUDA 依赖。仅 Windows 需要的 colorama 不参与安装。

在 Windows 本地已有的 wheel 目录运行下列命令即可离线校验，不把 Linux 包安装到本机。

```powershell
.\.venv\Scripts\python.exe deploy/scripts/check_wheels.py --dir deploy/outputs/linux312
```

只有维护者变更直接依赖并在可信构建机准备好新 wheel 后，才应执行下列命令重建哈希锁和目录内的 `SHA256SUMS`。同时复核变更并重新验证目标平台。收到校验失败时，请从可信来源重新取得相应文件。

```bash
python deploy/scripts/check_wheels.py --dir deploy/outputs/linux312 --write
```

## 迁入内网

分别交接审核后的代码包、依赖锁与对应 wheel、基础镜像、三个模型目录、许可证、模型版本和完整性清单。每个模型目录保留配置、词表及全部权重分片。模型父目录下应有 `Qwen3-30B-A3B`、`bge-m3`、`bge-reranker-v2-m3`。索引、分类模型与评估报告按获批范围单独交接。保留旧版本以便回滚。

在内网同架构 Linux 机器上使用目标路径，重新创建虚拟环境。下面的目录按实际部署位置替换。

```bash
cd /opt/model_to_gzb
export AUTODL_PYTHON=/opt/miniconda3/bin/python3
export MODEL_WEIGHTS_ROOT=/opt/model_weights
export WHEEL_DIR=/opt/wheelhouse312
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$WHEEL_DIR" && sha256sum -c SHA256SUMS)
bash deploy/scripts/setup_autodl.sh --offline
```

校验后在内网以同一份已授权材料复测召回证据、结构化特征和分类结果。保留当次模型、索引、提示词和采样配置版本，按实际评估结果验收。
