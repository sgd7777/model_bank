# AutoDL 部署与内网迁移

当前方案用固定权重做本地推理和 RAG 实验。Qwen3-30B-A3B、BGE-M3 和 BGE-reranker-v2-m3 的权重已下载并完成公开资料冒烟检查。开发和测试人天的两棵决策树已实现训练与推断接口，正式训练和业务精度评估仍待人工核验数据。本轮使用现有权重，无微调环节。

## 服务器与运行环境

| 项目 | 已记录配置 | 来源 |
| --- | --- | --- |
| 操作系统与架构 | Ubuntu 22.04.5 LTS，Linux x86_64 | 历史服务器检查 |
| GPU | NVIDIA RTX 6000D，单卡总显存 85,651 MiB | 历史服务器检查 |
| 数据盘 | 150 GB | 历史服务器检查 |
| NVIDIA 驱动 | 595.71.05，`nvidia-smi` 报告 CUDA 13.2 | 历史服务器截图 |
| Python | 3.12.3 | 历史服务器检查 |
| PyTorch | 2.8.0+cu128，`torch.version.cuda` 为 12.8 | 已验镜像，部署脚本校验 |
| Transformers / Accelerate | 4.57.6 / 1.10.1 | Linux 依赖锁 |
| safetensors / Hugging Face Hub / SentencePiece | 0.8.0 / 0.36.2 / 0.2.3 | Linux 依赖锁 |
| scikit-learn | 1.6.1，训练开发和测试两棵决策树。离线推断读取导出的树节点 | Linux 依赖锁 |

CUDA 13.2 指驱动报告的最高支持版本。CUDA 12.8 是此次 PyTorch 构建所对应的版本，也是部署脚本核验的版本。独立 CUDA Toolkit 的 `nvcc` 版本未记录。表中服务器状态来自历史记录，库版本来自仓库依赖锁。更换实例后可用下方命令重新采集。[NVIDIA 驱动与 CUDA 说明](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [PyTorch 2.8.0 构建版本](https://pytorch.org/get-started/previous-versions/#v280) · [依赖锁](../requirements-linux312.txt)

## 权重和实际调用分工

三个目录均位于 `/root/autodl-tmp/model_weights`，推理时从本地读取。`MODEL_WEIGHTS_ROOT` 可覆盖这个父目录。

| 本地权重目录 | 加载方式 | 流水线中的作用 |
| --- | --- | --- |
| `Qwen3-30B-A3B` | Transformers，GPU `cuda:0`，完整 BF16，16 个 safetensors 权重分片 | 读取需求分片和可选的个贷上下文，生成带原文引用的工作项 JSON |
| `bge-m3` | Transformers，CPU FP32 | 把检索问题和知识片段编码为 1024 维 L2 归一化向量，提供密集召回分数 |
| `bge-reranker-v2-m3` | Transformers，CPU FP32 | 对候选的查询与知识片段逐对打相关性分数，选择送给 Qwen 的上下文 |

历史公开资料测试中，Qwen 峰值已分配显存约 56.9 GiB。实际显存峰值随待处理分片长度与生成长度变化。BGE 处理知识检索，工作项经程序校验后再聚合为训练特征。可追溯模型输入输出见[模型方法](../docs/model-method.md)。代码入口见[离线模型加载器](../src/effort_predictor/offline_models.py)。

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
