# AutoDL 运行环境与模型配置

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

查看实际实例的复核命令见[部署与迁移手册](README.md#目录与复核命令)。
