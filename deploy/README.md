# 模型部署与迁移

本部分放云机部署、模型下载、适配器装载和迁移打包。静态 SCM 与 CatBoost 可用 CPU，GPU 优先用于 Qwen3-8B 抽取基线和可选的 QLoRA。

## 把项目放到云机数据盘

在本地仓库根目录生成代码包。默认只带演示文本，训练数据和权重需另行放置。解压后可用下列命令验证环境。

```bash
python deploy/scripts/package_project.py
```

上传生成的 `deploy/outputs/transfer/model_bank_project.zip`。AutoDL 实例常用数据盘为 `/root/autodl-tmp`，以实例控制台和 `df -Th` 为准。将项目、模型缓存和检查点放在同一持久路径，可避免占满系统盘。 [AutoDL 容器实例数据](https://api.autodl.com/docs/env/) · [官方快速开始](https://www.autodl.com/docs/quick_start/)

```bash
df -Th /root/autodl-tmp
cd /root/autodl-tmp
unzip -q model_bank_project.zip -d model_bank
cd model_bank
nvidia-smi
bash deploy/scripts/setup_autodl.sh
export HF_HOME=/root/autodl-tmp/hf_cache
source .venv-autodl/bin/activate
python deploy/scripts/download_hf_model.py
```

环境要求为 Python 3.11 或 3.12、Linux NVIDIA GPU 和 CUDA 版 PyTorch。只准备镜像时可传 `--prepare-only`，正式运行再检查 CUDA。下载将基座 commit 固定，写入 `llm/models/pretrained/Qwen3-8B/`，并生成本机配置。公开权重通常可匿名下载，遇到访问限制时才在云机环境设置只读 `HF_TOKEN`。 [Qwen3-8B 权重](https://huggingface.co/Qwen/Qwen3-8B)

## 先推断，之后按数据情况微调

代码包默认不含仓库里的 Word 样例。可用 `python run.py demo --document pipeline/examples/sample_a.md` 完成规则检查。

```bash
python pipeline/scripts/experiment.py predict --document pipeline/examples/sample_a.md --extractor qwen-local --config configs/autodl.local.json --output pipeline/outputs/gpu_probe
```

这一步验证权重加载、显存与 JSON 抽取。根据短跑实测的峰值显存、吞吐量和数据量再决定设备。

审核过的文档和业务 JSON 配对齐备后，从 [LLM 标注与评测说明](../llm/README.md) 导出训练、验证、测试 JSONL。用短检核对 token 长度，再正式启动 QLoRA。

```bash
python llm/scripts/train_lora.py --config configs/lora_qlora.local.json --dry-run --check-tokenizer
python llm/scripts/train_lora.py --config configs/lora_qlora.local.json
python deploy/scripts/configure_adapter.py --adapter llm/models/adapters/requirement-extractor-v001/adapter
```

用 `configs/autodl_lora.local.json` 回放适配器，验证集对比基座，再用留出测试评测定版。将冻结后的抽取配置交给端到端入口，结合已审核的开发与测试人时运行 CPU 分类器训练、验证及测试。适配器、检查点、日志和测试指标从对应目录下载备份。当前工作区已验证 CPU 和本地打包，实际云机上的显存、吞吐和 QLoRA 还待短跑。 [端到端训练与测试](../pipeline/README.md)


## 内网离线交接

1. 在与目标机一致的操作系统、Python 和 CUDA 环境准备依赖轮子与运行镜像。记录驱动、PyTorch、模型仓库、基座提交号和模型文件 SHA-256。默认代码包包含演示文本，单独交接核验过的模型、适配器、冻结配置和依赖。禁止把内网原件、日志、令牌或适配器回传外网。
2. 在内网解压代码，复核清单。在已含匹配 PyTorch 的环境，从批准的离线目录安装依赖。把基座放在 `llm/models/pretrained/Qwen3-8B/`，适配器放在 `llm/models/adapters/`。将冻结的本地配置放在 `configs/`，检查模型路径和版本。没有验证通过的分类器时先省略 `--model-dir`。
3. 设置离线模式。用同一脱敏文档比对证据、特征、档位及版本。对内网系统档案或抽取版本有任何修改，重新准备特征并用内网训练集拟合分类器，再做独立验收。保留可回滚的迁入版本。

```bash
python -m pip install --no-index --find-links /opt/wheels -r requirements-autodl.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python run.py doctor --check-imports --probe-cuda
python run.py predict --document pipeline/examples/sample_a.md --extractor qwen-local --config configs/autodl.local.json --output pipeline/outputs/intranet_probe
```

如需加载已审核的适配器，改用相应的 `configs/autodl_lora.local.json`。内网执行 [LLM 复核与微调](../llm/README.md)及[分类器重训](../pipeline/README.md)。本项目尚未在目标内网 GPU 完成验收。
