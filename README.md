# 需求基础模型 model_bank

对银行需求文档进行业务分析，输出开发、测试工作量档位。

模型流程：**Qwen3-8B抽取业务JSON → 程序生成31列特征 → 开发/测试两个CatBoost分类器**。

## Environment

- Python **3.11（推荐）或3.12**；本地验证版本为3.11.3。
- 默认案例只需`requirements.txt`，支持Windows/Linux，不需要GPU或PyTorch。
- 真实LLM推断/QLoRA使用Linux NVIDIA GPU环境，选择带**CUDA版PyTorch**的AutoDL镜像；建议单卡24GB起步，仍需短跑测显存。
- GPU依赖由`requirements-autodl.txt`固定：Transformers 4.57.1、PEFT 0.17.1、Accelerate 1.10.1、bitsandbytes 0.48.1。脚本复用镜像torch，不覆盖成CPU版。

## Installation

```bash
git clone https://github.com/sgd7777/model_bank.git
cd model_bank
python -m pip install -r requirements.txt
python -m pip install -e .
```

建议使用独立Python环境；以下命令中的`python`均指已安装本项目依赖的解释器。无需复制作者的`.venv`、安装缓存或模型下载碎片。

## Run the example

```bash
python run.py demo
```

输入：[银行脱敏需求文档](需求文档模型/银行业务需求说明书_姓名脱敏版.docx)。输出位于`outputs/demo/`，包括业务JSON、原文证据、31列特征、预测JSON和`report.md`。

**此命令使用规则后端演示流程，不下载或运行LLM。** 当前例子提取5项业务变更、6条规则、4个产品、1条业务路径；正式分类器尚未训练，预测为`null`，M/S仅是单独的人工规则演示。

## Download the LLM and analyze documents

Hugging Face基座为 **[Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)**。在上述CUDA PyTorch环境安装GPU依赖并下载一次：

```bash
python -m pip install -r requirements-autodl.txt
python deploy/download_hf_model.py
python run.py predict --document "需求文档模型/银行业务需求说明书_姓名脱敏版.docx" --extractor qwen-local --config configs/autodl.local.json
```

下载脚本固定基座commit，权重放入`models/pretrained/Qwen3-8B/`，自动生成`configs/autodl.local.json`。默认NF4四位推断。公开模型通常无需Token；实际需要鉴权时只在本机配置只读`HF_TOKEN`。长文超出预算会拒绝，需先按审核业务边界分块。

## Train and evaluate

整个数据集按文档台账批量处理：**N份需求 → N行31列特征**。训练和测试使用相同输入结构，需求/家族相互隔离；工时标签独立关联，不输入LLM。

先按[数据准备说明](docs/README_输入输出与训练测试.md)生成`data/splits/`并核验双角色标签，再训练CPU分类器：

```bash
python run.py train --split-dir data/splits --config configs/autodl.local.json --model-dir models/trained/v001
python run.py evaluate --data data/splits/test/requirements.jsonl --model-dir models/trained/v001 --output outputs/eval/test.json
python run.py predict --document "需求文档模型/银行业务需求说明书_姓名脱敏版.docx" --extractor qwen-local --model-dir models/trained/v001
```

LLM抽取的可选QLoRA使用另一个入口；先准备审核后的业务JSON标注：

```bash
python scripts/train_lora.py --config configs/lora_qlora.local.json --dry-run --check-tokenizer
python scripts/train_lora.py --config configs/lora_qlora.local.json
```

分类器主要评价Macro-F1、错档距离和严重低估率；抽取层评价JSON/契约、规则、事实及证据。当前公开候选缺少核验双工时标签，尚不具备正式训练条件；未报告真实业务准确率或GPU训练成功。

## Documentation

- [输入输出、31列聚合、数据划分和指标](docs/README_输入输出与训练测试.md)
- [完整训练与推断手册](docs/需求基础模型完整训练与推断手册.md)
- [特征字典](docs/特征字典.md) · [200元租卡执行单](docs/200元租卡执行单.md)

<details>
<summary>整体框架与训练测试流程图（点击展开）</summary>

![需求文档分析流程](docs/images/requirement_pipeline.png)

![训练验证测试流程](docs/images/training_workflow.png)

可编辑源文件：[分析流程](docs/images/requirement_pipeline.mmd)、[训练流程](docs/images/training_workflow.mmd)。首页使用PNG显示，不依赖Mermaid在线渲染。

</details>

<details>
<summary>为什么Git文件只有几MiB，而作者本地约2.39GiB？</summary>

此前约1.33MiB指纳入Git的项目文件逻辑大小，不是整台本地环境。本地统计的主要占用如下，新流程图会使Git文件体积小幅增加：

| 本地内容 | 约占用 | 在Git中 |
| --- | --- | --- |
| models：未完成的量化模型下载碎片 | 1.12 GiB | 忽略；不作为可用权重 |
| .venv：Python依赖环境 | 0.83 GiB | 忽略；由使用者自行安装 |
| outputs：主要为依赖安装缓存 | 0.30 GiB | 只保留小体积案例输出 |
| tools：本机llama.cpp运行库 | 0.13 GiB | 忽略；HF推断路线不依赖它 |
| 代码、配置、说明和脱敏案例 | 约几MiB | 纳入Git |

真实运行仍需安装依赖，LLM模式另需完整模型权重；这些通过安装/下载命令重建，不需要配置或上传作者的残留碎片和安装缓存。本次没有删除上述本地环境与大文件。

</details>
