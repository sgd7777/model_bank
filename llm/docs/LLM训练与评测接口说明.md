# 需求基础模型中 LLM 抽取层的训练与评测接口

本模块把需求文档转成有证据的业务JSON，不训练聊天产品，不让LLM直接生成未经校准的人天答案。开发、测试工作量分级由另一套需求级分类器完成。

## 先分开两种监督

| 层次 | 输入 | 必需人工目标 | 不应替代为 |
| --- | --- | --- | --- |
| LLM抽取层 | 已隔离工时和人员信息的文档块 | 人工审核的功能、规则、路径、未知与原文引用JSON | 需求总工时、自动生成但未审核的JSON |
| 开发/测试分类器 | 固定业务特征与经核验的系统驱动因素 | 同口径的开发/测试需求级标签 | 复制总工时到每个功能、把缺失测试工时填0 |

外网需求可以作为LLM抽取标注候选，前提是来源及训练使用许可已核验，并人工审核结构化答案。它们即使有需求文本，也未必有开发/测试两个工时标签；本代码不会给公开需求编造这两个标签。人工估算、实际投入和实验合成标签必须分别管理，不得混称行业真实数据。

当前只有单份银行案例，无法训练或证明具有泛化能力的需求基础模型。代码可完成数据审核、LoRA训练和推断接口，但正式性能结论需要独立留出数据。CPU检查使用临时合成测试夹具，未产生正式训练权重。

## 1 人工审核索引

训练索引为JSONL，每行记录一个需求或人工审定的需求片段。使用真实来源文档和人工审核的完整IR文件；IR格式与运行输出requirement.json一致。原始文档通过项目的parse_document（兼容时回退DOCX解析）和同一套标签隔离处理。

以下仅是待填写字段模板，不是已审核训练数据：

```json
{
  "requirement_id": "PUBLIC-真实需求编号",
  "family_id": "FAMILY-真实需求族编号",
  "split": "train",
  "review_status": "pending",
  "source_verified": false,
  "source": {
    "kind": "public",
    "reference": "真实原始来源URL",
    "license": "待核验",
    "license_review_status": "pending"
  },
  "document_path": "data/raw/真实需求文件",
  "target_path": "llm/data/extraction_annotations/reviewed/人工审核IR.json",
  "annotation_scope": "full_document"
}
```

必须完成审核后才设review_status=verified、source_verified=true；public来源还要求license_review_status=verified。原始工时不进入LLM输入或答案，未知项中夹带数值工时也会拒绝。

短文本可整份标注。长文档若要分块，显式设置annotation_scope=selected_blocks和block_ids数组，每块另有人工审定的目标IR；不能自动丢掉后半份需求再称完整分析。相同Word的不同片段、版本或近重复需求必须同一家族、同一分区。

## 2 导出SFT数据

```powershell
.\.venv\Scripts\python.exe -X utf8 llm/scripts/export_sft_dataset.py --annotations llm/data/extraction_annotations/reviewed_index.jsonl --output llm/data/extraction_annotations/sft_v001
```

Linux/AutoDL使用.venv-autodl/bin/python替代上述解释器。可选--config指向生成输入时使用的提取配置。

导出目录包含train.jsonl、validation.jsonl、test.jsonl和export_manifest.json。每条记录保存固定prompt_messages、只含业务字段的completion、已隔离文档块、需求/家族ID、实际输入和整份文档指纹、来源审核状态、提示词和Schema哈希。metadata、source_sha256、evidence逐字内容等由程序管理，不教模型重新猜出哈希或复制元数据。

导出会核查Schema、状态和证据存在性，并检查需求、家族、整份文档、实际输入指纹跨分区重复。规则语义是否正确仍依赖人工；Schema通过不代表业务正确。分块不能增加独立需求家族数，复制样本也不能满足训练最低数量。

## 3 不加载模型的dry-run

```powershell
.\.venv\Scripts\python.exe -X utf8 llm/scripts/train_lora.py --config configs/lora_qlora.json --dry-run
```

默认检查不导入torch，不下载模型，不启动GPU训练。没有审核数据时返回blocked及真实计数，退出码为2，表示数据条件未满足，不是伪造成功。默认要求训练20个独立家族、验证5个；它们只是工程保护阈值，不能保证模型可用。

在AutoDL准备好基座分词器后，先做实际token预算检查：

```bash
.venv-autodl/bin/python llm/scripts/train_lora.py --config configs/lora_qlora.local.json --dry-run --check-tokenizer
```

这一步只加载本地分词器，不加载8B权重。它报告输入、目标和总token长度；超过预算明确拒绝。当前默认4096仍不保证所有银行长文档都能容纳，需人工审定分块或调整上下文和显存预算。2048可能连完整提示词、Schema和目标都无法容纳，不作为当前契约的默认值。

## 4 AutoDL正式LoRA或QLoRA

先选择带CUDA PyTorch的镜像，运行部署模块的环境检查与权重下载命令。requirements-lora.txt复用requirements-autodl.txt，使用Transformers 4.57.1、Accelerate 1.10.1、PEFT 0.17.1和bitsandbytes 0.48.1。CUDA版torch由镜像提供。

```bash
.venv-autodl/bin/python -m pip install -r requirements-lora.txt
.venv-autodl/bin/python llm/scripts/train_lora.py --config configs/lora_qlora.local.json
```

部署下载命令生成configs/lora_qlora.local.json，记录已下载HF基座的本地路径及40位base_revision。公共Qwen模型通常不要求Token；下载受限时按专门的下载流程处理，不把密钥写进训练JSON。

起跑配置为NF4 QLoRA、rank 8、alpha 16、单卡batch 1、累积8步、3轮、梯度检查点和4096总token。它是待GPU实测的起点，不能保证任意文档都适配24GB。quantization=none可切普通LoRA，但8B全精度基座和激活会占更多显存。GGUF不是本入口的训练基座，不能直接拿本地GGUF训练PEFT适配器。

训练使用HF Trainer，冻结基座，只更新LoRA参数。prompt、输入文档和padding的labels为-100，只对completion及EOS计算损失。输入和答案总长度超过预算时拒绝，不截断监督目标。验证集loss用于选择检查点，test不用于优化或选参。请另外运行生成质量评测，不能用loss下降代替规则抽取准确性。

输出目录默认llm/models/adapters/requirement-extractor-v001，要求新目录：

- adapter/adapter_model.safetensors和adapter_config.json：PEFT适配器。
- adapter/内分词器相关文件：固定推理模板。
- adapter/adapter_manifest.json：基座repo/commit、文件SHA256、adapter_revision及契约哈希。
- training_manifest.json：实际配置、数据家族、版本、训练状态、loss和GPU内存测量。
- checkpoints/：训练检查点。

训练异常时不写成功状态。当前未租用GPU，也未执行真实8B LoRA训练；GPU依赖和显存表现需在租用实例做短跑确认后再扩展。

## 5 适配器推断

把训练后的adapter目录和完全相同commit的原始基座部署到AutoDL；在推断配置填adapter_path、adapter_revision，使用qwen-local后端。训练脚本不自动覆盖线上推断配置，也不把训练后的输出称为完成业务验收。

若要搬回这台小内存Windows电脑，应在远程先以相同基座合并适配器，再用官方llama.cpp转换和量化到GGUF；量化后必须重新做规则与证据评测。把adapter单独复制到GGUF旁边并不能完成同样的部署。前述推理和导出格式参考[PEFT LoRA文档](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora)、[PEFT量化训练文档](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization)。

## 6 留出抽取评测

运行基础模型与LoRA模型时使用同一份test数据和相同版本流程，分别输出报告：

```bash
.venv-autodl/bin/python llm/scripts/evaluate_extractor.py --dataset llm/data/extraction_annotations/sft_v001/test.jsonl --partition test --extractor qwen-local --config configs/autodl.local.json --output llm/outputs/eval/base_extraction.json
.venv-autodl/bin/python llm/scripts/evaluate_extractor.py --dataset llm/data/extraction_annotations/sft_v001/test.jsonl --partition test --extractor qwen-local --config configs/autodl_lora.local.json --output llm/outputs/eval/lora_extraction.json
```

也可用--predictions读取保存的JSONL。每行必须包含requirement_id和prediction（完整IR、业务对象或JSON字符串），失败记录保留error。不能把训练分区当留出集。

指标包含JSON通过率、契约通过率、证据ID存在率、规则/变更类型与证据集合的微平均匹配、固定事实状态和值一致率、unknown/conflict识别，以及明确测试要求状态。格式失败仍计入整体召回和事实准确率的分母。规则和证据集合是自动代理指标，不能证明原文语义蕴含；需人工核查术语、业务遗漏、过度推断与重复拆分。

该报告独立于小模型Macro-F1、错档距离和严重低估率。LLM抽取改善后，还需重新生成训练/验证特征并验证后端分类器；整个组合才是本项目的需求基础模型。

训练API参考[Transformers 4.57.1 Trainer](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)。
