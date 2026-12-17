# 端到端实验

从一份需求文档得到一条业务 JSON 和一行 31 列特征。开发与测试分类器共享这行特征，各自给出档位及概率。两列工时标签来自独立台账，LLM 只读取清理后的文档。

![文档分析与分类架构](docs/images/requirement_pipeline.png)

![训练、验证与最终测试](docs/images/training_workflow.png)

## 输入文件

| 要做什么 | 输入 |
| --- | --- |
| 单份推断 | `--document` 指定一份文件 |
| 批量推断 | `--documents-dir` 指定目录，递归处理支持的文件。每份文档单独输出，不支持的文件记入批次索引 |
| 训练、验证、最终测试 | `--manifest` 指定需求台账，可指向任意目录的多份文件。`--labels` 指定独立的开发／测试工时 CSV。台账为每项需求提供 ID、家族、系统、版本和估算时点 |

支持 **DOCX、带文本层的 PDF、UTF-8 TXT／Markdown、PURE `req_document` XML**。旧版 Word `.doc` 需要先转换并复核；扫描 PDF 或正文图片需要先做 OCR。一个文件默认是一个估算对象。如果其中多项变更分别有独立工时，应先按真实估算范围切分成各自的文档和台账行。

## 先跑单件或文件夹

在仓库根目录运行下列命令。Windows 使用项目虚拟环境中的 Python。示例为随代码包提供的工程文本，默认走规则抽取，可直接检查 31 列特征。规则仅覆盖当前 FTP 示例范围。

```bash
python pipeline/scripts/experiment.py predict --document pipeline/examples/sample_a.md --output pipeline/outputs/demo_single
python pipeline/scripts/experiment.py predict --documents-dir pipeline/examples --output pipeline/outputs/demo_batch
```

换成真实 LLM 时增加 `--extractor qwen-local --config configs/autodl.local.json`。加载同一流水线训练的正式模型时增加 `--model-dir 模型包目录`。单件输出的 `requirement.json`、`evidence.json` 和 `features.json` 可直接核对抽取、证据和转换，`prediction.json` 记录最终两角色结果。分类器权重未提供时，正式结果为 `null`。批量模式额外产出 `batch_index.json`，目录中有失败文档时仍处理其余文件，最终返回失败状态。

## 先准备复核数据

运行 `python classifier/scripts/review_features.py --input pipeline/outputs/demo_batch --output data/reviews/batch.csv`，每份需求输出十行。只读取抽取事实与聚合字段。已有表格不会被覆盖。[复核方法与三周计划](../classifier/docs/特征复核与三周计划.md)

## 完整训练、验证与测试

1. 在模型抽取阶段用审核后的业务 JSON 做验证，基座需要改进时才训练 QLoRA。选定后固定基座、可选适配器、提示词和 Schema。组合模型的最终测试需求家族从上游抽取训练中留出。 [LLM 训练和评测](../llm/README.md)
2. 为下游填入真实台账和独立两角色标签。工时口径需匹配 `config.training`，同一任务的原文、版本及标签相互对应。 [台账和标注](../data/real/README.md)
3. 运行封装入口。下面用两条示例截止日期，按实际台账覆盖范围替换。抽取版与生产推断版使用相同配置。

```bash
python pipeline/scripts/experiment.py train-test --manifest data/manifests/trainable.csv --labels data/labels/reviewed.csv --extractor qwen-local --config configs/autodl.local.json --train-end "2025-12-31T23:59:59+08:00" --validation-end "2026-03-31T23:59:59+08:00" --output pipeline/outputs/experiment_v001
```

| 阶段 | 内容 | 产出 |
| --- | --- | --- |
| 准备 | 各文档走同一抽取和 31 列聚合，按需求关联工时 | `extractions/` 每份业务 JSON、证据和特征，`prepared/requirements.jsonl` |
| 划分 | 按估算时间和家族隔离。跨分区家族、重复内容、来不及取得的标签进入隔离区 | `splits/` 下的 train、validation、test、quarantine 和划分审计 |
| 训练 | 开发和测试各训练一个分类器，验证集用于早停或模型选择 | `model/` 模型包 |
| 评价 | 分别评价验证集和独立测试集，记录各角色各档样本量 | `metrics/validation.json`、`metrics/test.json` |
| 回放 | 用同一配置和输出的 `model/` 做单件或批推断 | 证据、双角色档位、概率与报告 |

`workflow_status.json` 记录每步状态。已有的 `run.py prepare/split/train/evaluate/predict` 仍可逐步运行。当前用工程夹具验收了命令链；可核验的真实双标签与正式模型仍待补齐。工程夹具的指标仅用于验证训练、验证和测试能输出预期格式。 [现有银行脱敏文档跑法与输入输出](docs/输入输出示例.md)
