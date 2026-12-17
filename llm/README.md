# LLM 需求抽取

输入是已隔离历史工时和人员信息的文档块。输出是带原文证据的业务 JSON，包括业务变更、规则、产品、业务路径、事实状态和待核问题。程序校验这些字段并关联来源位置，随后由分类模块聚合成 31 列特征。

| 位置 | 内容 |
| --- | --- |
| [scripts/](scripts/) | 导出 SFT 数据、审计、LoRA/QLoRA 训练、生成质量评测 |
| [docs/](docs/) | 抽取契约、标注要求、版本固定、权重下载与验证 |
| `data/extraction_annotations/` | 人工审核的文档与结构化答案，按需求家族划分 train / validation / test |
| `models/pretrained/` | 本地基座权重和续传分片 |
| `models/adapters/` | 适配器与训练检查点 |
| [outputs/](outputs/README.md) | 数据审计、模型检查、抽取评测与运行记录 |

在项目根目录执行，`python` 指安装了本项目依赖的解释器。

```bash
python llm/scripts/train_lora.py --config configs/lora_qlora.json --dry-run
```

当前真实 SFT 标注不足，审计会以退出码 2 和 `blocked` 返回已核验样本数。基座部署与正式训练命令见[下载清单](docs/模型下载清单.md)和[训练与评测说明](docs/LLM训练与评测接口说明.md)。

真实工时标签的来源和审核见[真实数据](../data/real/README.md)。31 列特征和双 CatBoost 训练见[分类器模块](../classifier/README.md)。
