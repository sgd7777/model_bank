# LLM 输出

| 路径 | 含义 |
| --- | --- |
| `lora/data_audit.json` | 最近一次数据检查的状态、样本数和各分区审核结果 |
| `lora/dry_run_v03.txt` | 项目工程检查记录的审计摘要 |
| `eval/base_extraction.json` | 基座抽取留出集的评价报告 |
| `eval/lora_extraction.json` | 在相同留出集上评价适配器的报告 |
| `eval/*.predictions.jsonl` | 评价时生成的逐样本预测与失败详情 |
| `model_inspection.json`、`llm_smoke.json` | 本地权重检查与最小推断检查 |
| `deployment/`、`local_server/`、`llm_traces/` | 权重下载和校验回执、本机服务日志、抽取失败诊断 |

按对应命令生成文件。当前在本地已有 LLM 数据审计，状态为 `blocked`。真机推断与适配器评价尚待 GPU 实例和人工审核数据。
