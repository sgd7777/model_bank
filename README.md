# model_bank · 银行需求工作量分析

一份需求对应一行特征。目标是给出开发、测试各自的工作量区间，并能回查原文依据。**当前阶段先收集和复核 50 份需求。** 现有 18 份公开候选中，已通过双角色工时审核的有 0 份。尚无真实业务测试成绩。

## 先看一份文档

Python 3.11 或 3.12。进入仓库根目录，在虚拟环境运行以下命令。

```bash
python -m pip install -r requirements.txt
python run.py demo
python classifier/scripts/review_features.py --input pipeline/outputs/demo --output data/reviews/demo.csv
```

`demo` 用内置脱敏样例和规则检查流程。`pipeline/outputs/demo/` 下有业务结构、原文证据和特征。`data/reviews/demo.csv` 是可编辑的十维复核表，重复导出需改文件名。未加载训练好的分类器时，正式预测为 `null`。`heuristic_demo` 只演示分档。

## 一层抽取，两路估算

```text
需求文档 → 隔离历史工时 → Qwen3-8B → 业务 JSON 与原文证据
                                          ↓
估算时已知的系统档案 ───────────→ 校验、聚合为一行特征
                                   ├─ 开发分类器 → 开发人天区间
                                   └─ 测试分类器 → 测试人天区间
```

| 入口 | 用途 |
| --- | --- |
| [数据](data/README.md) | 需求台账、两列独立工时、系统档案和模拟对照 |
| [LLM](llm/README.md) | 使用 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 抽取变更、规则、对象和业务路径。真实推断需另备权重 |
| [两个分类器](classifier/README.md) | 共用当前 31 列输入，各按对应角色的标签拟合。可比较逻辑回归与 CatBoost |

[十个复核维度和三周计划](classifier/docs/特征复核与三周计划.md) · [单份、批量与训练测试](pipeline/README.md) · [输入输出和指标](pipeline/docs/输入输出示例.md) · [部署与内网迁移](deploy/README.md)
