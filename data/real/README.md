# 真实数据与工时标注

这里集中保存公开需求候选、原始材料、授权和工时核查。**现有公开材料中，通过版本、开发和测试独立工时三项核验的需求数为 0。** 本地银行演示文档的两列工时属于历史预计，仍待确认口径。真实实验的训练、验证与测试入口见[端到端实验](../../pipeline/README.md)。

| 目录 | 放什么 |
| --- | --- |
| `docs/` | 数据来源审查、行业规则、台账字段与工时标注口径 |
| `data/public_sources/` | PURE、银行公开 PDF、Kaggle、GitCode、Apache 工时样本、工业工时参考的本地原件和来源回执 |
| `data/public_candidates/` | PURE 导入候选、18 份解析结果、来源与待审核标注索引、独立的空工时表 |
| `outputs/` | 本地审计 JSON、公开银行样本文本与预览、各数据集的核查记录 |
| `scripts/` | 下载并校验原件、导入 PURE、核查标签、按活动将实际工时明细汇总成两列 |

公开原件、候选和审核产出留在本地。共享的[需求台账模板](../../data/manifests/manifest_template.csv)、[工时标签模板](../../data/labels/labels_template.csv)、[工时活动模板](../../data/labels/worklogs_template.csv)、[工时范围模板](../../data/labels/worklog_scope_template.csv)、[系统档案模板](../../data/system_profiles/profiles_template.json)用于正式实验。每行表示一个可单独估算且能对应到版本的需求。开发、测试两列分别按审核后的活动记录汇总为人时。实际投入标为 `actual`，历史评审预测标为 `estimated`，缺失留空。

## 已取得的材料

| 材料 | 本地现状 | 可用于 |
| --- | --- | --- |
| PURE | 18 份 XML，双标签审计 0 条合格 | 审核后做需求正文、规则和证据抽取基准 |
| Kaggle SRS | 106 条训练、26 条测试候选，每条有参考用例，未提供工时 | 测试点抽取辅助评测 |
| GitCode PRD | 197 个文件，去重 163 个，扫描其中 75 份；找到一条开发 12 人日和测试 8 人日的整份评审估算 | 中文文档抽取候选和预计工时参考，逐来源核查授权与口径 |
| 公开银行 PDF | 1 份原件，17 页可解析文本 | 银行业务文本解析和证据检查 |
| Apache、工业用户故事与 CESAW | 工单用时和工业工时样本，粒度或标签口径与逐需求开发、测试人时不同 | 记账方式和工作量量级参考 |

来源、许可证边界、存放位置和审计证据见[公开数据核查与工时标注](docs/公开数据与工时标注.md)及[候选可用性](docs/公开训练数据可用性核查.md)。需求文档格式及整套运行方法见[端到端实验](../../pipeline/README.md)。

## 复现已验证的导入和审计

从项目根目录运行。

```powershell
python -X utf8 data/real/scripts/fetch_public_sources.py --source all
python -X utf8 data/real/scripts/import_public_requirements.py
python -X utf8 data/real/scripts/audit_public_labels.py
```

已落盘的默认审计报告为 `data/real/outputs/label_audits/public_labels.json`。已有人工审核的候选台账时，为新导入指定另一个 `--output` 目录，保留审核过的记录。工时汇总前先填范围和明细两张表，操作见[工时标注规则](docs/公开数据与工时标注.md#本地汇总与审核)。
