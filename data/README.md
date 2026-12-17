# 数据与标注

先固定需求版本、系统和估算时点。一份能独立核对投入的需求对应一个 ID，同一需求的多个版本共用家族 ID。示例中的历史预计值待核实，不能混进正式样本。

| 内容 | 使用位置 |
| --- | --- |
| 需求文件与版本 | 原件放 `data/raw/`，按[台账模板](manifests/manifest_template.csv)登记。单份支持 DOCX、文本 PDF、UTF-8 TXT、MD 和 PURE XML |
| 照片与扫描件 | 原图放 `data/photos/`，转成可编辑文档后按页复核表格、金额、否定词及例外。留存页码，模糊处标为待确认 |
| 业务特征复核 | [按十个维度核对](../classifier/docs/特征复核与三周计划.md)。复核 CSV 留在 `data/reviews/`，已审业务 JSON 放在 `llm/data/extraction_annotations/` |
| 系统背景 | 依据[系统档案模板](system_profiles/profiles_template.json)登记估算时可用的耦合、环境、回归等信息 |
| 两列工时 | 分别记录开发和测试总人时。参见[标签模板](labels/labels_template.csv)、[工时明细](labels/worklogs_template.csv)及[范围审核](labels/worklog_scope_template.csv) |
| 真实与模拟 | [真实来源及审核](real/README.md)与[模拟实验](simulation/README.md)单独管理。模拟结果只验证分类方法 |

一个人工作 4 小时计 4 人时，两人各工作 4 小时计 8 人时。缺失留空，确认零投入才填 0。`actual` 表示实际投入，`estimated` 表示历史估算。两种口径分开训练。统一归属单元测试、联调、回归、缺陷修复等活动，每条明细只计算一次。

`pipeline/data/processed/` 与 `pipeline/data/splits/` 由命令生成。近重复需求手工归入同一需求家族。分区时同时隔离家族、重复文本和确认时间过晚的标签。详见[数据规范](real/docs/数据规范与训练流程.md)。
