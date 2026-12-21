# 需求与人天数据

每份需求保存为 `documents/<request_id>.docx` 或使用带文字层的 PDF。同一需求编号只放一份。标签放在 `labels.csv`，列为 `request_id,development_days,testing_days`。缺项留空。用于正式训练时，另加需求家族、分区和审核信息。[实验说明](../docs/model-method.md)

本机已从原始归档复制六份真实脱敏文档。迁入内网后可以按相同文件布局增加需求。LLM 只读文档目录。数据和索引均不进入代码迁移包。
