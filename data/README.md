# 需求与人天数据

每份需求保存为 `documents/<request_id>.docx` 或使用带文字层的 PDF。同一需求编号只放一份。标签放在 `labels.csv`，列为 `request_id,development_days,testing_days`。缺项留空。用于正式训练时，另加需求家族、分区和审核信息。[实验说明](../docs/model-method.md)

从[人天表模板](effort-labels.template.csv)和[分区表模板](partitions.template.csv)建立本地 `labels.csv` 和 `partitions.csv`。分区在 `split` 列填写 `train`、`validation` 或 `test`。同一需求家族始终归到同一分区。[数据布局与训练命令](../docs/experiment-guide.md#4-完整实验的文件布局)

本机已从原始归档复制六份真实脱敏文档。迁入内网后可以按相同文件布局增加需求。LLM 的需求正文来自指定文件或文档目录，人天表仅供分类训练和评估使用。实际数据和索引均不进入代码迁移包。
