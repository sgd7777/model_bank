# 模型文件目录

pretrained/ 用于以后手动准备的固定版本Qwen权重。当前没有下载权重。
trained/ 用于本项目用核验历史数据训练出的模型包。当前没有生成正式模型。

参数在 configs/，提示词在 prompts/，JSON契约在 schemas/；不能把这些配置文件称为训练后的权重。
模型包包括开发和测试两个 .cbm（或基线 .joblib）、model_manifest.json、validation_metrics.json。
包中冻结字段顺序、档位边界、预计/实际口径、范围版本、提取流水线指纹、训练/验证样本ID和库版本。
