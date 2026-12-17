# 分类器输出

| 路径 | 内容 |
| --- | --- |
| `models/effort-v001/development.cbm` | 开发档位模型 |
| `models/effort-v001/testing.cbm` | 测试档位模型 |
| `models/effort-v001/model_manifest.json` | 特征顺序、提取配置、标签口径和版本 |
| `models/effort-v001/validation_metrics.json` | 验证集表现与基线 |
| `eval/effort-v001-test.json` | 固定模型在独立测试集的分角色与分系统指标 |

这些路径为运行时输出位置。当前真实训练样本待审核，这里只保留说明与必要的空目录。已运行的模拟分类器与指标见[静态 SCM 实验](../../data/simulation/README.md)。
