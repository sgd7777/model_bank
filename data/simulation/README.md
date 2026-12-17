# 静态 SCM 模拟实验

一条模拟记录对应一次静态 DAG 采样。生成器先抽取系统场景、需求规模和噪声，再计算单项需求的规则、变更范围、接口等属性，以及开发和测试两列工时。观测层将可见信息聚合为 29 列特征。实验入口读取随机种子、样本量和工时分档配置，采样本身无需上传 DOCX、PDF 或目录。

## 内容

| 位置 | 用途 |
| --- | --- |
| [docs/](docs/) | [DAG 与实验说明](docs/静态SCM模拟实验.md)，包括模拟假设、训练划分、三次运行的指标和干预结果 |
| [scripts/](scripts/) | 工时结构方程、可见特征投影、数据生成和模型训练命令 |
| [data/](data/) | 仅采样运行生成的 JSONL 数据与数据清单 |
| [outputs/](outputs/) | 训练后的报告、指标、分区样本和模拟 CatBoost 权重 |

## 运行

在仓库根目录使用 Python 3.11。完整实验需安装 `requirements-training.txt`。

```bash
python data/simulation/scripts/run_scm_experiment.py --sample-only --seeds 41 --output data/simulation/data/scm_samples_repro
python data/simulation/scripts/run_scm_experiment.py --output data/simulation/outputs/scm_static_v3_repro
```

仅采样会输出 `dataset.json` 和 `seed_41/splits/*.jsonl`。完整实验另生成 `report.md`、`experiment.json`、每个随机种子的 `metrics.json` 与 `weights/`。首次运行使用一个新的输出目录。

更新 DAG 图时，先安装 Pillow，再运行 `python data/simulation/scripts/render_scm_dag.py`。若系统没有脚本预设的中文字体，用环境变量 `DIAGRAM_FONT` 指向本机支持中文的字体文件。

## 标签怎么对应

开发和测试使用同一行 29 列特征，分别监督两个分类器。同一条记录保留原始开发工时 `development_hours`、测试工时 `testing_hours`，以及按项目档位配置转换后的 `development_band` 和 `testing_band`。例如训练数据中有一条开发 6.877 人时、测试 19.355 人时的模拟需求，开发标为 `XS`，测试标为 `S`。训练、验证和测试均按同一个 JSONL 结构读写。

当前三个随机种子的平均 CatBoost Macro-F1 在同分布测试为开发 **0.602**、测试 **0.524**，未见系统测试为 **0.583／0.508**。详细数值见 [实验报告](docs/静态SCM模拟实验.md)。
