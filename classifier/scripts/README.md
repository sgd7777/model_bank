# 分类器运行入口

分类器和端到端推断公用根目录 `run.py`。从项目根目录运行下面的命令。

```bash
python run.py train --split-dir pipeline/data/splits --backend catboost --config configs/autodl.local.json --model-dir classifier/outputs/models/effort-v001
python run.py evaluate --data pipeline/data/splits/test/requirements.jsonl --model-dir classifier/outputs/models/effort-v001 --output classifier/outputs/eval/effort-v001-test.json
```

先在端到端流程生成带审核标签的分区。上例使用由 Qwen 下载命令生成的配置，训练时应与 `prepare` 的提取配置一致。更换提取器、业务提示词或特征版本后，重新生成特征，再训练对应版本。

共享实现位于 [features.py](../../src/effort_predictor/features.py)、[models.py](../../src/effort_predictor/models.py) 和 [metrics.py](../../src/effort_predictor/metrics.py)。
