# 模拟样本

`scm_static_samples/` 为当前样本目录。打开 `dataset.json` 可看采样版本、特征列和各分区数量。各条训练记录位于 `seed_41/splits/train.jsonl`，验证和三类测试位于同目录。每条 JSONL 对应一项模拟需求及其两种工时、档位。

在仓库根目录用 `python data/simulation/scripts/run_scm_experiment.py --sample-only` 重新生成，默认写入本目录下的 `samples/`。
