"""Offline file checks and mathematical boundaries, independent of model downloads."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from effort_predictor.offline_models import (
    OfflineModels, _check_length, _finish, _generation_args, _safe_header, doctor,
)


class OfflineFileTests(unittest.TestCase):
    def test_absolute_paths_only(self):
        for func in (doctor, OfflineModels):
            with self.assertRaisesRegex(ValueError, "绝对路径"):
                func(Path("weights"))

    def test_lazy_missing_models_and_empty_batches(self):
        with TemporaryDirectory() as tmp:
            models = OfflineModels(Path(tmp))
            self.assertEqual(models.embed([]).shape, (0, 1024))
            self.assertEqual(models.rerank("", []), [])
            with self.assertRaisesRegex(ValueError, "正文"):
                models.smoke(" ")
            report = doctor(Path(tmp))
            self.assertFalse(report["ok"])
            self.assertEqual(report["check"], "files_only")
            self.assertEqual(len(report["errors"]), 3)
            self.assertEqual(set(report["models"]), {"qwen", "embed", "rerank"})
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertEqual(models._loaded, {})

    def test_missing_shards_and_unsafe_manifest(self):
        # Only local metadata is created. Neither weights nor a tokenizer are loaded.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Qwen3-30B-A3B"
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps({
                "model_type": "qwen3_moe", "num_experts": 128, "num_experts_per_tok": 8,
                "hidden_size": 2048, "num_hidden_layers": 48,
            }), encoding="utf-8")
            (folder / "tokenizer_config.json").write_text('{"chat_template": "enable_thinking"}', encoding="utf-8")
            (folder / "tokenizer.json").write_text(" " * 256 + "{}", encoding="utf-8")
            index = folder / "model.safetensors.index.json"
            for entry, expected in (("part.safetensors", "缺失分片"), ("../part.safetensors", "非法")):
                index.write_text(json.dumps({"weight_map": {"weight": entry}}), encoding="utf-8")
                item = doctor(Path(tmp))["models"]["qwen"]
                self.assertFalse(item["ok"])
                self.assertIn(expected, item["error"])

    def test_safetensors_header_must_match_payload_and_index(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "header"
            path.write_bytes(b"version https://git-lfs.github.com/spec/v1")
            with self.assertRaisesRegex(ValueError, "LFS"):
                _safe_header(path, set())
            # A header without data must fail even when all listed shard files exist.
            header = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
            path.write_bytes(len(header).to_bytes(8, "little") + header)
            with self.assertRaisesRegex(ValueError, "不完整"):
                _safe_header(path, {"w"})
            with self.assertRaisesRegex(ValueError, "张量名"):
                _safe_header(path, {"x"})


class OfflineInferenceTests(unittest.TestCase):
    def test_sampling_and_greedy_are_distinct(self):
        greedy = _generation_args(0, 0, 2048)
        self.assertFalse(greedy["do_sample"])
        self.assertNotIn("temperature", greedy)
        self.assertEqual(greedy["max_new_tokens"], 2048)
        sample = _generation_args(42, 0.7, 32)
        self.assertTrue(sample["do_sample"])
        self.assertEqual((sample["temperature"], sample["top_p"], sample["top_k"]), (0.7, 0.8, 20))
        for args in ((-1, 0, 1), (True, 0, 1), (0, -0.1, 1), (0, np.nan, 1),
                     (0, np.inf, 1), (0, 0, 0), (0, 0, 1.1)):
            with self.assertRaises(ValueError):
                _generation_args(*args)

    def test_input_and_output_boundaries(self):
        tokenizer = SimpleNamespace(model_max_length=50)
        batch = {"input_ids": np.empty((1, 48))}
        config = SimpleNamespace(max_position_embeddings=50, model_type="qwen3_moe")
        _check_length(batch, tokenizer, config, reserve=2)
        with self.assertRaisesRegex(ValueError, "未截断"):
            _check_length(batch, tokenizer, config, reserve=3)
        config.model_type, config.pad_token_id = "xlm-roberta", 1
        _check_length(batch, tokenizer, config)
        with self.assertRaisesRegex(ValueError, "未截断"):
            _check_length({"input_ids": np.empty((1, 49))}, tokenizer, config)
        with self.assertRaisesRegex(ValueError, "结束符"):
            _finish(tokenizer, [1, 3], [2, 4])

    @unittest.skipUnless(os.environ.get("OFFLINE_WEIGHTS") and os.environ.get("OFFLINE_SANITIZED_EXCERPT"),
                         "需要真实权重目录和短篇脱敏正文文件")
    def test_live_checkpoints(self):
        weights = Path(os.environ["OFFLINE_WEIGHTS"])
        text = Path(os.environ["OFFLINE_SANITIZED_EXCERPT"]).read_text(encoding="utf-8-sig")
        report = doctor(weights)
        self.assertTrue(report["ok"], report["errors"])
        models = OfflineModels(weights)
        result = models.smoke(text)
        self.assertTrue(result["ok"])
        self.assertEqual(result["embedding_shape"], [1, 1024])
        self.assertAlmostEqual(result["embedding_norm"], 1.0, places=5)
        self.assertTrue(np.isfinite(result["rerank_logit"]))


if __name__ == "__main__":
    unittest.main()
