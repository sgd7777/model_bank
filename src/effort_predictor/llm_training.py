"""Reviewed requirement-to-JSON SFT and LoRA/QLoRA training.

Data validation and dry-run use no torch/transformers imports. Total effort labels
are deliberately not part of this task. All model loading is local-file-only.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
from typing import Any

from .common import ROOT, digest, load_config, read_json, read_jsonl, write_json, write_jsonl
from .local_llm import OWNED, assemble_ir, extraction_messages
from . import parsing
from .sanitization import has_label_text, sanitize_document
from .validation import validate_ir

SFT_VERSION = "requirement-business-sft-v1"
PARTITIONS = ("train", "validation", "test")
TARGET_FIELDS = {"development_hours", "testing_hours", "actual_hours", "estimated_hours", "development_person_days", "testing_person_days"}


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def contract_hashes() -> dict:
    return {"prompt_sha256": hashlib.sha256((ROOT / "prompts/extract_v2.txt").read_bytes()).hexdigest(),
            "schema_sha256": hashlib.sha256((ROOT / "schemas/requirement_v1.schema.json").read_bytes()).hexdigest()}


def human_provenance(config: dict) -> dict:
    hashes = contract_hashes()
    return {"extractor": "human-reviewed", "extractor_version": SFT_VERSION,
            "model_revision": "human_annotation", **hashes, "systems_sha256": digest(config["systems"]),
            "knowledge_snapshot": "none"}


def document_fingerprint(doc: dict) -> str:
    return digest(re.sub(r"\s+", "", "\n".join(b["text"] for b in doc["blocks"])))


def input_content_fingerprint(doc: dict, config: dict, system_id: str) -> str:
    payload = json.loads(extraction_messages(doc, config, system_id)[1]["content"])
    return digest(re.sub(r"\s+", "", "\n".join(block["text"] for block in payload["blocks"])))


def check_source(row: dict) -> None:
    if row.get("review_status") != "verified":
        raise ValueError("LLM答案必须由人工审核，review_status需为verified。")
    if row.get("source_verified") is not True:
        raise ValueError("样本来源须核验，source_verified需为true。")
    source = row.get("source")
    if not isinstance(source, dict) or source.get("kind") not in ("public", "internal_authorized") or not source.get("reference"):
        raise ValueError("source必须记录kind=public/internal_authorized及真实reference。")
    if source["kind"] == "public" and (not source.get("license") or source.get("license_review_status") != "verified"):
        raise ValueError("公开样本须有已核验的训练使用许可，不把可浏览视为可训练。")


def ensure_no_effort_fields(value: Any) -> None:
    if isinstance(value, str) and re.search(r"\d+(?:\.\d+)?\s*(?:人\s*[天日时]|工时|person.?days?|man.?hours?)", value, re.I):
        raise ValueError("LLM抽取答案不得夹带数值工时标签，即使放在unknowns中。")
    if isinstance(value, dict):
        if TARGET_FIELDS & set(value):
            raise ValueError("LLM抽取样本不得包含开发/测试总工时目标字段。")
        for item in value.values():
            ensure_no_effort_fields(item)
    elif isinstance(value, list):
        for item in value:
            ensure_no_effort_fields(item)


def prepare_annotation(row: dict, extraction_config: dict) -> dict:
    """Create one supervised record from a reviewed requirement document and IR."""
    check_source(row)
    for key in ("requirement_id", "family_id", "document_path", "target_path"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError("抽取标注缺少字段：" + key)
    if row.get("split") not in PARTITIONS:
        raise ValueError("标注split必须为train/validation/test。")
    parser = getattr(parsing, "parse_document", parsing.parse_docx)
    clean, _ = sanitize_document(parser(project_path(row["document_path"])))
    full_fingerprint = document_fingerprint(clean)
    scope = row.get("annotation_scope", "full_document")
    if scope not in ("full_document", "selected_blocks"):
        raise ValueError("annotation_scope只能为full_document或selected_blocks。")
    if scope == "selected_blocks":
        selected = row.get("block_ids")
        if not isinstance(selected, list) or not selected or len(selected) != len(set(selected)):
            raise ValueError("分块标注必须显式列出唯一block_ids，不能静默截断文档。")
        available = {b["block_id"] for b in clean["blocks"]}
        if not set(selected) <= available:
            raise ValueError("标注分块包含不存在的原文块。")
        clean["blocks"] = [b for b in clean["blocks"] if b["block_id"] in set(selected)]
        clean["issues"] = sorted(set(clean["issues"] + ["reviewed_partial_document_scope"]))
    target = read_json(project_path(row["target_path"]))
    if target.get("metadata", {}).get("requirement_id") != row["requirement_id"]:
        raise ValueError("人工答案requirement_id与标注索引不一致。")
    validate_ir(target, clean)
    business = {key: value for key, value in target.items() if key not in OWNED}
    ensure_no_effort_fields(business)
    for block in clean["blocks"]:
        if has_label_text(block["text"]):
            raise ValueError("训练输入仍包含目标工时/派工信息。")
    system_id = target["primary_system_id"]
    # App-owned fields are regenerated, rather than taught to the model.
    assemble_ir(business, clean, row["requirement_id"], system_id, human_provenance(extraction_config))
    return {"contract_version": SFT_VERSION, "requirement_id": row["requirement_id"], "family_id": row["family_id"],
            "split": row["split"], "review_status": "verified", "source_verified": True, "source": row["source"],
            "annotation_scope": scope, "primary_system_id": system_id, "document": clean,
            "document_content_fingerprint": full_fingerprint, "content_fingerprint": input_content_fingerprint(clean, extraction_config, system_id),
            "prompt_messages": extraction_messages(clean, extraction_config, system_id),
            "completion": json.dumps(business, ensure_ascii=False, separators=(",", ":")),
            "target_sha256": digest(business), **contract_hashes()}


def validate_record(row: dict, expected_split: str, extraction_config: dict) -> None:
    check_source(row)
    if row.get("contract_version") != SFT_VERSION or row.get("split") != expected_split:
        raise ValueError("SFT版本或分区标记与数据文件不符。")
    if not row.get("requirement_id") or not row.get("family_id"):
        raise ValueError("SFT记录缺少需求/家族ID。")
    if any(row.get(key) != value for key, value in contract_hashes().items()):
        raise ValueError("SFT提示词/Schema已变化，须重新导出审核数据。")
    document = row.get("document")
    if not isinstance(document, dict) or not document.get("blocks"):
        raise ValueError("SFT记录没有已隔离的文档块。")
    if input_content_fingerprint(document, extraction_config, row["primary_system_id"]) != row.get("content_fingerprint"):
        raise ValueError("SFT文档内容指纹不匹配。")
    if not row.get("document_content_fingerprint"):
        raise ValueError("缺少完整文档指纹，无法防止同一Word的不同片段跨分区。")
    if any(has_label_text(block["text"]) for block in document["blocks"]):
        raise ValueError("SFT文档存在目标标签文本。")
    if row.get("prompt_messages") != extraction_messages(document, extraction_config, row["primary_system_id"]):
        raise ValueError("SFT输入与当前固定提取流程不一致。")
    target = json.loads(row["completion"])
    ensure_no_effort_fields(target)
    if digest(target) != row.get("target_sha256"):
        raise ValueError("SFT答案已改变，须重新人工审核并导出。")
    assemble_ir(target, document, row["requirement_id"], row["primary_system_id"], human_provenance(extraction_config))


def audit_partitions(partitions: dict[str, list[dict]], extraction_config: dict, minimums: dict | None = None) -> dict:
    """Validate without importing a model library. Returns reviewable errors/counts."""
    errors = []
    for name in PARTITIONS:
        for index, row in enumerate(partitions.get(name, [])):
            try:
                validate_record(row, name, extraction_config)
            except (ValueError, KeyError, TypeError) as error:
                errors.append(f"{name}[{index}]: {error}")
    for key in ("requirement_id", "family_id", "document_content_fingerprint", "content_fingerprint"):
        seen = set()
        for name in PARTITIONS:
            rows = partitions.get(name, [])
            values = {r.get(key) for r in rows if r.get(key)}
            if seen & values:
                errors.append(f"数据泄漏：{key}跨train/validation/test重复。")
            seen |= values
            if key == "requirement_id" and len(values) != len(rows):
                errors.append(f"{name}需求ID缺失或重复。")
            if key == "content_fingerprint" and len(values) != len(rows):
                errors.append(f"{name}含相同输入的重复样本，不可复制扩充数据。")
    counts = {name: {"records": len(partitions.get(name, [])),
                     "independent_families": len({r.get("family_id") for r in partitions.get(name, [])})}
              for name in PARTITIONS}
    if minimums:
        for name in ("train", "validation"):
            minimum = int(minimums.get(name, 1))
            if minimum < 1:
                errors.append("训练/验证保护阈值不能小于1。")
            elif counts[name]["independent_families"] < minimum:
                errors.append(f"{name}独立需求家族不足：{counts[name]['independent_families']} < {minimum}。不生成假样本。")
    return {"status": "passed" if not errors else "blocked", "counts": counts, "errors": errors,
            "contract_version": SFT_VERSION, **contract_hashes(),
            "notice": "样本下限仅为工程保护，不能保证抽取质量；测试目标不用于训练或模型选择。"}


def export_annotations(index_path: Path, output_dir: Path, extraction_config: dict) -> dict:
    rows = read_jsonl(index_path)
    if not rows:
        raise ValueError("人工审核索引为空，不能生成假的训练样本。")
    partitions = {name: [] for name in PARTITIONS}
    for row in rows:
        record = prepare_annotation(row, extraction_config)
        partitions[record["split"]].append(record)
    report = audit_partitions(partitions, extraction_config)
    if report["errors"]:
        raise ValueError("；".join(report["errors"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("SFT输出目录非空，请指定新版本目录避免覆盖。")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in partitions.items():
        write_jsonl(output_dir / (name + ".jsonl"), values)
    write_json(output_dir / "export_manifest.json", report)
    return report


def load_sft_partitions(directory: Path) -> dict[str, list[dict]]:
    return {name: read_jsonl(directory / (name + ".jsonl")) if (directory / (name + ".jsonl")).is_file() else []
            for name in PARTITIONS}


def encode_completion(tokenizer, row: dict, max_length: int) -> dict:
    """Mask the entire inference prefix, supervise continuation+EOS, never truncate."""
    prefix = tokenizer.apply_chat_template(row["prompt_messages"], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("分词器缺少eos_token_id，无法建立明确目标边界。")
    if not completion_ids:
        raise ValueError("训练completion为空。")
    target_ids = completion_ids + [eos]
    input_ids = prefix_ids + target_ids
    if len(input_ids) > max_length:
        raise ValueError(f"{row['requirement_id']}共{len(input_ids)} token超过{max_length}，拒绝截断；需人工审定分块或提高上下文预算。")
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prefix_ids) + target_ids}


def pad_completion_batch(items: list[dict], pad_token_id: int) -> dict:
    length = max(len(item["input_ids"]) for item in items)
    return {"input_ids": [item["input_ids"] + [pad_token_id] * (length - len(item["input_ids"])) for item in items],
            "attention_mask": [item["attention_mask"] + [0] * (length - len(item["input_ids"])) for item in items],
            "labels": [item["labels"] + [-100] * (length - len(item["input_ids"])) for item in items]}


def tokenization_audit(tokenizer, partitions: dict, max_length: int) -> dict:
    records, too_long = [], []
    for split in ("train", "validation"):
        for row in partitions.get(split, []):
            prefix = tokenizer.apply_chat_template(row["prompt_messages"], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            inputs = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
            targets = len(tokenizer(row["completion"], add_special_tokens=False)["input_ids"]) + 1
            item = {"requirement_id": row["requirement_id"], "split": split,
                    "input_tokens": inputs, "target_tokens_with_eos": targets, "total_tokens": inputs + targets}
            records.append(item)
            if inputs + targets > max_length: too_long.append(row["requirement_id"])
    return {"status": "blocked" if too_long else "passed", "max_seq_length": max_length,
            "max_observed_tokens": max((r["total_tokens"] for r in records), default=0),
            "overflow_ids": too_long, "records": records, "targets_truncated": False, "test_read_for_selection": False}


def training_audit(config: dict, extraction_config: dict) -> tuple[dict, dict]:
    partitions = load_sft_partitions(project_path(config["dataset_dir"]))
    minimums = {"train": config.get("min_train_families", 20), "validation": config.get("min_validation_families", 5)}
    return audit_partitions(partitions, extraction_config, minimums), partitions


def run_lora_training(config: dict, extraction_config: dict, dry_run: bool = False) -> dict:
    audit, partitions = training_audit(config, extraction_config)
    audit_path = project_path(config.get("audit_output", "llm/outputs/lora/data_audit.json"))
    write_json(audit_path, audit)
    if dry_run:
        result = {**audit, "mode": "dry_run", "model_loaded": False, "training_started": False}
        if not audit["errors"] and config.get("check_tokenizer_in_dry_run"):
            from transformers import AutoTokenizer
            local = project_path(config["base_model_path"])
            tokenizer = AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)
            token_report = tokenization_audit(tokenizer, partitions, int(config.get("max_seq_length", 4096)))
            result["tokenization"] = token_report
            result["status"] = token_report["status"]
            write_json(audit_path, result)
        return result
    if audit["errors"]:
        raise ValueError("训练数据未通过审核：" + "；".join(audit["errors"]))
    revision = config.get("base_revision", "UNSET")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("正式LoRA训练必须固定base_revision为40位HF提交哈希。")
    for key in ("max_seq_length", "lora_r", "lora_alpha", "batch_size", "gradient_accumulation_steps", "epochs", "learning_rate", "min_gpu_memory_gib"):
        if float(config.get(key, 1)) <= 0:
            raise ValueError("训练参数必须大于0：" + key)
    if any(key in config for key in ("hf_token", "access_token", "api_key", "password")):
        raise ValueError("不要把密钥放进训练配置；公共模型下载通常不需要Token。")
    local = project_path(config["base_model_path"])
    source_manifest = local / "model_source.json"
    if source_manifest.is_file():
        source = read_json(source_manifest)
        if source.get("repo_id") != config["base_model_repo_id"] or source.get("revision") != revision:
            raise ValueError("基座目录的model_source.json与训练指定repo/commit不符。")
    if not (local / "config.json").is_file() or not list(local.glob("*.safetensors")):
        raise ValueError("本地原始HF基座权重不完整；GGUF不能直接用于本PEFT训练入口。")
    for index in local.glob("*.safetensors.index.json"):
        for filename in set(read_json(index).get("weight_map", {}).values()):
            target = (local / filename).resolve()
            if not target.is_relative_to(local.resolve()) or not target.is_file():
                raise ValueError("基座权重分片缺失：" + filename)
    out = project_path(config["output_dir"])
    if out.exists() and any(out.iterdir()):
        raise ValueError("LoRA输出目录非空；请使用新版本目录，不覆盖已有权重。")
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    except ImportError as error:
        raise ValueError("请在CUDA PyTorch镜像安装requirements-lora.txt；dry-run不需要GPU依赖。") from error
    if not torch.cuda.is_available():
        raise ValueError("LoRA/QLoRA正式训练需要CUDA GPU；本机小显存仅用于开发，不训练8B。")
    minimum_memory = float(config.get("min_gpu_memory_gib", 20))
    memory_gib = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    if memory_gib < minimum_memory:
        raise ValueError(f"GPU显存{memory_gib:.1f}GiB低于配置保护下限{minimum_memory}GiB。")
    set_seed(int(config.get("seed", 42)))
    tokenizer = AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    encoded = {name: [encode_completion(tokenizer, row, int(config.get("max_seq_length", 4096)))
                      for row in partitions[name]] for name in ("train", "validation")}
    # test.jsonl is audited for isolation but never tokenized, evaluated for selection, or optimized here.
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantized = config.get("quantization", "nf4") == "nf4"
    if config.get("quantization", "nf4") not in ("nf4", "none"):
        raise ValueError("quantization只支持nf4或none。")
    kwargs = {"local_files_only": True, "trust_remote_code": False, "torch_dtype": compute_dtype,
              "attn_implementation": config.get("attn_implementation", "sdpa")}
    if quantized:
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                      bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True), device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(str(local), **kwargs)
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.to("cuda:0")
        model.requires_grad_(False)
    model.config.use_cache = False
    adapter = LoraConfig(task_type=TaskType.CAUSAL_LM, r=int(config.get("lora_r", 8)),
                         lora_alpha=int(config.get("lora_alpha", 16)), lora_dropout=float(config.get("lora_dropout", 0.05)),
                         bias="none", target_modules=config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model = get_peft_model(model, adapter)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not trainable or any(p.requires_grad for name, p in model.named_parameters() if "lora_" not in name):
        raise ValueError("LoRA冻结检查失败：只能更新适配器参数。")
    class EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, index): return self.rows[index]
    def collator(items):
        batch = pad_completion_batch(items, tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "training", "task": "requirement_to_business_json", "created_at": datetime.now(timezone.utc).isoformat(),
                "base_model_repo_id": config["base_model_repo_id"], "base_revision": revision,
                "base_model_path": str(local), "training_config": config, "data_audit": audit,
                "trainable_parameters": trainable, "completion_only_loss": True, "target_truncated": False,
                "test_used_for_selection": False, "training_ids": [r["requirement_id"] for r in partitions["train"]],
                "validation_ids": [r["requirement_id"] for r in partitions["validation"]],
                "training_families": sorted({r["family_id"] for r in partitions["train"]}),
                "validation_families": sorted({r["family_id"] for r in partitions["validation"]}), **contract_hashes()}
    write_json(out / "training_manifest.json", manifest)
    args = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=float(config.get("epochs", 3)),
             per_device_train_batch_size=int(config.get("batch_size", 1)), per_device_eval_batch_size=1,
             gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 8)),
             learning_rate=float(config.get("learning_rate", 0.0002)), warmup_ratio=float(config.get("warmup_ratio", 0.05)),
             weight_decay=float(config.get("weight_decay", 0.01)), logging_steps=int(config.get("logging_steps", 1)),
             eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
             metric_for_best_model="eval_loss", greater_is_better=False, bf16=use_bf16, fp16=not use_bf16,
             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
             optim="paged_adamw_8bit" if quantized else "adamw_torch", report_to=[], remove_unused_columns=False,
             seed=int(config.get("seed", 42)), dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=EncodedDataset(encoded["train"]),
                      eval_dataset=EncodedDataset(encoded["validation"]), data_collator=collator, processing_class=tokenizer)
    try:
        trained = trainer.train()
        model.save_pretrained(str(out / "adapter"), safe_serialization=True)
        tokenizer.save_pretrained(str(out / "adapter"))
        adapter_files = {}
        for file in sorted((out / "adapter").glob("*")):
            if file.is_file():
                checksum = hashlib.sha256()
                with file.open("rb") as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""): checksum.update(block)
                adapter_files[file.name] = checksum.hexdigest()
        adapter_revision = digest(adapter_files)
        write_json(out / "adapter/adapter_manifest.json", {"base_model_repo_id": config["base_model_repo_id"],
                   "base_revision": revision, "adapter_revision": adapter_revision, "files_sha256": adapter_files, **contract_hashes()})
        manifest.update(status="trained_requires_generation_evaluation", metrics=trained.metrics,
                        adapter_revision=adapter_revision,
                        max_cuda_allocated_gib=torch.cuda.max_memory_allocated(0) / 1024 ** 3)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        write_json(out / "training_manifest.json", manifest)
        raise
    packages = {}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try: packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError: packages[package] = None
    manifest["package_versions"] = packages
    write_json(out / "training_manifest.json", manifest)
    return manifest
