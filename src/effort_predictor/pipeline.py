from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
import re

from .common import ROOT, FEATURE_VERSION, digest, pipeline_fingerprint, write_json
from .extraction import RuleExtractor, LocalQwenExtractor
from .features import aggregate, schema_dict, validate_features
from .grading import demo_grade
from .parsing import parse_document
from .sanitization import sanitize_document
from .validation import validate_ir


def analyze_document(path: Path, requirement_id: str, system_id: str, config: dict, extractor: str = "rules", as_of: str | None = None) -> dict:
    parsed = parse_document(path)
    clean, audit = sanitize_document(parsed)
    if extractor == "rules":
        impl = RuleExtractor()
    elif extractor == "qwen-local":
        impl = LocalQwenExtractor()
    elif extractor == "openai-local":
        from .local_llm import OpenAICompatibleExtractor
        impl = OpenAICompatibleExtractor()
    else:
        raise ValueError("未知提取器：" + extractor)
    ir = impl.extract(clean, requirement_id, system_id, config)
    validate_ir(ir, clean)
    from .system_profiles import resolve_system_context
    system_context = resolve_system_context(ir["primary_system_id"],config,as_of)
    features = aggregate(ir,system_context)
    validate_features(features)
    # Compare target-independent normalized document content, not source hash (which contains answers).
    content = re.sub(r"\s+", "", "\n".join(b["text"] for b in clean["blocks"]))
    return {"document": clean, "redaction_audit": audit, "requirement": ir, "features": features,
            "content_fingerprint": digest(content), "system_context":system_context,
            "pipeline_fingerprint": pipeline_fingerprint(ir["provenance"],system_context["catalog_sha256"])}


def predict_document(path: Path, requirement_id: str, system_id: str, config: dict, output: Path,
                     extractor: str = "rules", model=None, as_of: str | None = None) -> dict:
    analysis = analyze_document(path, requirement_id, system_id, config, extractor, as_of)
    ir, features = analysis["requirement"], analysis["features"]
    if model is None:
        formal = {"status": "not_trained", "development_prediction": None, "testing_prediction": None,
                  "class_probabilities": None, "message": "尚未用历史样本训练开发/测试分类器。"}
    else:
        prediction = model.predict(features, analysis["pipeline_fingerprint"])
        formal = {k:v for k,v in prediction.items() if k not in ("development", "testing")}
        for role in ("development", "testing"):
            formal[role + "_prediction"] = {k:v for k,v in prediction[role].items() if k != "probabilities"}
        formal["class_probabilities"] = {role:prediction[role]["probabilities"] for role in ("development", "testing")}
    result = {"requirement_id": requirement_id, "source_sha256": ir["metadata"]["source_sha256"],
              "mode": "offline_demo" if model is None else "trained_classifier",
              "extraction_backend": ir["provenance"]["extractor"], "extraction_model_revision": ir["provenance"]["model_revision"],
              "learned_model": formal, "heuristic_demo": demo_grade(features,config) if model is None else None,
              "feature_version": FEATURE_VERSION, "pipeline_fingerprint": analysis["pipeline_fingerprint"],
              "system_context": analysis["system_context"], "review_status": "needs_human_review", "review_flags": ir["review_flags"],
              "unknowns": ir["unknowns"], "conflicts": ir["conflicts"],
              "explanation_kind": "document_evidence_not_model_attribution",
              "hours_per_person_day": config["hours_per_person_day"]}
    output.mkdir(parents=True,exist_ok=True)
    write_json(output / "parsed_document.json",analysis["document"])
    write_json(output / "redaction_audit.json",analysis["redaction_audit"])
    write_json(output / "requirement.json",ir)
    write_json(output / "system_context.json",analysis["system_context"])
    write_json(output / "features.json",{"feature_version":FEATURE_VERSION,"values":features})
    write_json(output / "feature_schema.json",schema_dict())
    by_id = {b["block_id"]:b for b in analysis["document"]["blocks"]}
    write_json(output / "evidence.json",[{**e,"locator":by_id[e["block_id"]]["locator"]} for e in ir["evidence"]])
    write_json(output / "prediction.json",result)
    write_json(output / "run_manifest.json",{
        "created_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),"source_path":str(path.resolve()),
        "source_sha256":ir["metadata"]["source_sha256"], "content_fingerprint":analysis["content_fingerprint"],
        "pipeline_fingerprint":analysis["pipeline_fingerprint"], "config":config,
        "config_sha256":digest(config), "provenance":ir["provenance"], "system_context":analysis["system_context"], "read_historical_label_file":False})
    (output / "report.md").write_text(render_report(result,ir,features),encoding="utf-8")
    return result


def render_report(result, ir, features) -> str:
    def safe(text):
        return str(text).replace("|","\\|").replace("\n"," ")
    lines = ["# 需求工作量分级运行报告", "",f"需求 ID：{safe(result['requirement_id'])}", "",
             "本次读取来源文档可解析的正文；已识别的历史派工记录与人员栏目在提取前隔离。图片和扫描件未自动识别，文档中的命令仅作为数据处理。", ""]
    backend = ir["provenance"]["extractor"]
    llm_ran = "是" if backend != "rules" else "否，当前为规则提取"
    lines += [f"提取后端：{backend}。LLM是否实际运行：{llm_ran}。", ""]
    if result["learned_model"]["status"] == "not_trained":
        lines += ["**分类器尚未训练，开发和测试的正式模型预测均为 null。** 下表是人工参数驱动的流程演示，需要人工复核。", "",
                  "| 角色 | 规则演示档位 | 预设人天范围 |", "| --- | --- | --- |"]
        demo = result["heuristic_demo"]
        for role, label in (("development","开发"),("testing","测试")):
            value = demo.get(role)
            lines.append(f"| {label} | {value['band'] if value else '无法演示'} | {value['range']['display'] if value else '提取信息不足'} |")
        lines += ["", "演示档位由 configs/default.json 中可查看、可修改的人工系数计算；没有拟合历史标签，没有统计置信度。档位范围不是置信区间，代理分数不是精确人天预测。", ""]
    else:
        lines += ["**模型输出需人工复核，概率尚未校准。**", "", "| 角色 | 档位 | 人天范围 |", "| --- | --- | --- |"]
        for role, label in (("development","开发"),("testing","测试")):
            value = result["learned_model"][role + "_prediction"]
            lines.append(f"| {label} | {value['band']} | {value['range']['display']} |")
        lines += [""]
    context=result.get("system_context",{})
    lines += ["## 系统差异依据", "", "档案状态：{}；版本：{}。只使用估算时点已核验的系统驱动，未知不自动判为低复杂度；本报告没有按系统名称套用工时倍数。".format(context.get("state","unknown"),context.get("profile_version") or "未提供"), ""]
    lines += ["## 需求结构", "",ir["summary"] or "规则提取器未覆盖该业务，需要人工或本地LLM提取。", "",
              f"程序汇总得到 {len(ir['changes'])} 项业务变更、{len(ir['business_rules'])} 条规则、{features['products_count']} 个产品、{len(ir['data_paths'])} 条业务路径。它们是需求级特征，没有逐任务工时标签。", "",
              "| 业务变更 | 类型 | 原文证据 ID |", "| --- | --- | --- |"]
    for c in ir["changes"]:
        lines.append(f"| {safe(c['description'])} | {c['type']} | {', '.join(c['evidence_ids'])} |")
    lines += ["", "## 未知和复核事项", ""]
    lines += ["- " + safe(s) for s in ir["unknowns"]]
    lines += ["- 原文矛盾：" + safe(c["description"]) for c in ir["conflicts"]]
    lines += ["", "## 测试建议", "", "以下由业务规则推导，未冒充文档明确测试要求；建议数量不进入分类器。", ""]
    lines += ["- " + safe(s["description"]) for s in ir["tests_proposed"]]
    lines += ["", "## 原文证据", "", "位置使用来源块编号；DOCX为正文/表格位置，PDF为实际页码与抽取行，文本/XML使用行或节点编号。", "",
              "| 证据 ID | 原文逐字片段 |", "| --- | --- |"]
    lines += [f"| {e['id']} | {safe(e['text'])} |" for e in ir["evidence"]]
    lines += ["", "完整来源位置见 evidence.json；冻结特征见 features.json；隔离审计仅记录移除位置，不记录工时答案。", ""]
    return "\n".join(lines)
