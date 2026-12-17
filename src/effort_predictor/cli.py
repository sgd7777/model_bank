from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from .common import ROOT, load_config, read_jsonl, write_json, write_jsonl
from .parsing import SUPPORTED_DOCUMENT_SUFFIXES

WORKFLOW = "pipeline"
DEMO_DOCUMENT = f"{WORKFLOW}/data/reference/银行业务需求说明书_姓名脱敏版.docx"


def absolute(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def parser():
    p = argparse.ArgumentParser(description="需求文档开发/测试工作量分级：本地首版")
    sub = p.add_subparsers(dest="command",required=True)
    doctor = sub.add_parser("doctor",help="检查本地运行环境")
    doctor.add_argument("--output",default="deploy/outputs/environment.json")
    doctor.add_argument("--probe-cuda",action="store_true")
    doctor.add_argument("--check-imports",action="store_true")
    inspect = sub.add_parser("model-inspect",help="检查HF/GGUF模型文件，不加载权重")
    inspect.add_argument("--path",required=True)
    inspect.add_argument("--sha256",action="store_true")
    inspect.add_argument("--output",default="llm/outputs/model_inspection.json")
    status = sub.add_parser("deployment-status",help="查看8B下载与本地模型服务状态")
    status.add_argument("--config",default="configs/local_llm.json")
    smoke = sub.add_parser("llm-smoke",help="测试本地量化模型的最小JSON推理")
    smoke.add_argument("--config",default="configs/local_llm.json")
    smoke.add_argument("--output",default="llm/outputs/llm_smoke.json")
    for command in ("demo","predict"):
        cmd = sub.add_parser(command,help="运行已有样例" if command == "demo" else "处理一份需求文档")
        cmd.add_argument("--document",default=DEMO_DOCUMENT if command == "demo" else None,
                         required=command == "predict", help="支持 " + " / ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES)))
        cmd.add_argument("--requirement-id",default="REQ-DEMO-001" if command == "demo" else "REQ-NEW")
        cmd.add_argument("--system-id",default="unknown")
        cmd.add_argument("--extractor",choices=("rules","qwen-local","openai-local"),default="rules")
        cmd.add_argument("--config")
        cmd.add_argument("--as-of",help="估算时点，ISO8601含时区；不使用未来系统资料")
        cmd.add_argument("--model-dir")
        cmd.add_argument("--output",default=f"{WORKFLOW}/outputs/demo" if command == "demo" else None)
    prepare = sub.add_parser("prepare",help="按台账批量生成特征，不训练")
    prepare.add_argument("--manifest",required=True)
    prepare.add_argument("--labels",help="可选的独立标签CSV；仅在特征生成后关联，不传给提取器")
    prepare.add_argument("--output",default=f"{WORKFLOW}/data/processed/requirements.jsonl")
    prepare.add_argument("--artifact-dir",help="可选。按台账顺序保存每份审核管线的业务JSON、特征与证据位置")
    prepare.add_argument("--extractor",choices=("rules","qwen-local","openai-local"),default="rules")
    prepare.add_argument("--config")
    split = sub.add_parser("split",help="时间/家族/重复文档隔离划分")
    split.add_argument("--data",required=True)
    split.add_argument("--train-end",required=True)
    split.add_argument("--validation-end",required=True)
    split.add_argument("--output",default=f"{WORKFLOW}/data/splits")
    train = sub.add_parser("train",help="独立训练开发/测试分类器，只读取训练和验证集")
    train.add_argument("--split-dir",help="显式传入分区。省略时优先读取新区目录，再回退已有 data/splits")
    train.add_argument("--model-dir",required=True)
    train.add_argument("--backend",choices=("catboost","logistic"),default="catboost")
    train.add_argument("--config")
    evaluate = sub.add_parser("evaluate",help="显式评价最终测试集")
    evaluate.add_argument("--data",required=True)
    evaluate.add_argument("--model-dir",required=True)
    evaluate.add_argument("--output",required=True)
    evaluate.add_argument("--partition",choices=("validation","test"),default="test")
    api = sub.add_parser("serve",help="启动需求文档上传分析API")
    api.add_argument("--host",default="127.0.0.1")
    api.add_argument("--port",type=int,default=8000)
    api.add_argument("--config")
    api.add_argument("--extractor",choices=("rules","qwen-local","openai-local"),default="rules")
    api.add_argument("--model-dir")
    api.add_argument("--output",default=f"{WORKFLOW}/outputs/api")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            packages = {}
            for name in ("jsonschema","scikit-learn","numpy","torch","transformers","catboost","python-docx"):
                try:
                    packages[name] = metadata.version(name)
                except metadata.PackageNotFoundError:
                    packages[name] = None
            value = {"python":sys.version,"executable":sys.executable,"platform":platform.platform(),"packages":packages,
                     "default_demo_needs_download":False,"cuda_available":None}
            if args.check_imports:
                import importlib
                value["imports"] = {}
                for module in ("jsonschema","numpy","scipy","sklearn","catboost"):
                    try:
                        imported=importlib.import_module(module)
                        value["imports"][module]={"status":"ok","path":str(imported.__file__)}
                    except Exception as e:
                        value["imports"][module]={"status":"error","error":str(e)}
                value["classification_ready"]=all(v["status"]=="ok" for v in value["imports"].values())
            if args.probe_cuda:
                try:
                    import torch
                    value["cuda_available"] = torch.cuda.is_available()
                    value["cuda_device_count"] = torch.cuda.device_count()
                except ImportError:
                    value["cuda_available"] = False
            write_json(absolute(args.output),value)
            print(json.dumps(value,ensure_ascii=False,indent=2))
        elif args.command == "model-inspect":
            from .model_tools import inspect_model
            result=inspect_model(absolute(args.path),args.sha256)
            write_json(absolute(args.output),result)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        elif args.command == "deployment-status":
            from .model_tools import deployment_status
            print(json.dumps(deployment_status(load_config(absolute(args.config))),ensure_ascii=False,indent=2))
        elif args.command == "llm-smoke":
            from .model_tools import smoke_server
            result=smoke_server(load_config(absolute(args.config)))
            write_json(absolute(args.output),result)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        elif args.command in ("demo","predict"):
            from .models import DualEffortClassifier
            from .pipeline import predict_document
            cfg = load_config(absolute(args.config) if args.config else None)
            model = DualEffortClassifier.load(absolute(args.model_dir)) if args.model_dir else None
            if model is not None:
                if args.config and cfg != model.metadata["config"]:
                    raise ValueError("预测配置与模型包不同；请使用模型包内冻结配置。")
                cfg = model.inference_config()
            target = absolute(args.output) if args.output else ROOT / f"{WORKFLOW}/outputs/runs" / datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
            result = predict_document(absolute(args.document),args.requirement_id,args.system_id,cfg,target,args.extractor,model,args.as_of)
            print("输出目录：",target)
            print("工作量分类器状态：",result["learned_model"]["status"])
            if result["heuristic_demo"]:
                for role in ("development","testing"):
                    value = result["heuristic_demo"].get(role)
                    print(role,"规则演示：",value["band"] if value else "信息不足")
            print("报告：",target / "report.md")
        elif args.command == "serve":
            from .service import serve
            from .models import DualEffortClassifier
            cfg = load_config(absolute(args.config) if args.config else None)
            model = DualEffortClassifier.load(absolute(args.model_dir)) if args.model_dir else None
            if model is not None and args.config and cfg != model.metadata["config"]:
                raise ValueError("服务配置与模型冻结配置不同。")
            serve(args.host,args.port,cfg,absolute(args.output),args.extractor,model)
        elif args.command == "prepare":
            from .dataset import load_manifest
            from .pipeline import analyze_document
            from .grading import band_for_hours
            cfg = load_config(absolute(args.config) if args.config else None)
            result = []
            artifact_dir = absolute(args.artifact_dir) if args.artifact_dir else None
            artifacts = []
            for index, row in enumerate(load_manifest(absolute(args.manifest), absolute(args.labels) if args.labels else None), 1):
                for role in ("development","testing"):
                    band_for_hours(row[role + "_hours"],cfg)
                analysis = analyze_document(Path(row["document_path"]),row["requirement_id"],row["system_id"],cfg,args.extractor,row.get("estimation_as_of",""))
                result.append({**row,"features":analysis["features"],"summary":analysis["requirement"]["summary"],
                               "content_fingerprint":analysis["content_fingerprint"],"pipeline_fingerprint":analysis["pipeline_fingerprint"],
                               "review_flags":analysis["requirement"]["review_flags"],"system_context":analysis["system_context"]})
                if artifact_dir is not None:
                    folder = f"{index:05d}"
                    document_output = artifact_dir / folder
                    requirement = analysis["requirement"]
                    blocks = {block["block_id"]: block for block in analysis["document"]["blocks"]}
                    write_json(document_output / "requirement.json", requirement)
                    write_json(document_output / "features.json", analysis["features"])
                    write_json(document_output / "system_context.json", analysis["system_context"])
                    write_json(document_output / "evidence.json", [
                        {**item, "locator": blocks[item["block_id"]]["locator"]} for item in requirement["evidence"]
                    ])
                    artifacts.append({"requirement_id": row["requirement_id"], "directory": folder})
            write_jsonl(absolute(args.output),result)
            if artifact_dir is not None:
                write_json(artifact_dir / "index.json", artifacts)
            print(f"生成 {len(result)} 条需求级特征；未训练任何模型。")
        elif args.command == "split":
            from .dataset import split_temporal
            partitions = split_temporal(read_jsonl(absolute(args.data)),args.train_end,args.validation_end)
            for name,rows in partitions.items():
                write_jsonl(absolute(args.output) / name / "requirements.jsonl",rows)
            write_json(absolute(args.output) / "split_audit.json",{"train_end":args.train_end,"validation_end":args.validation_end,
                       "counts":{name:len(rows) for name,rows in partitions.items()},"near_semantic_duplicates":"requires_manual_family_assignment"})
            print(json.dumps({k:len(v) for k,v in partitions.items()},ensure_ascii=False))
        elif args.command == "train":
            from .models import DualEffortClassifier
            folder = absolute(args.split_dir) if args.split_dir else ROOT / f"{WORKFLOW}/data/splits"
            if not args.split_dir and not (folder / "train/requirements.jsonl").is_file():
                folder = ROOT / "data/splits"
            model = DualEffortClassifier(args.backend)
            cfg = load_config(absolute(args.config) if args.config else None)
            reports = model.fit(read_jsonl(folder / "train/requirements.jsonl"),read_jsonl(folder / "validation/requirements.jsonl"),cfg)
            model.save(absolute(args.model_dir),reports)
            print("模型包已保存：",absolute(args.model_dir))
        elif args.command == "evaluate":
            from .models import DualEffortClassifier
            model = DualEffortClassifier.load(absolute(args.model_dir))
            report = model.evaluate(read_jsonl(absolute(args.data)),args.partition)
            write_json(absolute(args.output),report)
            print("评价结果：",absolute(args.output))
        return 0
    except (ValueError,OSError,KeyError,ImportError,BadZipFile,ParseError) as error:
        print(f"处理失败：{error}",file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
