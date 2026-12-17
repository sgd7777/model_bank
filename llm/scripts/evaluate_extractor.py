"""Evaluate held-out requirement extraction separately from effort prediction."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from effort_predictor.common import load_config,read_jsonl,write_json,write_jsonl
from effort_predictor.llm_training import project_path
from effort_predictor.llm_evaluation import evaluate_saved_predictions,generate_predictions


def main(argv=None):
    p=argparse.ArgumentParser(description='抽取评测：格式、证据和规则代理指标，非工时准确率')
    p.add_argument('--dataset',required=True,help='导出的validation.jsonl或test.jsonl')
    p.add_argument('--partition',choices=('validation','test'),default='test')
    p.add_argument('--config')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predictions',help='保存的requirement_id/prediction JSONL')
    mode.add_argument('--extractor',choices=('rules','qwen-local','openai-local'))
    p.add_argument('--output',required=True)
    args=p.parse_args(argv)
    try:
        cfg=load_config(project_path(args.config) if args.config else None)
        rows=read_jsonl(project_path(args.dataset))
        predictions=read_jsonl(project_path(args.predictions)) if args.predictions else generate_predictions(rows,cfg,args.extractor)
        output=project_path(args.output)
        report=evaluate_saved_predictions(rows,predictions,cfg,args.partition)
        write_json(output,report)
        if not args.predictions:write_jsonl(output.with_suffix('.predictions.jsonl'),predictions)
        print(json.dumps({k:v for k,v in report.items() if k!='details'},ensure_ascii=False,indent=2));return 0
    except (ValueError,OSError,KeyError,TypeError) as error:
        print('评测未完成：'+str(error),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
