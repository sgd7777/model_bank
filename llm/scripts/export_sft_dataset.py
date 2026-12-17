"""Export manually reviewed document-to-business-JSON pairs, not effort targets."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from effort_predictor.common import load_config
from effort_predictor.llm_training import export_annotations,project_path


def main(argv=None):
    p=argparse.ArgumentParser(description='导出经人工核验的需求抽取SFT数据')
    p.add_argument('--annotations',required=True,help='人工审核索引JSONL')
    p.add_argument('--output',required=True)
    p.add_argument('--config',help='与推理相同的提取配置；默认configs/default.json')
    args=p.parse_args(argv)
    try:
        result=export_annotations(project_path(args.annotations),project_path(args.output),load_config(project_path(args.config) if args.config else None))
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except (ValueError,OSError,KeyError,TypeError) as error:
        print('导出失败：'+str(error),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
