"""LoRA/QLoRA training for requirement analysis, with model-free data dry-run."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from effort_predictor.common import read_json,load_config
from effort_predictor.llm_training import project_path,run_lora_training


def main(argv=None):
    p=argparse.ArgumentParser(description='训练需求结构化提取LoRA，不训练聊天助手或工时答案生成器')
    p.add_argument('--config',default='configs/lora_qlora.json')
    p.add_argument('--extraction-config',help='生成数据时使用的提取配置')
    p.add_argument('--dry-run',action='store_true',help='只校验数据，不加载torch或模型，不创建训练权重')
    p.add_argument('--check-tokenizer',action='store_true',help='dry-run额外用本地分词器测长度，不加载模型权重')
    args=p.parse_args(argv)
    try:
        config=read_json(project_path(args.config))
        if args.check_tokenizer and not args.dry_run:raise ValueError('--check-tokenizer只用于--dry-run')
        config['check_tokenizer_in_dry_run']=args.check_tokenizer
        result=run_lora_training(config,load_config(project_path(args.extraction_config) if args.extraction_config else None),args.dry_run)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0 if result['status']!='blocked' else 2
    except (ValueError,OSError,KeyError,ImportError,RuntimeError) as error:
        print('训练未完成：'+str(error),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
