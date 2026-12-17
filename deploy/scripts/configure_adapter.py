"""Create a reviewed-version inference config from the produced adapter manifest."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from effort_predictor.common import ROOT,read_json,write_json
from effort_predictor.local_llm import verify_adapter

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/autodl.local.json')
    parser.add_argument('--adapter',required=True)
    parser.add_argument('--output',default='configs/autodl_lora.local.json')
    args=parser.parse_args()
    def path(value):
        p=Path(value);return p if p.is_absolute() else ROOT/p
    config=read_json(path(args.config));target=path(args.adapter)
    manifest=read_json(target/'adapter_manifest.json')
    resolved=target.resolve()
    portable=str(resolved.relative_to(ROOT)).replace('\\','/') if resolved.is_relative_to(ROOT) else str(resolved)
    config['llm'].update(adapter_path=portable,adapter_revision=manifest['adapter_revision'])
    source=read_json(path(config['llm']['local_model_path'])/'model_source.json')
    verify_adapter(target,config['llm'],source)
    write_json(path(args.output),config)
    print('固定适配器推断配置：',path(args.output))
