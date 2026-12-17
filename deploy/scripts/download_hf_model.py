"""AutoDL-only explicit download; fixes the current upstream commit in a local config."""
from pathlib import Path
import argparse
import json
import os
import re
import sys

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',default='Qwen/Qwen3-8B')
    p.add_argument('--revision',help='Specific commit; omitted resolves once and records it')
    p.add_argument('--metadata-only',action='store_true',help='Check access and resolve commit; do not download weights')
    args=p.parse_args()
    from huggingface_hub import HfApi,snapshot_download
    token=os.environ.get('HF_TOKEN') or False
    commit=HfApi(token=token).model_info(args.repo,revision=args.revision).sha
    if not re.fullmatch(r'[0-9a-fA-F]{40}',commit):
        raise ValueError('Upstream did not return a fixed 40-character commit.')
    if args.metadata_only:
        print(json.dumps({'repo_id':args.repo,'revision':commit,'weights_downloaded':False}));return
    target=ROOT/'llm/models/pretrained'/args.repo.split('/')[-1]
    previous=target/'model_source.json'
    if previous.is_file() and json.loads(previous.read_text(encoding='utf-8')).get('revision')!=commit:
        raise ValueError('Model directory already contains another revision. Use a new directory/version.')
    snapshot_download(args.repo,revision=commit,local_dir=target,token=token,
                      allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja','LICENSE','README.md'])
    if not (target/'config.json').is_file() or not list(target.glob('*.safetensors')):
        raise ValueError('Downloaded snapshot is missing model weights.')
    previous.write_text(json.dumps({'repo_id':args.repo,'revision':commit},indent=2)+'\n',encoding='utf-8')
    cfg=json.loads((ROOT/'configs/autodl.json').read_text(encoding='utf-8'))
    cfg['llm']['local_model_path']=str(target.relative_to(ROOT)).replace('\\','/')
    cfg['llm']['revision_note']=args.repo+'@'+commit
    out=ROOT/'configs/autodl.local.json'
    out.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    training=json.loads((ROOT/'configs/lora_qlora.json').read_text(encoding='utf-8'))
    training.update(base_model_repo_id=args.repo,base_model_path=cfg['llm']['local_model_path'],base_revision=commit)
    (ROOT/'configs/lora_qlora.local.json').write_text(json.dumps(training,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Fixed base commit:',commit)
    print('Config:',out)
    print('No project documents or labels were uploaded.')

if __name__=='__main__':
    try:main()
    except Exception as error:
        # Never print request headers, token values, or credential-bearing URLs.
        code=getattr(getattr(error,'response',None),'status_code',None)
        if code in (401,403):
            print('Model access denied. Public Qwen usually needs no token; if required, set read-only HF_TOKEN in the environment.',file=sys.stderr)
        else:
            print('Download failed: '+type(error).__name__+'. Check network, free disk space and the fixed repo/revision; partial Hub downloads can resume.',file=sys.stderr)
        raise SystemExit(2)
