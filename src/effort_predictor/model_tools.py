"""Lightweight model artifact inspection; never loads model tensors."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request,ProxyHandler,build_opener

from .common import read_json
from .local_llm import local_base_url


def inspect_model(path: Path, verify_sha256=False):
    path=path.resolve()
    result={'path':str(path),'exists':path.exists(),'complete':False}
    if not path.exists():return {**result,'status':'missing'}
    if path.is_file():
        with path.open('rb') as handle:
            header=handle.read(24)
        if len(header)<24 or header[:4]!=b'GGUF':
            return {**result,'status':'unsupported_or_partial_file'}
        version,tensors,metadata=struct.unpack('<IQQ',header[4:24])
        result.update(format='gguf',version=version,tensor_count=tensors,metadata_count=metadata,
                      bytes=path.stat().st_size,status='gguf_header_readable',complete=None)
        # Header checks alone cannot prove tensor completeness; a successful runtime load does.
        result['completeness_note']='header_only_until_runtime_load_or_known_checksum'
        if verify_sha256:
            value=hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b''):value.update(block)
            result['sha256']=value.hexdigest()
        return result
    config_path=path/'config.json'
    if not config_path.exists():return {**result,'status':'missing_config'}
    config=read_json(config_path)
    weights=[w for w in list(path.glob('*.safetensors'))+list(path.glob('pytorch_model*.bin')) if w.stat().st_size>=16]
    missing=[]
    indexes=list(path.glob('*.index.json'))
    for index in indexes:
        value=read_json(index)
        for filename in set(value.get('weight_map',{}).values()):
            target=(path/filename).resolve()
            if not target.is_relative_to(path) or not target.is_file() or target.stat().st_size<16:missing.append(filename)
    tokenizer=any((path/name).exists() for name in ('tokenizer.json','tokenizer.model'))
    result.update(format='huggingface',model_type=config.get('model_type'),architectures=config.get('architectures'),
                  weight_files=[w.name for w in weights],weight_bytes=sum(w.stat().st_size for w in weights),
                  missing_shards=sorted(missing),tokenizer_present=tokenizer,
                  complete=bool(weights) and not missing and tokenizer)
    result['status']='files_present_requires_load_test' if result['complete'] else 'incomplete_model_directory'
    return result


def smoke_server(config):
    settings=config['llm']
    base=local_base_url(settings.get('base_url','http://127.0.0.1:8080/v1'))
    body={'model':settings.get('model_id','qwen3-8b-local'),
          'messages':[{'role':'user','content':'/no_think Return exactly the JSON object {"ready":true}.'}],
          'max_tokens':64,'temperature':0,'chat_template_kwargs':{'enable_thinking':False},
          'response_format':{'type':'json_schema','json_schema':{'name':'ready','strict':True,
                              'schema':{'type':'object','properties':{'ready':{'type':'boolean'}},'required':['ready'],'additionalProperties':False}}}}
    req=Request(base+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'},method='POST')
    try:
        with build_opener(ProxyHandler({})).open(req,timeout=settings.get('timeout_seconds',120)) as response:value=json.load(response)
    except OSError as e:
        raise ValueError('本地模型服务不可用，请先启动 llm/scripts/start_local_llm.ps1：'+str(e)) from e
    content=value['choices'][0]['message']['content']
    ready=json.loads(content)
    if ready!={'ready':True}:raise ValueError('模型连通，但未通过最小JSON检查：'+content)
    return {'status':'passed','backend':'openai-local','base_url':base,'model':value.get('model'),
            'response':ready,'usage':value.get('usage'),'model_revision':settings.get('revision_note')}


def deployment_status(config):
    from .common import ROOT
    settings=config['llm']
    path=Path(settings['local_model_path'])
    if not path.is_absolute():path=ROOT/path
    expected=5027783488
    chunks=path.parent/(path.name+'.chunks')
    cached=sum(p.stat().st_size for p in chunks.iterdir() if p.is_file()) if chunks.exists() else 0
    receipt_path=ROOT/'llm/outputs/deployment/model_asset.json'
    receipt=read_json(receipt_path) if receipt_path.exists() else None
    verified=bool(path.is_file() and path.stat().st_size==expected and receipt and receipt.get('sha256')=='d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785')
    result={'model_file':str(path),'expected_bytes':expected,'downloaded_range_bytes':min(cached,expected),
            'download_progress':round(min(cached,expected)/expected,4),'weights_verified':verified,
            'status':'weights_ready' if verified else 'downloading_or_not_started','server_ready':False}
    status_path=ROOT/'llm/outputs/deployment/download_status.json'
    if status_path.is_file() and not verified:
        saved=read_json(status_path)
        result['last_download_state']=saved.get('state')
        result['last_download_update']=saved.get('updated_at')
        if saved.get('state')=='failed':
            result['status']='download_failed_partial_retained'
            result['last_download_error']=saved.get('error')
        elif saved.get('state') not in ('complete','completed'):
            result['status']='weights_incomplete_check_download_process'
    base=local_base_url(settings.get('base_url','http://127.0.0.1:8080/v1'))
    try:
        with build_opener(ProxyHandler({})).open(base+'/models',timeout=2) as r:models=json.load(r)
        result['server_ready']=any(m.get('id')==settings.get('model_id','qwen3-8b-local') for m in models.get('data',[]))
    except (OSError,ValueError):pass
    if result['server_ready']:
        result['status']='server_ready_requires_smoke_and_extraction_test'
    return result
