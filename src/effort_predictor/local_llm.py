"""Local inference backends with application-owned metadata and evidence.

The HTTP backend talks only to a loopback OpenAI-compatible server. On AutoDL,
run both processes on the rented machine; no bank document needs a hosted API.
"""
from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener

from .common import ROOT, SCHEMA_VERSION, read_json, write_json, digest
from .validation import validate_ir

OWNED = ('schema_version','metadata','primary_system_id','evidence','provenance')


def resolve_system(doc, config, selected):
    if selected != 'unknown':
        return selected
    text='\n'.join(b['text'] for b in doc['blocks'])
    return next((key for key,aliases in config['systems'].items() if any(a in text for a in aliases)),'unknown')


def business_schema():
    schema=copy.deepcopy(read_json(ROOT/'schemas/requirement_v1.schema.json'))
    for key in OWNED:
        schema['properties'].pop(key,None)
    schema['required']=[k for k in schema['required'] if k not in OWNED]
    schema.pop('$schema',None)
    return schema


def extraction_messages(doc,config,system_id):
    blocks=doc['blocks']
    # Cover metadata and the duplicated table of contents are not business input.
    start=next((i for i,b in enumerate(blocks) if re.match(r'^第\s*1\s*章',b['text'])),0)
    selected=[{'id':b['block_id'],'text':b['text']} for b in blocks[start:]]
    prompt=(ROOT/'prompts/extract_v2.txt').read_text(encoding='utf-8')
    payload={'system_id':system_id,'blocks':selected,'source_issues':doc['issues'],'schema':business_schema()}
    return [{'role':'system','content':prompt},{'role':'user','content':json.dumps(payload,ensure_ascii=False,separators=(',',':'))}]


def parse_json_object(text):
    if not isinstance(text,str):
        raise ValueError('模型响应缺少文本内容。')
    # Some instruction checkpoints wrap otherwise valid JSON; remove only a full fence.
    clean=re.sub(r'^\s*```(?:json)?\s*\n?([\s\S]*?)\n?```\s*$',r'\1',text.strip(),flags=re.I)
    try:
        value=json.loads(clean)
    except json.JSONDecodeError as e:
        raise ValueError(f'模型未返回完整JSON：{e.msg}，位置{e.pos}。') from e
    if not isinstance(value,dict):
        raise ValueError('模型响应必须是JSON对象。')
    return value


def assemble_ir(business,doc,requirement_id,system_id,prov):
    if any(key in business for key in OWNED):
        raise ValueError('模型返回了应用管理的metadata/evidence等字段；请只输出业务字段。')
    used=set()
    def visit(value):
        if isinstance(value,dict):
            used.update(value.get('evidence_ids',[]))
            for child in value.values():visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    visit(business)
    blocks={b['block_id']:b for b in doc['blocks']}
    invalid=used-set(blocks)
    if invalid:
        raise ValueError('模型引用了不存在的文档块：'+', '.join(sorted(invalid)))
    result={**business,'schema_version':SCHEMA_VERSION,
            'metadata':{'requirement_id':requirement_id,'source_sha256':doc['source_sha256']},
            'primary_system_id':system_id,'provenance':prov,
            'evidence':[{'id':key,'block_id':key,'text':blocks[key]['text']} for key in blocks if key in used]}
    flags=result.get('review_flags')
    if not isinstance(flags,list):
        raise ValueError('review_flags必须为数组。')
    result['review_flags']=sorted(set(flags+doc['issues']+['semantic_review_required']))
    validate_ir(result,doc)
    return result


def local_base_url(value):
    parsed=urlsplit(value)
    if parsed.scheme!='http' or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('本地推理base_url必须是无凭据的 http://127.0.0.1:端口/v1。')
    host=parsed.hostname
    try:
        local=host=='localhost' or ipaddress.ip_address(host).is_loopback
    except (ValueError,TypeError):
        local=False
    if not local:
        raise ValueError('推理端点须为本机loopback地址；AutoDL上请将工程与推理服务放在同一台机器。')
    return value.rstrip('/')


class OpenAICompatibleExtractor:
    """llama.cpp/Ollama-compatible localhost endpoint, with schema constrained JSON."""
    def __init__(self):
        self.last_trace=None

    def _request(self,settings,messages):
        base=local_base_url(settings.get('base_url','http://127.0.0.1:8080/v1'))
        body={'model':settings.get('model_id','qwen3-8b-local'),'messages':messages,
              'temperature':0,'max_tokens':settings.get('max_new_tokens',4096),'stream':False}
        if settings.get('structured_output',True):
            body['response_format']={'type':'json_schema','json_schema':{'name':'requirement_business_v1','strict':True,'schema':business_schema()}}
        # llama.cpp accepts this field; non-thinking keeps the extraction token budget bounded.
        body['chat_template_kwargs']={'enable_thinking':False}
        req=Request(base+'/chat/completions',data=json.dumps(body,ensure_ascii=False).encode('utf-8'),
                    headers={'Content-Type':'application/json'},method='POST')
        try:
            with build_opener(ProxyHandler({})).open(req,timeout=settings.get('timeout_seconds',900)) as response:
                value=json.load(response)
        except HTTPError as e:
            detail=e.read(4000).decode('utf-8',errors='replace')
            raise ValueError(f'本地推理服务HTTP {e.code}：{detail}') from e
        except (URLError,TimeoutError) as e:
            raise ValueError(f'无法连接本地推理服务 {base}；请先运行 llm/scripts/start_local_llm.ps1。{e}') from e
        try:
            choice=value['choices'][0]
            text=choice['message']['content']
        except (KeyError,IndexError,TypeError) as e:
            raise ValueError('本地服务返回了非预期的chat/completions响应。') from e
        if choice.get('finish_reason')=='length':
            raise ValueError('模型输出因max_tokens或上下文限制被截断，不能把半份JSON当成成功。')
        return text,value.get('usage',{})

    def extract(self,doc,requirement_id,system_id,config):
        from .extraction import provenance
        settings=config['llm']
        if settings.get('revision_note','UNSET')=='UNSET':
            raise ValueError('请设置模型revision_note，固定具体的基座/量化版本。')
        system_id=resolve_system(doc,config,system_id)
        messages=extraction_messages(doc,config,system_id)
        trace={'backend':'openai-local','base_url':local_base_url(settings.get('base_url','http://127.0.0.1:8080/v1')),
               'model_revision':settings['revision_note'],'attempts':[],'status':'running'}
        start=time.monotonic()
        trace_path=ROOT/'llm/outputs/llm_traces'/f'{time.time_ns()}.json'
        attempts=max(1,min(3,int(settings.get('max_repair_attempts',1))+1))
        for attempt in range(attempts):
            text,usage=self._request(settings,messages)
            event={'attempt':attempt+1,'response':text,'usage':usage}
            trace['attempts'].append(event)
            try:
                result=assemble_ir(parse_json_object(text),doc,requirement_id,system_id,provenance(config,'openai-local'))
                trace.update(status='validated',elapsed_seconds=round(time.monotonic()-start,3))
                write_json(trace_path,trace)
                self.last_trace=trace_path
                return result
            except ValueError as e:
                event['validation_error']=str(e)
                trace.update(status='validation_failed',elapsed_seconds=round(time.monotonic()-start,3))
                write_json(trace_path,trace)
                if attempt+1==attempts:
                    raise ValueError(f'LLM结构化结果未通过校验，未降级伪造成功。详情：{trace_path}；{e}') from e
                messages += [{'role':'assistant','content':text},
                             {'role':'user','content':'仅修复以下JSON/证据/状态错误，保持原文有证据的内容，不添加工时。返回完整业务JSON：'+str(e)}]
        raise AssertionError('unreachable')


def verify_adapter(target, settings, source):
    manifest = read_json(target / 'adapter_manifest.json')
    if (manifest.get('base_model_repo_id') != source['repo_id'] or
            manifest.get('base_revision') != source['revision']):
        raise ValueError('LoRA适配器与基座repo/commit不匹配。')
    hashes = manifest.get('files_sha256', {})
    if not hashes or manifest.get('adapter_revision') != digest(hashes) or settings.get('adapter_revision') != digest(hashes):
        raise ValueError('LoRA适配器版本或文件清单不匹配。')
    from .llm_training import contract_hashes
    if any(manifest.get(k) != v for k,v in contract_hashes().items()):
        raise ValueError('LoRA提示词/Schema版本与当前抽取契约不符。')
    if not {'adapter_model.safetensors', 'adapter_config.json'} <= set(hashes):
        raise ValueError('适配器清单缺少必需权重或配置。')
    for name, expected in hashes.items():
        file = (target / name).resolve()
        if not file.is_relative_to(target.resolve()) or not file.is_file():
            raise ValueError('适配器文件缺失或路径不合法。')
        sha = hashlib.sha256()
        with file.open('rb') as handle:
            for block in iter(lambda:handle.read(8*1024*1024),b''):sha.update(block)
        if sha.hexdigest() != expected:
            raise ValueError('LoRA适配器文件校验失败：' + name)


class TransformersLocalExtractor:
    """GPU-oriented Hugging Face backend; local files only, optional PEFT adapter."""
    _runtime = None
    _runtime_key = None

    def extract(self,doc,requirement_id,system_id,config):
        from .extraction import provenance
        settings=config['llm']
        local=Path(settings['local_model_path'])
        if not local.is_absolute():local=ROOT/local
        if not (local/'config.json').is_file():
            raise ValueError(f'本地Qwen权重未准备：{local}。程序不会自动下载，见 llm/docs/模型下载清单.md。')
        if settings.get('revision_note','UNSET')=='UNSET':
            raise ValueError('请先在配置里填写固定模型commit/revision_note。')
        weights=list(local.glob('*.safetensors'))+list(local.glob('pytorch_model*.bin'))
        if not weights:
            raise ValueError('模型目录只有配置/分词器，没有完整权重。请先用 model-inspect 检查。')
        source = read_json(local/'model_source.json')
        if settings['revision_note'] != source['repo_id'] + '@' + source['revision']:
            raise ValueError('推断基座版本与model_source.json不一致。')
        for index in local.glob('*.safetensors.index.json'):
            for name in set(read_json(index).get('weight_map',{}).values()):
                shard = (local/name).resolve()
                if not shard.is_relative_to(local.resolve()) or not shard.is_file():
                    raise ValueError('基座权重分片缺失或路径不合法。')
        import os
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        try:
            import torch
            from transformers import AutoModelForCausalLM,AutoTokenizer
        except ImportError as e:
            raise ValueError('请在AutoDL GPU环境准备requirements-llm.txt；本地推荐openai-local量化推理。') from e
        device=settings.get('device','auto')
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
        if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
            raise ValueError('device配置无效或当前PyTorch无法使用CUDA。')
        system_id=resolve_system(doc,config,system_id)
        adapter=settings.get('adapter_path')
        if adapter and not settings.get('adapter_revision'):
            raise ValueError('LoRA适配器必须配置固定adapter_revision，避免模型特征版本混用。')
        if adapter:
            target=Path(adapter)
            if not target.is_absolute():target=ROOT/target
            verify_adapter(target,settings,source)
        key = (str(local.resolve()),settings['revision_note'],device,str(adapter),settings.get('adapter_revision'),settings.get('load_in_4bit',False))
        if type(self)._runtime_key != key:
            type(self)._runtime = None
            type(self)._runtime_key = None
            import gc
            gc.collect()
            if device == 'cuda':torch.cuda.empty_cache()
            tokenizer=AutoTokenizer.from_pretrained(str(local),local_files_only=True,trust_remote_code=False)
            dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float16 if device=='cuda' else torch.float32
            kwargs={'local_files_only':True,'trust_remote_code':False,'torch_dtype':dtype}
            if settings.get('load_in_4bit',False):
                if device != 'cuda':raise ValueError('本推断入口的NF4量化需要CUDA。')
                from transformers import BitsAndBytesConfig
                kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                              bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True),device_map={'':0})
            model=AutoModelForCausalLM.from_pretrained(str(local),**kwargs)
            if not settings.get('load_in_4bit',False):model.to(device)
            if adapter:
                from peft import PeftModel
                model=PeftModel.from_pretrained(model,str(target),local_files_only=True,is_trainable=False)
            model.eval()
            type(self)._runtime = (tokenizer,model)
            type(self)._runtime_key = key
        tokenizer,model = type(self)._runtime
        messages=extraction_messages(doc,config,system_id)
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tokenizer(rendered,return_tensors='pt',truncation=False).to(device)
        input_tokens=inputs['input_ids'].shape[1]
        output_tokens=settings.get('max_new_tokens',4096)
        if input_tokens>settings.get('max_input_tokens',16384):
            raise ValueError('输入超过上下文预算，未静默截断。')
        context=getattr(model.config,'max_position_embeddings',32768)
        if input_tokens+output_tokens>context:
            raise ValueError('输入加输出预算超出模型原生上下文长度。')
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=output_tokens,do_sample=False)
        answer=tokenizer.decode(generated[0][input_tokens:],skip_special_tokens=True).strip()
        return assemble_ir(parse_json_object(answer),doc,requirement_id,system_id,provenance(config,'qwen-local'))
