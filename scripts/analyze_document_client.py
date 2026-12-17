"""Upload one requirement document to the localhost analysis API."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,ProxyHandler,build_opener

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--document',required=True)
    parser.add_argument('--url',default='http://127.0.0.1:8000/v1/analyze')
    parser.add_argument('--requirement-id',default='REQ-CLIENT')
    parser.add_argument('--system-id',default='unknown')
    parser.add_argument('--as-of')
    parser.add_argument('--output',default='pipeline/outputs/api_client_response.json')
    args=parser.parse_args();path=Path(args.document)
    headers={'Content-Type':'application/octet-stream','X-File-Name':quote(path.name),
             'X-Requirement-Id':quote(args.requirement_id),'X-System-Id':quote(args.system_id)}
    if args.as_of:headers['X-Estimation-As-Of']=args.as_of
    if os.environ.get('REQUIREMENT_API_KEY'):headers['Authorization']='Bearer '+os.environ['REQUIREMENT_API_KEY']
    request=Request(args.url,data=path.read_bytes(),headers=headers,method='POST')
    with build_opener(ProxyHandler({})).open(request,timeout=1800) as response:result=json.load(response)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('需求分析结果：',target)
