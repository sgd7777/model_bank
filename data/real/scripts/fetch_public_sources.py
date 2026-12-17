"""Explicit public-source download with fixed checksums; never supplies effort labels."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request,urlopen
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
SOURCES={
    'pure':('https://zenodo.org/records/7118517/files/requirements-xml.zip?download=1',
            'data/real/data/public_sources/PURE/requirements-xml.zip','md5','c81235c40f88a2c947ae66e0eddad585'),
    'bank':('https://www.jjccb.com/portal/zh_CN/upload/Attachment/20200923191241619.pdf',
            'data/real/data/public_sources/bank_public/九江银行_资金头寸系统需求说明书_202009.pdf','sha256',
            '933a908ff15cbe96c811aa65bfab2b8a3c2b93d5b7f44468fd8f5389f856b044')}


def fetch(name):
    url,relative,algorithm,expected=SOURCES[name]
    path=ROOT/relative;path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        request=Request(url,headers={'User-Agent':'RequirementResearch/0.3'})
        with urlopen(request,timeout=90) as response:raw=response.read(25*1024*1024+1)
        if len(raw)>25*1024*1024:raise ValueError('Public source exceeds expected size')
        if hashlib.new(algorithm,raw).hexdigest()!=expected:raise ValueError('Source checksum changed; manual review required')
        path.write_bytes(raw)
    if hashlib.new(algorithm,path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Existing source checksum mismatch; do not overwrite automatically')
    if name=='pure':
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if not member.filename.endswith('.xml') or '__MACOSX' in member.filename or Path(member.filename).name.startswith('._'):continue
                if member.file_size>10*1024*1024:raise ValueError('Unexpected XML size')
                target=(path.parent/member.filename).resolve()
                if not target.is_relative_to(path.parent.resolve()):raise ValueError('Unsafe archive path')
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(member))
    record={'source_url':url,'file':relative,'checksum_algorithm':algorithm,'checksum':expected,
            'source_kind':'public','license_review_status':'pending','review_status':'pending',
            'development_hours':None,'testing_hours':None,'label_note':'No verified paired role-effort labels provided.'}
    (path.parent/'download_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',choices=tuple(SOURCES)+('all',),default='all')
    args=parser.parse_args()
    for source in SOURCES if args.source=='all' else (args.source,):fetch(source)
