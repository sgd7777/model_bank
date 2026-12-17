"""Download pinned public model/runtime assets; no upload, login or package dependency."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import urllib.parse
import concurrent.futures
import threading
import os
from datetime import datetime, timezone
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
MODEL = {"repo":"Qwen/Qwen3-8B-GGUF","revision":"7c41481f57cb95916b40956ab2f0b139b296d974",
         "file":"Qwen3-8B-Q4_K_M.gguf","bytes":5027783488,
         "sha256":"d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"}
RUNTIME = {"revision":"b11804","file":"llama-b11804-bin-win-vulkan-x64.zip","bytes":36865203,
           "sha256":"db9ab31997e93bf713d3dfec6eb1cf1b5a6a5f2940a3d4d111ad0ffab54c87d5"}


def sha256(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def download(url,path,size,expected):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size and sha256(path)==expected:
        print('Verified existing:',path,flush=True)
        return
    part=path.with_suffix(path.suffix+'.part')
    start_time=time.monotonic()
    last_notice=0
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        if offset==size:
            break
        headers={'User-Agent':'requirement-effort-local-deployment/0.2'}
        if offset:
            headers['Range']=f'bytes={offset}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=45) as response:
                if offset and response.status!=206:
                    raise ValueError('Server did not honor Range; existing partial download kept.')
                if offset and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('Invalid resume Content-Range.')
                with part.open('ab' if offset else 'wb') as target:
                    current=offset
                    while chunk:=response.read(1024*1024):
                        target.write(chunk);current+=len(chunk)
                        if current>size:
                            raise ValueError('Unexpected file length.')
                        if time.monotonic()-last_notice>15:
                            print(f'{path.name}: {current/size:.1%} ({current/1024**2:.1f}/{size/1024**2:.1f} MiB)',flush=True)
                            last_notice=time.monotonic()
            if part.stat().st_size==size:
                break
        except (OSError,ValueError) as error:
            print(f'Attempt {attempt+1}: {type(error).__name__}: {error}',flush=True)
            if attempt==5:
                raise
    if part.stat().st_size!=size or sha256(part)!=expected:
        raise ValueError('Asset checksum or size mismatch; partial file kept, never executed.')
    part.replace(path)
    print(f'Verified {path} in {time.monotonic()-start_time:.1f}s',flush=True)


def download_parallel(url,path,size,expected,workers=12,direct=False):
    """Resume independently verified byte ranges; final upstream SHA256 is mandatory."""
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size and sha256(path)==expected:
        print('Verified existing:',path,flush=True);return
    chunks=path.parent/(path.name+'.chunks')
    chunks.mkdir(exist_ok=True)
    chunk_size=16*1024*1024
    count=(size+chunk_size-1)//chunk_size
    complete=0
    lock=threading.Lock()
    started=time.monotonic()
    status_path=ROOT/'llm/outputs/deployment/download_status.json'
    status_path.parent.mkdir(parents=True,exist_ok=True)
    initial_bytes=sum(p.stat().st_size for p in chunks.glob('*') if p.is_file())
    def status(state='downloading',error=None):
        current_bytes=sum(p.stat().st_size for p in chunks.glob('*') if p.is_file())
        elapsed=max(time.monotonic()-started,0.01)
        progress={'state':state,'updated_at':datetime.now(timezone.utc).isoformat(),
                  'model':MODEL['repo'],'filename':path.name,'expected_bytes':size,
                  'downloaded_bytes':current_bytes,'percent':round(current_bytes/size*100,3),
                  'complete_chunks':len(list(chunks.glob('*.bin'))),'chunk_count':count,
                  'workers':workers,'process_id':os.getpid(),'source_host':urllib.parse.urlsplit(url).hostname,
                  'observed_bytes_per_second':round(max(0,current_bytes-initial_bytes)/elapsed,2),
                  'sha256_expected':expected,'sha256_verified':state=='verified','error':error,
                  'notice':'Partial data is retained. Model activation requires full original SHA256 verification.'}
        temporary=status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(progress,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        temporary.replace(status_path)
    stop_progress=threading.Event()
    def monitor():
        while not stop_progress.wait(15):
            status()
    status()
    progress_thread=threading.Thread(target=monitor,daemon=True)
    progress_thread.start()
    def get_chunk(i):
        nonlocal complete
        begin=i*chunk_size;end=min(size,begin+chunk_size)-1;expected_size=end-begin+1
        final=chunks/f'{i:04d}.bin';temp=chunks/f'{i:04d}.part'
        if not (final.exists() and final.stat().st_size==expected_size):
            for attempt in range(6):
                offset=temp.stat().st_size if temp.exists() else 0
                if offset>expected_size:
                    raise ValueError('Partial chunk exceeds expected range.')
                if offset==expected_size:break
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
                request=urllib.request.Request(url,headers={'Range':f'bytes={begin+offset}-{end}','User-Agent':'local-model-setup/0.2'})
                try:
                    with opener.open(request,timeout=60) as response:
                        if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {begin+offset}-{end}/{size}':
                            raise ValueError('Range response does not match requested bytes.')
                        with temp.open('ab' if offset else 'wb') as handle:
                            while block:=response.read(1024*1024):handle.write(block)
                    if temp.stat().st_size==expected_size:break
                except OSError:
                    if attempt==5:raise
            if temp.stat().st_size!=expected_size:raise ValueError('Incomplete chunk.')
            temp.replace(final)
        with lock:
            complete+=1
            elapsed=time.monotonic()-started
            print(f'{path.name}: chunks {complete}/{count}, {complete/count:.1%}, elapsed {elapsed:.0f}s',flush=True)
        return final
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(get_chunk,range(count)):pass
    except Exception as error:
        status('failed',str(error))
        raise
    finally:
        stop_progress.set()
        progress_thread.join(timeout=1)
    joined=path.with_suffix(path.suffix+'.assembled')
    with joined.open('wb') as out:
        for i in range(count):
            with (chunks/f'{i:04d}.bin').open('rb') as part:
                for block in iter(lambda:part.read(8*1024*1024),b''):out.write(block)
    if joined.stat().st_size!=size or sha256(joined)!=expected:
        raise ValueError('Final upstream SHA256 verification failed; file not activated.')
    joined.replace(path)
    status('verified')
    print('Verified complete model:',path,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runtime-only',action='store_true')
    p.add_argument('--model-only',action='store_true')
    p.add_argument('--modelscope',action='store_true',help='Use the official Qwen ModelScope replica; verify original HF checksum')
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    receipts=[]
    if not args.model_only:
        url=f'https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME["revision"]}/{RUNTIME["file"]}'
        folder=ROOT/'llm/tools/llama.cpp'/RUNTIME['revision']
        archive=folder/RUNTIME['file']
        download(url,archive,RUNTIME['bytes'],RUNTIME['sha256'])
        with ZipFile(archive) as z:
            base=folder.resolve()
            for member in z.infolist():
                dest=(folder/member.filename).resolve()
                if not dest.is_relative_to(base):
                    raise ValueError('Archive path escapes runtime directory.')
            z.extractall(folder)
        receipts.append({'kind':'runtime',**RUNTIME,'url':url,'path':str(folder)})
    if not args.runtime_only:
        url=f'https://huggingface.co/{MODEL["repo"]}/resolve/{MODEL["revision"]}/{MODEL["file"]}'
        path=ROOT/'llm/models/pretrained/Qwen3-8B-GGUF'/MODEL['file']
        if args.modelscope:
            url=f'https://modelscope.cn/models/{MODEL["repo"]}/resolve/master/{MODEL["file"]}'
            download_parallel(url,path,MODEL['bytes'],MODEL['sha256'],max(1,min(64,args.workers)),direct=True)
        else:
            download_parallel(url,path,MODEL['bytes'],MODEL['sha256'],max(1,min(64,args.workers)))
        receipts.append({'kind':'model',**MODEL,'url':url,'path':str(path)})
    out=ROOT/'llm/outputs/deployment'
    out.mkdir(parents=True,exist_ok=True)
    for receipt in receipts:
        (out/(receipt['kind']+'_asset.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
