"""Resumable verified HTTP range transfer with bounded connection parallelism."""
import concurrent.futures,hashlib,time,urllib.request
from pathlib import Path


def download(url,target,size,sha256,workers=8,block_bytes=256*1024*1024):
    target=Path(target);blocks=target.with_name(target.name+'.ranges');blocks.mkdir(exist_ok=True)
    def fetch(index):
        start=index*block_bytes;end=min(size,start+block_bytes)-1;length=end-start+1
        path=blocks/(str(index).zfill(4)+'.part')
        if path.exists() and path.stat().st_size==length:return path
        if path.exists() and path.stat().st_size>length:raise ValueError('Oversized range block')
        for attempt in range(5):
            offset=path.stat().st_size if path.exists() else 0
            first=start+offset
            try:
                req=urllib.request.Request(url,headers={'Range':'bytes='+str(first)+'-'+str(end)})
                with urllib.request.urlopen(req,timeout=90) as r:
                    expected='bytes '+str(first)+'-'+str(end)+'/'+str(size)
                    if r.status!=206 or r.headers.get('Content-Range')!=expected:
                        raise ValueError('Server did not honor exact byte range')
                    with path.open('ab' if offset else 'wb') as f:
                        remaining=length-offset
                        while remaining:
                            chunk=r.read(min(8*1024*1024,remaining))
                            if not chunk:raise ValueError('Incomplete HTTP range')
                            f.write(chunk);remaining-=len(chunk)
                        if r.read(1):raise ValueError('Oversized HTTP range')
                print('RANGE',target.name,index+1,(size+block_bytes-1)//block_bytes,flush=True)
                return path
            except Exception as e:
                print('RANGE RETRY',target.name,index,attempt+1,type(e).__name__,flush=True)
                if attempt==4:raise RuntimeError('HTTP range transfer failed') from None
        raise AssertionError('Unreachable range state')
    count=(size+block_bytes-1)//block_bytes
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:paths=list(pool.map(fetch,range(count)))
    assembling=target.with_name(target.name+'.assembling');digest=hashlib.sha256();total=0
    with assembling.open('wb') as f:
        for path in paths:
            with path.open('rb') as source:
                for chunk in iter(lambda:source.read(8*1024*1024),b''):f.write(chunk);digest.update(chunk);total+=len(chunk)
    if total!=size or digest.hexdigest()!=sha256:raise ValueError('Assembled download differs from official SHA256')
    if target.exists():raise FileExistsError('Refusing to overwrite promoted target')
    assembling.rename(target)
    # Validated range blocks are kept for interrupted-upload recovery. They may
    # be removed after the entire installation has an independent receipt.
    return target
