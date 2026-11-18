"""Install pinned public Wan14B weights through a network-connected workstation.

Workspace-local cache and remote destinations only; no credentials or HF login.
Shared T5/VAE/tokenizer files are reused only after matching official LFS hashes.
Model payloads stay outside Git. Interrupted downloads use verified HTTP ranges;
remote files are promoted only after SHA256 verification.
"""
import argparse,concurrent.futures,hashlib,json,shlex,subprocess,time,urllib.request
from pathlib import Path

REPO='Wan-AI/Wan2.1-T2V-14B'
GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',required=True);ap.add_argument('--host',default='wkx-8');ap.add_argument('--remote-root',required=True);ap.add_argument('--shared-root',required=True);a=ap.parse_args()
    root=Path(a.remote_root);shared=Path(a.shared_root)
    if not root.is_relative_to(GAFU) or not shared.is_relative_to(GAFU):raise ValueError('Remote model paths must stay within GAFU')
    cache=Path(a.cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen('https://huggingface.co/api/models/'+REPO+'?blobs=true',timeout=30) as response:meta=json.load(response)
    record=cache/'model_metadata.json'
    if record.exists() and json.loads(record.read_text())['sha']!=meta['sha']:raise ValueError('Pinned upstream commit changed; use a new cache/revision')
    record.write_text(json.dumps(meta,indent=2))
    needed=[s for s in meta['siblings'] if s['rfilename'] in ('config.json','diffusion_pytorch_model.safetensors.index.json','LICENSE.txt','Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth') or s['rfilename'].startswith(('diffusion_pytorch_model-','google/umt5-xxl/'))]
    def ssh(code,*args):
        command=['/home/tione/notebook/home/keithanwang/vlm-vla/gafu/conda/envs/geometry-forcing/bin/python','-c',code,*map(str,args)]
        return subprocess.check_output(['ssh',a.host,shlex.join(command)],text=True).strip()
    ssh('from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)',root)
    small=[];weights=[];installation=[]
    for item in needed:
        name=item['rfilename'];expected=item.get('lfs',{}).get('sha256');size=item.get('size')
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe upstream filename')
        entry=dict(file=name,size=size,sha256=expected)
        if name.startswith('google/') or name in ('Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth'):
            # SHA for small Git-managed tokenizer files is obtained from the
            # pinned official contents, not assumed from a matching filename.
            if expected is None:
                url='https://huggingface.co/'+REPO+'/resolve/'+meta['sha']+'/'+name
                with urllib.request.urlopen(url,timeout=60) as response:payload=response.read()
                expected=hashlib.sha256(payload).hexdigest();entry['sha256']=expected
            code='''import hashlib,sys
from pathlib import Path
src,dst=Path(sys.argv[1]),Path(sys.argv[2]);h=hashlib.sha256()
with src.open('rb') as f:
 for b in iter(lambda:f.read(8388608),b''):h.update(b)
if h.hexdigest()!=sys.argv[3]:raise ValueError('Shared checkpoint differs from pinned official hash')
dst.parent.mkdir(parents=True,exist_ok=True)
if dst.exists() or dst.is_symlink():
 if dst.resolve()!=src.resolve():raise ValueError('Existing target is not the verified shared file')
else:dst.symlink_to(src)
'''
            ssh(code,shared/name,root/name,expected);entry['reused_shared_file']=str(shared/name)
            installation.append(entry);print('VERIFIED SHARED',name,flush=True)
        else:
            (weights if name.endswith('.safetensors') else small).append((item,entry))
    def transfer(pair):
        item,entry=pair;name=item['rfilename'];dest=cache/name;dest.parent.mkdir(parents=True,exist_ok=True)
        expected=entry['sha256'];partial=dest.with_name(dest.name+'.partial')
        if dest.exists():
            if expected and sha(dest)!=expected:raise ValueError('Cached file hash mismatch: '+name)
        else:
            for attempt in range(3):
                try:
                    offset=partial.stat().st_size if partial.exists() else 0
                    url='https://huggingface.co/'+REPO+'/resolve/'+meta['sha']+'/'+name
                    headers={'Range':'bytes='+str(offset)+'-'} if offset else {}
                    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90) as response:
                        if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-')):offset=0
                        with partial.open('ab' if offset else 'wb') as f:
                            last=time.monotonic();total=offset
                            while True:
                                chunk=response.read(8*1024*1024)
                                if not chunk:break
                                f.write(chunk);total+=len(chunk)
                                if time.monotonic()-last>=30:print('DOWNLOADING',name,total,item.get('size'),flush=True);last=time.monotonic()
                    if item.get('size') is not None and partial.stat().st_size!=item['size']:raise ValueError('Incomplete size')
                    actual=sha(partial)
                    if expected and actual!=expected:raise ValueError('Downloaded SHA256 mismatch')
                    partial.rename(dest);break
                except Exception as error:
                    print('DOWNLOAD RETRY',name,attempt+1,type(error).__name__,flush=True)
                    if attempt==2:raise RuntimeError('Could not download '+name) from None
            print('DOWNLOADED',name,dest.stat().st_size,flush=True)
        entry['sha256']=sha(dest);entry['size']=dest.stat().st_size
        remote_partial=str(root/name)+'.uploading'
        ssh('from pathlib import Path; import sys; Path(sys.argv[1]).parent.mkdir(parents=True,exist_ok=True)',remote_partial)
        # Never overwrite an existing promoted model file without checking it.
        state=ssh('''from pathlib import Path
import hashlib,sys
p=Path(sys.argv[1]);h=hashlib.sha256()
if p.exists():
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 print(h.hexdigest())
else:print('absent')
''',root/name)
        if state!='absent':
            if state!=entry['sha256']:raise ValueError('Existing remote model file differs: '+name)
        else:
            subprocess.run(['scp',str(dest),a.host+':'+remote_partial],check=True,stdout=subprocess.DEVNULL)
            code='''from pathlib import Path
import sys,hashlib
p,d=Path(sys.argv[1]),Path(sys.argv[2]);h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8388608),b''):h.update(b)
if h.hexdigest()!=sys.argv[3]:raise ValueError('Remote upload hash mismatch')
if d.exists():raise FileExistsError('Concurrent model promotion')
p.rename(d)
'''
            ssh(code,remote_partial,root/name,entry['sha256'])
        print('INSTALLED',name,flush=True)
        return entry
    # Small config/index/license files precede expensive downloads.
    installation.extend(transfer(pair) for pair in small)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:installation.extend(pool.map(transfer,weights))
    manifest=dict(repo=REPO,repo_commit=meta['sha'],files=installation,credential_free_download=True,all_file_hashes_verified=True)
    file=cache/'install_manifest.json';file.write_text(json.dumps(manifest,indent=2))
    subprocess.run(['scp',str(file),a.host+':'+str(root/'install_manifest.json')],check=True)
    print('MODEL INSTALL COMPLETE',REPO,meta['sha'],flush=True)


if __name__=='__main__':main()
