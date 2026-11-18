"""Install public Wan14B shards from a hash-matched, pinned ModelScope revision.

Run under the existing GAFU runtime environment. Official HF metadata must be
provided through the connected workstation. No authentication, global cache or
system installation. Existing shared components are verified, never replaced.
"""
import argparse,concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path

GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();root=Path(a.root).resolve()
    if not root.is_relative_to(GAFU):raise ValueError('Model files must stay inside GAFU')
    official=json.loads((root/'official_metadata.json').read_text());mirror=json.loads((root/'modelscope_metadata.json').read_text())
    index={s['rfilename']:s for s in official['siblings']}
    files=[s for s in mirror['Data']['Files'] if s['Path'].startswith('diffusion_pytorch_model-')]
    expected={name:s['lfs']['sha256'] for name,s in index.items() if name.startswith('diffusion_pytorch_model-')}
    if set(expected)!={s['Path'] for s in files} or not files:raise ValueError('Mirror shard inventory differs from pinned official metadata')
    for item in files:
        if item['Sha256']!=expected[item['Path']] or item['Size']!=index[item['Path']]['size']:raise ValueError('Mirror checksum differs')
    def download(item):
        name=item['Path'];dest=root/name
        if dest.exists():
            if digest(dest)!=expected[name]:raise ValueError('Existing shard hash mismatch')
        else:
            url='https://modelscope.cn/models/Wan-AI/Wan2.1-T2V-14B/resolve/'+item['Revision']+'/'+name
            from range_download import download
            download(url,dest,item['Size'],expected[name],workers=8)
        print('VERIFIED',name,flush=True)
        return dict(file=name,sha256=expected[name],size=item['Size'],mirror_revision=item['Revision'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(download,files))
    # Metadata lists the official T5/VAE digests; check every shared large file.
    for name in ['Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth']:
        actual=digest(root/name)
        if actual!=index[name]['lfs']['sha256']:raise ValueError('Shared component hash differs')
        records.append(dict(file=name,sha256=actual,size=(root/name).stat().st_size,reused_shared_file=str((root/name).resolve())))
    for name in ['config.json','diffusion_pytorch_model.safetensors.index.json','LICENSE.txt']+[s for s in index if s.startswith('google/umt5-xxl/')]:
        records.append(dict(file=name,sha256=digest(root/name),size=(root/name).stat().st_size))
    record=dict(repo='Wan-AI/Wan2.1-T2V-14B',repo_commit=official['sha'],official_metadata_sha256=digest(root/'official_metadata.json'),
                mirror_metadata_sha256=digest(root/'modelscope_metadata.json'),files=records,all_file_hashes_verified=True,
                code_sha256=digest(__file__),range_download_sha256=digest(Path(__file__).with_name('range_download.py')),scope='LFS payloads match official HF SHA256; small files and tokenizer were installed from pinned official HF revision by workstation and locally hash-recorded')
    target=root/'install_manifest.json'
    with target.open('x') as f:json.dump(record,f,indent=2)
    print('MODEL INSTALL COMPLETE',record['repo'],record['repo_commit'],flush=True)


if __name__=='__main__':main()
