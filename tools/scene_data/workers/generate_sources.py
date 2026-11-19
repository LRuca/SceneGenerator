"""Run a fixed, predeclared screenplay-derived benchmark using deployed Wan."""
import argparse, hashlib, inspect, json, sys, time
from pathlib import Path

R = Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')
P = R / 'sceneblocker/pre-analysis'
sys.path.insert(0, str(P / 'Wan2.1'))
import numpy as np
import torch
import torch.nn.functional as F
import imageio.v2 as iio
from PIL import Image, ImageDraw
import wan
import wan.modules.model as wm
from wan.configs import WAN_CONFIGS

def sdpa(q,k,v,q_lens=None,k_lens=None,dropout_p=0.,softmax_scale=None,q_scale=None,causal=False,window_size=(-1,-1),deterministic=False,dtype=torch.bfloat16,version=None):
    assert window_size == (-1,-1)
    result = torch.zeros_like(q)
    for i in range(len(q)):
        nq = int(q_lens[i]) if q_lens is not None else q.shape[1]
        nk = int(k_lens[i]) if k_lens is not None else k.shape[1]
        qi,ki,vi = [a[i,:n].transpose(0,1).to(dtype) for a,n in [(q,nq),(k,nk),(v,nk)]]
        if q_scale is not None: qi = qi*q_scale
        y = F.scaled_dot_product_attention(qi[None],ki[None],vi[None],dropout_p=dropout_p,is_causal=causal,scale=softmax_scale)
        result[i,:nq] = y[0].transpose(0,1).to(result.dtype)
    return result

def main():
    models={'Wan2.1-T2V-1.3B':'t2v-1.3B','Wan2.1-T2V-14B':'t2v-14B'}
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--steps',type=int,required=True);ap.add_argument('--cfg',type=float,required=True);ap.add_argument('--only');ap.add_argument('--model',choices=list(models),default='Wan2.1-T2V-1.3B');a=ap.parse_args()
    outroot=Path(a.root); cases=json.loads((outroot/'cases.json').read_text())['cases']
    torch.set_num_threads(8);wm.flash_attention=sdpa
    checkpoint=P/'weights/Wan-AI'/a.model;receipt=checkpoint/'install_manifest.json'
    if a.model=='Wan2.1-T2V-14B':
        if not receipt.exists():raise ValueError('Pinned source model installation has not completed')
        installed=json.loads(receipt.read_text())
        if installed['repo']!='Wan-AI/'+a.model or not installed['all_file_hashes_verified']:raise ValueError('Source model installation receipt is invalid')
    config=WAN_CONFIGS[models[a.model]]
    pipe=wan.WanT2V(config=config,checkpoint_dir=str(checkpoint),device_id=0)
    # Record the actual conditioning, including defaults hidden by the public
    # generate API. Explicitly passing the existing default changes no policy.
    negative_prompt=pipe.sample_neg_prompt
    implementation_files={Path(inspect.getsourcefile(cls)).resolve() for cls in
                          [type(pipe),type(pipe.text_encoder),type(pipe.vae)]}
    implementation_files.add(Path(wm.__file__).resolve())
    implementation_files.update((P/'Wan2.1/wan/configs').glob('*.py'))
    runtime=dict(negative_prompt=negative_prompt,negative_prompt_policy='unchanged_model_default',
                 config_name=config.__name__,text_len=config.text_len,
                 num_train_timesteps=config.num_train_timesteps,param_dtype=str(config.param_dtype),
                 implementation_files=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(implementation_files)],
                 scope='Conditioning and selected installed implementation files observed at generator setup; external dependencies are not a frozen environment.')
    for j,c in enumerate(cases):
        if a.only and c['id']!=a.only:continue
        dest=outroot/f"{c['id']}_n{a.steps:02d}";dest.mkdir(exist_ok=False)
        seed=c['seed'];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        rgb=pipe.generate(c['prompt'],size=(480,480),frame_num=49,shift=5,sample_solver='unipc',sampling_steps=a.steps,guide_scale=a.cfg,n_prompt=negative_prompt,seed=seed,offload_model=True)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        arr=((rgb.float().clamp(-1,1)+1)/2).permute(1,2,3,0).cpu().numpy()
        np.save(dest/'rgb.npy',arr.astype('float16'))
        iio.mimwrite(dest/'rgb.mp4',(arr*255).astype('uint8'),fps=16,codec='libx264',macro_block_size=1,quality=8)
        sheet=Image.new('RGB',(5*240,265),(20,24,32));d=ImageDraw.Draw(sheet)
        for k,t in enumerate([0,12,24,36,48]):
            sheet.paste(Image.fromarray((arr[t]*255).astype('uint8')).resize((240,240)),(k*240,25))
            d.text((k*240+5,5),f"{c['id']} N{a.steps} f{t}",fill='white')
        sheet.save(dest/'rgb_contact.jpg')
        meta=dict(model=a.model,model_installation={'path':str(receipt),'sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()} if receipt.exists() else None,runtime=runtime,case=c['id'],film=c['film'],source_url=c['source_url'],prompt=c['prompt'],seed=seed,frames=49,fps=16,size=[480,480],steps=a.steps,cfg=a.cfg,shift=5,solver='unipc',artifact='final clean-endpoint output after full declared schedule; not an early x0 preview',seconds=seconds,peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,rgb_sha256=hashlib.sha256((dest/'rgb.npy').read_bytes()).hexdigest())
        (dest/'run.json').write_text(json.dumps(meta,indent=2))
        print(json.dumps(meta),flush=True)
        del rgb,arr;torch.cuda.empty_cache()

if __name__=='__main__':main()
