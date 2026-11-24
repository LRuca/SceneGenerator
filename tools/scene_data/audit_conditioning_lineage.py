"""Reproduce deterministic render/resampling edges without diffusion generation.

Every decoded frame must match the declared encoding exactly. An encoding/runtime
difference is unresolved reproduction, never evidence of a semantic motion error.
Old packages and their manifests remain unchanged; all expected media is separate.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import imageio.v2 as io


def frame_hash(frame):return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def encode_and_compare(frames,actual,out,fps):
    from scene_baseline.storage import reference
    out=Path(out);out.mkdir(exist_ok=False)
    expected=out/'expected.mp4'
    io.mimwrite(expected,frames,fps=fps,codec='libx264',macro_block_size=1,quality=8)
    a=io.get_reader(actual);b=io.get_reader(expected)
    an=a.count_frames();bn=b.count_frames();rows=[]
    for t in range(min(an,bn)):
        x=a.get_data(t);y=b.get_data(t)
        rows.append(dict(frame=t,actual_sha256=frame_hash(x),expected_sha256=frame_hash(y),identical=bool(np.array_equal(x,y))))
    meta=a.get_meta_data();a.close();b.close()
    passed=an==bn and abs(meta['fps']-fps)<1e-6 and all(r['identical'] for r in rows)
    return dict(passed=passed,status='exact_decoded_reproduction' if passed else 'unresolved_encoding_reproduction',
                actual=reference(actual),expected=reference(expected),actual_frames=an,expected_frames=bn,
                actual_fps=meta['fps'],expected_fps=fps,frames=rows,
                scope='Exact decoded-frame reproduction with the declared libx264/quality8 pipeline. Failure may reflect runtime/codec drift; no semantic acceptance or motion attribution from failure alone.')


def mapped_frames(parent,indices,size):
    reader=io.get_reader(parent)
    try:
        n=reader.count_frames();idx=np.asarray(indices)
        if idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer) or (idx<0).any() or (idx>=n).any():raise ValueError('Invalid declared parent-frame mapping')
        return [np.asarray(Image.fromarray(reader.get_data(int(t))).resize(tuple(size))) for t in idx]
    finally:reader.close()


def audit(package,render,out,allow_pending_root=False):
    from scene_baseline.storage import read_json,verify,reference
    from scene_baseline.scene import load_scene
    from scene_baseline.geometry import scene_parts,render_parts
    from scene_baseline.render_proxy import perspective_pixels
    from scene_baseline.lighting_proxy import render as lit_render
    from seedance_client import validate_package
    package=Path(package).resolve();render=Path(render).resolve();out=Path(out).resolve();out.mkdir(exist_ok=False)
    accepted=validate_package(package,require_approval=not allow_pending_root);scene_path=verify(accepted['scene']);scene,_,bundle=load_scene(scene_path)
    review=read_json(render/'render_review.json')
    if review['scene']!=accepted['scene']:raise ValueError('Native render belongs to another accepted scene')
    edges=[];seen=set()

    def reconstruct_native(actual,colors,name,materials=None):
        reader=io.get_reader(actual);meta=reader.get_meta_data();reader.close();w,h=meta['size']
        n,H,W=bundle['depth'].shape;A=np.array([[w/W,0,(w/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
        frames=[]
        for t in range(n):
            parts=scene_parts(scene,t)
            frame=lit_render(parts,A@bundle['K'][t],bundle['c2w'][t],h,w,scene['ground_normal'],colors,light_right=bundle['c2w'][0,:3,0],materials=materials)
            if scene.get('perspective_references'):
                # Same perspective guide pixels as render_proxy draws over the native render.
                _,labels=render_parts(parts,A@bundle['K'][t],bundle['c2w'][t],h,w)
                frame[perspective_pixels(scene['perspective_references'],A@bundle['K'][t],bundle['c2w'][t],labels)]=[116,122,132]
            frames.append(frame)
        fps=float(1/np.median(np.diff(bundle['times_s'])))
        edge=encode_and_compare(frames,actual,out/name,fps);edge['kind']='scene_to_native_render';edges.append(edge)

    def visit(root):
        root=Path(root).resolve()
        if root in seen:raise ValueError('Cyclic conditioning lineage')
        seen.add(root);m=validate_package(root,require_approval=not (allow_pending_root and root==package))
        if m['scene']!=accepted['scene']:raise ValueError('Conditioning lineage changes scene identity')
        actual=root/'white_model_reference.mp4';ablation=m.get('conditioning_ablation',{})
        timing=m.get('timing_ablation');request=m.get('request_ablation')
        # The outermost experiment takes precedence over inherited history.
        if ablation.get('variable')=='prompt_only' or request:
            detail=ablation if ablation.get('variable')=='prompt_only' else request
            parent=Path(verify(detail['parent_manifest'])).parent;visit(parent)
            parent_video=parent/'white_model_reference.mp4'
            identical=reference(actual)['sha256']==reference(parent_video)['sha256']
            edges.append(dict(kind='unchanged_video_experiment',manifest=reference(root/'manifest.json'),
                              actual=reference(actual),parent=reference(parent_video),passed=identical))
            return
        if timing:
            parent=Path(verify(timing['parent_manifest'])).parent;visit(parent)
            frames=mapped_frames(parent/'white_model_reference.mp4',timing['parent_frame_indices'],[m['width'],m['height']])
            edge=encode_and_compare(frames,actual,out/('edge_'+str(len(edges))),m['fps'])
            edge.update(kind='endpoint_frame_mapping',manifest=reference(root/'manifest.json'),indices=timing['parent_frame_indices']);edges.append(edge);return
        mode=ablation.get('variable')
        if mode=='material_reference':
            parent=Path(verify(ablation['parent_manifest'])).parent;visit(parent)
            parent_video=parent/'white_model_reference.mp4'
            edges.append(dict(kind='unchanged_video_experiment',manifest=reference(root/'manifest.json'),actual=reference(actual),parent=reference(parent_video),passed=reference(actual)['sha256']==reference(parent_video)['sha256']));return
        if mode=='neutral_color':
            native=root/'native_proxy.mp4'
            reconstruct_native(native,ablation['albedo'],'native_'+str(len(edges)))
        elif mode is None:
            native=render/'identity.mp4'
            reconstruct_native(native,review['colors'],'native_'+str(len(edges)),review.get('materials'))
        else:raise ValueError('Unassessed render-ablation policy: '+str(mode))
        indices=m['timing_adapter']['source_indices']
        if len(indices)!=m['timing_adapter']['output_frames']:raise ValueError('Conditioning frame count differs from declared mapping')
        frames=mapped_frames(native,indices,[m['width'],m['height']])
        edge=encode_and_compare(frames,actual,out/('edge_'+str(len(edges))),m['fps'])
        edge.update(kind='native_to_conditioning_mapping',manifest=reference(root/'manifest.json'),parent=reference(native),indices=indices);edges.append(edge)

    visit(package)
    return dict(schema='scene_data.conditioning_lineage.v1',package=reference(package/'manifest.json'),scene=accepted['scene'],reference_video_sha256=accepted['reference_video']['sha256'],
                render_review=reference(render/'render_review.json'),edges=edges,passed=bool(edges) and all(r['passed'] for r in edges),
                code=reference(__file__),training_accepted=False,diffusion_calls=0,
                scope='Actual decoded geometry-render and conditioning-frame lineage only; exact reproducibility, including declared resampling. This does not certify source semantics or downstream provider control.')


def main():
    import os
    ap=argparse.ArgumentParser();ap.add_argument('--package',required=True);ap.add_argument('--render',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    workspace=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu')).resolve()
    if not Path(a.out).resolve().is_relative_to(workspace):raise ValueError('Audit output outside workspace')
    result=audit(a.package,a.render,a.out);payload=json.dumps(result,indent=2)
    with (Path(a.out)/'quality.json').open('x') as f:f.write(payload)
    print('CONDITIONING LINEAGE',result['passed'],[(e['kind'],e['passed']) for e in result['edges']],flush=True)


if __name__=='__main__':main()
