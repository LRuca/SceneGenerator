"""One-factor media ablations of accepted geometry, without fitted-state edits.

neutral_color: same solid surfaces/light with uniform albedo.
visible_edges: same opaque visibility, showing only silhouettes/face boundaries.
material_reference: same video, replacing normalized cutouts by interior patches.
No provider state is copied. Each new package still needs visual review.
"""
import argparse,copy,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,distance_transform_edt
from scene_baseline.storage import new_run,reference,verify,read_json,write_json
from scene_baseline.scene import load_scene
from seedance_client import validate_package,copy_action_evidence
from scene_baseline.geometry import scene_parts,render_parts,rays
from scene_baseline.lighting_proxy import render as lit_render

MODES=('neutral_color','visible_edges','material_reference')


def visible_edge_mask(labels,face_codes):
    """Foreground-side edges preserve opaque depth ownership and screen bounds."""
    labels=np.asarray(labels);codes=np.asarray(face_codes)
    if labels.shape!=codes.shape or labels.ndim!=2:raise ValueError('Invalid edge labels')
    border=np.zeros(labels.shape,bool)
    for axis in (0,1):
        a=[slice(None),slice(None)];b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        a=tuple(a);b=tuple(b)
        changed=(labels[a]!=labels[b])|((labels[a]>=0)&(codes[a]!=codes[b]))
        border[a]|=changed;border[b]|=changed
    # A cropped surface has a real image boundary, not an invented outside edge.
    border[0]|=labels[0]>=0;border[-1]|=labels[-1]>=0
    border[:,0]|=labels[:,0]>=0;border[:,-1]|=labels[:,-1]>=0
    return binary_dilation(border,iterations=1)&(labels>=0)


def face_codes(parts,depth,labels,K,camera):
    origin,directions=rays(K,camera,*labels.shape);codes=np.full(labels.shape,-1,np.int16)
    for j,part in enumerate(parts):
        hit=np.flatnonzero(labels.ravel()==j)
        if not len(hit):continue
        values=np.zeros(len(hit),np.int16)
        if part['kind'] in ('box','plane'):
            inv=np.linalg.inv(np.asarray(part['canonical_to_world']))
            world=origin+directions[hit]*depth.ravel()[hit,None]
            local=world@inv[:3,:3].T+inv[:3,3]
            axis=np.argmin(abs(abs(local)-.5),axis=1)
            values=(2*axis+(local[np.arange(len(hit)),axis]>0)).astype(np.int16)
        codes.ravel()[hit]=values
    return codes


def encode_video(raw,out,original):
    import imageio.v2 as io
    timing=original['timing_adapter'];indices=np.asarray(timing['source_indices'],int)
    if len(raw)!=timing['source_frames'] or len(indices)!=timing['output_frames']:raise ValueError('Changed conditioning timeline')
    # Match the parent's two-stage native-MP4 -> resize -> conditioning-MP4 codec.
    io.mimwrite(out/'native_proxy.mp4',raw,fps=timing['source_fps'],codec='libx264',macro_block_size=1,quality=8)
    decoded=io.mimread(out/'native_proxy.mp4')
    video=[np.asarray(Image.fromarray(decoded[t]).resize((original['width'],original['height']))) for t in indices]
    io.mimwrite(out/'white_model_reference.mp4',video,fps=original['fps'],codec='libx264',macro_block_size=1,quality=8)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',required=True);ap.add_argument('--render',required=True);ap.add_argument('--mode',choices=MODES,required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    parent=Path(a.parent).resolve();original=validate_package(parent);approval=read_json(parent/'acceptance.json')
    if approval.get('status')!='accepted_for_downstream_control_test' or approval['scene']!=original['scene']:raise ValueError('Parent lacks bound visual acceptance')
    # Verify copied local package assets even when its original manifest uses remote paths.
    assets=[('prompt.txt',original['prompt']),('white_model_reference.mp4',original['reference_video'])]
    assets += [('references/'+Path(r['file']['path']).name,r['file']) for r in original['references']]
    for name,binding in assets:
        if reference(parent/name)['sha256']!=binding['sha256']:raise ValueError('Changed parent package asset: '+name)
    source_scene=verify(original['scene']);s,m,bundle=load_scene(source_scene)
    render=Path(a.render);render_review=read_json(render/'render_review.json')
    if render_review['scene']!=original['scene']:raise ValueError('Render belongs to a different scene')
    out=new_run(a.out);(out/'references').mkdir()
    for name,_ in assets:shutil.copyfile(parent/name,out/name)
    manifest=copy.deepcopy(original);copy_action_evidence(parent,out,manifest);details={'variable':a.mode,'parent_manifest':reference(parent/'manifest.json'),'parent_acceptance':reference(parent/'acceptance.json'),'source_scene':original['scene'],'source_render':reference(render/'render_review.json'),'code':reference(__file__),'prompt_unchanged':True,'provider_params_unchanged':True,'geometry_unchanged':True,'training_accepted':False}
    if a.mode in ('neutral_color','visible_edges'):
        import imageio.v2 as io
        metadata=io.get_reader(render/'identity.mp4').get_meta_data();w,h=metadata['size'];n,H,W=bundle['depth'].shape
        A=np.array([[w/W,0,(w/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
        K=A@bundle['K'];raw=[];occupancy=[]
        colors={e['id']:[245,245,245] for e in s['entities']} if a.mode=='neutral_color' else render_review['colors']
        for t in range(n):
            parts=scene_parts(s,t);camera=bundle['c2w'][t]
            frame=lit_render(parts,K[t],camera,h,w,s['ground_normal'],colors,light_right=bundle['c2w'][0,:3,0])
            depth,labels=render_parts(parts,K[t],camera,h,w)
            if a.mode=='visible_edges':
                keep=visible_edge_mask(labels,face_codes(parts,depth,labels,K[t],camera));frame[~keep]=[43,48,57]
            raw.append(frame)
            occupancy.append({'frame':t,'visible_pixels':{e['id']:int(sum(np.count_nonzero(labels==j) for j,p in enumerate(parts) if p['entity_id']==e['id'])) for e in s['entities']}})
        if occupancy!=render_review['frames']:raise ValueError('Re-render changes parent opaque visibility')
        (out/'white_model_reference.mp4').unlink();encode_video(raw,out,original)
        details.update(opaque_visibility_identical=True,appearance_references_unchanged=True,albedo=colors,edge_rule='foreground side of opaque silhouette and box face boundaries' if a.mode=='visible_edges' else None)
        picks=np.linspace(0,n-1,7).round().astype(int);board=Image.new('RGB',(w*7,h+24),(23,29,36));draw=ImageDraw.Draw(board)
        for j,t in enumerate(picks):board.paste(Image.fromarray(raw[t]),(j*w,24));draw.text((j*w+3,4),a.mode+' '+str(t),fill='white')
        board.save(out/'proxy_contact.jpg')
    else:
        details.update(reference_video_unchanged=True,patches=[])
        for item in manifest['references']:
            if item['role']!='appearance_only':continue
            # Original crop extents and segmentation remain the source of identity.
            t=item['frame'];eid=item['entity'];verify(original['source_run']);run=Path(original['source_run']['path']).parent
            with np.load(verify(read_json(run/'sam'/eid/'manifest.json')['data'])) as z:
                if len(z['ids'])!=1:raise ValueError('Material crop needs unique identity')
                mask=z['masks'][0,t]
            dist=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1];y,x=np.unravel_index(np.argmax(dist),dist.shape)
            radius=min(22,int(dist[y,x]*.55),x,y,mask.shape[1]-1-x,mask.shape[0]-1-y)
            if radius<2:raise ValueError('Insufficient strict-interior material area')
            box=[int(x-radius),int(y-radius),int(x+radius),int(y+radius)]
            if not mask[box[1]:box[3],box[0]:box[2]].all():raise ValueError('Material crop leaks outside source object')
            dest=out/'references'/Path(item['file']['path']).name
            image=Image.fromarray((bundle['rgb'][t]*255).astype('uint8')).crop(box).resize((720,720))
            dest.unlink();image.save(dest)
            item['parent_source_crop_box']=item['source_crop_box'];item['source_crop_box']=box
            item['strict_interior_material_only']=True;item['independently_normalized']=False;item['background_removed']=False
            details['patches'].append({'entity':eid,'frame':t,'source_crop_box':box,'mask_manifest':reference(run/'sam'/eid/'manifest.json')})
    manifest['prompt']=reference(out/'prompt.txt');manifest['reference_video']=reference(out/'white_model_reference.mp4')
    for item in manifest['references']:item['file']=reference(out/'references'/Path(item['file']['path']).name)
    manifest['conditioning_ablation']=details
    if manifest['prompt']['sha256']!=original['prompt']['sha256']:raise ValueError('Ablation changed prompt')
    if a.mode=='material_reference':
        if manifest['reference_video']['sha256']!=original['reference_video']['sha256']:raise ValueError('Reference ablation changed video')
    elif [r['file']['sha256'] for r in manifest['references']]!=[r['file']['sha256'] for r in original['references']]:raise ValueError('Video ablation changed references')
    board=Image.new('RGB',(240*len(manifest['references']),264),(28,32,38));draw=ImageDraw.Draw(board)
    for j,item in enumerate(manifest['references']):
        board.paste(Image.open(verify(item['file'])).resize((240,240)),(j*240,24));draw.text((j*240+4,4),f'Image {j+1} {item["entity"]}',fill='white')
    board.save(out/'appearance_contact.jpg');write_json(out/'manifest.json',manifest)
    write_json(out/'ablation_gate.json',{'status':'visual_review_required','parent_acceptance':reference(parent/'acceptance.json'),'geometry_unchanged':True,'conditioning_ablation':details,'training_accepted':False})
    print('ABLATION READY FOR VISUAL REVIEW',a.mode,out,flush=True)


if __name__=='__main__':main()
