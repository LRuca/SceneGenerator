"""Per-frame source-positive inequalities, with hard forward visibility.

The support and denominator match the independent width160 visibility audit.
Soft compositing supplies a straight-through gradient only; it never supplies
the reported fraction. Every applicable frame/direction has its own multiplier.
"""
import numpy as np
import torch
from PIL import Image

WIDTH=160
MIN_PIXELS=20
MAX_FRACTION=.12


def ordinal_residual(owner_depth, other_depth, evidence, scale):
    """Compare actual overlapping surfaces on source-owned rays."""
    overlap = evidence & torch.isfinite(owner_depth) & torch.isfinite(other_depth)
    owner = torch.where(overlap, owner_depth, 0.)
    other = torch.where(overlap, other_depth, 0.)
    gap = torch.relu((owner-other)/scale+.005)
    return (gap * (gap + .05) * overlap).sum() / evidence.sum().clamp_min(1)


def compile_constraints(scene,bundle,entity_masks,ids,device):
    from .storage import verify,read_json
    from .geometry import rays
    n,H,W=bundle['depth'].shape;h=round(WIDTH*H/W)
    A=np.array([[WIDTH/W,0,(WIDTH/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    origins=[];directions=[]
    for t in range(n):
        origin,ray=rays(A@bundle['K'][t],bundle['c2w'][t],h,WIDTH)
        origins.append(origin);directions.append(ray)
    resize=lambda masks:np.array([np.asarray(Image.fromarray(mask).resize((WIDTH,h),Image.Resampling.NEAREST),bool).ravel() for mask in masks])
    boolean=lambda x:torch.as_tensor(x,dtype=torch.bool,device=device)
    parts={};entities={};index=0
    for entity in scene['entities']:
        entities[entity['id']]=entity
        for part in entity['parts']:
            if part['kind'] not in ('box','plane','sphere'):
                raise ValueError('Source-positive constraints require analytic box/slab/sphere parts')
            parts[entity['id']+'/'+part['id']]=index;index+=1
    constraints=[];bindings={}
    for relation in scene.get('relations',[]):
        if relation.get('relation')!='occludes':continue
        front,back=relation['subject'],relation['object']
        foreground=[value for key,value in parts.items() if key.split('/',1)[0]==front]
        source_front=resize(entity_masks[ids.index(front)])
        gate=np.zeros(n,bool);frames=relation.get('frames',list(range(n)))
        if any(not isinstance(t,int) or not 0<=t<n for t in frames):raise ValueError('Invalid visibility frame declaration')
        gate[frames]=True
        for component,binding in entities[back].get('component_observations',{}).items():
            doc=read_json(verify(binding['manifest']))
            if doc['geometry_manifest']!=scene['geometry_manifest'] or doc['data']!=binding['data']:
                raise ValueError('Cross-source visibility observation')
            with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
            if mask.shape!=(n,H,W):raise ValueError('Visibility source timeline differs')
            key=back+'/'+component
            constraints.append(dict(foreground=front,component=key,front_indices=foreground,back_index=parts[key],
                source_front=boolean(source_front),source_back=boolean(resize(mask)),frames=boolean(gate)))
            bindings[key]=binding
    if not constraints:raise ValueError('No declared observed source-positive visibility constraints')
    f=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
    return dict(constraints=constraints,origin=f(origins)[:,None,:],directions=f(directions),
                bindings=bindings,width=WIDTH,height=h,part_order=list(parts))


def measure(constraints,hard_depths,soft_visible):
    """Exact forward inequalities; detached evidence regions cannot shrink by gradient."""
    depth=torch.stack(hard_depths);soft=torch.stack(soft_visible)
    nearest,owner=depth.min(0);owner=torch.where(nearest<1e5,owner,torch.full_like(owner,-1))
    values=[];knowns=[];rows=[]
    for constraint in constraints:
        front=constraint['source_front'];back=constraint['source_back'];index=constraint['back_index']
        amodal=(depth[index]<1e5).detach();ambiguity=front&back
        actual_front=torch.zeros_like(front)
        for j in constraint['front_indices']:actual_front|=owner==j
        soft_front=soft[constraint['front_indices']].sum(0).clamp(0,1)
        for direction,region,wrong,approximate in [
            ('background_visible',back&~front&amodal,actual_front,soft_front),
            ('foreground_excludes_background',front&~back&amodal,owner==index,soft[index])]:
            region=region.detach();count=region.sum(-1);known=(count>=MIN_PIXELS)&constraint['frames']
            exact=(wrong&region).sum(-1).to(soft.dtype)/count.clamp_min(1)
            surrogate=(approximate*region).sum(-1)/count.clamp_min(1)
            fraction=exact+(surrogate-surrogate.detach())
            values.append(torch.where(known,fraction-MAX_FRACTION,torch.zeros_like(fraction)))
            knowns.append(known)
            rows.append(dict(foreground=constraint['foreground'],component=constraint['component'],direction=direction,
                             count=count,wrong=(wrong&region).sum(-1),fraction=exact,known=known,
                             ambiguity=ambiguity.sum(-1)))
    return torch.cat(values),torch.cat(knowns),rows


class InequalityDual:
    """Unit-penalty primal/dual updates; no manually chosen per-case multiplier."""
    def __init__(self):self.value=None

    def penalty(self,g,known):
        if self.value is None:self.value=torch.zeros_like(g)
        active=torch.where(known,self.value,torch.zeros_like(self.value))
        return .5*((active+g).clamp_min(0).square()-active.square()).sum()

    def update(self,g,known):
        with torch.no_grad():
            self.value=torch.where(known,(self.value+g.detach()).clamp_min(0),torch.zeros_like(g))


def checkpoint_key(g,known,objective):
    violation=torch.where(known,g.detach().clamp_min(0),torch.zeros_like(g))
    maximum=float(violation.max());total=float(violation.sum())
    return (0,float(objective)) if maximum==0 else (1,maximum,total,float(objective))


def report(rows):
    result=[]
    for row in rows:
        for t in range(len(row['count'])):
            known=bool(row['known'][t]);fraction=int(row['wrong'][t])/max(int(row['count'][t]),1)
            result.append(dict(frame=t,foreground=row['foreground'],component=row['component'],direction=row['direction'],
                evidence_pixels=int(row['count'][t]),wrong_pixels=int(row['wrong'][t]),fraction=fraction,known=known,
                source_ambiguity_pixels=int(row['ambiguity'][t]),passed=not known or fraction<=MAX_FRACTION))
    return dict(passed=all(r['passed'] for r in result),rows=result,width=WIDTH,minimum_evidence_pixels=MIN_PIXELS,
                max_fraction=MAX_FRACTION,known_rows=sum(r['known'] for r in result),
                method='Hard current forward labels and detached source-positive evidence; straight-through soft visibility gradients; independent final renderer remains required.')


def source_occlusion_counts(frame):
    """Read the witnessed pair overlap and visible first-hit ownership."""
    overlap = frame.get('source_region_overlap', frame.get('projected_overlap', 0))
    pair_front = frame.get('source_region_subject_in_front', frame.get('subject_in_front', 0))
    return overlap, frame.get('source_region_subject_visible', pair_front)
