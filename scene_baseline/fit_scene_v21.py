"""Generic scene fitter with shared articulated states and pixel ownership. V3 retained unchanged."""
from .representation_v21 import PrimitiveState
import copy,time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from .scene import load_scene,load_observations,validate_scene
from .storage import reference,verify,new_run,write_json,read_json

def _intersection(o,d,kind):
    # o,d: T,S,3 in canonical primitive coordinates. Ray parameter remains camera-Z.
    eps=1e-8
    safe=torch.where(d.abs()>eps,d,torch.where(d>=0,eps,-eps))
    a=(-.5-o)/safe;b=(.5-o)/safe
    near=torch.minimum(a,b);far=torch.maximum(a,b)
    invalid=(d.abs()<eps)&(o.abs()>.5)
    if kind in ("box","plane"):
        lo=near.max(-1).values;hi=far.min(-1).values;valid=~invalid.any(-1)
    else:
        axes=[0,1,2] if kind=="sphere" else [0,2]
        qa=d[...,axes].square().sum(-1);qb=2*(o[...,axes]*d[...,axes]).sum(-1)
        qc=o[...,axes].square().sum(-1)-.25
        if kind=="cone":
            radius=.25-.5*o[...,1];slope=-.5*d[...,1]
            qa=qa-slope.square();qb=qb-2*radius*slope;qc=o[...,[0,2]].square().sum(-1)-radius.square()
        disc=qb.square()-4*qa*qc
        root=torch.sqrt(disc.clamp_min(1e-12));den=2*torch.where(qa.abs()>eps,qa,torch.full_like(qa,eps))
        r1=(-qb-root)/den;r2=(-qb+root)/den
        low=torch.minimum(r1,r2);high=torch.maximum(r1,r2)
        if kind=="sphere":
            lo=low;hi=high;valid=disc>=0
        else:
            lo=near[...,1];hi=far[...,1];valid=~invalid[...,1]
            positive=qa>eps
            lo=torch.where(positive,torch.maximum(lo,low),lo)
            hi=torch.where(positive,torch.minimum(hi,high),hi)
            valid=valid&~(positive&(disc<0))
            linear=(qa.abs()<=eps)&(qb.abs()>eps)
            bound=-qc/torch.where(qb.abs()>eps,qb,torch.full_like(qb,eps))
            lo=torch.where(linear&(qb<0),torch.maximum(lo,bound),lo)
            hi=torch.where(linear&(qb>0),torch.minimum(hi,bound),hi)
            valid=valid&~((qa.abs()<=eps)&(qb.abs()<=eps)&(qc>0))
            negative=(qa<-eps)&(disc>=0);left=negative&(lo<low)
            hi=torch.where(left,torch.minimum(hi,low),hi)
            lo=torch.where(negative&~left,torch.maximum(lo,high),lo)
    lo=lo.clamp_min(0.)
    hit=valid&(hi>lo+1e-6)&(lo>1e-5)
    return torch.where(hit,lo,torch.full_like(lo,1e6))

def _surface_distance(q,kind):
    if kind in ("box","plane"):
        a=q.abs()-.5
        return torch.linalg.norm(a.clamp_min(0),dim=-1)+torch.minimum(a.max(-1).values,torch.zeros_like(a[...,0]))
    if kind=="sphere":return torch.linalg.norm(q,dim=-1)-.5
    radial=torch.linalg.norm(q[...,[0,2]],dim=-1)
    if kind=="cylinder":
        a=torch.stack([radial-.5,q[...,1].abs()-.5],dim=-1)
        return torch.linalg.norm(a.clamp_min(0),dim=-1)+torch.minimum(a.max(-1).values,torch.zeros_like(radial))
    lateral=(radial-(.25-.5*q[...,1])).abs()/np.sqrt(1.25)
    return torch.minimum(lateral,(q[...,1]+.5).abs())+torch.relu(q[...,1].abs()-.5)

def fit(initial_scene,out,steps=160,resolution=48,device="cpu",lr=.015,entity_ids=None,
        surface_mode="first_hit",scan_entity=None,audit_only=False,term_weights=None,optimize_parts=False,joint_visibility=False,enforce_support_contacts=False,
        source_positive_constraints=False):
    if surface_mode not in ("sdf","first_hit","visible_faces"):raise ValueError("Unknown surface mode")
    if source_positive_constraints and not joint_visibility:raise ValueError('Source-positive constraints require joint visibility')
    if not 1<=steps<=10000 or not 8<=resolution<=256 or not 0<lr<1:raise ValueError("Invalid fit budget")
    torch.set_num_threads(8)
    scene,m,a=load_scene(initial_scene)
    all_ids={e["id"] for e in scene["entities"]}
    selected=all_ids if entity_ids is None else set(entity_ids)
    if not selected or not selected<=all_ids:raise ValueError("Unknown or empty optimization entity selection")
    if surface_mode=="visible_faces":
        unsupported=[e["id"] for e in scene["entities"] if e["id"] in selected and any(p["kind"] not in ("box","plane") for p in e["parts"])]
        if unsupported:raise ValueError("Visible-face fitting currently supports box/slab proxies only: "+str(unsupported))
    _,_,h,md,masks,ids=load_observations(verify(scene["geometry_manifest"]),verify(scene["hypothesis"]),verify(scene["masks_manifest"]))
    if {e["id"] for e in scene["entities"]}-set(ids):raise ValueError("Scene has unmasked identities")
    n,H,W=a["depth"].shape;rh=min(resolution,H);rw=max(8,round(W/H*rh))
    yy=np.minimum(((np.arange(rh)+.5)*H/rh).astype(int),H-1)
    xx=np.minimum(((np.arange(rw)+.5)*W/rw).astype(int),W-1)
    vv,uu=np.meshgrid(yy,xx,indexing="ij")
    pix=np.column_stack([uu.ravel(),vv.ravel(),np.ones(rh*rw)])
    f=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
    depth=f(a["depth"][:,vv,uu].reshape(n,-1));confidence=f(a["confidence"][:,vv,uu].reshape(n,-1))
    confidence=(confidence/confidence.median().clamp_min(1e-6)).clamp(.1,4)
    local=np.einsum("sj,nkj->nsk",pix,np.linalg.inv(a["K"]))
    dirs=f(np.einsum("nsj,nkj->nsk",local,a["c2w"][:,:3,:3]))
    origin=f(a["c2w"][:,:3,3])[:,None,:];points=origin+dirs*depth[...,None]
    sampled=masks[:,:,vv,uu].reshape(len(ids),n,-1)
    ambiguous=sampled.sum(0)>1
    known=f(sampled.any(0)&~ambiguous)
    world_scale=float(np.median(a["depth"]))
    w2c=f(np.linalg.inv(a["c2w"]));K=f(a["K"])
    from .support_contact import contact_constraints,project_translation
    contact_ids={r['subject'] for r in scene.get('relations',[]) if r.get('relation')=='supported_by' and r['subject'] in selected}
    tangent_support=scene.get('support_contact_policy',{}).get('kind')=='continuous_rigid_contact'
    contacts=contact_constraints(scene,contact_ids,optimized=selected,allow_rigid_tangent_motion=tangent_support) if enforce_support_contacts else {}
    params=[];nodes=[]
    for e in scene["entities"]:
        pose=np.asarray(e["entity_to_world"])
        anchor_mode=e.get('fit_constraints',{}).get('root_translation_mode')=='anchor_ray'
        if np.allclose(pose,pose[0],atol=1e-7) and not anchor_mode:pose=pose[:1]
        from .anchor_ray import prepare as prepare_anchor_ray
        anchor_ray=prepare_anchor_ray(e,pose,a['c2w'],device,optimize_parts)
        if anchor_ray is not None and e['id'] in contacts:raise ValueError('Anchor-ray and exact support root constraints need a joint parameterization')
        N=len(pose)
        center=torch.nn.Parameter(f(pose[:,:3,3]));yaw=torch.nn.Parameter(torch.zeros(N,device=device))
        logscale=torch.nn.Parameter(torch.zeros(1,device=device))
        plane=all(p["kind"]=="plane" for p in e["parts"])
        scale_free=f([0.] if plane else [1.])
        if e["id"] in selected:
            if e.get("fit_constraints",{}).get("lock_root",False):center.requires_grad_(False)
            else:params.append(center)
            if e.get("fit_constraints",{}).get("lock_shape",False):logscale.requires_grad_(False)
            else:params.append(logscale)
            if e.get("fit_constraints",{}).get("lock_yaw",False):yaw.requires_grad_(False)
            else:params.append(yaw)
        else:
            for parameter in [center,yaw,logscale]:parameter.requires_grad_(False)
        state=PrimitiveState(e,n,device,optimize=e["id"] in selected,optimize_parts=optimize_parts)
        params.extend(p for p in state.parameters() if p.requires_grad)
        base=f(pose[:,:3,:3]);mask=f(sampled[ids.index(e["id"])]&~ambiguous)
        sdf=np.stack([distance_transform_edt(~x.reshape(rh,rw)) for x in sampled[ids.index(e["id"])]])
        from .geometry import unit_mesh
        parts=[]
        for p in e["parts"]:
            mat=f(p["canonical_to_entity"]);mesh=unit_mesh("box" if p["kind"]=="plane" else p["kind"])[0]
            if p["kind"] in ("box","plane"):
                grid=np.linspace(-.5,.5,5);cloud=[]
                for ax in range(3):
                    for sign in [-.5,.5]:
                        q=np.zeros((25,3));q[:,ax]=sign;q[:,[k for k in range(3) if k!=ax]]=np.array(np.meshgrid(grid,grid)).reshape(2,-1).T;cloud.extend(q)
                mesh=np.asarray(cloud)
            else:mesh=mesh[::max(1,int(np.ceil(len(mesh)/150)))]
            part_record={"source":p,"matrix":mat,"samples":f(mesh)}
            binding=e.get("component_observations",{}).get(p["id"])
            if binding:
                doc=read_json(verify(binding["manifest"]))
                if doc["geometry_manifest"]!=scene["geometry_manifest"] or doc["data"]!=binding["data"]:raise ValueError("Component observation from another source")
                with np.load(verify(binding["data"])) as zz:cm=zz["masks"][zz["ids"].tolist().index(binding["candidate"])]
                cm=cm&masks[ids.index(e["id"])];cm=cm[:,vv,uu].reshape(n,-1)
                foreground=np.zeros_like(cm)
                for relation in scene.get("relations",[]):
                    if relation.get("relation")=="occludes" and relation.get("object")==e["id"]:
                        foreground|=sampled[ids.index(relation["subject"])]
                allowed=cm|foreground
                part_record["allowed_sdf"]=f(np.stack([distance_transform_edt(~row.reshape(rh,rw)) for row in allowed]))[:,None]
                # Empty segmentation alone is not proof of absence: constrain only
                # frames with a visible component or declared observed occluder.
                part_record["allowed_available"]=f(allowed.any(-1))[:,None]
                part_record["observation_mask"]=f(cm)
                part_record["observation_sdf"]=f(np.stack([distance_transform_edt(~row.reshape(rh,rw)) for row in cm]))[:,None]
            parts.append(part_record)
        nodes.append({"entity":e,"center":center,"center0":center.detach().clone(),"yaw":yaw,"logscale":logscale,
            "base":base,"mask":mask,"sdf":f(sdf)[:,None],"parts":parts,"state":state,"scale_free":scale_free,"anchor_ray":anchor_ray,
            "renderable":f(e["renderable"]),"mask_available":f(sampled[ids.index(e["id"])].any(-1))})
    from .pose_seed_v19 import seed_pose
    pose_seeds=seed_pose(nodes,K,w2c,H,W,uu,vv)
    constraint_data=None
    if source_positive_constraints:
        from .source_visibility_constraints import compile_constraints,InequalityDual
        constraint_data=compile_constraints(scene,a,masks,ids,device);constraint_dual=InequalityDual()
    nodes_by_id={node["entity"]["id"]:node for node in nodes}
    def transform(node):
        y=node["yaw"];c=torch.cos(y);s=torch.sin(y);z=torch.zeros_like(y);one=torch.ones_like(y)
        ry=torch.stack([c,z,s,z,one,z,-s,z,c],dim=-1).reshape(-1,3,3)
        R=node["base"]@ry;C=node["center"]
        if node['entity'].get('fit_constraints',{}).get('root_translation_mode')=='support_normal':
            normal=f(scene['ground_normal']);delta=C-node['center0']
            C=node['center0']+(delta*normal).sum(-1,keepdim=True)*normal
        if node['anchor_ray'] is not None:
            from .anchor_ray import project as project_anchor_ray
            C=project_anchor_ray(C,node['center0'],node['anchor_ray'])
        contact=contacts.get(node["entity"]["id"])
        if contact is not None:
            normal=f(contact['normal']);parent=nodes_by_id[contact['parent']]
            parent_height_delta=((parent['center']-parent['center0'])*normal).sum(-1)
            C=project_translation(C,normal,contact["root_height"]+parent_height_delta)
        if len(C)==1:R=R.expand(n,-1,-1);C=C.expand(n,-1)
        scale=torch.exp(node["logscale"]*node["scale_free"])
        return R,C,scale
    def loss_value():
        total_surface=torch.zeros((),device=device);total_sil=torch.zeros_like(total_surface)
        total_landmark=torch.zeros_like(total_surface);coverage_loss=torch.zeros_like(total_surface);component_loss=torch.zeros_like(total_surface)
        soft_alphas=[];soft_depths=[];component_targets=[];partial_targets=[];full_targets=[]
        constraint_depths=[];constraint_alphas=[];constraint_soft_depths=[]
        predicted=[];free=torch.zeros_like(total_surface);owned_diagnostic=torch.zeros_like(total_surface)
        per_entity={};ownership_logits=[];entity_masks=[]
        for node in nodes:
            node_part_start=len(soft_alphas)
            R,C,scale=transform(node);part_depth=[];part_sdf=[];part_visible=[];image_samples=[]
            lm=node["entity"].get("landmarks")
            if lm is not None:
                lp=f(lm["entity_points"]);target_uv=f(lm["image_points"]);valid=f(lm["valid"])
                world=torch.einsum("nij,pj->npi",R,lp*scale)+C[:,None,:]
                cam=torch.einsum("nij,npj->npi",w2c[:,:3,:3],world)+w2c[:,:3,3][:,None,:]
                pix=torch.einsum("nij,npj->npi",K,cam)
                uv=pix[...,:2]/cam[...,2:].clamp_min(1e-5)
                rel=(uv-target_uv)/max(H,W)
                error=torch.sqrt(rel.square().sum(-1)+1e-6)-.001
                total_landmark=total_landmark+float(lm.get("weight",8.))*(error*valid).sum()/valid.sum().clamp_min(1)

            local_matrices=node["state"].local()
            for part_index,part in enumerate(node["parts"]):
                mat=local_matrices[:,part_index];linear=scale*mat[:,:3,:3]
                shift=(R@(scale*mat[:,:3,3])[:,:,None]).squeeze(-1)+C
                full=R@linear;inverse=torch.linalg.inv(full)
                o=torch.einsum("nij,nsj->nsi",inverse,origin-shift[:,None,:])
                d=torch.einsum("nij,nsj->nsi",inverse,dirs)
                dp=_intersection(o,d,part["source"]["kind"])
                dp=torch.where(node["renderable"][:,None]>0,dp,torch.full_like(dp,1e6))
                part_depth.append(dp)
                if constraint_data is not None:
                    co=torch.einsum('nij,nsj->nsi',inverse,constraint_data['origin']-shift[:,None,:])
                    cd=torch.einsum('nij,nsj->nsi',inverse,constraint_data['directions'])
                    hard=_intersection(co,cd,part['source']['kind'])
                    hard=torch.where(node['renderable'][:,None]>0,hard,torch.full_like(hard,1e6))
                    from .joint_visibility_v20 import soft_hit
                    alpha,soft_depth=soft_hit(co,cd,part['source']['kind'],world_scale)
                    constraint_depths.append(hard);constraint_alphas.append(alpha*node['renderable'][:,None]);constraint_soft_depths.append(soft_depth)
                if joint_visibility:
                    from .joint_visibility_v20 import soft_hit
                    sa,sz=soft_hit(o,d,part["source"]["kind"],world_scale)
                    soft_alphas.append(sa*node["renderable"][:,None]);soft_depths.append(sz)
                    if "observation_mask" in part:component_targets.append((len(soft_alphas)-1,part["observation_mask"]))
                q=torch.einsum("nij,nsj->nsi",inverse,points-shift[:,None,:])
                # Canonical distance -> approximate world scale; robust to gross depth outliers.
                axis_lengths=torch.linalg.norm(full,dim=1)
                if part["source"]["kind"] in ("box","plane"):
                    delta=(q.abs()-.5)*axis_lengths[:,None,:]
                    signed=torch.linalg.norm(delta.clamp_min(0),dim=-1)+torch.minimum(delta.max(-1).values,torch.zeros_like(delta[...,0]))
                else:
                    signed=_surface_distance(q,part["source"]["kind"])*axis_lengths.min(1).values[:,None]
                part_sdf.append(signed.abs()/world_scale)
                if part["source"]["kind"] in ("box","plane"):
                    # A convex box face is visible only from the outside of its supporting plane.
                    face_distances=[]
                    for ax in range(3):
                        side=torch.where(o[...,ax]>=0,torch.ones_like(o[...,ax]),-torch.ones_like(o[...,ax]))
                        visible_face=o[...,ax].abs()>.5
                        components=[]
                        for k in range(3):
                            dface=(q[...,k]-side*.5) if k==ax else torch.relu(q[...,k].abs()-.5)
                            components.append(dface*axis_lengths[:,None,k])
                        distance=torch.sqrt(torch.stack(components,-1).square().sum(-1)+1e-12)/world_scale
                        face_distances.append(torch.where(visible_face,distance,torch.full_like(distance,1e3)))
                    part_visible.append(torch.stack(face_distances).min(0).values)
                else:
                    # Explicit capability limit: visible-face correction currently handles boxes/slabs.
                    part_visible.append(signed.abs()/world_scale)
                surface=torch.einsum("nij,pj->npi",full,part["samples"])+shift[:,None,:]
                cam=torch.einsum("nij,npj->npi",w2c[:,:3,:3],surface)+w2c[:,:3,3][:,None,:]
                projected=torch.einsum("nij,npj->npi",K,cam)
                uv=projected[...,:2]/cam[...,2:].clamp_min(1e-5)
                image_samples.append(uv/max(H,W))
                if "observation_mask" in part:
                    cm=part["observation_mask"];target=f(np.column_stack([uu.ravel(),vv.ravel()])/max(H,W))[None].expand(n,-1,-1)
                    nearest=torch.cdist(target,uv/max(H,W)).min(-1).values
                    component_loss+=(nearest*cm).sum()/cm.sum().clamp_min(1)
                    cg=torch.stack([2*(uv[...,0]+.5)/W-1,2*(uv[...,1]+.5)/H-1],-1)[:,None]
                    outside=F.grid_sample(part["allowed_sdf"],cg,align_corners=False,padding_mode="border")[:,0,0]/max(rh,rw)
                    usable=part["allowed_available"]*(cam[...,2]>0)*(cg[:,0].abs().max(-1).values<1)
                    component_loss+=(outside*usable).sum()/usable.sum().clamp_min(1)
                grid=torch.stack([2*(uv[...,0]+.5)/W-1,2*(uv[...,1]+.5)/H-1],-1)[:,None]
                distance=F.grid_sample(node["sdf"],grid,align_corners=False,padding_mode="border")[:,0,0]
                visible_depth=F.grid_sample(depth.reshape(n,1,rh,rw),grid,align_corners=False,padding_mode="border")[:,0,0]
                visible=((cam[...,2]>0)&(cam[...,2]<=visible_depth*1.05)&(grid[:,0].abs().max(-1).values<1)).float()
                visible=visible*node["renderable"][:,None]*node["mask_available"][:,None]
                if node["state"].mode!="two_hinge_human":
                    total_sil=total_sil+((distance/max(rh,rw))*visible).sum()/visible.sum().clamp_min(1)
            if joint_visibility and node['entity'].get('observation_contract',{}).get('silhouette_mode')=='partial':
                partial_targets.append((list(range(node_part_start,len(soft_alphas))),node['mask']))
            elif joint_visibility:
                # Whole rigid entities and their support participate in the same
                # visible-mask objective as observed articulated components.
                full_targets.append((list(range(node_part_start,len(soft_alphas))),node['mask']))
            ed=torch.stack(part_depth).min(0).values;predicted.append(ed)
            if node["state"].mode!="two_hinge_human" and node["entity"].get("observation_contract",{}).get("silhouette_mode","full")!="partial":
                # Target-to-projection term gives uncovered target pixels a gradient.
                # Full object masks are only valid for representations retaining occupancy.
                projected_samples=torch.cat(image_samples,1)
                target_pixels=f(np.column_stack([uu.ravel(),vv.ravel()])/max(H,W))[None].expand(n,-1,-1)
                closest=torch.cdist(target_pixels,projected_samples).min(-1).values
                coverage_loss+=(closest*node["mask"]).sum()/node["mask"].sum().clamp_min(1)
            dist=torch.stack(part_sdf).min(0).values;mask=node["mask"]
            sdf_value=((torch.sqrt(dist.square()+.0004)-.02)*mask*confidence).sum()/(mask*confidence).sum().clamp_min(1)
            entry_error=torch.where(ed<1e5,(ed-depth)/world_scale,torch.ones_like(depth))
            entry_value=((torch.sqrt(entry_error.square()+.0004)-.02)*mask*confidence).sum()/(mask*confidence).sum().clamp_min(1)
            visible_dist=torch.stack(part_visible).min(0).values
            visible_value=((torch.sqrt(visible_dist.square()+.0004)-.02)*mask*confidence).sum()/(mask*confidence).sum().clamp_min(1)
            owned_diagnostic=owned_diagnostic+entry_value
            # Soft ownership keeps a gradient for near misses; observed surface distance
            # attracts uncovered geometry, ray depth penalizes front/back swaps.
            proximity=torch.stack(part_sdf).min(0).values
            soft_depth=torch.where(ed<1e5,(ed-depth)/world_scale,proximity+.05)
            ownership_logits.append(-soft_depth/.025-proximity/.04)
            entity_masks.append(mask)
            if node["state"].mode=="two_hinge_human":
                # Only already covered pixels supervise proxy surfaces; full human
                # masks are not a target for omitted arms or detailed gait.
                covered=mask*(ed<1e5).float()
                total_surface+=((torch.sqrt(entry_error.square()+.0004)-.02)*covered*confidence).sum()/(covered*confidence).sum().clamp_min(1)
            else:
                total_surface=total_surface+{"sdf":sdf_value,"first_hit":entry_value+.3*sdf_value,"visible_faces":visible_value}[surface_mode]
            per_entity[node["entity"]["id"]]={"sdf":sdf_value,"first_hit":entry_value,"visible_faces":visible_value,
                "mask_pixels":mask.sum(),"hit_fraction":((ed<1e5).float()*mask).sum()/mask.sum().clamp_min(1)}
            other=(1-mask)*known;hit=(ed<1e5).float()
            free=free+(torch.relu((depth-ed)/depth-.04)*other*hit).sum()/other.sum().clamp_min(1)
        visibility_loss=torch.zeros((),device=device)
        if joint_visibility:
            from .joint_visibility_v20 import visible_layers,mask_loss
            visible=visible_layers(soft_alphas,soft_depths,world_scale)
            for index,target in component_targets:visibility_loss+=mask_loss(visible[index],target)
            full_valid=f(~ambiguous)
            # Fine human limbs omitted by the representation cannot supervise a
            # rigid proxy's visible boundary. Represented human pixels remain.
            for j,node in enumerate(nodes):
                if node['entity'].get('observation_contract',{}).get('silhouette_mode')=='partial':
                    omitted=(node['mask']>0)&(predicted[j]>=1e5)
                    full_valid=full_valid*(~omitted).float()
            for indices,target in full_targets:
                occupancy=torch.stack([visible[i] for i in indices]).sum(0).clamp(0,1)
                visibility_loss+=mask_loss(occupancy,target,valid=full_valid)
            for indices,target in partial_targets:
                occupancy=torch.stack([visible[i] for i in indices]).sum(0).clamp(0,1)
                # Omitted limbs impose no coverage target, but visible proxy
                # body cannot occupy observed non-human pixels.
                excess=(occupancy*(1-target)).sum(-1)/occupancy.sum(-1).clamp_min(1.)
                visibility_loss+=.15*excess.mean()
        order_loss=torch.zeros((),device=device)
        node_index={node["entity"]["id"]:j for j,node in enumerate(nodes)}
        for relation in scene.get("relations",[]):
            if relation.get("relation")!="occludes":continue
            si=node_index.get(relation.get("subject"));oi=node_index.get(relation.get("object"))
            if si is None or oi is None:continue
            # Relation applies only where the observed foreground subject is visible
            # and both geometries project. Never compare whole-object center depths.
            front_depth,back_depth=predicted[si],predicted[oi]
            valid=nodes[si]["mask"]*(front_depth<1e5)*(back_depth<1e5)
            if "frames" in relation:
                frame_gate=torch.zeros(n,device=device);frame_gate[relation["frames"]]=1;valid*=frame_gate[:,None]
            order_loss+=(torch.relu((front_depth-back_depth)/world_scale+.002)*valid).sum()/valid.sum().clamp_min(1)
        rendered=torch.stack(predicted).min(0).values
        hit=(rendered<1e5).float();rel=torch.where(hit>0,(rendered-depth)/depth,torch.ones_like(depth))
        robust=torch.sqrt(rel.square()+.0025)-.05
        depth_loss=(robust*known*confidence).sum()/(known*confidence).sum().clamp_min(1)
        shape=sum((node["logscale"]*node["scale_free"]).square().mean() for node in nodes)
        joint_prior=sum(node["state"].regularization() for node in nodes)
        logits=torch.stack(ownership_logits,dim=-1);targets=torch.stack(entity_masks,dim=-1)
        eligible=targets.sum(-1)>0
        # Omitted fine human limbs must not force full-mask occupancy.
        for j,node in enumerate(nodes):
            if node["state"].mode=="two_hinge_human":eligible&=~(targets[...,j]>0)
        ce=-(torch.log_softmax(logits,dim=-1)*targets).sum(-1)
        ownership=(ce*eligible).sum()/eligible.sum().clamp_min(1)
        motion=torch.zeros((),device=device)
        for node in nodes:
            if node["center"].shape[0]>=3:
                dt=f(np.diff(a["times_s"]))[:,None]
                vel=torch.diff(node["center"],dim=0)/dt
                acc=torch.diff(vel,dim=0)/world_scale
                motion=motion+(torch.sqrt(acc.square()+.25)-.5).mean()
                motion=motion+.1*torch.diff(node["yaw"],n=2).square().mean()
        support=torch.zeros((),device=device);by_id={node["entity"]["id"]:node for node in nodes}
        up=f(scene["ground_normal"])
        for r in scene.get("relations",[]):
            if r.get("relation")!="supported_by" or r.get("subject") not in by_id or r.get("object") not in by_id:continue
            child,parent=by_id[r["subject"]],by_id[r["object"]]
            R,C,scale=transform(child);_,P,_=transform(parent)
            min_heights=[]
            child_matrices=child["state"].local()
            for part_index,part in enumerate(child["parts"]):
                mat=child_matrices[:,part_index]
                local=(torch.einsum("pj,nkj->npk",part["samples"],mat[:,:3,:3])+mat[:,None,:3,3])*scale
                world=torch.einsum("nij,npj->npi",R,local)+C[:,None,:]
                min_heights.append(((world-P[:,None,:])*up).sum(-1).min(-1).values)
            contact=torch.stack(min_heights).min(0).values/world_scale
            support=support+contact.square().mean()
        pieces={"joint_visibility":visibility_loss,"surface":total_surface,"depth":depth_loss,"silhouette":total_sil,"free_space":free,
            "shape_prior":shape,"motion":motion,"support":support,"landmark":total_landmark,"ownership":ownership,"joint_prior":joint_prior,"coverage":coverage_loss,"depth_order":order_loss,"components":component_loss}
        weights={"joint_visibility":3.,"surface":1.,"depth":1.,"silhouette":.4,"free_space":.5,"shape_prior":.01,"motion":.0001,"support":.3,"landmark":1.,"ownership":.1,"joint_prior":1.,"coverage":4.,"depth_order":1.,"components":8.}
        if term_weights:weights.update(term_weights)
        loss=sum(weights[k]*v for k,v in pieces.items())
        if constraint_data is not None:
            from .source_visibility_constraints import measure
            from .joint_visibility_v20 import visible_layers
            constraint_visible=visible_layers(constraint_alphas,constraint_soft_depths,world_scale)
            g,applicable,rows=measure(constraint_data['constraints'],constraint_depths,constraint_visible)
            loss_value.constraint=(g,applicable,rows)
        loss_value.per_entity=per_entity
        loss_value.weights=weights
        return loss,pieces
    run_dir=new_run(out)
    write_json(run_dir/"pose_seed.json",pose_seeds)
    audit={"surface_mode":surface_mode,"source_scene":reference(initial_scene),"scan":[]}
    if scan_entity:
        node=next(x for x in nodes if x["entity"]["id"]==scan_entity)
        center_base=node["center"].detach().clone()
        direction=f(a["c2w"][0,:3,2])
        extent=max(float(np.linalg.norm(np.asarray(node["parts"][0]["source"]["canonical_to_entity"])[:3,:3],axis=0).max()),1e-4)
        with torch.no_grad():
            for alpha in np.linspace(-.8,.8,65):
                node["center"].copy_(center_base+direction*float(alpha*extent))
                val,terms=loss_value()
                ent=loss_value.per_entity[scan_entity]
                audit["scan"].append({"offset_extent":float(alpha),"offset_world":float(alpha*extent),"loss":float(val),
                    "terms":{k:float(v) for k,v in terms.items()},
                    "entity":{k:float(v) for k,v in ent.items()}})
            node["center"].copy_(center_base)
        val,terms=loss_value();gradients={}
        for key,term in terms.items():
            if term.requires_grad:
                g=torch.autograd.grad(term,node["center"],retain_graph=True,allow_unused=True)[0]
                if g is not None:gradients[key]={"weighted_depth_direction_gradient":float((g*direction).sum()*loss_value.weights[key]),"weight":loss_value.weights[key]}
        audit["gradients"]=gradients
        audit["scan_extent_world"]=extent
        audit["scan_direction"]="camera0 +Z; all other parameters fixed"
    write_json(run_dir/"audit.json",audit)
    if audit_only:return audit
    optimizer=torch.optim.Adam(params,lr=lr)
    history=[];start=time.perf_counter();best=None;best_value=float("inf");best_key=None
    for step in range(steps+1):
        optimizer.zero_grad();objective,terms=loss_value();loss=objective
        value=float(objective.detach());key=(value,)
        if constraint_data is not None:
            from .source_visibility_constraints import checkpoint_key
            g,applicable,_=loss_value.constraint
            loss=objective+constraint_dual.penalty(g,applicable)
            key=checkpoint_key(g,applicable,value)
        if not torch.isfinite(loss):raise ValueError("Nonfinite scene fit loss")
        if best_key is None or key<best_key:
            best_key=key;best_value=value;best=[p.detach().clone() for p in params]
        if step%20==0 or step==steps:
            row={"step":step,"loss":value,**{k:float(v.detach()) for k,v in terms.items()}}
            if constraint_data is not None:
                row.update(source_positive_max_violation=float(g.clamp_min(0).max()),source_positive_known=int(applicable.sum()),
                           augmented_objective=float(loss.detach()),dual_max=float(constraint_dual.value.max()))
            history.append(row);print(row,flush=True)
        if step==steps:break
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):raise ValueError("Nonfinite fit gradient")
        torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step()
        with torch.no_grad():
            for node in nodes:
                node["logscale"].clamp_(-.7,.7)
                node["state"].constrain()
        if constraint_data is not None:constraint_dual.update(g,applicable)
    with torch.no_grad():
        for parameter,value in zip(params,best):parameter.copy_(value)
        if constraint_data is not None:
            from .source_visibility_constraints import report as constraint_report
            loss_value();source_constraint_report=constraint_report(loss_value.constraint[2])
    result=copy.deepcopy(scene)
    with torch.no_grad():
        for e,node in zip(result["entities"],nodes):
            if e["id"] not in selected:continue
            R,C,scale=transform(node)
            count=1 if e["motion"]=="static" else n
            poses=np.tile(np.eye(4),(count,1,1));poses[:,:3,:3]=R[:count].cpu().numpy();poses[:,:3,3]=C[:count].cpu().numpy()
            e["entity_to_world"]=poses.tolist()
            if "landmarks" in e:
                e["landmarks"]["entity_points"]=(np.asarray(e["landmarks"]["entity_points"])*scale.cpu().numpy()).tolist()
            node["state"].export(e,float(scale))
            # Updated sampled poses supersede any previous continuous curve.
            e.pop("continuous_motion",None)
    result["generic_fit_v16"]={"case_specific_coordinate_rules":False,"input_initialization_may_be_assisted":True,"part_optimization":optimize_parts,"adapters":{node["entity"]["id"]:{"mode":node["state"].mode,"migration_max_error":node["state"].migration_max_error} for node in nodes}}
    result["stage"]="fitted_candidate_not_validated";result["fit_source"]=reference(initial_scene)
    result["limitations"]+=["silhouette uses projected surface-sample distance, not exact differentiable rasterization",
        "V2 absent-mask silhouette loss gated off; sparse landmark observations retained","VGGT depth and predicted cameras are not ground truth","unknown/ambiguous mask pixels excluded from fit, reported by delivery"]
    validate_scene(result,n)
    write_json(run_dir/"scene.json",result)
    report={"surface_mode":surface_mode,"visibility_capability":"shared per-frame primitive state; first-hit scene depth and soft observed pixel ownership; not a guarantee of true hidden geometry","joint_visibility":joint_visibility,"support_contacts":contacts,"term_weights":term_weights,"history":history,"best_loss":best_value,"steps":steps,"resolution_hw":[rh,rw],"device":device,
        "anchor_ray_priors":{node['entity']['id']:{key:node['anchor_ray'][key] for key in ['part','scope']} for node in nodes if node['anchor_ray'] is not None},
        "optimized_entities":sorted(selected),"frozen_entities":sorted(all_ids-selected),
        "seconds":time.perf_counter()-start,"known_pixel_fraction":float(known.mean().cpu()),"camera_optimized":False,
        "train_protocol":"all selected times; independent heldout evaluation not implemented",
        "inputs":{"scene":reference(initial_scene),"geometry":scene["geometry_manifest"],"masks":scene["masks_manifest"]}}
    if constraint_data is not None:
        source_constraint_report.update(bindings=constraint_data['bindings'],checkpoint_key=list(best_key),
            scene=reference(run_dir/'scene.json'),part_order=constraint_data['part_order'],
            multiplier_policy='One nonnegative dual per frame/direction; unit penalty/update, sum of inequalities; no per-case tuning',
            training_accepted=False)
        write_json(run_dir/'source_visibility_constraints.json',source_constraint_report)
        report['source_positive_constraints']=reference(run_dir/'source_visibility_constraints.json')
    write_json(run_dir/"report.json",report);return report


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--steps',type=int,default=120);ap.add_argument('--resolution',type=int,default=48)
    ap.add_argument('--device',default='cuda');ap.add_argument('--entities',nargs='+');ap.add_argument('--optimize-parts',action='store_true')
    x=ap.parse_args();fit(x.scene,x.out,steps=x.steps,resolution=x.resolution,device=x.device,lr=.002,entity_ids=x.entities,optimize_parts=x.optimize_parts)
