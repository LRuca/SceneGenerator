"""Independent consistency audit of declared box-on-slab support.

No correction or physical-ground-truth claim. Reject unknown adapters; report
contact relative to child extent, including finite support footprint overlap.
"""
import argparse
import numpy as np
from scipy.spatial import ConvexHull
from .geometry import scene_parts
from .storage import reference,write_json
from .scene import load_scene

CORNERS=np.array(np.meshgrid(*[[-.5,.5]]*3)).reshape(3,-1).T


def footprint_intersects(points):
    """Clip a convex contact footprint against a slab's canonical top rectangle."""
    p=np.unique(np.asarray(points,float),axis=0)
    if len(p)>2 and np.linalg.matrix_rank(p-p[0])==2:p=p[ConvexHull(p).vertices]
    for axis,sign,bound in [(0,1,.5),(0,-1,.5),(1,1,.5),(1,-1,.5)]:
        if not len(p):return False
        result=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            da=bound-sign*a[axis];db=bound-sign*b[axis];ina=da>=-1e-9;inb=db>=-1e-9
            if ina:result.append(a)
            if ina!=inb:result.append(a+(b-a)*da/(da-db))
        p=np.asarray(result)
    return bool(len(p))


def evaluate(scene,relative_gap_limit=.05):
    entities={e['id']:e for e in scene['entities']};n=len(scene['entities'][0]['renderable']);rows=[];issues=[]
    declared=[r for r in scene.get('relations',[]) if r.get('relation')=='supported_by']
    for relation in declared:
        child=relation['subject'];parent=relation['object'];failure=None;observations=[]
        if child not in entities or parent not in entities:failure='missing_relation_entity'
        elif entities[parent].get('initialization',{}).get('representation')!='horizontal_surface':failure='unsupported_support_representation'
        if failure is None:
            for t in range(n):
                parts=scene_parts(scene,t);cp=[p for p in parts if p['entity_id']==child];pp=[p for p in parts if p['entity_id']==parent]
                if not cp or len(pp)!=1 or any(p['kind'] not in ('box','plane') for p in cp+pp):failure='unsupported_or_missing_contact_geometry';break
                slab=np.asarray(pp[0]['canonical_to_world']);inv=np.linalg.inv(slab)
                normal=inv[:3,:3].T@np.array([0.,1.,0.]);normal/=np.linalg.norm(normal)
                top=slab[:3,3]+slab[:3,:3]@np.array([0.,.5,0.])
                vertices=[]
                for part in cp:
                    matrix=np.asarray(part['canonical_to_world']);vertices.append(CORNERS@matrix[:3,:3].T+matrix[:3,3])
                v=np.concatenate(vertices);height=(v-top)@normal;extent=float(np.ptp(height))
                if extent<=1e-9:failure='degenerate_subject_extent';break
                gap=float(height.min());relative_gap=gap/extent
                contact=v[height<=height.min()+relative_gap_limit*extent]
                local=contact@inv[:3,:3].T+inv[:3,3]
                overlap=footprint_intersects(local[:,[0,2]])
                observations.append({'frame':t,'signed_contact_gap':gap,'subject_normal_extent':extent,'relative_gap':relative_gap,'finite_support_overlap':overlap})
        bad_gap=[r['frame'] for r in observations if abs(r['relative_gap'])>relative_gap_limit]
        outside=[r['frame'] for r in observations if not r['finite_support_overlap']]
        passed=failure is None and len(observations)==n and not bad_gap and not outside
        record={'subject':child,'object':parent,'passed':passed,'status':'unresolved' if failure else 'passed' if passed else 'rejected','unresolved_reason':failure,'contact_gap_failed_frames':bad_gap,'outside_support_frames':outside,'max_abs_relative_gap':max((abs(r['relative_gap']) for r in observations),default=None),'frames':observations}
        rows.append(record)
        if not passed:issues.append({'entity':child,'other':parent,'issue':'declared_support_inconsistent','status':record['status'],'unresolved_reason':failure,'contact_gap_failed_frames':bad_gap,'outside_support_frames':outside})
    return {'passed':not issues,'declared_relations':len(declared),'relative_gap_limit':relative_gap_limit,'relations':rows,'issues':issues,'scope':'Self-consistency of represented boxes and observed horizontal slabs, not source contact truth or a dynamics simulation. Unknown geometry remains unresolved.'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    scene,_,_=load_scene(a.scene);report=evaluate(scene);report['scene']=reference(a.scene);report['code']=reference(__file__)
    write_json(a.out,report);print('SUPPORT RELATIONS',report['passed'],report['declared_relations'],flush=True)


if __name__=='__main__':main()
