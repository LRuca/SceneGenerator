"""Compile explicit continuous rigid support into existing constrained variables.

Semantic relation -> locked geometry, tangent root path, shared normal support
height. No coordinates, new fitting weights, or fitted-state inheritance.
"""
import copy
import numpy as np
from .storage import read_json,reference,new_run,write_json


def eligible(scene):
    relations=[r for r in scene.get('relations',[]) if r.get('relation')=='supported_by']
    entities={e['id']:e for e in scene['entities']}
    if not relations:return False
    for r in relations:
        if r.get('contact_mode')!='continuous':return False
        child=entities[r['subject']];parent=entities[r['object']]
        if child.get('initialization',{}).get('representation')!='box' or child['motion'] not in ('static','rigid') or child.get('deformation'):return False
        if parent.get('initialization',{}).get('representation')!='horizontal_surface' or parent['motion']!='static':return False
        if any(p['kind'] not in ('box','plane') for e in (child,parent) for p in e['parts']):return False
    return True


def prepare_document(scene):
    if not eligible(scene):raise ValueError('Continuous rigid-support adapter not applicable')
    result=copy.deepcopy(scene);entities={e['id']:e for e in result['entities']}
    selected=set()
    for r in result['relations']:
        if r.get('relation')!='supported_by':continue
        for eid in (r['subject'],r['object']):
            e=entities[eid];poses=np.asarray(e['entity_to_world'])
            if not np.allclose(poses[:,:3,:3],poses[0,:3,:3],atol=1e-7,rtol=0):raise ValueError('Continuous support needs fixed orientation')
            if e.get('fit_constraints',{}).get('lock_root'):raise ValueError('Cannot change an explicitly locked root')
            e.setdefault('fit_constraints',{}).update(lock_shape=True,lock_yaw=True,lock_joint=True)
            selected.add(eid)
        entities[r['object']]['fit_constraints']['root_translation_mode']='support_normal'
    result['support_contact_policy']={'kind':'continuous_rigid_contact','evidence':'Explicit continuous supported_by relations; fixed rigid shapes/orientations; independent source/render/support gates remain required','learned_variables':'Per-frame tangent translations for moving children, constant tangent positions for static children, one shared normal height per support','new_coordinates_or_weights':False}
    return result,sorted(selected)


def prepare(source,out):
    original=read_json(source);scene,selected=prepare_document(original);p=new_run(out)
    scene['support_contact_policy']['source_scene']=reference(source)
    scene['support_contact_policy']['compiler']=reference(__file__)
    write_json(p/'scene.json',scene)
    write_json(p/'policy.json',{'source_scene':reference(source),'selected_entities':selected,'policy':scene['support_contact_policy']})
    return p/'scene.json',selected
