"""Scene-bound critical-state gate using the independent hard-render report."""
import quality
from quality import component_state_contract


def validate_gate(out,result):
    """Packaging must use the exact scene/evidence checked by the state gate."""
    import json,hashlib
    from pathlib import Path
    out=Path(out)
    def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    gate=out/'component_states.json';evidence=out/'components.json';scene=out/'fit/scene.json'
    binding=result['geometry_quality'].get('critical_states')
    if not binding or not gate.is_file() or binding!=ref(gate):raise ValueError('Missing or changed component state gate; create a new revision')
    state=json.loads(gate.read_text())
    if state['scene']!=result['scene'] or state['scene']!=ref(scene) or state['evidence']!=ref(evidence):raise ValueError('Component state scene or evidence changed')
    if not state['passed'] or state!=evaluate(scene,evidence):raise ValueError('Component state gate failed or evidence changed')
    return state


def evaluate(scene_path,components_path):
    from scene_baseline.scene import load_scene
    from scene_baseline.storage import read_json,reference
    scene,_,bundle=load_scene(scene_path)
    report=read_json(components_path)
    if report['scene']!=reference(scene_path):raise ValueError('Component report belongs to another scene')
    expected=[e['id']+'/'+part for e in scene['entities'] for part in e.get('component_observations',{})]
    angles={}
    for e in scene['entities']:
        deformation=e.get('deformation',{})
        for j,name in enumerate(deformation.get('joint_names',[])):
            if name=='lid_hinge':angles[e['id']+'/'+name]=[r[j] for r in deformation['joint_angles']]
    result=component_state_contract(report['frames'],int(bundle['depth'].shape[0]),expected,angles)
    return dict(schema='scene_data.component_states.v1',scene=reference(scene_path),
                evidence=reference(components_path),code=dict(audit=reference(__file__),contract=reference(quality.__file__)),
                **result,training_accepted=False)


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',required=True);parser.add_argument('--components',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();result=evaluate(args.scene,args.components)
    with Path(args.out).open('x') as stream:json.dump(result,stream,indent=2)
    print('COMPONENT STATES',result['passed'],result['issues'],flush=True)
