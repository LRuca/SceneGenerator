"""Read-only independent component/ownership audit of a solver-only proposal."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    args=parser.parse_args();root=Path(args.run).resolve()
    from scene_baseline.component_quality import evaluate
    from scene_baseline.review_scene_v16 import evaluate as review
    from component_states import evaluate as states
    from quality import component_contract
    summary={}
    for folder in sorted(root.glob('batch_*')):
        scene=folder/'proposed_scene.json'
        if not scene.is_file():continue
        before=ref(scene)
        # Earlier postchecks are read-only inputs, never silently overwritten.
        if (folder/'components.json').exists():
            component=json.loads((folder/'components.json').read_text())
            if component['scene']!=ref(scene):raise ValueError('Independent components bound to another scene')
        else:component=evaluate(scene,folder/'components.json')
        if (folder/'whole_scene.json').exists():
            whole=json.loads((folder/'whole_scene.json').read_text())
            if whole['scene']!=ref(scene):raise ValueError('Independent ownership bound to another scene')
        else:
            whole,panels=review(scene)
            write(folder/'whole_scene.json',whole)
            Image.fromarray(np.concatenate(panels,0)).save(folder/'source_proxy.jpg')
        state=states(scene,folder/'components.json')
        if (folder/'component_states.json').exists():
            if state!=json.loads((folder/'component_states.json').read_text()):raise ValueError('Critical-state evidence changed')
        else:write(folder/'component_states.json',state)
        pairs={}
        for row in whole['pixel_ownership_errors']:
            if not row['known'] or row['fraction']<=.12:continue
            key=row['visible_owner']+' <- '+row['wrong_front_entity']
            pairs.setdefault(key,[]).append(row)
        if ref(scene)!=before:raise ValueError('Read-only scene changed')
        summary[folder.name]=dict(scene=before,component_evidence=ref(folder/'components.json'),
            ownership_evidence=ref(folder/'whole_scene.json'),critical_evidence=ref(folder/'component_states.json'),
            component_average=component_contract(component['summary']),critical_passed=state['passed'],critical_issues=state['issues'],
            ownership_violations={k:dict(frames=[r['frame'] for r in rows],max_fraction=max(r['fraction'] for r in rows)) for k,rows in pairs.items()},
            eligible_for_full_regression=state['passed'],training_accepted=False)
    # The preregistered common method advances as a set, never per-case fallback.
    write(root/'postcheck_summary.json',dict(cases=summary,all_critical_passed=all(s['critical_passed'] for s in summary.values()),
        proceed_to_full_regression=bool(summary) and all(s['critical_passed'] for s in summary.values()),
        code=ref(__file__),scope='Independent read-only checks. Average component success cannot override a failed critical state or ownership conflict. No calibration/fitting/provider call.',training_accepted=False))


if __name__=='__main__':main()
