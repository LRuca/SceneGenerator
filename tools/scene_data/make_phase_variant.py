"""One prompt-only experiment from source-supported terminal phase evidence.

Source observations and scene binding are verified before creating any package.
No trajectory, reference image, seed, duration or provider option is changed.
"""
import argparse,json
from pathlib import Path
import numpy as np
from make_prompt_variant import create_variant,ref
from seedance_client import validate_package
from source_motion import terminal_root_hold_contract


def phase_instruction(reports):
    supported=[r for r in reports if r['terminal_hold']['passed']]
    if not supported:raise ValueError('No source-supported terminal hold')
    return ' '.join('Follow the motion phases of Video 1: the '+r['label']+
                    ' moves, then stops. After it stops, keep it at that final position through the end of the shot.'
                    for r in supported)


def create_phase_variant(parent,out,scene_path,plan_path,recipe_path):
    from scene_baseline.storage import verify
    parent=Path(parent);out=Path(out)
    manifest=validate_package(parent)
    if manifest['scene']!=ref(scene_path):raise ValueError('Phase source scene differs from accepted package')
    approval=json.loads((parent/'acceptance.json').read_text())
    if approval.get('recipe')!=ref(recipe_path):raise ValueError('Phase recipe differs from visually accepted source')
    scene=json.loads(Path(scene_path).read_text());plan=json.loads(Path(plan_path).read_text())
    recipe=json.loads(Path(recipe_path).read_text())
    if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Phase plan geometry differs from accepted scene')
    entities={e['id']:e for e in plan['entities']}
    labels={e['id']:e['label'] for e in recipe['observations']}
    reports=[]
    for spec in recipe['root_motion_checks']:
        if spec.get('expected')=='stationary':continue
        entity=entities[spec['entity']]
        if entity['motion']=='static':raise ValueError('Moving phase conflicts with static entity')
        binding=entity['observation'];observation=json.loads(Path(verify(binding['manifest'])).read_text())
        if observation['geometry_manifest']!=plan['geometry'] or observation['data']!=binding['data']:
            raise ValueError('Cross-source terminal phase observation')
        with np.load(verify(binding['data'])) as z:
            mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
        reports.append(dict(entity=spec['entity'],label=labels[spec['entity']],observation=binding,
                            terminal_hold=terminal_root_hold_contract(mask)))
    instruction=phase_instruction(reports)
    result=create_variant(parent,out,instruction)
    evidence=dict(scene=ref(scene_path),plan=ref(plan_path),recipe=ref(recipe_path),reports=reports,
                  instruction=instruction,code=ref(__file__),motion_code=ref(Path(__file__).with_name('source_motion.py')),
                  scope='Source-observed terminal hold only; normalized phase order, not exact stop time or physical pose',training_accepted=False)
    (out/'terminal_phase_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    result['conditioning_ablation']['terminal_phase_evidence']=ref(out/'terminal_phase_evidence.json')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    variant_approval=json.loads((out/'acceptance.json').read_text())
    variant_approval['conditioning_ablation']=result['conditioning_ablation']
    (out/'acceptance.json').write_text(json.dumps(variant_approval,indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser()
    for name in ('parent','out','scene','plan','recipe'):ap.add_argument('--'+name,required=True)
    a=ap.parse_args();create_phase_variant(a.parent,a.out,a.scene,a.plan,a.recipe)
    print('Created source-evidence terminal-phase prompt-only experiment',flush=True)


if __name__=='__main__':main()
