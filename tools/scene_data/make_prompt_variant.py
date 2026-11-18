"""Create an immutable prompt-only conditioning ablation from an accepted package.

Copies an explicit media allowlist, never provider requests, tokens or task IDs.
All spatial inputs and appearance assets must match the original package hashes.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
from seedance_client import validate_package,copy_action_evidence


def ref(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def create_variant(parent,out,addition):
    parent=Path(parent).resolve();out=Path(out).resolve()
    original=validate_package(parent)
    acceptance=json.loads((parent/'acceptance.json').read_text())
    if acceptance.get('status')!='accepted_for_downstream_control_test':raise ValueError('Parent white model has not passed visual review')
    if not addition.strip():raise ValueError('Empty prompt addition')
    assets=[('white_model_reference.mp4',original['reference_video'])]
    assets.extend(('references/'+Path(r['file']['path']).name,r['file']) for r in original['references'])
    assets.append(('prompt.txt',original['prompt']))
    for name,binding in assets:
        if ref(parent/name)['sha256']!=binding['sha256']:raise ValueError('Parent asset changed: '+name)
    out.mkdir(exist_ok=False)
    for name,_ in assets:
        if name=='prompt.txt':continue
        dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/name,dest)
    if (parent/'appearance_contact.jpg').exists():shutil.copyfile(parent/'appearance_contact.jpg',out/'appearance_contact.jpg')
    (out/'prompt.txt').write_text((parent/'prompt.txt').read_text().rstrip()+'\n\n'+addition.strip()+'\n')
    manifest={**original,'reference_video':ref(out/'white_model_reference.mp4'),'prompt':ref(out/'prompt.txt')}
    copy_action_evidence(parent,out,manifest)
    manifest['references']=[{**r,'file':ref(out/'references'/Path(r['file']['path']).name)} for r in original['references']]
    manifest['conditioning_ablation']={'variable':'prompt_only','parent_manifest':ref(parent/'manifest.json'),'parent_acceptance':ref(parent/'acceptance.json'),'parent_prompt':original['prompt'],'added_instruction':addition.strip(),'spatial_assets_unchanged':True,'training_accepted':False}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'acceptance.json').write_text(json.dumps({**acceptance,'conditioning_ablation':manifest['conditioning_ablation'],'training_accepted':False},indent=2)+'\n')
    return manifest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',required=True);ap.add_argument('--out',required=True);ap.add_argument('--instruction',required=True);a=ap.parse_args()
    manifest=create_variant(a.parent,a.out,Path(a.instruction).read_text())
    print('Created prompt-only variant; identical spatial/appearance hashes;',len(manifest['references']),'appearance assets')


if __name__=='__main__':main()
