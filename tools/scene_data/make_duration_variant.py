"""Bind provider duration to the existing conditioning contract, changing no media."""
import argparse,copy,json,shutil
from pathlib import Path
from seedance_client import validate_package,digest,copy_action_evidence


def ref(path):
    p=Path(path).resolve();return {'path':str(p),'sha256':digest(p)}


def create_variant(parent,out):
    parent=Path(parent).resolve();out=Path(out).resolve();original=validate_package(parent)
    duration=original['duration_s']
    if duration!=int(duration) or not 2<=duration<=12:raise ValueError('Provider explicit duration requires integer seconds in [2,12]')
    if original['provider_params']['duration']==duration:raise ValueError('Duration already explicit; no new experiment needed')
    approval=json.loads((parent/'acceptance.json').read_text())
    out.mkdir(exist_ok=False);(out/'references').mkdir()
    names=['prompt.txt','white_model_reference.mp4']+['references/'+Path(r['file']['path']).name for r in original['references']]
    for name in names:shutil.copyfile(parent/name,out/name)
    manifest=copy.deepcopy(original);manifest['provider_params']['duration']=int(duration)
    copy_action_evidence(parent,out,manifest)
    manifest.update(prompt=ref(out/'prompt.txt'),reference_video=ref(out/'white_model_reference.mp4'))
    for item in manifest['references']:item['file']=ref(out/'references'/Path(item['file']['path']).name)
    detail=dict(variable='provider_duration_only',parent_manifest=ref(parent/'manifest.json'),
                parent_acceptance=ref(parent/'acceptance.json'),original_duration=original['provider_params']['duration'],
                duration=int(duration),media_prompt_seed_unchanged=True,code=ref(__file__),training_accepted=False)
    manifest['request_ablation']=detail
    for filename,data in [('manifest.json',manifest),('acceptance.json',{**approval,'request_ablation':detail,'training_accepted':False})]:
        with (out/filename).open('x') as f:json.dump(data,f,indent=2)
    validate_package(out)
    return manifest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    m=create_variant(a.parent,a.out);print('DURATION VARIANT',m['provider_params']['duration'],'media/prompt unchanged')


if __name__=='__main__':main()
