"""Expose Agent-selected existing tracks as separate scene identities.

Raw masks remain untouched. This only copies an explicitly selected candidate;
it never draws, unions, ranks, or filters masks by a quality threshold.
"""
import argparse
import hashlib
import json
from pathlib import Path


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2)


def build(source_run, raw_roots, decision_path, out):
    import numpy as np
    source_run=Path(source_run).resolve();out=Path(out).resolve()
    decision_path=Path(decision_path).resolve()
    decision=json.loads(decision_path.read_text())
    geometry=ref(source_run/'geometry/manifest.json')
    if decision.get('source_video_sha256')!=ref(source_run/'rgb.mp4')['sha256'] or decision.get('geometry')!=geometry:
        raise ValueError('Agent observation choices belong to another source/geometry')
    if not decision.get('reviewer') or not decision.get('analysis'):
        raise ValueError('Record the actual Agent review')
    roots=[Path(root).resolve() for root in raw_roots]
    # All raw reports survive; a supplement explicitly replaces a semantic query.
    raw={}
    for root in roots:
        for path in sorted(root.glob('*/manifest.json')):
            report=json.loads(path.read_text())
            if report.get('geometry_manifest')!=geometry:
                raise ValueError('Raw observation has different geometry')
            raw[path.parent.name]=(path,report)
    choices=decision.get('selections',[])
    names=[choice['entity'] for choice in choices]
    if len(set(names))!=len(names) or any(not name or Path(name).name!=name or name in ('.','..') for name in names):
        raise ValueError('Agent aliases must be unique directory names')
    prepared=[]
    for choice in choices:
        if not choice.get('evidence') or not choice.get('evidence_frames'):
            raise ValueError('Candidate choice needs frame evidence')
        path,report=raw[choice['observation']]
        if ref(path)!=choice['raw_manifest']:
            raise ValueError('Raw identity report changed after Agent inspection')
        data_path=Path(report['data']['path'])
        if ref(data_path)!=report['data']:
            raise ValueError('Raw candidate data changed')
        with np.load(data_path) as data:
            ids=data['ids'].tolist()
            if choice['candidate_id'] not in ids:
                raise ValueError('Agent selected an absent candidate')
            mask=data['masks'][ids.index(choice['candidate_id'])].copy()
        if any(type(t) is not int or not 0<=t<len(mask) for t in choice['evidence_frames']):
            raise ValueError('Evidence frame outside source timeline')
        prepared.append((choice,path,report,mask))
    out.mkdir(exist_ok=False)
    reports=[]
    for name,(path,report) in raw.items():
        if name not in names:
            (out/name).symlink_to(path.parent,target_is_directory=True)
            reports.append(report)
    for choice,path,original,mask in prepared:
        folder=out/choice['entity'];folder.mkdir()
        candidate=choice['entity']+':agent_selected'
        np.savez_compressed(folder/'masks.npz',masks=mask[None],ids=np.array([candidate]))
        report=dict(entity=choice['entity'],query=original['query'],
            candidate_ids=[candidate],visible_frames=[int(mask.any((1,2)).sum())],
            data=ref(folder/'masks.npz'),geometry_manifest=geometry,
            raw_observation=dict(manifest=ref(path),data=original['data'],candidate_id=choice['candidate_id']),
            agent_selection=dict(decision=ref(decision_path),evidence_frames=choice['evidence_frames'],evidence=choice['evidence']),
            status='agent_selected_existing_candidate_not_new_segmentation')
        write(folder/'manifest.json',report);reports.append(report)
    write(out/'summary.json',dict(entities=reports,status='agent_observation_view',
        source_video_sha256=decision['source_video_sha256'],geometry_manifest=geometry,
        agent_decision=ref(decision_path),raw_roots=[str(root) for root in roots],
        raw_manifests=[ref(path) for path,_ in raw.values()],
        mask_operation='exact existing candidate copy only; no pixel edits',
        producer=ref(__file__),training_accepted=False))
    return out/'summary.json'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-run',required=True);ap.add_argument('--raw',action='append',required=True)
    ap.add_argument('--decision',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args()
    print(build(args.source_run,args.raw,args.decision,args.out))


if __name__=='__main__':main()
