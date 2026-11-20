"""Generate an unconditioned source separately from accepted-proxy submission.

One immutable paid attempt per directory. Queries may resume; no seed search.
The source is not a proxy acceptance and never receives acceptance.json here.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from seedance_client import Venus, download, write_new


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def submit(recipe_path, out, client):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    recipe=json.loads(Path(recipe_path).read_text())
    duration=recipe.get('source_duration_s',4)
    if type(duration) is not int or not 4 <= duration <= 15:
        raise ValueError('Seedance source duration must be an integer from 4 to 15 seconds')
    payload=dict(model='seedance-2.5',generation_type='text2video',params=dict(
        prompt=recipe['source_prompt'],resolution='720p',ratio='1:1',duration=duration,
        seed=recipe['seed'],generate_audio=False,watermark=False))
    request=out/'source_request.json'
    if request.exists():
        if json.loads(request.read_text())!=payload:raise ValueError('Source request changed; use another version directory')
    else:write_new(request,payload)
    task=out/'source_task.json'
    if task.exists():return json.loads(task.read_text())
    attempt=out/'source_submission_attempt.json'
    if attempt.exists():raise RuntimeError('Unreconciled source attempt; do not resubmit')
    write_new(attempt,dict(started_unix=time.time(),request_sha256=digest(request),
        reason='Explicit source-generation fallback for Agent-chain validation',training_accepted=False))
    data=client.api('/llmproxy/v2/video/generate',payload)
    result=dict(task_id=data['task_id'],model='seedance-2.5',status=data.get('status'))
    write_new(task,result)
    return result


def query(out,client):
    out=Path(out);task=json.loads((out/'source_task.json').read_text())
    data=client.api('/llmproxy/v2/video/query?task_id='+str(task['task_id']))
    status={k:data.get(k) for k in ('status','status_message','usage')}
    status.update(task_id=task['task_id'],queried_unix=time.time(),training_accepted=False)
    history=out/'source_history';history.mkdir(exist_ok=True)
    write_new(history/(str(time.time_ns())+'.json'),status)
    (out/'source_status.json').write_text(json.dumps(status,indent=2)+'\n')
    if status['status']=='succeed':
        from urllib.parse import urlsplit
        target=out/'generated.mp4';artifact=out/'source_artifact.json'
        if artifact.exists():
            receipt=json.loads(artifact.read_text())
            if receipt['task_id']!=task['task_id'] or receipt['sha256']!=digest(target):raise ValueError('Source artifact changed')
        else:
            if target.exists():raise ValueError('Unbound source output; reconcile before adopting')
            urls=[u for u in data.get('response_attachment_urls',[]) if urlsplit(u).path.endswith('.mp4')]
            if len(urls)!=1:raise ValueError('Expected one provider source video')
            target.write_bytes(download(urls[0]))
            write_new(artifact,dict(task_id=task['task_id'],sha256=digest(target)))
    return status


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True);ap.add_argument('--recipe')
    credentials=ap.add_mutually_exclusive_group(required=True)
    credentials.add_argument('--credential-file')
    credentials.add_argument('--credential-ssh',nargs=2,metavar=('HOST','ABSOLUTE_PATH'))
    ap.add_argument('--action',choices=['submit','query'],required=True)
    args=ap.parse_args()
    if args.credential_ssh:
        import shlex
        import subprocess
        host,path=args.credential_ssh
        if not Path(path).is_absolute():ap.error('Credential SSH path must be absolute')
        key=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',host,'cat -- '+shlex.quote(path)],
                                    text=True,stderr=subprocess.DEVNULL).strip()
    else:key=Path(args.credential_file).read_text().strip()
    client=Venus(key)
    if args.action=='submit':
        if not args.recipe:ap.error('Source submission needs --recipe')
        result=submit(args.recipe,args.out,client)
    else:result=query(args.out,client)
    print(json.dumps(result))


if __name__=='__main__':main()
