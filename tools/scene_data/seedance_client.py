"""Resume a visually accepted package through Venus without duplicate submission.

Run locally when the provider is reachable only through the workstation VPN.
Credentials are read at runtime and never saved in package metadata or errors.
Provider success does not accept geometry, appearance, or training data.
"""
import argparse
import base64
import hashlib
import hmac
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = 'http://v2.open.venus.oa.com'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, record):
    with Path(path).open('x') as handle:
        json.dump(record, handle, indent=2)


def validate_package(root,require_approval=True):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    approval = json.loads((root / 'acceptance.json').read_text()) if require_approval else None
    if require_approval and (approval.get('status') != 'accepted_for_downstream_control_test' or approval.get('scene') != manifest['scene']):
        raise ValueError('Package lacks visual acceptance bound to the same scene')
    agent_flow=manifest.get('schema')=='scene_baseline.seedance_package.v18'
    current_schema=manifest.get('schema') in ('scene_baseline.seedance_package.v16','scene_baseline.seedance_package.v17','scene_baseline.seedance_package.v18')
    if current_schema and not agent_flow and 'action_preservation' not in manifest:
        raise ValueError('Package lacks final-proxy action evidence')
    if manifest.get('schema')=='scene_baseline.seedance_package.v17' and 'foreground_exclusion' not in manifest:
        raise ValueError('Package lacks foreground visibility evidence')
    assets = [(root / 'prompt.txt', manifest['prompt']),
              (root / 'white_model_reference.mp4', manifest['reference_video'])]
    if agent_flow:
        if manifest.get('review_policy')!='agent_review_v1' or 'agent_decision' not in manifest or 'agent_review_packet' not in manifest:
            raise ValueError('Package lacks an agent review record')
        assets.extend([(root/'agent_decision.json',manifest['agent_decision']),(root/'agent_review_packet.json',manifest['agent_review_packet'])])
    if 'action_preservation' in manifest:
        assets.append((root/'action_preservation.json',manifest['action_preservation']))
    if 'foreground_exclusion' in manifest:
        assets.append((root/'foreground_exclusion.json',manifest['foreground_exclusion']))
    if 'semantic_legend' in manifest:
        assets.append((root/'semantic_legend.json',manifest['semantic_legend']))
    names = []
    for item in manifest['references']:
        name = Path(item['file']['path']).name
        names.append(name)
        assets.append((root / 'references' / name, item['file']))
    if len(set(names)) != len(names):
        raise ValueError('Duplicate appearance filenames')
    if sorted(names) != sorted(p.name for p in (root / 'references').glob('*.png')):
        raise ValueError('Appearance files differ from the explicit manifest')
    for path, binding in assets:
        if digest(path) != binding['sha256']:
            raise ValueError('Package asset hash mismatch: ' + path.name)
    if agent_flow:
        decision=json.loads((root/'agent_decision.json').read_text());packet=json.loads((root/'agent_review_packet.json').read_text())
        if decision.get('schema')!='agent_review_v1' or decision.get('decision')!='accept' or packet.get('schema')!='agent_review_v1':
            raise ValueError('Agent has not accepted this package')
        if decision['packet']['sha256']!=manifest['agent_review_packet']['sha256'] or packet['evidence']['scene']!=manifest['scene'] or decision.get('control_prompt')!=(root/'prompt.txt').read_text():
            raise ValueError('Packaged scene or prompt differs from the agent review')
        if require_approval and (approval.get('policy')!='agent_review_v1' or approval.get('agent_decision',{}).get('sha256')!=manifest['agent_decision']['sha256']):
            raise ValueError('Package approval differs from the agent decision')
    if 'action_preservation' in manifest:
        gate=json.loads((root/'action_preservation.json').read_text())
        if not gate['passed'] or gate['scenes']['fit']!=manifest['scene']:
            raise ValueError('Package final-proxy action evidence failed or belongs to another scene')
    if 'foreground_exclusion' in manifest:
        gate=json.loads((root/'foreground_exclusion.json').read_text())
        if not gate['passed'] or gate['scene']!=manifest['scene']:
            raise ValueError('Package foreground visibility evidence failed or belongs to another scene')
    if require_approval and current_schema:
        binding=approval.get('conditioning_lineage');path=root/'conditioning_lineage/quality.json'
        if not binding or not path.exists() or digest(path)!=binding['sha256']:
            raise ValueError('Package lacks verified decoded conditioning lineage')
        lineage=json.loads(path.read_text())
        if not lineage['passed'] or lineage['scene']!=manifest['scene'] or lineage['reference_video_sha256']!=manifest['reference_video']['sha256']:
            raise ValueError('Package decoded conditioning lineage failed or media changed')
    return manifest


def copy_action_evidence(parent,out,manifest):
    """Keep source/scene action evidence when copying a package experiment."""
    if manifest.get('schema')=='scene_baseline.seedance_package.v18':
        raise ValueError('Agent-reviewed media/prompt variants need a fresh agent review before submission')
    if 'action_preservation' not in manifest:return
    import shutil
    target=Path(out)/'action_preservation.json'
    shutil.copyfile(Path(parent)/'action_preservation.json',target)
    manifest['action_preservation']={'path':str(target.resolve()),'sha256':digest(target)}
    if 'foreground_exclusion' in manifest:
        target=Path(out)/'foreground_exclusion.json'
        shutil.copyfile(Path(parent)/'foreground_exclusion.json',target)
        manifest['foreground_exclusion']={'path':str(target.resolve()),'sha256':digest(target)}
    lineage=Path(parent)/'conditioning_lineage/quality.json'
    if lineage.exists():
        dest=Path(out)/'conditioning_lineage';dest.mkdir()
        shutil.copyfile(lineage,dest/'quality.json')


class Venus:
    def __init__(self, key):
        self.key = key

    def request(self, url, body=None, method=None, headers=None, raw=False):
        payload = body if raw else json.dumps(body).encode() if body is not None else None
        hdr = {'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}
        if headers is not None:
            hdr = headers
        req = urllib.request.Request(url, data=payload, method=method, headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                return response.read() if raw else json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError('Provider HTTP ' + str(error.code)) from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            raise RuntimeError('Provider transport or response failure; reconcile existing submission before retry') from None

    def api(self, route, body=None):
        response = self.request(BASE + route, body)
        if response.get('code') not in (None, 0):
            raise RuntimeError('Provider API code ' + str(response.get('code')))
        return response['data']

    def upload(self, path):
        data = self.api('/midjourney/temp/storage/info', {'filename': 'white_model_reference.mp4'})
        endpoint = data['endpoint'].removeprefix('http://').removeprefix('https://').rstrip('/')
        host = data['bucketName'] + '.' + endpoint
        route = '/' + urllib.parse.quote(data['filepath'], safe='/~')
        now = int(time.time())
        key_time = str(now - 60) + ';' + str(now + 1800)
        sign_key = hmac.new(data['secretKey'].encode(), key_time.encode(), hashlib.sha1).hexdigest()
        canonical = 'put\n' + route + '\n\nhost=' + urllib.parse.quote(host, safe='') + '\n'
        to_sign = 'sha1\n' + key_time + '\n' + hashlib.sha1(canonical.encode()).hexdigest() + '\n'
        signature = hmac.new(sign_key.encode(), to_sign.encode(), hashlib.sha1).hexdigest()
        auth = ('q-sign-algorithm=sha1&q-ak=' + data['accessKey'] + '&q-sign-time=' + key_time +
                '&q-key-time=' + key_time + '&q-header-list=host&q-url-param-list=&q-signature=' + signature)
        self.request('http://' + host + route, Path(path).read_bytes(), method='PUT', raw=True,
                     headers={'Authorization': auth, 'x-cos-security-token': data['token'],
                              'Host': host, 'Content-Type': 'video/mp4'})
        return {'bucketName': data['bucketName'], 'filepath': data['filepath']}


def submit(root, client):
    root = Path(root)
    manifest = validate_package(root)
    if json.loads((root/'acceptance.json').read_text()).get('export_regression_only'):
        raise ValueError('Offline export regression package cannot be submitted')
    taskfile = root / 'seedance_task.json'
    if taskfile.exists():
        return json.loads(taskfile.read_text())
    # Exclusive creation also serializes simultaneous invocations. It deliberately
    # survives an uncertain network response; retry must never create a paid duplicate.
    attempt = root / 'submission_attempt.json'
    if attempt.exists():
        raise RuntimeError('Unreconciled submission attempt; automatic resubmission blocked')
    write_new(attempt, {'started_unix': time.time(), 'manifest_sha256': digest(root / 'manifest.json'),
                        'status': 'attempt_started_do_not_duplicate'})
    attachment_file = root / 'video_attachment.json'
    if attachment_file.exists():
        attachment = json.loads(attachment_file.read_text())
    else:
        attachment = client.upload(root / 'white_model_reference.mp4')
        write_new(attachment_file, attachment)
    params = dict(manifest['provider_params'])
    params.update(prompt=(root / 'prompt.txt').read_text(),
                  reference_videos=[{'attachment': attachment}],
                  reference_images=[{'url': 'data:image/png;base64,' + base64.b64encode(
                      (root / 'references' / Path(item['file']['path']).name).read_bytes()).decode()}
                                    for item in manifest['references']])
    body = {'model': manifest['model'], 'generation_type': 'image2video', 'params': params}
    data = client.api('/llmproxy/v2/video/generate', body)
    task = {'task_id': data['task_id'], 'model': manifest['model'], 'status': data.get('status')}
    write_new(taskfile, task)
    return task


def query(root, client):
    root = Path(root)
    validate_package(root)
    task = json.loads((root / 'seedance_task.json').read_text())
    data = client.api('/llmproxy/v2/video/query?task_id=' + str(task['task_id']))
    public = {k: data.get(k) for k in ('status', 'status_message', 'usage')}
    public.update(task_id=task['task_id'], queried_unix=time.time(), training_accepted=False)
    history = root / 'provider_history'
    history.mkdir(exist_ok=True)
    write_new(history / (str(time.time_ns()) + '.json'), public)
    # Latest status is a view; immutable individual observations remain above.
    (root / 'generation_status.json').write_text(json.dumps(public, indent=2))
    if public['status'] == 'succeed':
        output = root / 'generated.mp4'
        provenance = root / 'generated_artifact.json'
        if provenance.exists():
            bound = json.loads(provenance.read_text())
            if bound['task_id'] != task['task_id'] or digest(output) != bound['sha256']:
                raise ValueError('Downloaded output changed or belongs to another task')
        elif output.exists():
            # Legacy output must be compared with a fresh download before adopting.
            urls = [u for u in data.get('response_attachment_urls', []) if urllib.parse.urlsplit(u).path.endswith('.mp4')]
            if len(urls) != 1:
                raise ValueError('Expected one provider MP4')
            remote_bytes = download(urls[0])
            if hashlib.sha256(remote_bytes).hexdigest() != digest(output):
                raise ValueError('Existing output differs from the provider result')
            write_new(provenance, {'task_id': task['task_id'], 'sha256': digest(output)})
        else:
            urls = [u for u in data.get('response_attachment_urls', []) if urllib.parse.urlsplit(u).path.endswith('.mp4')]
            if len(urls) != 1:
                raise ValueError('Expected one provider MP4')
            payload = download(urls[0])
            with output.open('xb') as handle:
                handle.write(payload)
            write_new(provenance, {'task_id': task['task_id'], 'sha256': digest(output)})
    return public


def download(url):
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError('Provider output download failed') from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--action', choices=('submit', 'query', 'wait'), required=True)
    credentials = parser.add_mutually_exclusive_group(required=True)
    credentials.add_argument('--credential-file')
    credentials.add_argument('--credential-ssh', nargs=2, metavar=('HOST', 'ABSOLUTE_PATH'))
    parser.add_argument('--poll-seconds', type=float, default=30.)
    parser.add_argument('--max-wait-seconds', type=float, default=300.)
    args = parser.parse_args()
    if not 1 <= args.poll_seconds <= 60 or args.max_wait_seconds < 0:
        parser.error('Use a polling interval in [1,60] seconds and a nonnegative wait limit')
    if args.credential_ssh:
        import shlex
        host, path = args.credential_ssh
        if not Path(path).is_absolute():
            parser.error('Credential SSH path must be absolute')
        key = subprocess.check_output(['ssh', '-n', '-o', 'BatchMode=yes', host,
                                       'cat -- ' + shlex.quote(path)], text=True, stderr=subprocess.DEVNULL).strip()
    else:
        key = Path(args.credential_file).read_text().strip()
    client = Venus(key)
    if args.action == 'submit':
        print(json.dumps(submit(args.run, client)), flush=True)
        return
    deadline = time.monotonic() + args.max_wait_seconds
    while True:
        status = query(args.run, client)
        print(json.dumps(status), flush=True)
        if args.action == 'query' or status['status'] in ('succeed', 'failed', 'canceled', 'cancelled') or time.monotonic() >= deadline:
            return
        time.sleep(min(args.poll_seconds, max(0., deadline - time.monotonic())))


if __name__ == '__main__':
    main()
