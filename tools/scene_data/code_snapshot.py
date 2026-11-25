"""Freeze committed runtime code once per immutable pipeline revision."""
import hashlib,json,os,subprocess,tarfile,io
import copy
from pathlib import Path

PATHS=['scene_baseline','tools/scene_data']

def freeze_code(out,driver_root):
    out=Path(out);dest=out/'code_snapshot';meta=dest/'snapshot.json'
    if meta.exists():
        record=json.loads(meta.read_text())
        # Archive content is checked against a hash-bound file inventory.
        for name,digest in record['files'].items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] not in ('scene_baseline','tools'):
                raise ValueError('Unsafe frozen code inventory path')
            if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen code modified: '+name)
        return dest,record
    if dest.exists() or (out/'executions').exists():raise ValueError('Legacy/partial run needs a new revision directory for code isolation')
    # A frozen orchestration entry point must remain runnable without .git.
    # Verify and copy its own immutable inventory, rather than accidentally
    # taking newer code from an unrelated current working directory.
    parent_meta=Path(driver_root).resolve().parents[1]/'snapshot.json'
    if parent_meta.is_file():
        parent,parent_record=freeze_code(parent_meta.parent.parent,driver_root)
        contents={name:(parent/name).read_bytes() for name in parent_record['files']}
        for name,content in contents.items():
            if hashlib.sha256(content).hexdigest()!=parent_record['files'][name]:raise ValueError('Frozen code changed during inheritance: '+name)
        dest.mkdir(exist_ok=False)
        for name,content in contents.items():
            target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:stream.write(content)
        record=copy.deepcopy(parent_record)
        record['inherited_snapshot']={'path':str(parent_meta),'sha256':hashlib.sha256(parent_meta.read_bytes()).hexdigest()}
        with meta.open('x') as stream:json.dump(record,stream,indent=2)
        return dest,record
    root=Path(subprocess.check_output(['git','-C',str(driver_root),'rev-parse','--show-toplevel'],text=True).strip())
    dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain','--',*PATHS],text=True)
    if dirty:raise ValueError('Commit runtime code before freezing a pipeline run')
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    archive=subprocess.check_output(['git','-C',str(root),'archive',commit,*PATHS])
    dest.mkdir(exist_ok=False);files={}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not (member.isdir() or member.isfile()):raise ValueError('Unsafe code archive entry')
            target=dest/name
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True);content=tar.extractfile(member).read()
            with target.open('xb') as f:f.write(content)
            files[str(name)]=hashlib.sha256(content).hexdigest()
    record={'commit':commit,'archive_sha256':hashlib.sha256(archive).hexdigest(),'files':files,'policy':'one immutable committed code snapshot for all stages; external model runtimes recorded separately'}
    with meta.open('x') as f:json.dump(record,f,indent=2)
    return dest,record


def snapshot_environment(snapshot):
    env=os.environ.copy();env['SCENE_DATA_CODE_SNAPSHOT']=str(Path(snapshot)/'snapshot.json')
    env['PYTHONUTF8']='1'
    env['PYTHONPATH']=str(snapshot)+os.pathsep+env.get('PYTHONPATH','')
    return env


def active_snapshot(driver_root,declared=None):
    """Direct package/audit entry points discover and verify their own snapshot."""
    path=Path(declared).resolve() if declared else Path(driver_root).resolve().parents[1]/'snapshot.json'
    if not declared and not path.exists():return None
    if not path.is_file():raise ValueError('Declared snapshot does not exist')
    frozen,_=freeze_code(path.parent.parent,driver_root)
    if path!=frozen/'snapshot.json':raise ValueError('Snapshot must belong to this frozen execution layout')
    return path
