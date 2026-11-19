"""Reuse a verified geometry prediction while recomputing semantic observations."""
import hashlib
import json
from pathlib import Path


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def link_geometry(source_run, destination_run, output, workspace):
    source_run, destination_run, output, workspace = map(
        lambda p: Path(p).resolve(), (source_run, destination_run, output, workspace))
    if any(not p.is_relative_to(workspace) for p in (source_run, destination_run, output)):
        raise ValueError('Geometry reuse outside workspace')
    manifest = source_run / 'geometry/manifest.json'
    geometry = json.loads(manifest.read_text())
    meta = json.loads((source_run / 'run.json').read_text())
    rgb = reference(source_run / 'rgb.npy')
    if geometry['source_rgb'] != rgb or geometry['script'] != reference(source_run / 'run.json'):
        raise ValueError('Geometry does not belong to this source')
    if meta['rgb_sha256'] != rgb['sha256']:
        raise ValueError('Source RGB differs from generation metadata')
    if reference(destination_run / 'rgb.npy') != rgb or reference(destination_run / 'run.json') != geometry['script']:
        raise ValueError('Destination is not the same immutable source')
    data = geometry['geometry']
    if not Path(data['path']).resolve().is_relative_to(workspace) or reference(data['path']) != data:
        raise ValueError('Geometry data changed or left workspace')
    if geometry['fps'] != meta['fps']:
        raise ValueError('Geometry/source timeline differs')
    indices = geometry.get('source_frame_indices')
    if indices is None:
        if geometry['frames'] != meta['frames']:
            raise ValueError('Geometry/source timeline differs')
    else:
        import numpy as np
        if (len(indices) != geometry['frames'] or not indices or
            any(type(t) is not int or not 0 <= t < meta['frames'] for t in indices) or
            indices != sorted(set(indices))):
            raise ValueError('Invalid sampled source timeline')
        with np.load(data['path']) as prediction:
            if (not np.array_equal(prediction['frame_indices'], indices) or
                len(prediction['depth']) != len(indices) or
                not np.allclose(prediction['times_s'], np.asarray(indices) / meta['fps'], rtol=0, atol=1e-7)):
                raise ValueError('Sampled geometry/source times differ')
    record = output / 'geometry_reuse.json'
    if record.exists() or (destination_run / 'geometry').exists():
        raise FileExistsError('Geometry reuse target already exists')
    payload = json.dumps({'manifest': reference(manifest), 'source_rgb': rgb,
                          'source_metadata': geometry['script'], 'geometry': data,
                          'scope': 'Same-source immutable geometry only; semantic observations and scenes are not inherited.'}, indent=2)
    (destination_run / 'geometry').symlink_to(manifest.parent, target_is_directory=True)
    with record.open('x') as stream:
        stream.write(payload)
