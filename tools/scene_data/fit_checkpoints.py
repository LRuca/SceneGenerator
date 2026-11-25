"""Content-addressed fit stages reused only from the verified revision parent."""
import hashlib
import json
from shutil import copyfile

from scene_baseline.storage import read_json, reference, verify, write_json


def content(value):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"}:
            verify(value)
            return {"sha256": value["sha256"]}
        return {key: content(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [content(item) for item in value]
    return value


class Checkpoints:
    def __init__(self, out, parent_packet):
        self.path = out / "fit_checkpoints.json"
        binding = parent_packet.get("evidence", {}).get("fit_checkpoints")
        self.prior = read_json(verify(binding))["stages"] if binding else {}
        self.stages = {}
        # Full transitive code snapshot, independent of its checkout path.
        snapshot = out / "code_snapshot/snapshot.json"
        self.code = read_json(snapshot).get("files") if snapshot.is_file() else None

    def run(self, name, inputs, destination, action, *, required, optional=()):
        encoded = json.dumps([name, self.code, content(inputs)], sort_keys=True)
        key = hashlib.sha256(encoded.encode()).hexdigest()
        previous = self.prior.get(name, {})
        reused = bool(self.code and previous.get("key") == key)
        if reused:
            bindings = previous["artifacts"]
            validated = {file: verify(bindings[file]) for file in required}
            validated.update({file: verify(bindings[file]) for file in optional if file in bindings})
            destination.mkdir()
            for file, source in validated.items():
                copyfile(source, destination / file)
        else:
            action()
        artifacts = {file: reference(destination / file) for file in required}
        artifacts.update({file: reference(destination / file) for file in optional if (destination / file).is_file()})
        self.stages[name] = dict(key=key, reused=reused, artifacts=artifacts)
        return reused

    def save(self):
        write_json(self.path, dict(schema="scene_data.fit_checkpoints.v1", stages=self.stages))
