"""Agent-declared roles/materials; stable identity hue independent of motion."""
import colorsys
import hashlib

POLICY = 'semantic_style_v1'
ROLES = {'primary': (.72, .63), 'key_prop': (.47, .65),
         'support': (.16, .72), 'background': (.07, .77)}
# Broad surface cues, not measured PBR parameters or source texture recovery.
MATERIALS = {'neutral': (.02, 12), 'wood': (.035, 18),
             'plastic': (.16, 36), 'metal': (.32, 72),
             'fabric': (.005, 5), 'fur': (.005, 5), 'stone': (.015, 8)}


def resolve(entities):
    result = {}
    for entity in entities:
        declared = entity.get('semantic_style')
        if declared is None:
            continue
        role, material = declared['role'], declared['material']
        if role not in ROLES or material not in MATERIALS:
            raise ValueError('Unknown semantic role/material: ' + entity['id'])
        identity = declared.get('identity', entity['id'])
        if not isinstance(identity, str) or not identity:
            raise ValueError('Missing stable style identity')
        hue = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) / 2**32
        saturation, lightness = ROLES[role]
        color = [round(255 * c) for c in colorsys.hls_to_rgb(hue, lightness, saturation)]
        result[entity['id']] = dict(identity=identity, role=role, material=material,
                                    albedo=color, hue=hue,
                                    evidence=declared.get('evidence', 'Agent semantic declaration'))
    return result
