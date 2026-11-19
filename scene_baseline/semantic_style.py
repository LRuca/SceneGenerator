"""Scene-joint identity colors, independent of motion and surface material."""
import colorsys
import hashlib
import math

POLICY = 'semantic_style_v2'
ROLES = {'primary': (.72, .63), 'key_prop': (.47, .65),
         'support': (.16, .72), 'background': (.07, .77)}
# Broad surface cues, not measured PBR parameters or source texture recovery.
MATERIALS = {'neutral': (.02, 12), 'wood': (.035, 18),
             'plastic': (.16, 36), 'metal': (.32, 72),
             'fabric': (.005, 5), 'fur': (.005, 5), 'stone': (.015, 8)}


def lab(color):
    """sRGB to D65 Lab for relative palette separation, not a quality gate."""
    rgb = [c / 255 for c in color]
    r, g, b = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
    xyz = [(.4124564*r + .3575761*g + .1804375*b) / .95047,
           .2126729*r + .7151522*g + .0721750*b,
           (.0193339*r + .1191920*g + .9503041*b) / 1.08883]
    x, y, z = [v ** (1/3) if v > (6/29)**3 else v / (3*(6/29)**2) + 4/29 for v in xyz]
    return [116*y - 16, 500*(x-y), 200*(y-z)]


def albedo(hue, role):
    saturation, lightness = ROLES[role]
    if role in ('support', 'background'):
        saturation = 0.
    return [round(255*c) for c in colorsys.hls_to_rgb(hue, lightness, saturation)]


def resolve(entities):
    declarations = []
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
        requested = declared.get('hue')
        if requested is not None and (isinstance(requested, bool) or not isinstance(requested, (int, float))
                                      or not math.isfinite(requested) or not 0 <= requested < 1):
            raise ValueError('Explicit style hue must be in [0,1)')
        declarations.append((entity, declared, identity, role, material, requested))
    # Stable for the same scene roster, irrespective of input order or motion.
    # Explicit Agent colors reserve their position before automatic choices.
    priority = {'primary': 0, 'key_prop': 1, 'support': 2, 'background': 3}
    declarations.sort(key=lambda row: (row[5] is None, priority[row[3]], row[2], row[0]['id']))
    result, hues, salient = {}, {}, []
    for entity, declared, identity, role, material, requested in declarations:
        base = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) / 2**32
        if requested is not None:
            hue, source = requested, 'agent_declared'
        elif identity in hues:
            hue, source = hues[identity], 'shared_identity'
        elif role in ('support', 'background'):
            hue, source = 0., 'neutral_support'
        elif salient:
            # Joint maximum separation replaces unrelated per-ID hash colors.
            candidates = [(base + j/12) % 1 for j in range(12)]
            hue = max(candidates, key=lambda h: min(math.dist(lab(albedo(h, role)), old) for old in salient))
            source = 'scene_joint_perceptual_separation'
        else:
            hue, source = base, 'identity_hash_anchor'
        color = albedo(hue, role)
        if role in ('primary', 'key_prop') and identity not in hues:
            hues[identity] = hue
            salient.append(lab(color))
        result[entity['id']] = dict(identity=identity, role=role, material=material,
                                    albedo=color, hue=hue, hue_source=source,
                                    palette_scope='same_scene_roster',
                                    evidence=declared.get('evidence', 'Agent semantic declaration'))
    return result
