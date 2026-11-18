"""Compile a bounded rigid-motion shot from semantic identities and relations.

No pixel coordinates, case-name rules or fitted geometry. This adapter explicitly
supports a lateral move followed by a hold; other action families keep their own
contracts rather than being silently rewritten into this one.
"""


def compile_rigid_move_hold(recipe):
    if recipe.get('motion_schedule')!='move_then_hold':raise ValueError('Explicit move_then_hold schedule required')
    if recipe.get('camera_policy')!='verify_static_image':raise ValueError('This source adapter requires a fixed-camera contract')
    labels={e['id']:e['label'] for e in recipe['observations']}
    entities={e['id']:e for e in recipe['scene_plan']['entities']}
    checks=recipe['root_motion_checks'];moving=[c for c in checks if c.get('expected')!='stationary']
    if len(moving)!=1 or recipe['expected_action'] not in ('left_to_right','right_to_left'):
        raise ValueError('Expected one explicitly declared lateral mover')
    actor=moving[0]['entity']
    if moving[0].get('expected',recipe['expected_action'])!=recipe['expected_action']:raise ValueError('Conflicting mover direction')
    if entities[actor]['representation']!='box' or entities[actor]['motion']!='rigid':raise ValueError('Rigid occupancy adapter only')
    if not moving[0].get('terminal_hold'):raise ValueError('Source text must have a matching terminal-hold check')
    direction='right' if recipe['expected_action']=='left_to_right' else 'left'
    start='left' if direction=='right' else 'right'
    static=[c['entity'] for c in checks if c.get('expected')=='stationary']
    if set(entities)!={actor,*static}:raise ValueError('Every scene entity needs an explicit motion declaration')
    supports=[r for r in recipe['scene_plan'].get('relations',[]) if r.get('relation')=='supported_by']
    relations=' '.join('The '+labels[r['subject']]+' rests on the '+labels[r['object']]+'.' for r in supports)
    fixed=' '.join('The '+labels[eid]+' remains stationary.' for eid in static)
    return ('One continuous realistic shot with a locked wide side-view camera. '
            'The shot starts with the entire '+labels[actor]+' already visible '+start+' of center. '
            'The '+labels[actor]+' moves a short distance toward the '+direction+', within the central area of the frame. '
            'It stops '+direction+' of center before the final part of the shot and remains at that final position until the shot ends. '
            'The entire '+labels[actor]+' is visible from the first frame through the last frame, with clear space between it and every image edge. '
            +fixed+' '+relations+' '
            'Frame the scene wide enough to contain both endpoints and all named objects throughout. '
            'One moving object, constant identities and scale, natural contact and motion, realistic indoor daylight, no people or hands.')


def compile_downstream_move_hold(recipe):
    compile_rigid_move_hold(recipe)
    labels={e['id']:e['label'] for e in recipe['observations']}
    moving=next(c['entity'] for c in recipe['root_motion_checks'] if c.get('expected')!='stationary')
    direction='right' if recipe['expected_action']=='left_to_right' else 'left'
    refs=' '.join('Image '+str(i+1)+' supplies only the '+('material' if item['role']=='material_only' else 'appearance')+' of the '+labels[item['entity']]+'.' for i,item in enumerate(recipe['appearance']))
    fixed=' '.join('The '+labels[c['entity']]+' stays stationary.' for c in recipe['root_motion_checks'] if c.get('expected')=='stationary')
    support=' '.join('Keep the '+labels[r['subject']]+' supported by the '+labels[r['object']]+' according to Video 1.' for r in recipe['scene_plan'].get('relations',[]) if r.get('relation')=='supported_by')
    return ('Create one continuous four-second photorealistic shot. Video 1 supplies spatial bounding volumes, camera framing, scales, depth, support and trajectories. Replace all proxy surfaces with realistic appearance. '
            +refs+' Images are independent appearance references and supply no spatial layout. The '+labels[moving]+' moves toward the '+direction+' following Video 1, then stops and holds its final position during the final part of the shot. '
            +fixed+' '+support+' Preserve full object visibility, path, relative scale, support, occlusion and motion phases from Video 1. Fixed camera, fixed identities, no extra objects, no people, no proxy blocks, no labels, no watermark, no audio.')
