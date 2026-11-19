"""One semantic posture/action contract for hinged-container shot conditions.

The planner supplies identities, posture and topology. This compiler supplies
both source and control text. No image coordinates or fitting values enter it.
Hidden human posture stays a declared prior, not an observed reconstruction.
"""
POSTURES={'standing':'stands','seated':'sits','crouching':'crouches'}
ACTIONS={'open_hold','close_hold','open_close'}


def semantics(recipe):
    context=recipe['semantic_context'];posture=context['actor_posture']
    if posture not in POSTURES:raise ValueError('Unsupported declared actor posture')
    entities=recipe['scene_plan']['entities']
    humans=[e for e in entities if e['representation']=='two_hinge_human']
    props=[e for e in entities if e['representation']=='hollow_revolute']
    surfaces=[e for e in entities if e['representation']=='horizontal_surface']
    if len(humans)!=1 or len(props)!=1 or len(surfaces)!=1 or len(entities)!=3:
        raise ValueError('This shot compiler supports one human, one articulated container and one horizontal support')
    human,prop=humans[0],props[0]
    if human.get('posture')!=posture:raise ValueError('Prompt posture and proxy posture prior disagree')
    if recipe['expected_action'] not in ACTIONS:raise ValueError('Unsupported declared hinge action')
    if any(not context[key].strip() for key in ('actor_description','container_description','support_description')):
        raise ValueError('Missing semantic identity description')
    expected_relations={(prop['id'],surfaces[0]['id'],'supported_by'),(prop['id'],human['id'],'occludes')}
    actual_relations={(r['subject'],r['object'],r['relation']) for r in recipe['scene_plan'].get('relations',[])}
    if actual_relations!=expected_relations:raise ValueError('This shot compiler requires container support and foreground occlusion of the actor')
    return context,human,prop


def action_text(action,container='container',start_deg=0.,end_deg=0.):
    if action not in ACTIONS:raise ValueError('Unsupported hinge action')
    start='closed' if start_deg<=5 else 'nearly closed';end='closed' if end_deg<=5 else 'nearly closed'
    if action=='open_hold':return f'The {container} starts {start}. The adult opens its lid around the rear hinge, then keeps it open through the end of the shot.'
    if action=='close_hold':return f'The {container} starts open. The adult lowers its lid around the rear hinge until it is {end}, then keeps it {end} through the end of the shot.'
    return f'The {container} starts {start}. The adult opens its lid around the rear hinge, then lowers it again. The {container} is {end} at the end of the shot.'


def compile_source(recipe):
    context,human,prop=semantics(recipe);posture=context['actor_posture']
    return ('One continuous locked frontal medium-wide shot, centered with generous margins. '
            'Exactly one '+posture+' adult behind the '+context['support_description']+' and exactly one hinged rectangular container on that support. '
            'The entire head and entire container remain inside the frame throughout. The container base stays on the support. '
            'The '+context['actor_description']+' '+POSTURES[posture]+' behind the '+context['container_description']+'. '
            +action_text(recipe['expected_action'])+' '
            'Keep the adult '+posture+' and looking at the container. The lid stays attached to its rear hinge. '
            'No camera motion, cuts, zoom, extra people or objects. Natural hands and ordinary indoor lighting.')


def compile_control(recipe,gate=None):
    context,human,prop=semantics(recipe)
    action=recipe['expected_action'];start=end=0.
    if gate is not None:
        if not gate['passed'] or gate['requested_action']!=action:raise ValueError('Control text requires a passed action gate bound to the requested action')
        effective=gate['effective_action']
        if effective!=action and (recipe.get('action_label_policy')!='observed_dataset_candidate' or not gate.get('observed_label') or gate.get('source_prompt_fidelity') is not False):
            raise ValueError('Changed action requires an explicit audited observed-action label; original prompt failure must remain recorded')
        action=effective;report=gate['stages']['fit']['entities'][prop['id']]
        if not report['passed'] or report['expected']!=action:raise ValueError('Control text and fitted action contract disagree')
        start,end=report['start_deg'],report['end_deg']
    labels={e['id']:e['label'] for e in recipe['observations']}
    labels[human['id']]=context['actor_description'];labels[prop['id']]=context['container_description']
    surface=next(e for e in recipe['scene_plan']['entities'] if e['representation']=='horizontal_surface')
    labels[surface['id']]=context['support_description']
    for ref in recipe['appearance']:
        if ref['entity'] not in labels or ref['role'] not in ('material_only','appearance_only'):
            raise ValueError('Unknown appearance entity or role')
    refs=' '.join('Image '+str(i+1)+' supplies only the '+('material' if r['role']=='material_only' else 'appearance')+' of the '+labels[r['entity']]+'.' for i,r in enumerate(recipe['appearance']))
    relations=[]
    for relation in recipe['scene_plan'].get('relations',[]):
        a,b=labels[relation['subject']],labels[relation['object']]
        if relation['relation']=='supported_by':relations.append(f'Keep the {a} supported by the {b}, following Video 1.')
        elif relation['relation']=='occludes':relations.append(f'Preserve the occlusion of the {b} by the {a}, following Video 1.')
        else:raise ValueError('Unsupported control-text relation')
    return ('Create one continuous four-second photorealistic shot. Video 1 supplies spatial bounding volumes, scale, depth, camera framing, support and trajectories. '
            'Replace every proxy surface with realistic appearance. The sphere and attached boxes represent one '+context['actor_posture']+' adult. '
            'The articulated hollow box represents the hinged container. '+refs+' '
            'Images are independent normalized appearance references and supply no spatial layout. '
            +action_text(action,start_deg=start,end_deg=end)+' '+' '.join(relations)+' '
            'Preserve the head path, component trajectories, relative scale and visibility of Video 1. '
            'Generate natural hands and omitted limbs from the action, keeping the adult '+context['actor_posture']+'. '
            'Fixed camera, fixed identities, no additional people or objects, no proxy blocks or proxy colors, no labels, no watermark, no audio.')
