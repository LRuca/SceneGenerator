"""Build semantic hinge-shot recipes without modifying historical recipes.

Import and build are pure. The CLI requires a new output directory. Posture is
declared once and used by both prompt compilers and the human proxy prior.
"""
import argparse
import copy
import json
from pathlib import Path

from hinged_prompt import POSTURES, compile_source, compile_control


def build_recipes(posture='seated'):
    if posture not in POSTURES:
        raise ValueError('Unsupported declared posture')
    observations=[]
    for eid,label,query,frame in [
        ('actor','adult person','person',0),('case','hinged case','case',0),
        ('table','wooden tabletop','wooden table',0),('head','human head','human head',0),
        ('lid','case lid','lid',24),('face','human face','human face',0),
    ]:
        observations.append(dict(id=eid,label=label,query=query,query_frame=frame,
                                 motion='static' if eid=='table' else 'rigid_dynamic',
                                 kind='box',role='observation'))
    # Restore the already deployed observation strategies in newly built shots.
    # Fixed midpoint queries and hair-only head masks are not complete evidence.
    lid=next(item for item in observations if item['id']=='lid')
    lid.update(query_frame_policy='parent_max_visible_area',query_parent='case',
               candidate_association='temporal_fragments_in_parent')
    scene={'entities':[
        dict(id='actor',label=posture+' adult',representation='two_hinge_human',motion='rigid',
             observation='actor',head_observation='whole_head',posture=posture,facing='camera'),
        dict(id='case',label='hinged box',representation='hollow_revolute',motion='rigid',
             observation='case',base_observation='base',lid_observation='lid'),
        dict(id='table',label='wooden tabletop',representation='horizontal_surface',
             motion='static',observation='table'),
    ],'relations':[
        dict(subject='case',object='table',relation='supported_by',
             evidence='Declared source support to verify from masks and render'),
        dict(subject='case',object='actor',relation='occludes',
             evidence='Declared actor behind case; verify observed ownership and render'),
    ]}
    base=dict(schema='scene_data.recipe.v1',source_family='hinged-container transfer benchmark',
              observations=observations,derived_observations={'base':{'parent':'case','exclude':'lid'},
              'whole_head':{'parent':'head','exclude':'face','operation':'union'}},
              scene_plan=scene,source_prompt_policy='semantic_hinged_action',
              appearance=[dict(entity='actor',role='appearance_only',exclude_masks=['case'],largest_component=True,frame=0),
                          dict(entity='case',role='appearance_only',exclude_masks=['actor'],largest_component=True,frame=0),
                          dict(entity='table',role='material_only')])
    cases=[
        ('close_equipment',43101,'close_hold','adult man wearing a green sweater','black equipment case'),
        ('open_wooden_chest',43102,'open_hold','adult woman wearing a blue cardigan','small dark wooden chest with a flat hinged lid'),
        ('open_close_cycle',43103,'open_close','adult man wearing a gray sweater','black equipment case'),
    ]
    recipes=[]
    for name,seed,action,actor,container in cases:
        recipe=copy.deepcopy(base)
        recipe.update(id=name,seed=seed,expected_action=action,split='heldout_transfer',
                      semantic_context=dict(actor_posture=posture,actor_description=actor,
                                            container_description=container,support_description='wooden tabletop'))
        if name=='open_wooden_chest':
            for item in recipe['observations']:
                if item['id']=='case':item['query']='wooden chest'
                if item['id']=='lid':item['query']='wooden chest lid'
        elif action=='close_hold':
            next(item for item in recipe['observations'] if item['id']=='lid')['query_frame']=0
        recipe['source_prompt']=compile_source(recipe)
        recipe['downstream_prompt']=compile_control(recipe)
        recipes.append(recipe)
    return recipes


def write_recipes(out,posture='seated'):
    recipes=build_recipes(posture)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    for recipe in recipes:
        with (out/(recipe['id']+'.json')).open('x') as stream:
            json.dump(recipe,stream,indent=2)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,help='New directory; existing directories are never overwritten')
    parser.add_argument('--posture',choices=sorted(POSTURES),default='seated')
    args=parser.parse_args()
    write_recipes(args.out,args.posture)


if __name__=='__main__':main()
