"""One coarse proposal followed by agent review; no numeric quality vetoes."""
import json
from pathlib import Path
from agent_review import POLICY,prepare,validate_decision,verify,ref,write

FIT_STEPS=160
FIT_RESOLUTION=64


def model(recipe,out,run_dir,revision_parent=None,spatial_hypotheses=None,interaction_hypotheses=None,structure_hypotheses=None):
    from runner import plan,run,GF,binding
    from scene_baseline.initialize_v21 import initialize
    from scene_baseline.fit_scene_v21 import fit
    from scene_baseline.scene import load_scene
    from scene_baseline.review_scene_v16 import review
    from scene_baseline.component_quality import evaluate
    out=Path(out);run_dir=Path(run_dir)
    parent_packet = {}
    if revision_parent is not None:
        previous=validate_decision(revision_parent,require_accept=False)
        if previous['decision']!='revise' or previous['repair_attempt']>=1:raise ValueError('No unused agent-authorized repair')
        parent_packet=json.loads(verify(previous['packet']).read_text(encoding="utf-8"))
        if parent_packet['evidence']['source_video']['sha256']!=ref(run_dir/'rgb.mp4')['sha256']:
            raise ValueError('Repair source changed; stop before candidate construction')
    result=dict(status='agent_review_required',review_policy=POLICY,recipe=ref(out/'recipe.json'),
        seedance_submission_allowed=False,training_accepted=False,
        execution_budget=dict(candidate_fits=1,fit_steps=FIT_STEPS,fit_resolution=FIT_RESOLUTION,max_repairs=1),
        metrics_role='advisory_only',automatic_retry=False)
    from tools.scene_data.fit_checkpoints import Checkpoints
    checkpoints = Checkpoints(out, parent_packet)
    def finish():
        checkpoints.save()
        write(out/'result.json',result);prepare(out,recipe,result,run_dir,revision_parent)
        print('AGENT REVIEW REQUIRED',out,flush=True)
    passage_ids = set()
    wall_ids = set()
    entity_ids = {e['id'] for e in recipe.get('scene_plan', {}).get('entities', [])}
    if structure_hypotheses:
        supplied=Path(structure_hypotheses).read_bytes();saved_structure=out/'structure_hypotheses.json'
        if saved_structure.exists() and saved_structure.read_bytes()!=supplied:raise ValueError('Structure hypotheses changed; use a new revision')
        if not saved_structure.exists():saved_structure.write_bytes(supplied)
        from scene_baseline.structure_refinement import validate as validate_structure
        from scene_baseline.contracts import load_bundle
        _,geometry=load_bundle(run_dir/'geometry/manifest.json')
        structure = validate_structure(json.loads(supplied),ref(run_dir/'geometry/manifest.json'),run_dir/'rgb.mp4',
                                       geometry['depth'].shape,entity_ids)
        passage_ids.update(g['id'] for g in structure.get('ground_passages', []))
        passage_ids.update(g['id'] for p in structure.get('layout', []) for g in p.get('openings', []))
        solids = [p for p in structure.get('layout', []) if p.get('mode', 'solid') == 'solid']
        wall_ids.update(p['id'] for p in solids if p['role'] == 'wall')
        entity_ids.update(p['id'] for p in solids)
        entity_ids.update(p['entity'] for p in structure.get('shapes', []))
    groups = []
    passage_phases = []
    if interaction_hypotheses:
        supplied=Path(interaction_hypotheses).read_bytes();saved_interactions=out/'interaction_hypotheses.json'
        if saved_interactions.exists() and saved_interactions.read_bytes()!=supplied:
            raise ValueError('Interaction hypotheses changed; use a new revision')
        if not saved_interactions.exists():saved_interactions.write_bytes(supplied)
        # Validate source/prompt bindings before constructing or fitting a scene.
        from scene_baseline.interaction_refinement import validate
        metadata=json.loads((run_dir/'run.json').read_text(encoding="utf-8"))
        groups = validate(json.loads(supplied),out/'recipe.json',run_dir/'rgb.mp4',run_dir/'geometry/manifest.json',
                 entity_ids,metadata['frames'],passage_ids,wall_ids)
        from scene_baseline.passage_events import observed_events
        passage_phases = [item for group in groups for phase in group['phases']
                          for item in observed_events(phase)]
    # A unique track is needed to construct a candidate, but its duration does
    # not decide semantic quality. Missing identity is handed to the agent.
    spatial = {}
    try:
        if spatial_hypotheses:
            supplied=Path(spatial_hypotheses).read_bytes();saved=out/'spatial_hypotheses.json'
            if saved.exists() and saved.read_bytes()!=supplied:raise ValueError('Spatial hypotheses changed; use a new revision')
            if not saved.exists():saved.write_bytes(supplied)
            proposal=plan(recipe,run_dir,agent_review=True,spatial_hypotheses=saved)
            spatial = json.loads(supplied)
        else:proposal=plan(recipe,run_dir,agent_review=True)
        # The older joint-visibility initializer prunes candidates with hard
        # semantic thresholds. In this flow the same surface solver proposes
        # a candidate and the agent inspects the joint scene instead.
        if proposal.get('hinge_evidence_model')=='joint_visibility':
            proposal['hinge_evidence_model']='shared_surface'
            result['initializer_policy']=dict(requested='joint_visibility',used='shared_surface',
                reason='No numeric visibility pruning before agent inspection')
        if not structure_hypotheses or structure['camera']['mode'] == 'estimated':
            from scene_baseline.camera_calibration import calibrate_plan
            camera_dir = out/'camera_calibration'
            fields = ('observation', 'head_observation', 'base_observation', 'lid_observation')
            excluded = [{field: e[field] for field in fields if field in e}
                        for e in proposal['entities'] if e['motion'] != 'static']
            checkpoints.run('camera', [proposal['geometry'], excluded], camera_dir,
                            lambda: calibrate_plan(proposal, camera_dir),
                            required=['report.json'], optional=['camera.json'])
            result['camera_calibration'] = ref(camera_dir/'report.json')
            if (camera_dir/'camera.json').is_file():
                proposal['camera_calibration'] = ref(camera_dir/'camera.json')
        write(out/'plan.json',proposal)
        source = out/'initial/scene.json'
        initializer_inputs = dict(proposal)
        if 'spatial_hypotheses' in initializer_inputs:
            initializer_inputs['spatial_hypotheses'] = spatial['entities']
        checkpoints.run('initialize', initializer_inputs, source.parent,
                        lambda: initialize(out/'plan.json', source.parent),
                        required=['scene.json'], optional=['report.json'])
    except ValueError as exc:
        result.update(reason=str(exc),candidate_available=False,construction_issue='observation_or_initialization')
        finish();return
    scene,_,_=load_scene(source)
    refine_boundaries = bool(scene.get('masks_manifest'))
    diagnostics=[]
    from quality import motion_contract,hinge_evidence_contract
    try:
        for entity in scene['entities']:
            if entity.get('deformation',{}).get('joint_names')==['lid_hinge']:
                states=entity['initialization']['hinge_sequence']
                diagnostics.append(dict(entity=entity['id'],action=motion_contract(states['angles_deg'],recipe['expected_action']),
                    observation=hinge_evidence_contract(states['angles_deg'],states['observed_frames'])))
        if recipe['expected_action'] in ('left_to_right','right_to_left'):
            from source_motion import observed_root_checks
            diagnostics=observed_root_checks(recipe,run_dir,lambda directory,entity:binding(directory,entity,1))
    except ValueError as exc:diagnostics.append(dict(status='diagnostic_unavailable',reason=str(exc)))
    write(out/'source_action_quality.json',diagnostics)
    # Avoid the historical400-step calibration +1000-step fit chain. Semantic
    # articulation stays as initialized; one bounded generic fit refines only
    # the represented human or declared moving rigid entities.
    selected=[e['id'] for e in scene['entities'] if not e['initialization'].get('spatial_hypotheses') and
              (e['initialization']['representation']=='two_hinge_human'
              or (e['motion']!='static' and e['initialization']['representation']=='box'))]
    bend_entities = {entity['id']: entity for entity in spatial.get('entities', []) if 'axis_bend' in entity}
    joint_bends = {eid: entity for eid, entity in bend_entities.items()
                   if interaction_hypotheses and entity['axis_bend'].get('model') == 'spline'}
    legacy_bends = {eid: entity for eid, entity in bend_entities.items() if eid not in joint_bends}
    has_bend = bool(legacy_bends)
    has_corridor = any(event.get('corridor') for _, event in passage_phases)
    terrain_ids = {spec['id'] for spec in structure.get('layout', [])
                   if spec.get('surface_model') in ('terrain', 'auto_ground')} if structure_hypotheses else set()
    terrain_refitted = any(rel['kind'] == 'supported_by' and rel['object'] in terrain_ids
                          for group in groups for phase in group['phases'] for rel in phase['relations'])
    pose_dir = out/('fit_before_support_surface' if terrain_refitted else 'fit')
    visible_dir = out/'fit_before_bend' if has_bend else pose_dir
    fit_dir = out/'fit_before_visibility' if refine_boundaries else visible_dir
    retiming_report = None
    selected_visibility = None
    coarse = out/'occupancy_fit' if interaction_hypotheses or structure_hypotheses else fit_dir
    def fit_occupancy():
        if selected:
            fit(source,coarse,steps=FIT_STEPS,resolution=FIT_RESOLUTION,device='cuda',lr=.002,
                entity_ids=selected,joint_visibility=True,term_weights={'depth_order':20.})
        else:
            coarse.mkdir();write(coarse/'scene.json',scene)
            write(coarse/'report.json',dict(scope='Spatial-hypothesis entities use their joint temporal/reprojection solve',steps=0))
    checkpoints.run('occupancy', [ref(source), selected, FIT_STEPS, FIT_RESOLUTION], coarse, fit_occupancy,
                    required=['scene.json', 'report.json'])
    if structure_hypotheses:
        from scene_baseline.structure_refinement import refine as refine_structure
        structural = out/'structure/scene.json'
        checkpoints.run('structure', [ref(coarse/'scene.json'), ref(saved_structure), ref(run_dir/'rgb.mp4')],
                        structural.parent,
                        lambda: refine_structure(coarse/'scene.json',saved_structure,run_dir/'rgb.mp4',structural.parent),
                        required=['scene.json', 'report.json'])
        result['structure_policy']='source_bound_layout_oriented_assemblies_v1'
    else:
        structural=coarse/'scene.json'
    if joint_bends:
        from scene_baseline.arc_box import fit_scene
        structural = fit_scene(structural, joint_bends, out/'initial_bend', initialize_only=True)
    finite_report = {}
    if interaction_hypotheses and spatial.get('finite_observations'):
        from tools.scene_data.action_constraints import resolve_finite
        fitted, _, bundle = load_scene(structural)
        original = json.loads(saved_interactions.read_text(encoding="utf-8"))
        replacement, document, finite_report = resolve_finite(fitted,bundle,original,spatial['finite_observations'])
        write(out/'finite_geometry.json',finite_report)
        if any(row['status']=='compiled' for row in finite_report.values()):
            structural = out/'finite_structure.json'
            write(structural,replacement)
        if document['groups']:
            saved_interactions = out/'resolved_interaction_hypotheses.json'
            write(saved_interactions,document)
            groups = document['groups']
            passage_phases = [item for group in groups for phase in group['phases'] for item in observed_events(phase)]
        else:
            groups, passage_phases, has_corridor = [], [], False
            interaction_hypotheses = None
    if structure_hypotheses and interaction_hypotheses:
        from scene_baseline.static_occlusion_refinement import refine as refine_static_occlusion
        structural = refine_static_occlusion(structural, structure.get('shapes', []), groups, out/'static_occlusion')
    local_variant = None
    tracks = spatial.get('repeated_member_tracks', {})
    member_specs = [spec for spec in structure.get('shapes', []) if spec.get('member_evidence') or spec.get('member_inventory')] if structure_hypotheses else []
    if tracks and (interaction_hypotheses or member_specs):
        from tools.scene_data.refit_repeated_parts import refine_scene
        fitted_structure, _, arrays = load_scene(structural)
        structural, fitted_structure, tracks, checked_members = refine_scene(
            structural, fitted_structure, arrays, tracks, out/'member_refit', member_specs=member_specs)
    if interaction_hypotheses and tracks:
        from tools.scene_data.bind_scene_parts import bind_interactions, bind_members
        from scene_baseline.passage_events import observed_events
        document = json.loads(saved_interactions.read_text(encoding="utf-8"))
        bindings = bind_members(fitted_structure, arrays, tracks)
        from tools.scene_data.route_evidence import recover, verified_routes
        import numpy as np
        mask_manifest = verify(fitted_structure['masks_manifest'])
        with np.load(verify(json.loads(mask_manifest.read_text(encoding="utf-8"))['data']),
                     allow_pickle=False) as archive:
            occupied = archive['masks'].any(axis=0)
        document, route_tracks, route_bindings, route_specs, aliases = verified_routes(
            document, tracks, bindings[0], checked_members)
        document, evidence_report = recover(
            document, spatial, fitted_structure, arrays, route_tracks, route_bindings,
            route_specs, occupied)
        for eid, mapping in aliases.items():
            bindings[0][eid].update(mapping)
            bindings[1][eid]['verified_inventory_mapping'] = mapping
        evidence_report['verified_inventory_mapping'] = aliases
        write(out/'route_evidence.json', evidence_report)
        from tools.scene_data.action_constraints import rebuild_ledger
        rebuild_ledger(spatial, document['groups'])
        bound, mapping = bind_interactions(document, fitted_structure, arrays, tracks, bindings=bindings)
        write(out/'part_binding.json', mapping)
        if bound['groups']:
            saved_interactions = out/'bound_interaction_hypotheses.json'
            write(saved_interactions, bound)
            groups = bound['groups']
            passage_phases = [item for group in groups for phase in group['phases'] for item in observed_events(phase)]
            has_corridor = any(event.get('corridor') for _, event in passage_phases)
            if any(event.get('corridor') and event.get('source_candidate') for _, event in passage_phases):
                local, _ = bind_interactions(document, fitted_structure, arrays, tracks,
                                             use_shared_route=False, bindings=bindings)
                local_variant = out/'local_interaction_hypotheses.json'
                write(local_variant, local)
        else:
            groups, passage_phases, has_corridor = [], [], False
            interaction_hypotheses = None
    if passage_phases:
        from scene_baseline.passage_views import export as export_passage_views
        export_passage_views(structural, passage_phases, out/'passage_initial')
    if interaction_hypotheses:
        from scene_baseline.interaction_refinement import refine
        crops = {spec['id']: spec['continuous_crop_spans'] for spec in spatial.get('entities', [])
                 if spec.get('continuous_crop_spans')}
        if crops:
            import numpy as np
            from scene_baseline.continuous_crop import adjacent_visibility
            from scene_baseline.storage import read_json
            from scene_baseline.structure_refinement import polygon_mask

            fitted, _, _ = load_scene(structural)
            data = read_json(verify(fitted['masks_manifest']))['data']
            with np.load(verify(data), allow_pickle=False) as archive:
                masks, mask_ids = archive['masks'], archive['ids'].tolist()
            for eid, spans in crops.items():
                if eid not in mask_ids:
                    continue
                index = mask_ids.index(eid)
                blocked = np.delete(masks, index, axis=0).any(axis=0)
                for group in groups:
                    for phase in group['phases']:
                        for rel in phase.get('relations', ()):
                            if rel['kind'] == 'occludes' and rel['object'] == eid and rel['basis'] == 'observed':
                                for row in rel.get('source_regions', ()):
                                    blocked[row['frame']] |= polygon_mask(row['polygon'], *blocked.shape[1:])
                for span in spans:
                    span['visible_context'] = adjacent_visibility(masks[index], span, blocked)
        pre_interaction_dir = fit_dir
        if has_corridor:
            fit_dir = out/'interaction_fit'
        fitted_scene = refine(structural, saved_interactions, out/'recipe.json', run_dir/'rgb.mp4', fit_dir,
                              steps=FIT_STEPS, source_crops=crops)
        if has_corridor:
            from scene_baseline.corridor_retiming import refine as refine_timing
            retimed_dir = (out/'shared_candidate' if local_variant else
                           out/'fit_before_visibility' if refine_boundaries else visible_dir)
            retimed_scene = refine_timing(fitted_scene, fit_dir/'report.json', retimed_dir,
                                          source_crops=crops, groups=groups)
            retiming_report = retimed_dir/'report.json'
            if local_variant:
                from shutil import copyfile
                from tools.scene_data.route_acceptance import compare_candidates
                local_fit = out/'local_candidate'
                local_scene = refine(structural, local_variant, out/'recipe.json', run_dir/'rgb.mp4', local_fit,
                                     steps=FIT_STEPS, source_crops=crops)
                common = json.loads(local_variant.read_text(encoding="utf-8"))['groups']
                candidates = {'shared': retimed_scene, 'local': local_scene}
                timing = json.loads(retiming_report.read_text(encoding="utf-8"))
                if any(row.get('strong_windows') or row.get('side_witnesses') or row.get('crop_spans')
                       or row.get('surface_witnesses')
                       for row in timing['entities'].values()):
                    candidates['shared_before_retiming'] = fitted_scene
                from scene_baseline.terminal_sweep import refine as refine_terminal
                from scene_baseline.visibility_transition import refine as refine_visibility
                def finalize_route(name, candidate):
                    stage = out/'route_candidate_reviews'/name
                    candidate = refine_terminal(candidate, common, spatial, stage/'terminal_sweep')
                    if refine_boundaries:
                        visibility = stage/'visibility'
                        refine_visibility(candidate, spatial, visibility, scan_masks=True, groups=common)
                        candidate = visibility/'scene.json'
                    return candidate

                finalized = {name: finalize_route(name, candidate) for name, candidate in candidates.items()}
                from tools.scene_data.action_constraints import rebuild_ledger
                rebuild_ledger(spatial, common)
                selected_route, scores = compare_candidates(finalized, common, spatial, finite_report=finite_report)
                selected_scene = finalized[selected_route]
                audit = json.loads((selected_scene.parent/'selection_events.json').read_text(encoding='utf-8'))
                from scene_baseline.local_occlusion_refinement import eligible_entities, select as select_local
                scene, _, _ = load_scene(selected_scene)
                local_scene_applied = False
                if eligible_entities(scene, audit['events']):
                    trial = refine(structural, local_variant, out/'recipe.json', run_dir/'rgb.mp4',
                                   out/'scene_occlusion_fit', steps=FIT_STEPS, source_crops=crops,
                                   full_scene_occlusion=True)
                    refined_trial = finalize_route('scene_occlusion', trial)
                    restored = select_local(selected_scene, audit, refined_trial, common, spatial,
                                            out/'scene_occlusion_selection', finite_report=finite_report)
                    if restored != selected_scene:
                        selected_scene, local_scene_applied = restored, True
                write(out/'route_selection.json', dict(selected=selected_route, candidates=scores,
                    scoped_scene_occlusion=local_scene_applied, selected_scene=ref(selected_scene)))
                pre_interaction_dir.mkdir()
                copyfile(selected_scene, pre_interaction_dir/'scene.json')
                if refine_boundaries:
                    selected_visibility = finalized[selected_route].parent
                retiming_report = None
                fit_dir = pre_interaction_dir
                report_dir = local_fit if selected_route == 'local' else out/'interaction_fit'
                copyfile(report_dir/'report.json', fit_dir/'report.json')
                groups = common
                passage_phases = [item for group in groups for phase in group['phases']
                                  for item in observed_events(phase)]
        result['interaction_policy']='prompt_assessed_source_positive_group_refinement_v1'
    elif structure_hypotheses or structural != fit_dir/'scene.json':
        import shutil
        fit_dir.mkdir(exist_ok=True)
        shutil.copyfile(structural,fit_dir/'scene.json')
    if refine_boundaries:
        from scene_baseline.visibility_transition import refine as refine_visibility
        visibility_input = retiming_report.with_name('scene.json') if retiming_report else fit_dir/'scene.json'
        if selected_visibility:
            from shutil import copyfile
            visible_dir.mkdir(exist_ok=True)
            copyfile(fit_dir/'scene.json', visible_dir/'scene.json')
            copyfile(selected_visibility/'visibility_report.json', visible_dir/'visibility_report.json')
        else:
            if interaction_hypotheses:
                from scene_baseline.terminal_sweep import refine as refine_terminal
                visibility_input = refine_terminal(visibility_input, groups, spatial, out/'terminal_sweep')
            refine_visibility(visibility_input, spatial, visible_dir, scan_masks=True, groups=groups)
        result['visibility_policy'] = 'source_bound_local_geometry_transitions'
    if has_bend:
        from shutil import copyfile
        from scene_baseline.arc_box import fit_scene
        bend_input = visible_dir if refine_boundaries else retiming_report.parent if retiming_report else fit_dir
        fit_scene(bend_input/'scene.json', legacy_bends, out/'bend_feedback')
        pose_dir.mkdir()
        copyfile(out/'bend_feedback/scene.json', pose_dir/'scene.json')
        result['axis_bend_policy'] = 'source_bound_curve_with_same_pose_straight_review'
    if terrain_refitted:
        from shutil import copyfile
        from scene_baseline.terrain import refine_support_surfaces
        refine_support_surfaces(pose_dir/'scene.json', groups, out/'fit', spatial=spatial)
        visibility_report = visible_dir/'visibility_report.json'
        if visibility_report.is_file():
            copyfile(visibility_report, out/'fit/visibility_report.json')
    if joint_bends:
        from scene_baseline.arc_box import fit_scene
        output = out/('joint_bend_feedback' if legacy_bends else 'bend_feedback')
        fit_scene(out/'fit/scene.json', joint_bends, output, report_only=True)
        result['axis_bend_policy'] = 'source_bound_spline_in_joint_scene_fit'
    if structure_hypotheses:
        from scene_baseline.structure_refinement import feedback as structure_feedback
        structure_feedback(out/'fit/scene.json',out/'structure/report.json',out/'structure_feedback')
    if passage_phases:
        export_passage_views(out/'fit/scene.json', passage_phases, out/'passage_final', structural)
    if groups or spatial:
        from scene_baseline.event_review import review as review_events
        from tools.scene_data.action_constraints import rebuild_ledger
        rebuild_ledger(spatial, groups)
        review_events(out/'fit/scene.json', groups, spatial, out/'final_events.json')
        write(out/'geometry_review_context.json', dict(scene=ref(out/'fit/scene.json'),
            audit=ref(out/'final_events.json'), groups=groups, spatial=spatial, finite_report=finite_report))
        if spatial.get('action_ledger'):
            from tools.scene_data.action_constraints import verify_actions
            events = json.loads((out/'final_events.json').read_text(encoding="utf-8"))['events']
            actions = verify_actions(spatial['action_ledger'],events,finite_report)
            write(out/'action_coverage.json',dict(scene=ref(out/'fit/scene.json'), actions=actions,
                required_failures=[a['id'] for a in actions if a['required'] and a['status']!='verified']))

        if 'repeated_member_tracks' in spatial and passage_phases:
            from tools.scene_data.route_acceptance import assessment
            events = json.loads((out/'final_events.json').read_text(encoding="utf-8"))['events']
            write(out/'route_acceptance.json', dict(scene=ref(out/'fit/scene.json'), **assessment(events)))
    if 'source_observations' in spatial:
        from scene_baseline.passage_views import export as export_views
        from tools.scene_data.observation_timeline import review_focus
        events = json.loads((out/'final_events.json').read_text(encoding="utf-8"))['events']
        subjects, obstacles, focus, detailed = review_focus(
            spatial['source_observations'], bend_entities, groups, events)
        modeled, _, _ = load_scene(out/'fit/scene.json')
        known = {e['id'] for e in modeled['entities']}
        subjects = (subjects or {e['id'] for e in modeled['entities'] if e['motion'] != 'static'} or known) & known
        if subjects:
            export_views(out/'fit/scene.json', passage_phases, out/'scene_views', source,
                         subjects=subjects, obstacles=obstacles & known, focus=focus,
                         video=detailed or bool(passage_phases))
    review(source,out/'fit/scene.json',out/'review')
    evaluate(out/'fit/scene.json',out/'components.json')
    run(GF,'-m','scene_baseline.render_proxy','--scene',out/'fit/scene.json','--out',out/'render','--width',256)
    if spatial_hypotheses:
        from scene_baseline.spatial_feedback import render as spatial_feedback
        spatial_feedback(out/'fit/scene.json',out/'spatial_feedback')
    result.update(scene=ref(out/'fit/scene.json'),candidate_available=True,
        diagnostics=dict(whole_scene=ref(out/'review/review.json'),components=ref(out/'components.json'),source_action=ref(out/'source_action_quality.json')),
        reason='Agent judges coarse control usefulness from source/proxy imagery and time sequence; numeric failures do not reject this candidate')
    interaction_report = fit_dir / 'report.json'
    if interaction_hypotheses and interaction_report.is_file():
        result['diagnostics']['interaction'] = ref(interaction_report)
    if (out/'final_events.json').is_file():
        result['diagnostics']['final_events'] = ref(out/'final_events.json')
    if terrain_refitted:
        result['diagnostics']['support_surfaces'] = ref(out/'fit/support_surface_report.json')
    if retiming_report:
        result['diagnostics']['corridor_retiming'] = ref(retiming_report)
    finish()


def package(recipe,out,run_dir,result):
    from runner import run,GF
    from audit_conditioning_lineage import audit as audit_lineage
    out=Path(out)
    if result.get('review_policy')!=POLICY:raise ValueError('Candidate is not from the agent review flow')
    decision=validate_decision(out)
    approval=json.loads((out/'acceptance.json').read_text(encoding="utf-8"))
    if result.get('scene')!=ref(out/'fit/scene.json') or approval['scene']!=result['scene']:raise ValueError('Reviewed scene changed')
    write(out/'conditioning_spec.json',dict(references=recipe['appearance'],prompt=decision['control_prompt'],
        duration_s=recipe.get('source_duration_s',4),review_policy=POLICY,
        agent_decision=ref(out/'agent_decision.json'),training_accepted=False))
    run(GF,'-m','scene_baseline.package_conditioning','--scene',out/'fit/scene.json','--run',run_dir,
        '--render',out/'render','--spec',out/'conditioning_spec.json','--out',out/'conditioning')
    lineage=audit_lineage(out/'conditioning',out/'render',out/'conditioning/conditioning_lineage',allow_pending_root=True)
    write(out/'conditioning/conditioning_lineage/quality.json',lineage)
    # File/video identity is an execution invariant, not a visual quality score.
    if not lineage['passed']:raise ValueError('Packaged video differs from the reviewed render; inspect export before submission')
    write(out/'conditioning/acceptance.json',dict(**approval,conditioning_lineage=ref(out/'conditioning/conditioning_lineage/quality.json')))
