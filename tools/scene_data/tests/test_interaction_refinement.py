"""Source/prompt separation and a real optimizer/independent-render regression."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_baseline.interaction_refinement import validate, refine, SCHEMA
from scene_baseline.storage import reference
from scene_baseline.geometry import box_matrix, scene_parts, render_parts


class InteractionTests(unittest.TestCase):
    def test_visibility_envelope_requires_a_witness_and_positive_inside_fragment(self):
        from scene_baseline.ownership_evidence import clipped_observation_frames

        masks = np.zeros((7, 30, 40), dtype=bool)
        masks[:3, 8:25, 12:22] = True
        masks[3, 19:25, 21:24] = True
        masks[4, 19:25, 0:3] = True
        masks[6, 19:25, 19:22] = True
        self.assertEqual(clipped_observation_frames(masks, [0,1,2,3,4,5,5]), [3])

    def test_source_ray_counts_a_missing_proxy_and_a_nearer_blocker(self):
        import torch
        from scene_baseline.interaction_refinement import visible_owner_residual

        alpha = torch.tensor([.8, .8, .2, .8], requires_grad=True)
        depth = torch.tensor([3., 2., torch.inf, 3.])
        other = (torch.tensor([.8, .8, .8, .8]), torch.tensor([2., 3., 2., 2.]))
        evidence = torch.tensor([True, True, True, False])
        loss, nearest = visible_owner_residual(alpha, depth, [other], evidence, 1.)
        self.assertAlmostEqual(float(loss), 2/3)
        torch.testing.assert_close(nearest, other[1])
        loss.backward()
        self.assertLess(alpha.grad[2], 0.)
        self.assertEqual(alpha.grad[3], 0.)

    def test_structural_source_region_and_instance_masks_share_exclusive_ownership(self):
        from scene_baseline.ownership_evidence import source_owners

        masks = np.zeros((1, 2, 10, 10), dtype=bool)
        masks[0, :, 2:6, 2:6] = True
        relation = dict(subject='partition', source_regions=[
            dict(frame=1, polygon=[[.4, .4], [.9, .4], [.9, .9], [.4, .9]]),
        ])
        visible = source_owners(masks, ['actor'], [relation])
        self.assertTrue(visible['actor'][0, 5, 5])
        self.assertFalse(visible['actor'][1, 5, 5])
        self.assertFalse(visible['partition'][1, 5, 5])
        self.assertTrue(visible['partition'][1, 8, 8])
        self.assertFalse(visible['partition'][0].any())

    def test_ordinal_residual_only_uses_overlapping_source_rays(self):
        import torch
        from scene_baseline.source_visibility_constraints import ordinal_residual

        owner = torch.tensor([3., 2., 3., 3.], requires_grad=True)
        other = torch.tensor([2., 3., torch.inf, 2.], requires_grad=True)
        evidence = torch.tensor([True, True, True, False])
        ordinal_residual(owner, other, evidence, 1.).backward()
        self.assertGreater(owner.grad[0], 0.)
        torch.testing.assert_close(owner.grad[1:], torch.zeros(3))
        torch.testing.assert_close(other.grad, -owner.grad)

    def test_passage_penalizes_missing_crossing_and_wrong_side(self):
        import torch
        from scene_baseline.passage_events import crossing_terms, crossing_report

        progress = torch.tensor([-1., -.2, .8])
        side = torch.full_like(progress, 1.5)
        valid, _ = crossing_terms(progress, side, 10, 1)
        wrong, _ = crossing_terms(progress, -side, 10, 1)
        missing, _ = crossing_terms(progress-2, side, 10, 1)
        self.assertGreater(float(wrong), float(valid))
        self.assertGreater(float(missing), float(valid))
        hit, = crossing_report(progress, side, 10, 1)
        self.assertAlmostEqual(hit['frame'], 11.2, places=5)
        self.assertTrue(hit['side_matches'])

    def test_swept_station_detects_collision_off_the_frame_midpoint(self):
        import torch
        from scene_baseline.passage_events import swept_segment_depth

        first = torch.tensor([[-1., 0., 0.]])
        last = torch.tensor([[5., 0., 0.]])
        miss = torch.tensor([[0., .7, 0.]])
        for kind in ('box', 'cylinder', 'sphere'):
            self.assertGreater(float(swept_segment_depth(first, last, kind)), 0.)
            self.assertLessEqual(float(swept_segment_depth(first+miss, last+miss, kind)), 0.)

    def test_corridor_gate_windows_are_used_as_source_passages(self):
        from scene_baseline.passage_events import observed_events, validate
        primary = dict(subject='sweep', object='posts', axis='x', object_part='second',
                       side='far', evidence='Visible alternating sides',
                       crossings=[dict(part='occupancy', landmark='head', frames=[2, 4])],
                       corridor=[dict(object_part='first', side='near', evidence='Early passage',
                                      crossings=[dict(part='occupancy', landmark='rear', frames=[0, 2])]),
                                 dict(object_part='second', side='far', evidence='Late passage')])
        phase = dict(frames=[0, 4], passage_events=[primary])
        rows = list(observed_events(phase))
        self.assertEqual([event['object_part'] for _, event in rows], ['first', 'second'])
        self.assertEqual(rows[0][1]['crossings'][0]['frames'], [0, 2])
        validate([event for _, event in rows], 0, 4, {'sweep': ['root']}, {'sweep', 'posts'})

    def test_corridor_requires_observed_landmarks_and_follows_the_path_between_frames(self):
        import torch
        from scene_baseline.passage_events import validate as validate_passages
        from scene_baseline.route_corridor import evaluate_sweep, seed_path

        event = dict(subject='sweep', object='obstacles', object_part='post',
                     axis='x', side='near', evidence='The front passes on the near side.',
                     corridor=[dict(object_part='post', side='near', evidence='Source frame')],
                     crossings=[dict(part='occupancy', landmark='front', frames=[0, 2])])
        validate_passages([event], 0, 2, {'sweep': ['root']}, {'sweep', 'obstacles'})
        del event['crossings'][0]['landmark']
        event['crossings'][0]['station'] = 1.
        with self.assertRaisesRegex(ValueError, 'named sweep landmarks'):
            validate_passages([event], 0, 2, {'sweep': ['root']}, {'sweep', 'obstacles'})

        x, _, _ = seed_path(-1., 1., np.array([[-1.+2/127+1e-8, .5]]), .1)
        self.assertTrue((np.diff(x.astype('float32')) > 0).all())
        # Endpoints lie on y=0. Interpolation must reach the route's waypoint,
        # which clears the obstacle where the endpoint chord would cross it.
        distance = np.sqrt(2.)
        route = dict(points=[[-1.,0.,0.],[0.,1.,0.],[1.,0.,0.]],
                     progress=[0.,2*distance],times_s=[0.,1.],length=.2)
        centers = evaluate_sweep(route,.5,3)
        torch.testing.assert_close(centers[1], torch.tensor([0.,1.,0.],dtype=centers.dtype))
        self.assertGreater(float(centers[:,1].min()), .9)

    def test_traversal_preserves_identity_and_crosses_at_the_observed_key(self):
        from scene_baseline.interaction_refinement import seed_traversal

        a = dict(c2w=np.tile(np.eye(4),(5,1,1)))
        a['c2w'][:,0,3] = np.linspace(-.1,.1,5)
        original = np.tile([0.,0.,2.], (5,1))
        passage = dict(origin=[0,0,4], inward=[0,0,1], right=[1,0,0], width=1.)
        keys = [dict(frame=t,distance=s) for t,s in [(0,-1.),(2,0.),(4,.75)]]
        corrected, idx, target, ratio = seed_traversal(original,a,passage,keys,np.ones(5,dtype=bool))
        np.testing.assert_array_equal(idx, np.arange(5))
        np.testing.assert_allclose(corrected[:,2]-4., target)
        np.testing.assert_allclose(corrected-a['c2w'][:,:3,3],
                                   (original-a['c2w'][:,:3,3])*ratio[:,None])
        with self.assertRaises(ValueError):
            seed_traversal(original,a,passage,keys,np.array([True,True,False,True,True]))
        doorway = dict(passage, origin=[0.,-.2,4.], up=[0.,-1.,0.], height=2.)
        supported, _, _, _ = seed_traversal(original,a,doorway,keys,np.ones(5,dtype=bool),
                                           root_is_support_point=True)
        self.assertGreaterEqual((supported[2]-doorway['origin']) @ doorway['up'], 0.)
        np.testing.assert_allclose(supported[:,2]-4., target)
        np.testing.assert_allclose(supported[0], corrected[0])

    def test_rotated_support_relation_keeps_anchor_on_finite_surface(self):
        from scipy.spatial.transform import Rotation
        import torch
        from scene_baseline.interaction_refinement import support_residual
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('y', .7).as_matrix() @ np.diag([2., .1, .5])
        pose[:3, 3] = [1., 2., 3.]
        local = np.array([[.1, .5, .3], [.1, 1.5, .9]])
        world = torch.tensor(local@pose[:3, :3].T+pose[:3, 3], requires_grad=True)
        error = support_residual(world, torch.tensor(np.repeat(pose[None], 2, axis=0)))
        np.testing.assert_allclose(error.detach(), [[0.,0.,0.],[0.,.4,.2]], atol=1e-8)
        error.square().sum().backward()
        self.assertGreater(float(world.grad[1].norm()), 0.)

    def test_face_support_leaves_unseen_gap_and_earlier_key_untouched(self):
        from scipy.spatial.transform import Rotation
        from scene_baseline.interaction_refinement import seed_face_support

        root = np.repeat(np.eye(4)[None], 6, axis=0)
        root[:, :3, :3] = Rotation.from_euler('z', .4).as_matrix()
        root[:, 1, 3] = 1.4
        original = root.copy()
        anchors = np.array([[x, -.5, z] for x in [-.5, .5] for z in [-.5, .5]])
        identity = np.repeat(np.eye(4)[None], 6, axis=0)
        shown = np.array([True, True, False, True, True, True])
        active = np.arange(6) == 5
        fitted = seed_face_support(root, identity, identity, anchors, active, shown, [1, 3, 5])
        np.testing.assert_allclose(fitted[:4], original[:4])
        self.assertGreater(np.linalg.norm(fitted[4]-original[4]), 0)
        contact = anchors @ fitted[5, :3, :3].T + fitted[5, :3, 3]
        np.testing.assert_allclose(contact[:, 1], .5, atol=1e-7)

    def fixture(self, root):
        n=5;h=w=48
        source=root/'rgb.mp4';source.write_bytes(b'synthetic source identity')
        recipe=root/'recipe.json';recipe.write_text(json.dumps(dict(source_prompt='Two people hold a visible parcel above a counter.')))
        geometry=root/'geometry.json';geometry.write_text('{}')
        scene_path=root/'input_scene.json'
        def entity(eid,center,size,motion='static'):
            poses=np.tile(np.eye(4),(1 if motion=='static' else n,1,1));poses[:,:3,3]=center
            return dict(id=eid,motion=motion,entity_to_world=poses.tolist(),renderable=[True]*n,
                parts=[dict(id='occupancy',kind='box',canonical_to_entity=box_matrix([0,0,0],size).tolist())],
                initialization=dict(representation='box'))
        scene=dict(schema='scene_baseline.scene.v1',ground_normal=[0,-1,0],geometry_manifest=reference(geometry),
            hypothesis=reference(geometry),masks_manifest=reference(geometry),entities=[
                entity('parcel',[0,0,4.25],[.6,.3,.2],'rigid'),
                entity('counter',[0,.25,4],[2,1.5,.5]),
                entity('background',[-2,0,6],[.3,1,.3])])
        scene_path.write_text(json.dumps(scene))
        a=dict(depth=np.full((n,h,w),4.),K=np.tile([[65,0,23.5],[0,65,23.5],[0,0,1]],(n,1,1)),
            c2w=np.tile(np.eye(4),(n,1,1)))
        solo=[]
        for t in range(n):
            _,labels=render_parts([p for p in scene_parts(scene,t) if p['entity_id']=='parcel'],a['K'][t],a['c2w'][t],h,w)
            solo.append(labels>=0)
        masks=np.stack([solo,np.zeros((n,h,w),bool),np.zeros((n,h,w),bool)])
        doc=dict(schema=SCHEMA,reviewer='test Agent',analysis='Source visibly contains a parcel; test initial wrong counter occlusion.',
            recipe=reference(recipe),source_video=reference(source),geometry=reference(geometry),
            prompt_assessment=[dict(quote='visible parcel',status='supported',evidence='source-positive parcel observation')],
            groups=[dict(evidence='full synthetic clip',members=[dict(entity='parcel',adjust=['root']),dict(entity='counter',adjust=['root'])],
                phases=[dict(frames=[0,n-1],evidence='visible throughout',relations=[dict(kind='visible',subject='parcel',basis='observed',evidence='source positive pixels',evidence_frames=[0,n-1])])])])
        interactions=root/'interactions.json';interactions.write_text(json.dumps(doc))
        return scene, a, masks, doc, (scene_path,interactions,recipe,source,root/'refined')

    def test_finite_barrier_runs_through_optimizer_and_final_geometry_audit(self):
        from scene_baseline.event_review import review

        with tempfile.TemporaryDirectory() as folder:
            scene, arrays, masks, doc, args = self.fixture(Path(folder))
            arrays['times_s'] = np.arange(len(arrays['depth'])) / 12
            actor, barrier = scene['entities'][:2]
            root = np.asarray(actor['entity_to_world']).copy()
            root[:, :3,:3] = np.eye(3)
            root[:, :3,3] = np.c_[np.zeros(len(root)),np.full(len(root),-.30),
                                  np.linspace(3.1,4.8,len(root))]
            actor['entity_to_world'] = root.tolist()
            actor['parts'][0]['canonical_to_entity'] = np.diag([.18,.14,.23,1]).tolist()
            rail = np.eye(4)
            rail[:3,3] = [0,0,4.]
            barrier['entity_to_world'] = [rail.tolist()]
            barrier['parts'][0]['canonical_to_entity'] = np.diag([.8,.08,.08,1]).tolist()
            for frame in range(len(root)):
                _, labels = render_parts(scene_parts(dict(entities=[actor]),frame),
                                         arrays['K'][frame], arrays['c2w'][frame], 48,48)
                masks[0,frame] = labels >= 0
            group = doc['groups'][0]
            group['members'] = [dict(entity='parcel',adjust=['root']),dict(entity='counter',adjust=[])]
            group['phases'] = [dict(frames=[0,4],evidence='visible approach and exit',relations=[],
                passage_events=[dict(subject='parcel',object='counter',object_part='occupancy',axis='z',
                    side='above',finite_span=True,evidence='physical span viewed before crossing',
                    crossings=[dict(part='occupancy',anchor=[0,0,0],frames=[1,4])])])]
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene',return_value=(scene,None,arrays)), \
                 patch('scene_baseline.scene.load_observations',
                       return_value=(None,None,None,None,masks,['parcel','counter','background'])):
                output = refine(*args,steps=5,device='cpu')
            fitted = json.loads(output.read_text())
            audit = Path(folder)/'event_audit.json'
            with patch('scene_baseline.event_review.load_scene',return_value=(fitted,None,arrays)):
                review(output,doc['groups'],{},audit)
            event, = json.loads(audit.read_text())['events']
            hit, = event['crossings'][0]['hits']
            self.assertTrue(hit['within_span'])
            self.assertGreater(hit['clearance_radii'],0.)
            self.assertEqual(event['sampled_penetration'],0.)

    def test_parcel_follows_moving_platform_in_its_local_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            scene, a, masks, doc, args = self.fixture(Path(folder))
            parcel, platform = scene['entities'][:2]
            platform['motion'] = 'rigid'
            poses = np.repeat(np.asarray(platform['entity_to_world']), 5, axis=0)
            poses[:, :3, :3] = np.diag([1., -1., -1.])
            poses[:, :3, 3] = np.stack([np.linspace(-.18, .18, 5),
                                        np.full(5, .875), np.full(5, 4.25)], axis=-1)
            platform['entity_to_world'] = poses.tolist()
            expected = copy.deepcopy(parcel)
            poses_on_platform = np.asarray(expected['entity_to_world'])
            poses_on_platform[:, :3, 3] = poses[:, :3, 3] + [0., -.9, 0.]
            expected['entity_to_world'] = poses_on_platform.tolist()
            for frame in range(5):
                _, labels = render_parts(scene_parts(dict(entities=[expected]), frame),
                                         a['K'][frame], a['c2w'][frame], 48, 48)
                masks[0, frame] = labels >= 0
            group = doc['groups'][0]
            group['members'] = [dict(entity='parcel', adjust=['root'])]
            group['phases'][0]['relations'] = [
                dict(kind='supported_by', subject='parcel', subject_part='occupancy',
                     object='counter', object_part='occupancy', subject_anchor=[0,.5,0],
                     tangent_motion='follow', basis='observed', evidence='Box travels on the platform',
                     evidence_frames=[0,4])]
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene',return_value=(scene,None,a)), \
                 patch('scene_baseline.scene.load_observations',
                       return_value=(None,None,None,None,masks,['parcel','counter','background'])):
                fitted = json.loads(refine(*args,steps=120,device='cpu').read_text())
            roots = np.asarray(fitted['entities'][0]['entity_to_world'])[:, :3, 3]
            self.assertGreater(roots[-1,0] - roots[0,0], .20)
            self.assertLess(np.max(np.abs(roots[:,1] + .025)), .04)
            np.testing.assert_array_equal(fitted['entities'][1]['entity_to_world'], poses)

    def test_binding_and_prompt_only_geometry_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            scene,a,masks,doc,args=self.fixture(Path(folder))
            def check(d):return validate(d,args[2],args[3],Path(scene['geometry_manifest']['path']),{'parcel','counter','background'},5)
            check(doc)
            wrong=copy.deepcopy(doc);wrong['recipe']['sha256']='other prompt'
            with self.assertRaises(ValueError):check(wrong)
            wrong=copy.deepcopy(doc);wrong['groups'][0]['phases'][0]['relations'][0]['basis']='prompt_only'
            with self.assertRaises(ValueError):check(wrong)
            wrong=copy.deepcopy(doc);wrong['prompt_assessment'][0]['quote']='Not in the original prompt'
            with self.assertRaises(ValueError):check(wrong)

    def test_contradicted_prompt_is_recorded_but_does_not_create_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            scene,a,masks,doc,args=self.fixture(Path(folder))
            doc['prompt_assessment'].append(dict(quote='Two people hold',status='contradicted',evidence='not completed'))
            semantic=dict(kind='semantic',subject='parcel',basis='prompt_only',evidence='desired event, not a measured pose',evidence_frames=[0])
            doc['groups'][0]['phases'][0]['relations'].append(semantic)
            validate(doc,args[2],args[3],Path(scene['geometry_manifest']['path']),{'parcel','counter','background'},5)

    def test_joint_solver_recovers_visible_parcel_and_preserves_unrelated_entity(self):
        with tempfile.TemporaryDirectory() as folder:
            scene,a,masks,doc,args=self.fixture(Path(folder))
            original=copy.deepcopy(scene)
            # The selected track supplies its own visibility without a redundant declaration.
            doc['groups'][0]['phases'][0]['relations'] = []
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene',return_value=(scene,None,a)), \
                 patch('scene_baseline.scene.load_observations',return_value=(None,None,None,None,masks,['parcel','counter','background'])):
                result=refine(*args,steps=60,device='cpu')
            corrected=json.loads(result.read_text())
            self.assertEqual(scene,original)
            self.assertEqual(corrected['entities'][2],original['entities'][2])
            self.assertEqual(len(corrected['entities'][1]['entity_to_world']),1)
            def coverage(s):
                parts=scene_parts(s,2);_,labels=render_parts(parts,a['K'][2],a['c2w'][2],48,48)
                visible=np.isin(labels,[i for i,p in enumerate(parts) if p['entity_id']=='parcel'])
                return (visible&masks[0,2]).sum()/masks[0,2].sum()
            self.assertGreater(coverage(corrected),coverage(original)+.5)
            report = json.loads((args[-1]/'report.json').read_text())
            self.assertEqual(report['visibility_subjects'], ['parcel'])
            factor = report['changes']['parcel']['shared_scale']
            self.assertEqual(factor, 1.0)
            expected = np.array(original['entities'][0]['parts'][0]['canonical_to_entity'])
            expected[:3] *= factor
            np.testing.assert_allclose(corrected['entities'][0]['parts'][0]['canonical_to_entity'], expected)
            self.assertFalse(report['automatic_acceptance'])

    def test_local_occlusion_compares_named_parts_and_reports_before_after(self):
        with tempfile.TemporaryDirectory() as folder:
            scene, a, masks, doc, args = self.fixture(Path(folder))
            counter = scene['entities'][1]
            counter['parts'].append(dict(
                id='side', kind='box',
                canonical_to_entity=box_matrix([1.5, 0, -1], [.2, .6, .2]).tolist()))
            region = dict(frame=2, polygon=[[.47,.48],[.53,.48],[.53,.52],[.47,.52]])
            relation = dict(kind='occludes', subject='parcel', subject_part='occupancy',
                            object='counter', object_part='occupancy', basis='observed',
                            evidence='Parcel hides the middle of the counter.', evidence_frames=[2],
                            source_regions=[region])
            doc['groups'][0]['phases'][0]['relations'] = [relation]
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene', return_value=(scene, None, a)), \
                 patch('scene_baseline.scene.load_observations',
                       return_value=(None, None, None, None, masks, ['parcel', 'counter', 'background'])):
                refine(*args, steps=60, device='cpu')
            report = json.loads((args[-1]/'report.json').read_text())
            binding, = report['local_occlusion']
            before, = binding['before']
            after, = binding['after']
            self.assertEqual(binding['object_part'], 'occupancy')
            self.assertGreater(before['wrong_order'], 0, binding)
            self.assertGreater(after['pair_overlap'], 0)
            self.assertEqual(after['wrong_order'], 0)
            self.assertGreater(after['visible_in_scene'], before['visible_in_scene'])

    def test_foreground_wall_constraint_uses_the_joint_solution(self):
        with tempfile.TemporaryDirectory() as folder:
            scene, a, masks, doc, args = self.fixture(Path(folder))
            wall = scene['entities'][1]
            wall['initialization'] = dict(representation='layout_surface', role='wall')
            doc['groups'][0]['members'][0].update(
                adjust=['root', 'shared_scale'],
                scale_evidence='The measured width at the observed front surface supports a smaller parcel.',
            )
            doc['groups'][0]['members'][1]['adjust'] = []
            doc['groups'][0]['phases'][0]['relations'] = [dict(
                kind='in_front_of', subject='parcel', object='counter', basis='observed',
                evidence='Parcel is visible in front of the plane', evidence_frames=[2])]
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene', return_value=(scene, None, a)), \
                 patch('scene_baseline.scene.load_observations', return_value=(None,None,None,None,masks[:1],['parcel'])):
                output = refine(*args, steps=60, device='cpu')
            result = json.loads(output.read_text())
            report = json.loads((args[-1]/'report.json').read_text())
            relation, = report['foreground']
            self.assertLess(relation['minimum_clearance_before'], 0)
            self.assertGreater(relation['minimum_clearance_after'], 0)
            self.assertLess(float(report['changes']['parcel']['shared_scale']), 1)
            np.testing.assert_allclose(result['entities'][0]['entity_to_world'][2][2][3]
                                       + result['entities'][0]['parts'][0]['canonical_to_entity'][2][2]/2,
                                       3.75-relation['minimum_clearance_after'], atol=1e-5)

    def test_joint_extent_variables_have_valid_gradients(self):
        with tempfile.TemporaryDirectory() as folder:
            scene,a,masks,doc,args=self.fixture(Path(folder))
            for member in doc['groups'][0]['members']:
                member['adjust'].append('box_extent')
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene',return_value=(scene,None,a)), \
                 patch('scene_baseline.scene.load_observations',return_value=(None,None,None,None,masks,['parcel','counter','background'])):
                result=refine(*args,steps=3,device='cpu')
            corrected=json.loads(result.read_text())
            self.assertEqual(corrected['entities'][2],scene['entities'][2])
            report=json.loads((args[-1]/'report.json').read_text())
            self.assertTrue(np.isfinite(report['best_loss']))

    def test_fixed_occluder_conflict_does_not_expand_small_subject(self):
        with tempfile.TemporaryDirectory() as folder:
            scene,a,masks,doc,args=self.fixture(Path(folder))
            # The scene cannot satisfy visibility and projection simultaneously.
            # Preserve useful occupancy and leave conflict for Agent analysis.
            doc['groups'][0]['members'][1]['adjust']=[]
            args[1].write_text(json.dumps(doc))
            with patch('scene_baseline.scene.load_scene',return_value=(scene,None,a)), \
                 patch('scene_baseline.scene.load_observations',return_value=(None,None,None,None,masks,['parcel','counter','background'])):
                result=refine(*args,steps=60,device='cpu')
            corrected=json.loads(result.read_text())
            def bounds(s):
                part=scene_parts(s,2)[0];M=np.asarray(part['canonical_to_world'])
                corners=np.array(np.meshgrid(*[[-.5,.5]]*3)).reshape(3,-1).T
                xyz=corners@M[:3,:3].T+M[:3,3]
                pixel=xyz@a['K'][2].T;uv=pixel[:,:2]/pixel[:,2:]
                return uv.min(0),uv.max(0)
            lo,hi=bounds(scene);newlo,newhi=bounds(corrected)
            drift=np.max(np.abs(np.r_[newlo-lo,newhi-hi])/np.tile(hi-lo,2))
            self.assertLess(drift,.1)


if __name__=='__main__':unittest.main()
