"""Behavioral regressions for shared perspective, voids and source binding."""
import copy
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scene_baseline.structure_refinement import (SCHEMA, validate, fit_assembly, cut_wall_openings,
    ground_model, layout_surface, camera_arrays, project, prepare_camera)
from scene_baseline.geometry import scene_parts, render_parts
from scene_baseline.storage import reference


def cameras(moving=False):
    n,h,w=5,96,128
    K=np.repeat(np.array([[120.,0,63.5],[0,120.,47.5],[0,0,1.]])[None],n,0)
    pose=np.repeat(np.eye(4)[None],n,0)
    if moving:pose[:,0,3]=np.linspace(-.25,.25,n)
    return dict(depth=np.full((n,h,w),4.),K=K,c2w=pose,rgb=np.zeros((n,h,w,3)),times_s=np.arange(n)/12)


class StructureTests(unittest.TestCase):
    def test_static_volume_depth_refit_preserves_independent_visibility(self):
        from scene_baseline.geometry import box_matrix
        from scene_baseline.static_occlusion_refinement import Evidence, fit_box

        matrix = box_matrix([0., 0., 3.], [1.2, 1.2, .5])
        directions = np.array([[.02, .02, 1], [.04, .05, 1], [-.04, -.04, 1]])
        indices = np.arange(len(directions))
        samples = [Evidence(t, np.zeros(3), directions, np.full(len(indices), 4.),
                            dict(source_visible=indices, structure_back=indices)) for t in range(6)]
        points = np.array([[-.5, -.5, -.5], [.5, .5, -.5]])
        K = np.array([[100., 0, 60, 0], [0,100.,45,0], [0,0,1.,0]])
        wh = np.array([120,90])
        uv = np.c_[points @ matrix[:3,:3].T + matrix[:3,3], np.ones(2)] @ K.T
        uv = (uv[:,:2]/uv[:,2:] + .5) / wh
        corners = [(t, points, uv, K, wh) for t in range(6)]
        fixed, report = fit_box(matrix, samples, corners, np.zeros(3), wh)
        self.assertEqual(report['status'], 'accepted')
        self.assertGreater(report['held_out']['order_gain'], .9)
        self.assertGreater(fixed[2, 3], matrix[2, 3])

        for t in report['held_out_occlusion_frames']:
            samples[t].depth[:] = 8.
        fixed, report = fit_box(matrix, samples, corners, np.zeros(3), wh)
        self.assertIsNone(fixed)
        self.assertEqual(report['status'], 'held_out_evidence_rejected')

    def test_ground_model_checks_held_out_depth_and_preserves_detail(self):
        x, z = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(2, 4, 20))
        x, z = x.ravel(), z.ravel()
        up = np.array([0., -1., 0.])
        flat = [np.c_[x + t*.03, .2 + .001*np.sin(x+t), z] for t in range(8)]
        uneven = [np.c_[x + t*.03, .2 + .18*x**2, z] for t in range(8)]
        self.assertEqual(ground_model(flat, [], up, 3.)['model'], 'plane')
        self.assertEqual(ground_model(uneven, [], up, 3.)['model'], 'terrain')
        self.assertEqual(ground_model(flat, [flat[0]], up, 3.)['model'], 'terrain')

    def test_perspective_guides_move_with_camera_without_covering_solids(self):
        from scene_baseline.render_proxy import perspective_pixels

        a = cameras(moving=True)
        references = [dict(outline=[[-1,-.5,3.], [1,-.5,3.], [1,.5,3.], [-1,.5,3.]])]
        labels = np.full((96,128), -1)
        labels[:, 50:78] = 0
        first, last = [perspective_pixels(references, a['K'][t], a['c2w'][t], labels) for t in (0,4)]
        self.assertTrue(first.any())
        self.assertFalse(first[:, 50:78].any())
        self.assertFalse(last[:, 50:78].any())
        self.assertFalse(np.array_equal(first, last))

    def test_wall_opening_remains_empty_under_two_camera_views(self):
        a = cameras(moving=True)
        up = np.array([0., -1., 0.])
        wall_pose = np.eye(4)
        wall_pose[2, 3] = 4.
        wall = dict(id='partition', motion='static', renderable=[True]*5,
                    entity_to_world=[wall_pose.tolist()],
                    parts=[dict(id='surface', kind='plane',
                                canonical_to_entity=np.diag([3., 2., .01, 1.]).tolist())])
        corners = np.array([[-.4,-.6,4.],[.4,-.6,4.],[.4,.9,4.],[-.4,.9,4.]])
        opening = dict(id='opening', evidence='Visible jambs',
                       views=[dict(frame=t, uv=((project(corners,a,t)+.5)/[128,96]).tolist()) for t in (0,4)])
        # The right threshold is occluded in both views. One observed lower
        # corner constrains the height of the threshold across the aperture.
        opening['views'][0]['uv'][2:] = [None,None]
        opening['views'][1]['uv'][2] = None
        passage = cut_wall_openings(wall, [opening], a, up)['opening']
        np.testing.assert_allclose(passage['origin'], [0.,.9,4.], atol=1e-8)
        self.assertAlmostEqual(passage['width'], .8)
        for t in (0,4):
            pixels = project(np.array([[0.,0.,4.],[.9,0.,4.]]), a, t).round().astype(int)
            _, labels = render_parts(scene_parts(dict(entities=[wall]),t),a['K'][t],a['c2w'][t],96,128)
            self.assertEqual(labels[pixels[0,1], pixels[0,0]], -1)
            self.assertGreaterEqual(labels[pixels[1,1], pixels[1,0]], 0)

    def test_single_semantic_face_uses_declared_hidden_extent(self):
        a = cameras(moving=True)
        up = np.array([0., -1., 0.])
        local = np.array(list(itertools.product([-.5, .5], [-.5, .5], [.5])))
        world = (local * [1.8, .6, .5]) @ np.diag([1., -1., -1.]) + [0, .2, 4.25]
        spec = dict(entity='object', evidence='one exposed face',
                    keyframes=[dict(frame=t, corners=[
                        dict(local=v, uv=p) for v, p in zip(local, (project(world, a, t)+.5)/[128,96])])
                        for t in [1,3]],
                    parts=[dict(id='body', kind='box', center=[0,0,0], size=[1,1,1])],
                    dimension_ratios=[dict(axes=[2,1], ratio=.8, evidence='hidden depth prior')])
        old = dict(id='object', motion='static', initialization={})
        _, report = fit_assembly(old, spec, a, up, {})
        self.assertEqual(report['axes_without_corner_span'], [2])
        self.assertAlmostEqual(report['world_size'][2]/report['world_size'][1], .8, places=3)
        self.assertLess(report['corner_rms_px'], .1)

    def test_oriented_shared_box_recovers_faces_across_moving_camera(self):
        a=cameras(moving=True);up=np.array([0.,-1.,0.])
        base=np.diag([1.,-1.,-1.]);R=base@Rotation.from_euler('y',.6).as_matrix()
        size=np.array([1.6,.9,.8]);center=np.array([.05,.25,4.])
        local=np.array(list(itertools.product([-.5,.5],repeat=3)))
        keys=[]
        for t in [0,2,4]:
            uv=(project((local*size)@R.T+center,a,t)+.5)/[128,96]
            keys.append(dict(frame=t,evidence='Synthetic known projected corners',corners=[dict(local=v.tolist(),uv=p.tolist()) for v,p in zip(local,uv)]))
        spec=dict(entity='object',orientation='upright',evidence='synthetic',keyframes=keys,
                  parts=[dict(id='body',kind='box',center=[0,0,0],size=[1,1,1])])
        old=dict(id='object',motion='static',initialization={},entity_to_world=[np.eye(4).tolist()])
        fitted,report=fit_assembly(old,spec,a,up,{})
        self.assertLess(report['corner_rms_px'],.15)
        self.assertGreater(abs(report['yaw_radians']),.2)
        self.assertEqual(len(fitted['entity_to_world']),1)
        p0=project((local*report['world_size'])@np.asarray(fitted['entity_to_world'])[0,:3,:3].T+np.asarray(fitted['entity_to_world'])[0,:3,3],a,0)
        p4=project((local*report['world_size'])@np.asarray(fitted['entity_to_world'])[0,:3,:3].T+np.asarray(fitted['entity_to_world'])[0,:3,3],a,4)
        self.assertGreater(np.mean(np.linalg.norm(p4-p0,axis=1)),10)

    def test_single_depth_measurement_does_not_flatten_a_witnessed_volume(self):
        from scene_baseline.structure_refinement import fit_depth_anchored_assembly

        a = cameras(moving=True)
        up = np.array([0., -1., 0.])
        size = np.array([1.5, .6, 1.8])
        center = np.array([0., .4, 4.])
        local = np.array(list(itertools.product([-.5, .5], repeat=3)))
        rotation = np.diag([1., -1., -1.]) @ Rotation.from_euler('y', .35).as_matrix()
        world = (local * size) @ rotation.T + center
        keys = []
        for t in range(5):
            uv = (project(world, a, t) + .5) / [128, 96]
            keys.append(dict(frame=t, corners=[dict(local=v, uv=p) for v, p in zip(local, uv)]))
        spec = dict(entity='volume', evidence='Observed adjacent faces', keyframes=keys,
                    unsegmented_background=True, parts=[dict(id='body', kind='box', center=[0,0,0], size=[1,1,1])])
        entity = dict(id='volume', motion='static', initialization={})
        _, report = fit_depth_anchored_assembly(entity, spec, a, up, {}, (center, np.array([0., 0., 1.])))
        self.assertEqual(report['depth_anchor_selection']['selected'], 'scale_only')
        np.testing.assert_allclose(report['world_size'], size, rtol=.15)

        for key in keys:
            key['corners'] = [p for p in key['corners'] if p['local'][2] == .5]
        _, report = fit_depth_anchored_assembly(entity, spec, a, up, {}, (center, np.array([0., 0., 1.])))
        self.assertEqual(report['depth_anchor_selection']['selected'], 'depth_plane')
        self.assertFalse(report['depth_anchor_selection']['held_out_frames'])

    def test_background_corners_outside_crop_do_not_supply_exact_coordinates(self):
        a = cameras(moving=True)
        up = np.array([0., -1., 0.])
        local = np.array(list(itertools.product([-.5, .5], repeat=3)))
        world = (local * [3., .9, .7]) @ np.diag([1., -1., -1.]) + [-1.2, .3, 4.]
        keys = []
        for t in (0, 2, 4):
            uv = (project(world, a, t)+.5)/[128,96]
            keys.append(dict(frame=t, evidence='Visible corners and left crop',
                             corners=[dict(local=v.tolist(), uv=p.tolist()) for v,p in zip(local, uv)]))
        spec = dict(entity='structure', evidence='upright clipped box', keyframes=keys,
                    unsegmented_background=True, parts=[dict(id='body', kind='box', center=[0,0,0], size=[1,1,1])])
        old = dict(id='structure', motion='static', initialization={})
        first, report = fit_assembly(old, spec, a, up, {})
        self.assertGreater(report['censored_corners'], 0)
        self.assertGreater(report['corner_observations']-report['censored_corners'], 5)
        for key in spec['keyframes']:
            for point in key['corners']:
                if point['uv'][0] < 0. and 0. < point['uv'][1] < 1.:
                    point['uv'] = [point['uv'][0]-.4, .9]
        second, _ = fit_assembly(old, spec, a, up, {})
        np.testing.assert_allclose(first['entity_to_world'], second['entity_to_world'], atol=1e-6)
        np.testing.assert_allclose(first['parts'][0]['canonical_to_entity'],
                                   second['parts'][0]['canonical_to_entity'], atol=1e-6)

    def test_hollow_parts_leave_real_center_ray_open(self):
        # A four-wall assembly must not be rendered as its enclosing box.
        a=cameras();pose=np.eye(4);pose[:3,3]=[0,0,4]
        parts=[]
        for center,size in [([-.45,0,0],[.1,1,1]),([.45,0,0],[.1,1,1]),([0,-.45,0],[.8,.1,1]),([0,.45,0],[.8,.1,1])]:
            M=np.eye(4);M[:3,:3]=np.diag(size);M[:3,3]=center
            parts.append(dict(id=str(len(parts)),kind='box',canonical_to_entity=M.tolist()))
        scene=dict(entities=[dict(id='frame',motion='static',parts=parts,entity_to_world=[pose.tolist()],renderable=[True]*5)])
        depth,labels=render_parts(scene_parts(scene,0),a['K'][0],a['c2w'][0],96,128)
        self.assertEqual(labels[48,64],-1)
        self.assertGreater(np.sum(labels>=0),0)

    def test_ground_plane_uses_depth_and_preserves_source_arrays(self):
        a=cameras();h,w=a['depth'].shape[1:]
        yy,xx=np.mgrid[:h,:w];rays=np.stack([(xx-63.5)/120,(yy-47.5)/120,np.ones_like(xx)],-1)
        # Plane y=.8. Only bottom region has positive intersections.
        z=.8/np.maximum(rays[:,:,1],.001)
        a['depth'][:]=z
        original=a['depth'].copy()
        spec=dict(id='floor',role='ground',evidence='synthetic lower image floor',
                  regions=[dict(frame=0,polygon=[[.05,.65],[.95,.65],[.95,.98],[.05,.98]])])
        entity,normal,report=layout_surface(spec,a,np.zeros_like(a['depth'],bool),np.array([0.,-1.,0.]),{})
        self.assertGreater(normal@np.array([0.,-1.,0.]),.999)
        self.assertEqual(entity['initialization']['evidence_contract'],'source_regions_not_instance_masks')
        self.assertTrue(np.array_equal(a['depth'],original))

    def test_wall_boundary_foreground_depth_does_not_pull_wall_forward(self):
        a=cameras();a['depth'][:]=6.
        # All declared rectangle corners land on a foreground frame. Only
        # the central source-positive region observes the actual rear wall.
        for x,y in [(12,8),(115,8),(115,86),(12,86)]:
            a['depth'][:,y-3:y+4,x-3:x+4]=2.
        spec=dict(id='wall',role='wall',evidence='rear wall between foreground frame',
            regions=[dict(frame=0,polygon=[[.3,.3],[.7,.3],[.7,.7],[.3,.7]])],
            bounds=[dict(frame=0,polygon=[[12.5/128,8.5/96],[115.5/128,8.5/96],
                                               [115.5/128,86.5/96],[12.5/128,86.5/96]])])
        wall,_,report=layout_surface(spec,a,np.zeros_like(a['depth'],bool),np.array([0.,-1.,0.]),{})
        depth,_=render_parts(scene_parts(dict(entities=[wall]),0),a['K'][0],a['c2w'][0],96,128)
        self.assertGreater(depth[48,64],5.8)
        self.assertLess(report['boundary_fit']['corner_rms_px'],1.)
        pose=np.asarray(wall['entity_to_world'][0])
        np.testing.assert_allclose(report['center'],pose[:3,3])

    def test_attached_face_uses_layout_depth_instead_of_independent_depth(self):
        a=cameras();a['depth'][:]=8.
        uv=np.array([[.4,.2],[.6,.2],[.6,.7],[.4,.7]])
        spec=dict(entity='door',orientation='upright',evidence='closed wall leaf',
            keyframes=[dict(frame=0,evidence='visible four face corners',corners=[dict(local=l,uv=p.tolist())
                for l,p in zip([[-.5,.5,0],[.5,.5,0],[.5,-.5,0],[-.5,-.5,0]],uv)])],
            parts=[dict(id='leaf',kind='plane',center=[0,0,0],size=[1,1,.1])])
        old=dict(id='door',motion='static',initialization={},entity_to_world=[np.eye(4).tolist()])
        fitted,report=fit_assembly(old,spec,a,np.array([0.,-1.,0.]),{},
            depth_plane=(np.array([0.,0.,5.9]),np.array([0.,0.,-1.])))
        self.assertAlmostEqual(np.asarray(fitted['entity_to_world'])[0,2,3],5.9,places=2)
        self.assertLess(report['corner_rms_px'],.3)

    def test_fixed_camera_is_explicit_and_preserves_dynamic_projection(self):
        a=cameras(moving=True);original=copy.deepcopy(a)
        roots=np.repeat(np.eye(4)[None],5,0);roots[:,:3,3]=[0,0,4]
        scene=dict(entities=[dict(id='actor',motion='rigid',entity_to_world=roots.tolist())])
        spec=dict(mode='fixed',evidence='Synthetic fixed-camera declaration',static_regions=[])
        updated,derived,_=prepare_camera(scene,a,spec,dict(path='evidence',sha256='hash'))
        self.assertTrue(np.array_equal(a['c2w'],original['c2w']))
        for t in range(5):
            before=project(roots[t:t+1,:3,3],a,t)
            after=project(np.asarray(updated['entities'][0]['entity_to_world'])[t:t+1,:3,3],derived,t)
            np.testing.assert_allclose(before,after)
        malformed=copy.deepcopy(updated['camera_model']);malformed['c2w'][0][0][0]=2
        with self.assertRaises(ValueError):camera_arrays(a,malformed)

    def test_cylinder_visibility_has_cap_side_hits_and_finite_gradients(self):
        import torch
        from scene_baseline.joint_visibility_v20 import soft_hit
        o=torch.tensor([[0.,0.,-2.],[0.,-2.,0.],[2.,0.,-2.]],requires_grad=True)
        d=torch.tensor([[0.,0.,1.],[0.,1.,0.],[0.,0.,1.]])
        alpha,z=soft_hit(o,d,'cylinder',1.)
        self.assertGreater(float(alpha[0]),.99)
        self.assertGreater(float(alpha[1]),.99)
        self.assertLess(float(alpha[2]),.001)
        np.testing.assert_allclose(z[:2].detach().numpy(),[1.5,1.5],atol=.001)
        (alpha.sum()+z.sum()).backward()
        self.assertTrue(torch.isfinite(o.grad).all())

    def test_cross_source_and_missing_background_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'source.mp4';source.write_bytes(b'one')
            doc=dict(schema=SCHEMA,geometry=dict(path='geometry',sha256='same'),source_video=reference(source),
                image_hw=[96,128],coordinate_space='normalized_image_edges',reviewer='test',analysis='synthetic',
                camera=dict(mode='estimated',evidence='moving'),layout=[],shapes=[])
            validate(doc,doc['geometry'],source,(5,96,128),set())
            source.write_bytes(b'other')
            with self.assertRaises(ValueError):validate(doc,doc['geometry'],source,(5,96,128),set())
            doc['source_video']=reference(source);doc['camera']['mode']='fixed'
            with self.assertRaises(ValueError):validate(doc,doc['geometry'],source,(5,96,128),set())


if __name__=='__main__':unittest.main()
