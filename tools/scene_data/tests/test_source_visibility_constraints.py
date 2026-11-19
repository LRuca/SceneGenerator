"""Exact audit support, missing-front gradients and per-frame feasibility."""
import sys,unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_joint_visibility import fixture
from scene_baseline.hinge_surface_v24 import lid_matrix
from scene_baseline.geometry import primitive_depth,rays
from scene_baseline.fit_scene_v21 import _intersection
from scene_baseline.joint_visibility_v20 import soft_hit,visible_layers
from scene_baseline.source_visibility_constraints import measure,InequalityDual,checkpoint_key,report

torch.set_num_threads(4)


def render_fixture(shift=None):
    truth,bundle,root,base,masks,points,c=fixture();H,W=masks.shape[1:];n=len(truth)
    f=lambda value:torch.as_tensor(np.asarray(value),dtype=torch.double)
    hard=[[] for _ in range(len(base)+2)];alphas=[[] for _ in hard];soft=[[] for _ in hard];independent=[]
    for t,angle in enumerate(truth):
        origin,directions=rays(bundle['K'][t],bundle['c2w'][t],H,W);origin=f(origin);directions=f(directions)
        moving=f(root@lid_matrix(2.,.2,1.5,1.,angle,-1)).clone()
        if shift is not None:moving[0,3]=moving[0,3]+shift
        matrices=[*[f(M) for M in base],moving,f(c['matrices'][t])]
        kinds=['box']*(len(matrices)-1)+['sphere'];depths=[]
        for j,(kind,M) in enumerate(zip(kinds,matrices)):
            inverse=torch.linalg.inv(M);o=inverse[:3,:3]@origin+inverse[:3,3];d=directions@inverse[:3,:3].T
            hard[j].append(_intersection(o[None],d[None],kind)[0])
            alpha,z=soft_hit(o[None],d[None],kind,1.)
            alphas[j].append(alpha[0]);soft[j].append(z[0])
            depths.append(primitive_depth(kind,M.detach().numpy(),bundle['K'][t],bundle['c2w'][t],H,W).ravel())
        independent.append(np.array(depths))
    hard=[torch.stack(rows) for rows in hard]
    visible=visible_layers([torch.stack(rows) for rows in alphas],[torch.stack(rows) for rows in soft],1.)
    constraint=dict(foreground='assembly',component='actor/head',front_indices=list(range(len(base)+1)),back_index=len(base)+1,
                    source_front=torch.tensor(c['source_front'].reshape(n,-1)),source_back=torch.tensor(c['source_back'].reshape(n,-1)),
                    frames=torch.ones(n,dtype=torch.bool))
    return [constraint],hard,visible,np.array(independent)


def test_forward_matches_independent_rays_and_exact_source_positive_denominators():
    constraints,hard,visible,depth=render_fixture();g,known,rows=measure(constraints,hard,visible)
    assert bool((g[known]<=0).all()) and report(rows)['passed']
    for t,stack in enumerate(depth):
        owner=stack.argmin(0);owner[np.isinf(stack).all(0)]=-1
        c=constraints[0];front=c['source_front'][t].numpy();back=c['source_back'][t].numpy();amodal=np.isfinite(stack[-1])
        regions=[back&~front&amodal,front&~back&amodal]
        wrong=[np.isin(owner,c['front_indices']),owner==c['back_index']]
        for j in range(2):
            assert int(rows[j]['count'][t])==int(regions[j].sum())
            assert int(rows[j]['wrong'][t])==int((regions[j]&wrong[j]).sum())


def test_missing_foreground_has_a_finite_restoring_gradient():
    shift=torch.tensor(.9,dtype=torch.double,requires_grad=True)
    constraints,hard,visible,_=render_fixture(shift);g,known,rows=measure(constraints,hard,visible)
    assert float(g.max())>0 and not report(rows)['passed']
    dual=InequalityDual();penalty=dual.penalty(g,known);penalty.backward()
    assert torch.isfinite(shift.grad) and float(shift.grad)>0


def toy(frames=17):
    front=torch.ones((frames,20),dtype=torch.double);back=front*2
    front[0]=1e6
    c=dict(foreground='front',component='back/anchor',front_indices=[0],back_index=1,
        source_front=torch.ones((frames,20),dtype=torch.bool),source_back=torch.zeros((frames,20),dtype=torch.bool),
        frames=torch.ones(frames,dtype=torch.bool))
    visible_front=(front<1e5).double();visible_back=1-visible_front
    return [c],[front,back],[visible_front,visible_back]


def test_one_bad_frame_is_not_diluted_and_duals_are_independent():
    penalties=[]
    for n in [1,17]:
        c,hard,visible=toy(n);g,known,_=measure(c,hard,visible);dual=InequalityDual()
        penalties.append(float(dual.penalty(g,known)));dual.update(g,known)
        assert float(dual.value.max())==.88
        assert int((dual.value>0).sum())==1
    np.testing.assert_allclose(penalties[0],penalties[1])


def test_ambiguous_and_undeclared_frames_stay_unknown_not_zero_error_evidence():
    c,hard,visible=toy();c[0]['source_back'][:]=True
    g,known,rows=measure(c,hard,visible)
    assert not known.any() and torch.count_nonzero(g)==0 and report(rows)['known_rows']==0
    c,hard,visible=toy();c[0]['frames'][:]=False
    g,known,_=measure(c,hard,visible)
    assert not known.any()


def test_feasible_checkpoint_wins_over_lower_loss_and_infeasible_recovery_is_lexicographic():
    known=torch.tensor([True,True])
    feasible=checkpoint_key(torch.tensor([-.1,0.]),known,10.)
    invalid=checkpoint_key(torch.tensor([-.1,.01]),known,.1)
    assert feasible<invalid
    assert checkpoint_key(torch.tensor([.1,.1]),known,20.)<checkpoint_key(torch.tensor([.2,0.]),known,1.)


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
