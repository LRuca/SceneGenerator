"""Averaging cannot excuse a wrong starting pose or an unobserved endpoint."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quality import component_contract,component_state_contract


def evidence():
    return [dict(entity='box',component='lid',frame=i,coverage=.9,iou=.85,source_pixels=100) for i in range(49)]


def test_high_mean_cannot_hide_open_initial_gap():
    rows=evidence();rows[0].update(coverage=.47,iou=.46)
    summary={'box/lid':{k:sum(r[k] for r in rows)/49 for k in ['coverage','iou']}}
    assert component_contract(summary)['passed']
    result=component_state_contract(rows,49,['box/lid'])
    assert not result['passed'] and result['issues'][0]['frame']==0


def test_open_close_apex_and_plateau_edges_are_checked():
    rows=evidence();rows[20]['iou']=.2
    angles=list(range(20))+[20]*10+list(range(18,-1,-1))
    assert len(angles)==49
    result=component_state_contract(rows,49,['box/lid'],{'box/lid_hinge':angles})
    assert not result['passed'] and result['issues'][0]['frame']==20
    assert any(r['frame']==29 for r in result['components']['box/lid']['critical'])


def test_missing_or_empty_endpoint_is_unknown():
    rows=evidence()
    assert not component_state_contract(rows[:-1],49,['box/lid'])['passed']
    rows[-1]['source_pixels']=0
    report=component_state_contract(rows,49,['box/lid'])
    assert not report['passed'] and report['issues'][0]['reason']=='insufficient_key_state_evidence'


def test_same_thresholds_good_clip_passes_without_case_parameters():
    assert component_state_contract(evidence(),49,['box/lid'])['passed']
    rows=[{**r,'entity':'actor','component':'head','iou':.4} for r in evidence()]
    assert component_state_contract(rows,49,['actor/head'])['passed']


def test_duplicates_nonfinite_and_out_of_range_frames_reject():
    rows=evidence()
    with unittest.TestCase().assertRaises(ValueError):component_state_contract(rows+[rows[0]],49,['box/lid'])
    rows[-1]['iou']=float('nan')
    with unittest.TestCase().assertRaises(ValueError):component_state_contract(rows,49,['box/lid'])
    with unittest.TestCase().assertRaises(ValueError):component_state_contract(evidence(),48,['box/lid'])


def test_package_rejects_legacy_gate_and_postcheck_evidence_changes():
    import tempfile,json,hashlib
    from unittest.mock import patch
    from component_states import validate_gate
    def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder).resolve();(root/'fit').mkdir()
        scene=root/'fit/scene.json';scene.write_text('{}')
        evidence=root/'components.json';evidence.write_text('{}')
        state=dict(scene=ref(scene),evidence=ref(evidence),passed=True)
        gate=root/'component_states.json';gate.write_text(json.dumps(state))
        result=dict(scene=ref(scene),geometry_quality={})
        with unittest.TestCase().assertRaises(ValueError):validate_gate(root,result)
        result['geometry_quality']['critical_states']=ref(gate)
        with patch('component_states.evaluate',return_value=state):
            assert validate_gate(root,result)['passed']
            evidence.write_text('{"changed":true}')
            with unittest.TestCase().assertRaises(ValueError):validate_gate(root,result)
