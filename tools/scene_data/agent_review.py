"""Evidence-bound agent review; metrics are advisory, never visual verdicts.

This module prepares a review handoff and records an external agent's actual
inspection. It does not invoke a model or invent approval from numeric reports.
"""
import argparse,hashlib,json
from pathlib import Path

POLICY='agent_review_v1'
PLANNING_GUIDANCE = '''一次看原始 prompt 和源片全景。先按画面盘点可辨识的人、活动物体和关键静态结构，再结合实际事件和 prompt 决定主次及建模粒度。
回查柜台后、画面边缘及局部遮挡处持续可见的身份。对关系或构图有贡献的次要实体可用低细节代理，有疑义的身份保留源帧依据。
静态结构按构图、透视、尺度、支撑、遮挡或通行作用选取，记录它与人物或其他场景结构的关系。给关键结构选少量源帧依据和最简单的可用几何。平面用可见区域，组合体用主边、轮廓点与部件比例。对起伏明显的背景底座，按连续结构标注少量可见区域，使用 layout.surface_model=terrain。用有证据的坡顶、坡脚、路缘区分相邻的地形块，避免把遮挡的坡脊和实际承托的路面混作一块。需要保留局部坡形时，在该地形的 detail_regions 提供少量可见区域，沿用 regions 的帧号和图像多边形格式。
先保留定义场景的主要结构和影响动作、遮挡的关键结构。门框、窗沿等局部特征可以用来定位整面墙；只有独立影响构图或交互时才单独建模。局部定位点和整面覆盖范围分别记录。
为需要分割的实体给查询词和参考帧。画框边界优先复用已绑定身份的连续分割。只补有歧义的身份、遮挡参照和局部证据。刚性组合体若连续裁切且只能看见某个部位，可用 crop_spans 记录部位、露出宽度与确实在画外的部位。
给关键移动盒体明确建模范围，例如完整占位或仅躯干。若转向改变轮廓、遮挡或交互，在同一次观测选转向前后可见帧，用 rigid_pose.keys 记录同一实体局部坐标下至少四个非共线的可辨认点。方向确定时给 front_axis（如 +x），仅有长轴时记录依据与首尾不确定性。估尺寸时区分完整占位与定位用的局部标志。主体全程完整且有可靠实例分割时可声明 rigid_pose.occupancy=fully_visible。两侧视角接近、主要维持正常直立的主体可以标 upright，保留原片俯仰。
按动作阶段判断实体内部是否需要变形。共同转向用刚体姿态，固定关节用铰链。沿长轴连续弯曲且改变轮廓、通行或遮挡时，给盒体提供 axis_bend，采用 model=spline。保持沿身体的点序，在可见轴线上标少量点，覆盖曲率变号、弯曲内侧空隙及裁切边界。有足够平坦地面证据的贴地运动可用二维样条与共享高度。给出拟合平面、截面大小、预期画面关系与留出帧。可见体型支持宽高有别时，用 section_ratio 和 section_evidence 给出截面沿参考法向和横向的比例及依据。地面样条的比例按高、宽填写。可在能看清两侧的拟合帧给出截面的投影厚度。交互组记录双方应可见的局部区域，供联合拟合使用。对有证据的遮挡关系，若两实体占位在该阶段应互不穿入，可标 nonpenetrating。
复杂绕障先在同一份原片里确认障碍顺序、经过侧和先后通过的部位。先写 axis_bend.landmarks，确保每个部位有实际的代理区段，再在已有 passage_events 中提交 corridor。逐一回看与主体接近或重叠的障碍部件，记录有证据的经过侧和具名部位的时间窗。开场或片尾只见到一部分通过时，记录见到的部位和证据。虚拟机位可检查当前三维假设，并用来定位要回看的源帧。
在交互阶段中用 supported_by 指明具名主体部位、局部接触点和承托表面。分别记录能够确认的接触与离地时间窗，给出证据帧，未知阶段保留未知。有独立的刚体位姿时先按主体证据拟合，通过已观测接触点局部校正背景地形。遮挡推断只保留在关系和复核记录里。平台和载物保持相对位置时可标 tangent_motion=follow，沿面滑动或滚动保留默认自由。
核验时一次对照全景和局部疑点，统一返回结论。'''
GUIDANCE='''核验目标是单视角粗白模能否为后续生成保留拍摄方案。
先看源与白模的同步预览，必要时播放视频，再读诊断；不要从passed或IoU推导结论。
有地形与支撑时，先核对共享背景底座的路缘、坡脊和覆盖，再对照主体接触间隙、俯仰变化和遮挡。侧视作为三维合理性检查。
综合分析主体是否齐全、大小/前后/遮挡是否合理、镜头/构图/轨迹、关键道具状态和时间变化。
同一次核验中查看主透视线和前中后空间层次，确认有构图、尺度、遮挡或通行作用的背景结构已进入白模。
区分同一实体和连续路径。对照入画、遮挡、出画和再次出现的前后帧，检查补出的部分是否留在实际不可见的范围。用相机视角、遮挡物边缘、运动方向和可用时间判断隐蔽路径是否合理。分割漏检时按源片可见证据修正，整段不可见且路径无依据时保留身份并分段拟合可见轨迹。
有可见性变化时，分别核对消失和重现的原因、局部运动及露出顺序。查看完整投影、可见轮廓和参照边界，留意从画面内部突然出现、错误遮挡及关联道具的时序。未知的中间路线保留为未知。
保留动作依赖的门洞、通道、支撑和遮挡边界。在源片支持主体穿过开口时，对照主体、开口和周围遮挡的前后帧，核对主体是否在正确一侧、是否经过通行空间，以及穿过后仍可见的部分。
有朝向局部对照时，结合全景和前后帧检查人物身体、物体可见面和交互方向。有明确正面的移动盒体对照前端、近侧和转向时刻。复看位姿关键帧与未用于拟合的过渡帧，同时核对占位和局部遮挡。无明确正面的物体仅核对可见轴和支撑关系。
判断坐姿时，结合源片和白模看人物是否贴近座面、上半身下缘是否大致落在座面高度，以及坐者是否相对座面保持稳定或完成坐下后稳定。正面远景里，大腿和小腿可能在投影中重合，此时结合这些线索判断。源片中可见的屈膝、双腿斜交等姿态可以补充判断，并写进控制 prompt。
弯盒回看同位姿、同尺寸的直盒对照。先核对预留帧中的局部遮挡、轴线与通行，再看整段的弯曲时序、足底支撑和穿模。
有经过事件时，同步查看源片机位、俯视和侧视，核对路径两侧、身体各段的跟随、净空和出画时序。源片跟踪或局部遮挡退化以及路径余量不足，应指出具体失配，结合留出帧判断能否保留。修正后用同一视角复核。
人体允许球头盒身、无细肢体；细动作由prompt表达。不要要求精确解剖或隐藏几何真值。
容忍不改变事件含义和下游控制的小偏差。只指出会误导生成的实质问题及其源帧证据。
决定为accept（可做下游控制测试）、revise（一次有明确依据的修正）或skip（跳过此样本）。
修正建议描述通用原因和语义/观测/结构；允许提交源绑定的关键帧粗完整框/姿态作为可修订假设。
图像假设与实测mask分开记录，不写单例世界坐标补丁、权重、门限或seed搜索。
默认一次候选、至多一次修正；第二次仍有实质错误则skip，不继续loop。
不确定处明确记录。接受控制测试不等于训练验收。'''


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2)


def verify(binding):
    if ref(binding['path'])!=binding:raise ValueError('Review evidence changed: '+binding['path'])
    return Path(binding['path'])


def prepare_planning(out, recipe, source_dir):
    source_dir = Path(source_dir)
    packet = dict(requested_source_prompt=recipe['source_prompt'],
                  source_video=ref(source_dir/'rgb.mp4'),
                  source_preview=ref(source_dir/'rgb_contact.jpg'),
                  guidance=PLANNING_GUIDANCE)
    path = Path(out)/'agent_planning_packet.json'
    if path.exists():
        if json.loads(path.read_text()) != packet:
            raise ValueError('Planning packet source changed')
    else:
        write(path, packet)


def prepare(out,recipe,result,source_dir,revision_parent=None):
    out=Path(out).resolve();source_dir=Path(source_dir)
    evidence={}
    visibility = out/'fit_before_bend/visibility_report.json'
    if not visibility.is_file():
        visibility = out/'fit/visibility_report.json'
    for name,path in {
        'recipe':out/'recipe.json','result':out/'result.json','plan':out/'plan.json',
        'review_policy':out/'review_policy.json',
        'scene':out/'fit/scene.json','source_metadata':source_dir/'run.json',
        'sam_summary':source_dir/'sam/summary.json','geometry_manifest':source_dir/'geometry/manifest.json',
        'source_video':source_dir/'rgb.mp4','source_preview':source_dir/'rgb_contact.jpg',
        'planning':out/'agent_planning_packet.json',
        'comparison':out/'review/after.jpg','initial_comparison':out/'review/before.jpg',
        'whole_scene_diagnostics':out/'review/review.json','component_diagnostics':out/'components.json',
        'source_action_diagnostics':out/'source_action_quality.json',
        'spatial_hypotheses':out/'spatial_hypotheses.json',
        'interaction_hypotheses':out/'interaction_hypotheses.json',
        'bound_interaction_hypotheses':out/'bound_interaction_hypotheses.json',
        'part_binding':out/'part_binding.json',
        'member_refit':out/'member_refit/report.json',
        'route_retiming':out/'shared_candidate/report.json',
        'terminal_sweep':out/'terminal_sweep/report.json',
        'route_evidence':out/'route_evidence.json',
        'route_selection':out/'route_selection.json',
        'action_coverage':out/'action_coverage.json',
        'finite_geometry':out/'finite_geometry.json',
        'route_acceptance':out/'route_acceptance.json',
        'structure_hypotheses':out/'structure_hypotheses.json',
        'candidate_selection':out/'candidate_selection.json',
        'fit_checkpoints':out/'fit_checkpoints.json',
        'structure_diagnostics':out/'structure/report.json',
        'structure_feedback':out/'structure_feedback/feedback.json',
        'structure_overlay':out/'structure_feedback/overlay.mp4',
        'interaction_diagnostics':out/'fit/report.json',
        'interaction_before_visibility':(out/'interaction_fit/report.json'
            if (out/'interaction_fit/report.json').is_file() else out/'fit_before_visibility/report.json'),
        'visibility_transitions':visibility,
        'visibility_preview':out/'render/visibility_contact.jpg',
        'joint_bend_preview':out/'joint_bend_feedback/contact.jpg',
        'joint_bend_diagnostics':out/'joint_bend_feedback/report.json',
        'bend_preview':out/'bend_feedback/contact.jpg',
        'bend_diagnostics':out/'bend_feedback/report.json',
        'spatial_feedback':out/'spatial_feedback/feedback.json',
        'spatial_overlay':out/'spatial_feedback/overlay.mp4',
        'spatial_preview':out/'spatial_feedback/contact.jpg',
    }.items():
        if path.is_file():evidence[name]=ref(path)
    if result.get('route_markup'):
        verify(result['route_markup'])
        evidence['route_markup_selection'] = result['route_markup']
    for name in ('interaction', 'corridor_retiming', 'final_events'):
        binding = result.get('diagnostics', {}).get(name)
        if binding:
            evidence[name] = binding
    for stage in ('initial', 'final'):
        for name in ('views.mp4', 'contact.jpg', 'manifest.json'):
            path = out/('passage_'+stage)/name
            if path.is_file():
                evidence['passage_'+stage+'/'+name] = ref(path)
    for path in sorted((out/'route_candidate_reviews').glob('*/terminal_sweep/report.json')):
        evidence[str(path.relative_to(out))] = ref(path)
    for path in sorted((out/'scene_views').glob('frame_*.jpg')):
        evidence['scene_views/'+path.name] = ref(path)
    for filename in ('contact.jpg', 'manifest.json', 'views.mp4'):
        path = out/'scene_views'/filename
        if path.is_file():
            evidence['scene_views/'+filename] = ref(path)
    sam=source_dir/'sam'
    for path in sorted(sam.rglob('*')) if sam.is_dir() else []:
        if path.is_file() and path.suffix in ('.jpg','.png','.json'):
            evidence['observations/'+str(path.relative_to(sam))]=ref(path)
    unresolved=out/'initial/hinge_unresolved.json'
    if unresolved.is_file():evidence['initialization_diagnostics']=ref(unresolved)
    render=out/'render'
    for path in sorted(render.glob('*')) if render.is_dir() else []:
        if path.is_file() and path.suffix in ('.json','.jpg','.png','.mp4'):evidence['render/'+path.name]=ref(path)
    attempts=0
    if revision_parent is not None:
        previous=validate_decision(revision_parent,require_accept=False)
        if previous['decision']!='revise':raise ValueError('A repair must follow an explicit agent revise decision')
        attempts=previous['repair_attempt']+1
        if attempts>1:raise ValueError('One repair already used; skip this sample')
        # A repair is the same source, never a fresh seed disguised as a repair.
        old=json.loads(verify(previous['packet']).read_text())
        if old['evidence'].get('source_video')!=evidence.get('source_video'):
            if not old['evidence'].get('source_video') or not evidence.get('source_video') or old['evidence']['source_video']['sha256']!=evidence['source_video']['sha256']:
                raise ValueError('Repair changed the source video')
    packet=dict(schema=POLICY,recipe_id=recipe['id'],evidence=evidence,
        requested_source_prompt=recipe['source_prompt'],proposed_control_prompt=recipe['downstream_prompt'],
        appearance=recipe['appearance'],candidate_available='scene' in evidence and any(k.startswith('render/') and k.endswith('.mp4') for k in evidence),
        execution_note=result.get('reason'),guidance=GUIDANCE,repair_attempt=attempts,max_repairs=1,
        parent_decision=ref(Path(revision_parent)/'agent_decision.json') if revision_parent else None,
        metrics_are_advisory=True,training_accepted=False)
    write(out/'agent_review_packet.json',packet)
    return packet


def record(out,review):
    out=Path(out).resolve();path=out/'agent_review_packet.json';packet=json.loads(path.read_text())
    if packet['schema']!=POLICY:raise ValueError('Unknown agent review policy')
    for binding in packet['evidence'].values():verify(binding)
    decision=review.get('decision')
    if decision not in ('accept','revise','skip'):raise ValueError('Expected accept, revise or skip')
    if not review.get('reviewer') or not review.get('analysis','').strip():raise ValueError('Agent identity and substantive analysis required')
    inspected=review.get('inspected',[])
    if not inspected or any(key not in packet['evidence'] for key in inspected):raise ValueError('List the evidence actually inspected')
    if not any(key=='source_video' or key=='source_preview' or key=='comparison' for key in inspected):
        raise ValueError('Review needs visual source evidence, not metric reports alone')
    if decision=='accept':
        gate=packet['evidence'].get('route_acceptance')
        if gate:
            verdict=json.loads(verify(gate).read_text(encoding='utf-8'))
            if verdict['scene'] != packet['evidence']['scene'] or verdict['required_failures']:
                raise ValueError('Source-witnessed route events must pass before acceptance')
        coverage=packet['evidence'].get('action_coverage')
        if coverage:
            checked=json.loads(verify(coverage).read_text(encoding='utf-8'))
            if checked['scene'] != packet['evidence']['scene'] or checked['required_failures']:
                raise ValueError('Source-witnessed required actions must pass before acceptance')
        if not packet['candidate_available']:raise ValueError('No rendered candidate to accept')
        if 'comparison' not in inspected or not any(key.startswith('render/') and key.endswith('.mp4') for key in inspected):
            raise ValueError('Acceptance needs source/proxy comparison and temporal proxy video inspection')
        if not review.get('control_prompt','').strip():raise ValueError('Record the actual prompt supported by the inspected clip')
    if decision=='revise':
        if packet['repair_attempt']>=packet['max_repairs']:raise ValueError('Repair budget exhausted; accept usable approximation or skip')
        if not review.get('revision','').strip():raise ValueError('Specify one evidence-based general correction')
    record=dict(schema=POLICY,packet=ref(path),decision=decision,reviewer=review['reviewer'],
        analysis=review['analysis'],inspected=inspected,observations=review.get('observations',[]),
        uncertainties=review.get('uncertainties',[]),revision=review.get('revision'),
        source_prompt_assessment=review.get('source_prompt_assessment','not_recorded'),
        control_prompt=review.get('control_prompt'),repair_attempt=packet['repair_attempt'],training_accepted=False)
    if review.get('failure'):
        record['failure'] = review['failure']
    if decision=='accept' and (out/'acceptance.json').exists():raise FileExistsError('Existing approval; use a separate review revision')
    write(out/'agent_decision.json',record)
    if decision=='accept':
        write(out/'acceptance.json',dict(status='accepted_for_downstream_control_test',policy=POLICY,
            scene=packet['evidence']['scene'],recipe=packet['evidence']['recipe'],agent_decision=ref(out/'agent_decision.json'),
            control_prompt=record['control_prompt'],observed_action_verified=True,training_accepted=False))
    return record


def validate_decision(out,require_accept=True):
    out=Path(out);decision=json.loads((out/'agent_decision.json').read_text())
    if decision['schema']!=POLICY or (require_accept and decision['decision']!='accept'):raise ValueError('Agent has not accepted this candidate')
    packet=json.loads(verify(decision['packet']).read_text())
    if decision['packet']!=ref(out/'agent_review_packet.json'):raise ValueError('Review belongs to another packet')
    for binding in packet['evidence'].values():verify(binding)
    if require_accept:
        approval=json.loads((out/'acceptance.json').read_text())
        if approval.get('policy')!=POLICY or approval.get('status')!='accepted_for_downstream_control_test' or approval.get('agent_decision')!=ref(out/'agent_decision.json') or approval.get('scene')!=packet['evidence']['scene'] or approval.get('control_prompt')!=decision['control_prompt']:
            raise ValueError('Approval and reviewed scene/prompt differ')
    return decision


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True);ap.add_argument('--decision',required=True)
    args=ap.parse_args();result=record(args.run,json.loads(Path(args.decision).read_text()))
    print('AGENT REVIEW',result['decision'])


if __name__=='__main__':main()
