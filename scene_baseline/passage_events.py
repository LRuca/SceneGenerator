"""Source-observed passage of persistent proxy locations past a stationary part."""
import torch


def observed_events(phase):
    """Expand corridor evidence into the same events used for ordinary passages."""
    for event in phase.get('passage_events', []):
        for gate in event.get('corridor', []):
            if not gate.get('crossings'):
                continue
            if gate['object_part'] == event['object_part']:
                raise ValueError('Put the primary gate crossing windows directly on the passage')
            evidence = {key: event[key] for key in ('subject', 'object', 'axis', 'station_sign') if key in event}
            evidence.update(gate)
            yield phase['frames'], evidence
        yield phase['frames'], event


def validate(events, start, end, members, entity_ids):
    for event in events:
        subject, obstacle = event.get('subject'), event.get('object')
        if (subject not in members or obstacle not in entity_ids or obstacle == subject
                or not event.get('object_part') or event.get('axis') not in ('x','-x','y','-y','z','-z')
                or event.get('side') not in ('near','far','above','unknown') or not event.get('evidence')):
            raise ValueError('Passage needs a moving subject, modeled obstacle, axis, side and source evidence')
        if 'root' not in members[subject]:
            raise ValueError('Passage subject requires adjustable root')
        if event.get('finite_span') and (event['side'] != 'above' or event['axis'] not in ('z','-z')):
            raise ValueError('A finite horizontal barrier needs an above passage along its local normal')
        if 'station_sign' in event and (type(event['station_sign']) is not int or event['station_sign'] not in (-1, 1)):
            raise ValueError('Passage station direction must be +1 or -1')
        corridor = event.get('corridor', [])
        if corridor:
            parts = [gate.get('object_part') for gate in corridor]
            if (event['side'] not in ('near', 'far')
                    or len(parts) != len(set(parts))
                    or any(not gate.get('object_part') or gate.get('side') not in ('near', 'far')
                           or not gate.get('evidence') for gate in corridor)
                    or not any(gate['object_part'] == event['object_part'] and gate['side'] == event['side']
                               for gate in corridor)
                    or any(not crossing.get('landmark') for crossing in event.get('crossings', []))):
                raise ValueError('A corridor needs ordered observed sides and named sweep landmarks')
        for gate in corridor:
            if 'crossings' in gate and (not gate['crossings']
                    or any(not item.get('landmark') for item in gate['crossings'])):
                raise ValueError('Corridor crossing windows need named sweep landmarks')
        crossings = event.get('crossings', [])
        if not crossings:
            raise ValueError('Passage requires ordered crossing windows')
        for crossing in crossings:
            first, last = crossing.get('frames', [None,None])
            station = crossing.get('station')
            anchor = crossing.get('anchor', [0,0,0])
            if (len(anchor) != 3 or any(type(x) not in (int,float) or not -.5 <= x <= .5 for x in anchor)
                    or sum(field in crossing for field in ('anchor', 'station', 'landmark')) > 1):
                raise ValueError('Passage anchor must be inside the canonical part')
            if crossing.get('side_only') and (crossing.get('witness_frame') != last
                                              or not crossing.get('landmark')
                                              or event['side'] not in ('near','far')):
                raise ValueError('A source side observation needs a named station and its witness frame')
            if (type(first) is not int or type(last) is not int or not start <= first < last <= end
                    or (station is not None and (type(station) not in (float,int) or not 0 <= station <= 1))
                    or not crossing.get('part')):
                raise ValueError('Crossing needs a named location and a valid time window')
        for guide in event.get('path_sides', []):
            if (type(guide.get('frame')) is not int or not start <= guide['frame'] <= end
                    or type(guide.get('crossing')) is not int or not 0 <= guide['crossing'] < len(crossings)
                    or guide.get('side') not in ('near', 'far') or not guide.get('evidence')
                    or event['side'] not in ('near', 'far', 'unknown')):
                raise ValueError('Path side needs a phase frame, crossing index, horizontal side and evidence')
        bracketed = [c for c in crossings if not c.get('side_only')]
        for previous, following in zip(bracketed, bracketed[1:]):
            if previous['frames'][0] >= following['frames'][1]:
                raise ValueError('Crossing windows contradict the declared order')


def passage_coordinates(points, origin, direction, lateral, radius):
    relative = (points-origin)/radius
    return relative @ direction, relative @ lateral


def crossing_terms(progress, side, offset, side_sign):
    """Bracket one crossing, constrain its side and estimate its fractional frame."""
    advance = progress[1:]-progress[:-1]
    blend = (-progress[:-1]/advance.clamp_min(1e-5)).clamp(0,1)
    at_crossing = torch.lerp(side[:-1], side[1:], blend)
    # Smooth localization around the crossing also supplies a gradient to a
    # near miss. A flat segment gets no special exemption from the bracket.
    proximity = torch.minimum(progress[:-1].abs(), progress[1:].abs())
    spans_zero = (progress[:-1] <= 0) & (progress[1:] >= 0)
    proximity = torch.where(spans_zero, 0., proximity)
    weight = torch.softmax(-4*proximity, dim=0)
    passage_side = (weight*at_crossing).sum()
    time = offset + (weight*(torch.arange(len(weight), device=weight.device)+blend)).sum()
    bracket = torch.relu(progress[0]+.15).square()+torch.relu(.15-progress[-1]).square()
    reversal = torch.relu(-advance).square().mean()
    clearance = torch.relu(1-side_sign*passage_side).square() if side_sign else bracket*0
    return (bracket+reversal+clearance), time


def crossing_report(progress, side, first, sign):
    hits = []
    for i in range(len(progress)-1):
        if progress[i] <= 0 < progress[i+1]:
            u = float(-progress[i]/(progress[i+1]-progress[i]))
            lateral = float(torch.lerp(side[i],side[i+1],u))
            hits.append(dict(frame=first+i+u, lateral_radii=lateral,
                             side_matches=None if not sign else lateral*sign > 0))
    return hits



def swept_segment_depth(start, end, kind):
    """Interior witness along each line segment in a unit analytic primitive."""
    delta = end-start
    if kind == 'sphere':
        weight = (-(start*delta).sum(-1)/delta.square().sum(-1).clamp_min(1e-12)).clamp(0,1)
        return .5-(start+weight[...,None]*delta).norm(dim=-1)
    if kind == 'cylinder':
        vertical = delta[...,1]
        safe = torch.where(vertical.abs()>1e-8,vertical,torch.ones_like(vertical))
        a, b = (-.5-start[...,1])/safe, (.5-start[...,1])/safe
        low = torch.minimum(a,b).clamp(0,1)
        high = torch.maximum(a,b).clamp(0,1)
        parallel = vertical.abs()<=1e-8
        low = torch.where(parallel,0.,low)
        high = torch.where(parallel,1.,high)
        xy = start[...,[0,2]]
        direction = delta[...,[0,2]]
        closest = -(xy*direction).sum(-1)/direction.square().sum(-1).clamp_min(1e-12)
        weight = torch.maximum(low,torch.minimum(high,closest))
        # Include a mid-slab sample so an entry through a cap supplies a gradient.
        weight = torch.stack((weight,(low+high)/2,(weight+(low+high)/2)/2),-1)
        probes = start[...,None,:]+weight[...,None]*delta[...,None,:]
        return torch.minimum(.5-probes[...,1].abs(),.5-probes[...,[0,2]].norm(dim=-1)).amax(-1)
    parallel = delta.abs()<=1e-8
    safe = torch.where(parallel,torch.ones_like(delta),delta)
    a, b = (-.5-start)/safe, (.5-start)/safe
    in_slab = start.abs()<.5
    low = torch.where(parallel,torch.where(in_slab,0.,2.),torch.minimum(a,b)).amax(-1).clamp(0,1)
    high = torch.where(parallel,torch.where(in_slab,1.,-1.),torch.maximum(a,b)).amin(-1).clamp(0,1)
    witness = start+((low+high)/2)[...,None]*delta
    return torch.where(low<high,.5-witness.abs().amax(-1),0.)
