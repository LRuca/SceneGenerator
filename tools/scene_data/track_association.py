"""Conservative same-part track stitching, preserving raw segmentation candidates."""
import numpy as np
from itertools import combinations


def resolve_duplicate_tracks(masks, anchors):
    """Separate cross-identity duplicates supported by distinct source anchors."""
    area = {eid: mask.sum(axis=(1, 2)) for eid, mask in masks.items()}
    decisions = []
    for left, right in combinations(sorted(masks), 2):
        a, b = area[left], area[right]
        overlap = (masks[left] & masks[right]).sum(axis=(1, 2))
        weak = (np.minimum(a,b) >= 12) & (overlap >= .75*np.minimum(a,b))
        strong = weak & (overlap >= .55*np.maximum(a,b))
        times = np.flatnonzero(weak)
        if np.count_nonzero(strong) < 3:
            continue
        for run in np.split(times, np.flatnonzero(np.diff(times) > 1) + 1):
            if np.count_nonzero(strong[run]) < 3:
                continue
            first, last = int(run[0]), int(run[-1])
            active = {eid: sorted(t for t in anchors.get(eid, ())
                                  if first <= t <= last and area[eid][t] >= 12) for eid in (left,right)}
            claimant = [eid for eid, frames in active.items() if frames]
            row = dict(entities=[left,right], frames=[first,last], anchors=active, status='unresolved')
            if len(claimant) == 1:
                winner, = claimant
                loser = right if winner == left else left
                distinct = sorted(t for t in anchors.get(loser, ())
                                  if not first <= t <= last and area[loser][t] >= 12
                                  and overlap[t] <= .20*area[loser][t])
                if distinct:
                    row.update(status='resolved', winner=winner, loser=loser, distinct_anchors=distinct)
            decisions.append(row)

    confirmed = {}
    for row in decisions:
        if row['status'] == 'resolved':
            key = tuple(row['entities']), row['winner']
            confirmed.setdefault(key, set()).update(row['anchors'][row['winner']])
    for row in decisions:
        if row['status'] == 'resolved':
            continue
        anchored = [eid for eid, frames in row['anchors'].items() if frames]
        if len(anchored) != 1:
            continue
        winner, = anchored
        loser = next(eid for eid in row['entities'] if eid != winner)
        # The other identity may have already been verified in a distinct
        # interval of this same pair, even if that interval also overlapped.
        distinct = confirmed.get((tuple(row['entities']), loser), ())
        if distinct:
            row.update(status='resolved', winner=winner, loser=loser, distinct_anchors=sorted(distinct))

    removing = {eid: np.zeros(len(counts),bool) for eid, counts in area.items()}
    for row in decisions:
        if row['status'] == 'resolved':
            first,last = row['frames']
            removing[row['loser']][first:last+1] = True
    result = dict(masks)
    for row in decisions:
        if row['status'] != 'resolved':
            continue
        first,last = row['frames']
        winner,loser = row['winner'],row['loser']
        frames = np.arange(first,last+1)
        frames = frames[~removing[winner][frames]]
        row['removed_frames'] = frames.tolist()
        if len(frames):
            if result[loser] is masks[loser]:
                result[loser] = masks[loser].copy()
            result[loser][frames] = False
    return result, decisions

def stitch_fragments(masks,parent,max_gap=2,min_iou=.5,min_parent_containment=.9):
 masks=np.asarray(masks,bool);parent=np.asarray(parent,bool)
 if masks.ndim!=4 or masks.shape[1:]!=parent.shape or len(masks)<2:raise ValueError('Invalid fragment/parent shapes')
 visible=masks.any((2,3));report={'policy':'temporal_fragments_in_parent','passed':False,'edges':[],'issues':[]}
 if (visible.sum(0)>1).any():report['issues'].append('simultaneously_visible_candidates');return None,report
 intervals=[]
 for i,seen in enumerate(visible):
  ts=np.flatnonzero(seen)
  if len(ts)<3 or len(ts)!=ts[-1]-ts[0]+1:report['issues'].append('noncontiguous_or_short_track');return None,report
  containment=float((masks[i]&parent).sum()/max(masks[i].sum(),1))
  if containment<min_parent_containment:report['issues'].append('parent_membership_not_supported');return None,report
  intervals.append((int(ts[0]),int(ts[-1]),i,containment))
 intervals.sort()
 for left,right in zip(intervals,intervals[1:]):
  start,end,i,_=left;next_start,_,j,_=right;gap=next_start-end-1
  a=masks[i,end];b=masks[j,next_start];iou=float((a&b).sum()/max((a|b).sum(),1));ratio=float(b.sum()/max(a.sum(),1))
  edge={'from_candidate':i,'to_candidate':j,'from_frame':end,'to_frame':next_start,'gap':gap,'endpoint_iou':iou,'area_ratio':ratio};report['edges'].append(edge)
  if gap<0 or gap>max_gap or iou<min_iou or not .5<=ratio<=2:report['issues'].append('unsupported_identity_transition');return None,report
 report.update(passed=True,source_candidate_indices=[r[2] for r in intervals],parent_containment=[r[3] for r in intervals],interpolated_masks=False,limitation='Short track continuity supports identity association; does not prove source topology or action')
 return masks.any(0),report
