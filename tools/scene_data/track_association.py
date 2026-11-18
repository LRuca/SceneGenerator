"""Conservative same-part track stitching, preserving raw segmentation candidates."""
import numpy as np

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
