"""Exact coordinate contract between native semantic masks and geometry pixels."""
import numpy as np
from PIL import Image

def map_native_masks(masks,target_hw,original_to_model):
    masks=np.asarray(masks,bool)
    if masks.ndim!=4:raise ValueError('Expected candidate/time/native-HW masks')
    _,n,h,w=masks.shape;th,tw=target_hw
    A=np.asarray(original_to_model,float);sx,sy=tw/w,th/h
    expected=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    if A.shape!=(n,3,3) or not np.allclose(A,expected[None],atol=1e-6):
        raise ValueError('Unsupported image warp; explicit mask adapter required')
    result=np.empty((len(masks),n,th,tw),bool)
    for k,track in enumerate(masks):
        for t,mask in enumerate(track):result[k,t]=np.asarray(Image.fromarray(mask).resize((tw,th),Image.Resampling.NEAREST),bool)
    return result
