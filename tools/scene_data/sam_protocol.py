"""Boundary-safe requests using the deployed predictor's public dispatch API."""

def propagation_requests(session_id,frame,frame_count):
    if not 0<=frame<frame_count:raise ValueError('Invalid query frame')
    # Running a degenerate forward pass at the final frame makes this SAM3
    # deployment cache-fetch the unprocessed reverse half. Run the nonempty
    # backward pass first, then fetch/propagate the anchor through forward.
    directions=['backward','forward'] if frame==frame_count-1 and frame_count>1 else ['both']
    return [dict(type='propagate_in_video',session_id=session_id,
                 propagation_direction=d,start_frame_index=frame) for d in directions]


def propagate(predictor,session_id,frame,frame_count):
    for request in propagation_requests(session_id,frame,frame_count):
        yield from predictor.handle_stream_request(request)
