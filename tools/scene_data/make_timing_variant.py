"""Endpoint-inclusive reference timing; retain video-edit duration=-1.

The provider's internal temporal codec is unknown. This experiment tests a
97-frame/24fps reference covering four seconds between first/last timestamps,
instead of a 96-frame container whose endpoint span is only 3.958 seconds.
No spatial state, text, appearance reference, seed or legal provider option changes.
"""
import argparse,copy,json,shutil
from pathlib import Path
import numpy as np
from seedance_client import validate_package,digest,copy_action_evidence


def endpoint_timeline(duration,fps,source_frames):
    intervals=duration*fps
    if not np.isfinite(intervals) or intervals<=0 or abs(intervals-round(intervals))>1e-8 or source_frames<2:
        raise ValueError('Endpoint timing requires positive integer frame intervals')
    count=round(intervals)+1
    return np.linspace(0,source_frames-1,count).round().astype(int)


def ref(path):
    p=Path(path).resolve();return {'path':str(p),'sha256':digest(p)}


def create_variant(parent,out):
    import imageio.v2 as io
    from PIL import Image,ImageDraw
    parent=Path(parent).resolve();out=Path(out).resolve();original=validate_package(parent)
    if original['provider_params']['duration']!=-1:raise ValueError('Video-edit route requires automatic duration')
    video=io.get_reader(parent/'white_model_reference.mp4');n=video.count_frames();meta=video.get_meta_data()
    if meta['fps']!=original['fps'] or n!=original['timing_adapter']['output_frames']:raise ValueError('Parent video timing differs from manifest')
    idx=endpoint_timeline(original['duration_s'],original['fps'],n)
    if len(idx)==n:raise ValueError('Reference is already endpoint-inclusive')
    frames=[video.get_data(int(t)) for t in idx];video.close()
    out.mkdir(exist_ok=False);(out/'references').mkdir()
    for name in ['prompt.txt']+['references/'+Path(r['file']['path']).name for r in original['references']]:shutil.copyfile(parent/name,out/name)
    io.mimwrite(out/'white_model_reference.mp4',frames,fps=original['fps'],codec='libx264',macro_block_size=1,quality=8)
    manifest=copy.deepcopy(original);manifest.update(prompt=ref(out/'prompt.txt'),reference_video=ref(out/'white_model_reference.mp4'))
    copy_action_evidence(parent,out,manifest)
    for item in manifest['references']:item['file']=ref(out/'references'/Path(item['file']['path']).name)
    native=np.asarray(original['timing_adapter']['source_indices'])
    manifest['timing_adapter'].update(output_frames=len(idx),source_indices=native[idx].tolist(),
          output_endpoint_span_s=(len(idx)-1)/original['fps'],output_container_duration_s=len(idx)/original['fps'],
          reason='Endpoint-inclusive reference spans the declared duration between first and last presentation timestamps; nearest existing decoded frames, no invented motion')
    detail=dict(variable='endpoint_reference_timing',parent_manifest=ref(parent/'manifest.json'),code=ref(__file__),
                parent_frame_indices=idx.tolist(),parent_endpoint_span_s=(n-1)/original['fps'],
                source_geometry_unchanged=True,prompt_references_provider_params_unchanged=True,
                reencoded=True,internal_provider_codec_claim='unknown; endpoint convention is a testable hypothesis',training_accepted=False)
    manifest['timing_ablation']=detail
    approval=json.loads((parent/'acceptance.json').read_text())
    for filename,data in [('manifest.json',manifest),('acceptance.json',{**approval,'timing_ablation':detail,'training_accepted':False})]:
        with (out/filename).open('x') as f:json.dump(data,f,indent=2)
    w,h=frames[0].shape[1],frames[0].shape[0];picks=np.linspace(0,len(frames)-1,7).round().astype(int)
    board=Image.new('RGB',(7*240,264),(24,30,36));draw=ImageDraw.Draw(board)
    for j,t in enumerate(picks):board.paste(Image.fromarray(frames[t]).resize((240,240)),(240*j,24));draw.text((240*j+3,3),'endpoint '+str(t),fill='white')
    board.save(out/'proxy_contact.jpg');validate_package(out)
    return manifest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    m=create_variant(a.parent,a.out);print('TIMING VARIANT',m['timing_adapter']['output_frames'],'frames, endpoint span',m['timing_adapter']['output_endpoint_span_s'])


if __name__=='__main__':main()
