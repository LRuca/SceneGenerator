"""Import an existing video as source observations without altering its time axis."""
import argparse
import hashlib
import json
from pathlib import Path


def reference(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    import numpy as np
    import imageio.v2 as iio
    from PIL import Image,ImageDraw
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',required=True);ap.add_argument('--recipe',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--provider-artifact',required=True)
    args=ap.parse_args();recipe=json.loads(Path(args.recipe).read_text())
    artifact=json.loads(Path(args.provider_artifact).read_text())
    if reference(args.video)['sha256']!=artifact['sha256']:raise ValueError('Imported source differs from provider artifact')
    out=Path(args.out);out.mkdir(exist_ok=False,parents=True)
    reader=iio.get_reader(args.video);meta=reader.get_meta_data();fps=float(meta['fps'])
    frames=[]
    for frame in reader:
        image=Image.fromarray(frame);factor=min(1.,480/max(image.size))
        image=image.resize((round(image.width*factor),round(image.height*factor)),Image.Resampling.LANCZOS)
        frames.append(np.asarray(image))
    reader.close();array=np.asarray(frames)
    np.save(out/'rgb.npy',(array.astype('float32')/255).astype('float16'))
    iio.mimwrite(out/'rgb.mp4',array,fps=fps,codec='libx264',macro_block_size=1,quality=8)
    sheet=Image.new('RGB',(1200,264),(25,29,35));draw=ImageDraw.Draw(sheet)
    picks=np.linspace(0,len(frames)-1,5).round().astype(int)
    for k,t in enumerate(picks):
        image=Image.fromarray(array[t]);image.thumbnail((240,240))
        sheet.paste(image,(k*240,24));draw.text((k*240+3,5),f'{recipe["id"]} f{t}',fill='white')
    sheet.save(out/'rgb_contact.jpg')
    record=dict(model=recipe['source_model'],case=recipe['id'],seed=recipe['seed'],prompt=recipe['source_prompt'],
        film=recipe['source_family'],source_url='',frames=len(array),fps=fps,size=list(array.shape[1:3][::-1]),
        steps=None,artifact='Imported provider clean output; no proxy conditioning used for this source',
        original_video=reference(args.video),provider_artifact=reference(args.provider_artifact),task_id=artifact['task_id'],
        rgb_sha256=reference(out/'rgb.npy')['sha256'],
        temporal_policy='All decoded frames retained at original decoded fps; no crop, no retiming; spatial resize preserves aspect ratio',
        directory_note='The legacy _n50 source-directory suffix is a lookup convention; steps is null for this provider source.')
    (out/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(frames=len(array),fps=fps,size=record['size'],model=record['model'])))


if __name__=='__main__':main()
