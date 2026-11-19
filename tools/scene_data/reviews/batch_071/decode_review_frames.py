"""Make bound, all-frame pages for actual Agent inspection; no quality verdict."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--width', type=int, default=240)
    parser.add_argument('--columns', type=int, default=4)
    parser.add_argument('--page-frames', type=int, default=28)
    args = parser.parse_args()
    video = Path(args.video).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames or fps <= 0:
        raise ValueError('No usable decoded video')
    width = args.width
    height = round(width * frames[0].height / frames[0].width)
    pages = []
    for start in range(0, len(frames), args.page_frames):
        chunk = frames[start:start + args.page_frames]
        rows = (len(chunk) + args.columns - 1) // args.columns
        sheet = Image.new('RGB', (args.columns * width, rows * (height + 22)), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, frame in enumerate(chunk):
            index = start + j
            x = j % args.columns * width
            y = j // args.columns * (height + 22)
            sheet.paste(frame.resize((width, height)), (x, y))
            draw.text((x + 3, y + height + 2), f'f{index} / {index / fps:.3f}s', fill='black')
        path = out / f'frames_{start:03d}_{start + len(chunk) - 1:03d}.jpg'
        sheet.save(path, quality=93)
        pages.append(dict(file=path.name, first_frame=start, last_frame=start + len(chunk) - 1,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    receipt = dict(video=str(video), sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                   fps=fps, decoded_frames=len(frames), original_size=list(frames[0].size),
                   viewing_method='Every decoded frame, ordered contact pages; not real-time playback',
                   pages=pages, automatic_visual_verdict=False)
    (out / 'decode_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
