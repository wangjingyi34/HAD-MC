"""Build a balanced synthetic short-video probe and frozen answer key."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess

from PIL import Image, ImageDraw

SIDE = 224
FPS = 4
FRAMES = 16
TYPES = {
    'motion': ('In which direction does the bright circle move across the clip?', ('left', 'right', 'up', 'down')),
    'change': ('What color is the disk in the last part of the clip, after its color changes?', ('red', 'green', 'blue', 'yellow')),
    'count': ('How many white diamonds are visible together in the clip?', ('one', 'two', 'three', 'four')),
    'appearance': ('In which corner does the white circle appear near the end?', ('top-left', 'top-right', 'bottom-left', 'bottom-right')),
}
COLORS = {'red': '#f53f47', 'green': '#55d863', 'blue': '#487dff', 'yellow': '#f4e63f'}


def frame(kind, class_index, i, alternate):
    picture = Image.new('RGB', (SIDE, SIDE), '#171a27')
    draw = ImageDraw.Draw(picture)
    progress = i / (FRAMES - 1)
    if kind == 'motion':
        motion = ((170, 54, 112, 112), (54, 170, 112, 112),
                  (112, 112, 170, 54), (112, 112, 54, 170))[class_index]
        x = motion[0] + progress * (motion[1] - motion[0])
        y = motion[2] + progress * (motion[3] - motion[2])
        draw.ellipse((x-24, y-24, x+24, y+24), fill=COLORS[alternate])
    elif kind == 'change':
        final_color = tuple(COLORS)[class_index]
        draw.ellipse((63, 63, 161, 161), fill=COLORS[alternate if i < FRAMES // 2 else final_color])
    elif kind == 'count':
        positions = ((61, 61), (163, 61), (61, 163), (163, 163))
        start = int(alternate)
        for j in range(class_index+1):
            x, y = positions[(start+j) % len(positions)]
            draw.polygon(((x, y-26), (x+26, y), (x, y+26), (x-26, y)), fill='white')
    elif i >= FRAMES // 2:
        x, y = ((56, 56), (168, 56), (56, 168), (168, 168))[class_index]
        draw.ellipse((x-24, y-24, x+24, y+24), fill='white')
    return picture.tobytes()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    rng = Random(2026121604)
    cases = []
    for kind, (question, answers) in TYPES.items():
        for repeat in range(3):
            for index in range(4):
                answer = answers[index]
                choices = list(answers)
                rng.shuffle(choices)
                letter = 'ABCD'[choices.index(answer)]
                alternate = str(rng.randrange(4)) if kind == 'count' else rng.choice(
                    [color for color in COLORS if color != answer])
                ident = f'{kind}-{repeat}-{index}'
                filename = ident + '.mp4'
                path = args.directory / filename
                raw = b''.join(frame(kind, index, i, alternate) for i in range(FRAMES))
                subprocess.run([
                    args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{SIDE}x{SIDE}',
                    '-framerate', str(FPS), '-i', '-', '-metadata', 'creation_time=1970-01-01T00:00:00Z',
                    '-an', '-codec:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '1',
                    '-movflags', '+faststart', str(path),
                ], input=raw, check=True)
                prompt = question + '\n' + '\n'.join(f'{opt}. {text}' for opt, text in zip('ABCD', choices))
                cases.append({'id': ident, 'category': kind, 'video': filename,
                              'sha256': sha256(path.read_bytes()).hexdigest(), 'prompt': prompt, 'answer': letter})
    rng.shuffle(cases)
    (args.directory / 'video_cases.json').write_text(json.dumps(
        {'seed': 2026121604, 'fps': FPS, 'frames': FRAMES, 'resolution': [SIDE, SIDE], 'cases': cases},
        indent=2) + '\n')


if __name__ == '__main__':
    main()
