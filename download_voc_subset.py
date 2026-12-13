"""Export a small VOC segmentation subset in the layout used by experiment.py."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from datasets import load_dataset

CLASSES = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()


def palette_color(index):
    rgb = [0, 0, 0]
    for bit in range(8):
        for channel in range(3):
            rgb[channel] |= ((index >> channel) & 1) << (7 - bit)
        index >>= 3
    return tuple(rgb)


def mask_indices(mask):
    if mask.mode in ('P', 'L', 'I', 'I;16'):
        arr = np.asarray(mask)
        if set(np.unique(arr)).issubset(set(range(21)) | {255}):
            if mask.mode != 'P' or all(tuple(mask.getpalette()[3*i:3*i+3]) == palette_color(i) for i in np.unique(arr) if i != 255):
                return arr.astype(np.uint8)
    rgb = np.asarray(mask.convert('RGB'))
    result = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    known = np.zeros(rgb.shape[:2], dtype=bool)
    for i in list(range(21)) + [255]:
        match = np.all(rgb == palette_color(i), axis=-1)
        result[match] = i
        known |= match
    if not known.all():
        raise ValueError('Mask contains colors outside the standard VOC palette')
    return result


def export(root, split, limit, seed):
    ds = load_dataset('nateraw/pascal-voc-2012', split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=100)
    ids = []
    for row in ds.take(limit):
        stem = f'{split}_{len(ids):05d}'
        image = row['image'].convert('RGB')
        mask = mask_indices(row['mask'])
        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f'Image/mask size mismatch: {stem}')
        image.save(root / 'JPEGImages' / f'{stem}.jpg', quality=95)
        # Derive image-level labels; no pixel masks are saved for training.
        annotation = ET.Element('annotation')
        for index in np.unique(mask):
            if 1 <= index <= 20:
                ET.SubElement(ET.SubElement(annotation, 'object'), 'name').text = CLASSES[index-1]
        ET.ElementTree(annotation).write(root / 'Annotations' / f'{stem}.xml', encoding='utf-8')
        if split == 'val':
            Image.fromarray(mask).save(root / 'SegmentationClass' / f'{stem}.png')
        ids.append(stem)
        if len(ids) % 25 == 0:
            print(f'{split}: {len(ids)}/{limit}', flush=True)
    (root / 'ImageSets' / 'Segmentation' / f'{split}.txt').write_text('\n'.join(ids) + '\n')
    print(f'{split}: saved {len(ids)} images')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', type=int, default=500)
    p.add_argument('--val', type=int, default=200)
    p.add_argument('--root', type=Path, default=Path('data/VOCsubset'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not (1 <= args.train <= 1464 and 1 <= args.val <= 1449):
        p.error('Choose train in 1..1464 and val in 1..1449')
    for folder in ('JPEGImages', 'Annotations', 'SegmentationClass', 'ImageSets/Segmentation'):
        (args.root / folder).mkdir(parents=True, exist_ok=True)
    export(args.root, 'train', args.train, args.seed)
    export(args.root, 'val', args.val, args.seed)


if __name__ == '__main__':
    main()
