"""Split IDs once, preserving optional group/ID hierarchy."""
import argparse, random, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path); p.add_argument('--output',required=True,type=Path)
    p.add_argument('--val-fraction',type=float,default=.15); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--layout',choices=['flat','grouped'],default='flat')
    a=p.parse_args(); src=a.input.resolve(); dst=a.output.resolve()
    if not src.is_dir() or dst.exists() or src==dst or src in dst.parents or dst in src.parents: p.error('Input must exist and output must be a new non-overlapping directory')
    if not 0<a.val_fraction<1: p.error('val-fraction must be between zero and one')
    exts={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff','.ppm','.pgm'}
    groups=sorted(x for x in src.iterdir() if x.is_dir()) if a.layout=='grouped' else [src]
    plans=[]; rng=random.Random(a.seed)
    for group in groups:
        ids=sorted(x for x in group.iterdir() if x.is_dir() and not x.is_symlink() and sum(f.is_file() and f.suffix.lower() in exts for f in x.rglob('*'))>=2)
        minimum=2 if a.layout=='grouped' else 4
        if len(ids)<minimum: p.error(f'{group}: need at least {minimum} IDs with two or more images')
        rng.shuffle(ids); edge=1 if a.layout=='grouped' else 2
        count=max(edge,min(len(ids)-edge,round(len(ids)*a.val_fraction)))
        for i,path in enumerate(ids): plans.append((path,dst/('valid' if i<count else 'train')/path.relative_to(src)))
        print(f'{group.name}: train={len(ids)-count} IDs, valid={count} IDs')
    if not plans: p.error('No IDs found')
    for path,target in plans: shutil.copytree(path,target)
    print('Folders with fewer than two images omitted.')
if __name__=='__main__': main()
