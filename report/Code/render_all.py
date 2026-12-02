#!/usr/bin/env python3
"""Render all self-contained figure folders, sequentially or with --jobs N."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, subprocess, sys

def run(p):
    subprocess.run([sys.executable,str(p)],check=True)
    return p.parent.name

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args();jobs=sorted(Path(__file__).resolve().parent.glob('*/render.py'))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(run,jobs):print('Complete:',result,flush=True)
