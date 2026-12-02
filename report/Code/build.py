#!/usr/bin/env python3
"""Compile the static/animated presentation or text draft. Requires latexmk."""
from pathlib import Path
import argparse, subprocess, shutil

if __name__=='__main__':
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group()
    mode.add_argument('--text-only',action='store_true')
    mode.add_argument('--animated',action='store_true');args=p.parse_args()
    root=Path(__file__).resolve().parent.parent;(root/'build').mkdir(exist_ok=True)
    if args.text_only:
        cmd=['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory=build',
             '-jobname=text-draft',r'\def\TextDraft{1}\input{01-uiuc-theme.tex}']
        subprocess.run(cmd,cwd=root,check=True,stdout=subprocess.DEVNULL)
    else:
        name='01-uiuc-theme-animated' if args.animated else '01-uiuc-theme'
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-outdir=build',
                        name+'.tex'],cwd=root,check=True,stdout=subprocess.DEVNULL)
        shutil.copy2(root/('build/'+name+'.pdf'),root/(name+'.pdf'))
    print('Built', 'build/text-draft.pdf' if args.text_only else name+'.pdf')
