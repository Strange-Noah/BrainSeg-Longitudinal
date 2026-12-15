"""Create a self-contained browser demo and an HF Gradio Space folder (no model or data uploads)."""
import argparse, base64, hashlib, shutil, subprocess, tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WEB=ROOT/'web'
EXPECTED='421a10e872fd6cadae7f61d358dffbcc1795a497d61ee76c5dda2503e1a1e9e6'
HF_TEXT="""---
title: MetSeg Longitudinal Review
emoji: 🧠
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.1.0
python_version: '3.12'
app_file: app.py
---
Browser-local research viewer for simulated or approved studies. No server-side inference.
See ATLAS.txt for template credit. No private files should be committed here.
"""
def build(atlas,out):
    data=atlas.read_bytes()
    if hashlib.sha256(data).hexdigest()!=EXPECTED:
        raise ValueError('Use the pinned Nilearn ICBM 2009a symmetric template from web/ATLAS.txt')
    def read(name):return (WEB/name).read_text(encoding='utf-8')
    page=read('index.html').replace('<link rel="stylesheet" href="style.css">','<style>'+read('style.css')+'</style>')
    from bake import bake
    turn=base64.b64encode(bake(atlas)).decode("ascii")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'ghost.bin'
        subprocess.run(['node',str(ROOT/'bake_masks.cjs'),str(atlas),str(path)],check=True)
        ghost=base64.b64encode(path.read_bytes()).decode('ascii')
    content='window.TURN64="'+turn+'";window.GHOST64="'+ghost+'";window.ATLAS64="'+base64.b64encode(data).decode('ascii')+'";'
    page=page.replace('<script src="engine.js"></script>','<script>'+content+'</script><script>'+read('engine.js')+'</script>')
    page=page.replace('<script src="scene.js"></script>','<script>'+read('scene.js')+'</script>')
    page=page.replace('<script src="app.js"></script>','<script>'+read('app.js')+'</script>')
    if '<script src=' in page or 'rel="stylesheet"' in page:
        raise ValueError('Unresolved asset')
    out.mkdir(parents=True,exist_ok=False)
    (out/'MetSeg_Review.html').write_text(page,encoding='utf-8')
    (out/'README.md').write_text(HF_TEXT,encoding='utf-8')
    shutil.copyfile(ROOT/'space_app.py',out/'app.py')
    shutil.copyfile(WEB/'ATLAS.txt',out/'ATLAS.txt')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('atlas',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    build(a.atlas,a.out)
