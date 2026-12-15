"""Build a private, offline-only presentation from approved study packages."""
import argparse,base64,gzip,json,os,struct
from pathlib import Path

def create(viewer,studies,out):
    if not 1<=len(studies)<=3 or len(set(p.resolve() for p in studies))!=len(studies):
        raise ValueError('Choose one to three distinct studies')
    if out.suffix!='.html' or out.exists() or out.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Use a new .html path outside the source tree')
    html=viewer.read_text()
    marker='<script>window.TURN64='
    if html.count(marker)!=1 or 'window.LOCAL_CASES=[' in html:
        raise ValueError('Use the unmodified offline viewer')
    if sum(p.stat().st_size for p in studies)>150*1024**2:
        raise ValueError('Use the Load cases button for larger collections')
    payload=[]
    for p in studies:
        with gzip.open(p,'rb') as fp:
            length=struct.unpack('<I',fp.read(4))[0]
            if not 0<length<65536: raise ValueError('Bad header')
            meta=json.loads(fp.read(length))
            if meta.get('format')!='metseg-review-1' or not 2<=len(meta['visits'])<=8:
                raise ValueError('Invalid study')
        payload.append(base64.b64encode(p.read_bytes()).decode('ascii'))
    data=html.replace(marker,'<script>window.LOCAL_CASES='+json.dumps(payload)+'</script>'+marker)
    with out.open('x',encoding='utf8') as f:f.write(data)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('viewer',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('studies',nargs='+',type=Path)
    a=ap.parse_args()
    os.umask(0o077)
    create(a.viewer,a.studies,a.out)
