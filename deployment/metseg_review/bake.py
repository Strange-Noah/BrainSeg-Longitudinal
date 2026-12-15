"""Build the atlas-only rotation sheet with 180 fixed camera angles."""
from pathlib import Path
import subprocess,hashlib,sys,io
from PIL import Image
from build import EXPECTED

def bake(atlas):
    if hashlib.sha256(atlas.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError("Unexpected template")
    result=Image.new('RGB',(3600,4500))
    with subprocess.Popen(['node',str(Path(__file__).with_suffix('.cjs')),str(atlas)],stdout=subprocess.PIPE) as proc:
        for i in range(180):
            data=proc.stdout.read(360000)
            frame=Image.frombytes('RGBA',(300,300),data)
            result.paste(frame,(i%12*300,i//12*300))
        if proc.wait():
            raise RuntimeError('Rendering failed')
    stream=io.BytesIO()
    result.save(stream,format='WEBP',quality=87,method=4)
    return stream.getvalue()

if __name__=='__main__':
    Path(sys.argv[2]).write_bytes(bake(Path(sys.argv[1])))
