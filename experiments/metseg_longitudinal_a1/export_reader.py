"""Export an independent reader's view, omitting the separate adjudication hints."""
import argparse
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

ALLOWED=('README.txt','reader-form.csv','components.json','0/T1c.nii.gz','0/raw_GT.nii.gz',
         '1/T1c.nii.gz','1/raw_GT.nii.gz')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('private_packet',type=Path)
    p.add_argument('reader_delivery',type=Path)
    a=p.parse_args()
    with ZipFile(a.private_packet) as source, ZipFile(a.reader_delivery,'x',ZIP_DEFLATED) as output:
        for name in ALLOWED:
            output.writestr(name,source.read(name))
