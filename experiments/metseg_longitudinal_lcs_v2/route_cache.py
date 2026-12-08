"""Content-proven aliases for historical Phase 0–I contour replay."""
import json
from pathlib import Path
import hashlib

PILOT_ACCEPTANCE='59569094422c5064008932aa69dee0de3792bfb1ff41a612f46062d0c3fd8f66'


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def route_path(cache, slot, prior, old_gt, acceptance, receipt_sha=PILOT_ACCEPTANCE):
    file=cache/f'{slot}-{prior}.npz'
    if file.is_file():
        return file
    if prior!='reviewed' or old_gt.any() or file_sha(acceptance)!=receipt_sha:
        raise ValueError('Route missing and exact empty-prior alias is unproven')
    receipts=json.loads(acceptance.read_bytes())['checkpoint_readback']
    base=receipts[f'visit{slot}-v3-baseline-fp32.npz']['sha256']
    review=receipts[f'visit{slot}-v3-reviewed_prior_gt-fp32.npz']['sha256']
    original=cache/f'{slot}-v3.npz'
    if base!=review or file_sha(original)!=base:
        raise ValueError('Baseline and independently archived reviewed bytes differ')
    return original
