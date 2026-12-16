"""Compare completed Swin UNETR checkpoints on one held-out visit.

Creates a same-slice T1c comparison image, metric CSV/JSON, and per-model masks.
Every checkpoint uses the same threshold and component filter for a fair visual
comparison. Single-visit metrics are illustrative, not cohort performance.
"""
import argparse, csv, hashlib, importlib, json, os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from research.dataset import Dataset as BMETSDataset
from research.evaluate import components, evaluate

VARIANTS = {
    "initial_baseline": "run_f24_roi96",
    "voxel_selector45": "voxel_selector45_control",
    "patient_balanced_voxel": "voxel_patient_balanced_v1",
    "lesion_balanced_v1": "lesion_balanced_v1",
    "lesion_uniform_v1": "lesion_uniform_v1",
    "local_crop_p05": "lesion_uniform_multiscale_p05",
    "hard_negative_v1_fraction05": "lesion_uniform_hardneg_label124_v1",
}

def save_mask(array, ref, path):
    header=ref.header.copy(); header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(np.asarray(array,np.uint8),ref.affine,header),path)

def make_panel(t1c, truth, pred, title, slice_index):
    a=t1c[:,:,slice_index].T
    nz=a[np.isfinite(a)&(a!=0)]
    lo,hi=np.percentile(nz,[1,99]) if nz.size else (float(a.min()),float(a.max()))
    gray=np.clip((a-lo)/max(float(hi-lo),1e-6),0,1)
    rgb=np.repeat((gray*255).astype(np.uint8)[...,None],3,axis=2)
    gt=truth[:,:,slice_index].T; pr=pred[:,:,slice_index].T
    rgb[gt&~pr]=(0,230,90)       # green: reference label 3 only
    rgb[pr&~gt]=(255,55,55)      # red: prediction only
    rgb[gt&pr]=(255,220,0)       # yellow: overlap
    # Crop to the acquired brain rather than showing the full black field.
    support=(np.abs(a)>max(float(np.max(np.abs(a)))*0.015,1e-6))
    yy,xx=np.where(support)
    if len(xx):
        margin=max(8,int(max(xx.max()-xx.min()+1,yy.max()-yy.min()+1)*0.08))
        x0=max(0,int(xx.min())-margin); x1=min(rgb.shape[1],int(xx.max())+margin+1)
        y0=max(0,int(yy.min())-margin); y1=min(rgb.shape[0],int(yy.max())+margin+1)
        rgb=rgb[y0:y1,x0:x1]
    im=Image.fromarray(rgb).resize((640,640))
    return title,im

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--manifest',type=Path,required=True); ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--exam-id',required=True); ap.add_argument('--partition',choices=['validation','test'],default='test')
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--threshold',type=float,default=.20)
    ap.add_argument('--min-component-mm3',type=float,default=.5)
    ap.add_argument('--include',nargs='*',choices=VARIANTS,default=list(VARIANTS))
    args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(f'Choose a new output folder: {args.output}')
    if not 0<=args.threshold<=1 or args.min_component_mm3<0: raise ValueError('Invalid threshold/filter')
    split=args.project/'protocol/v1/patients.csv'
    ds=BMETSDataset(args.manifest,split,args.cache/'raw',args.partition)
    found=[(i,v) for i,v in enumerate(ds.visits) if v['exam_id']==args.exam_id]
    if len(found)!=1: raise ValueError(f'{args.exam_id} must occur once in {args.partition}')
    idx,visit=found[0]; sample=ds.load(idx,'enhancing'); ref=sample['reference']
    truth=np.asarray(sample['target'],bool); images=sample['images']
    manifest_sha=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    os.environ['SWIN_SUPPORT_CACHE']=str((args.cache/'derived'/'support'/manifest_sha[:12]).resolve())
    predictor=importlib.import_module('experiments.swin_unetr')
    outputs=[]; metric_rows=[]; predictions=[]
    for name in args.include:
        run=args.project/'outputs/swin_unetr_bmets'/VARIANTS[name]
        ckpt=run/'best_checkpoint.pt'; meta=run/'run_metadata.json'
        if not ckpt.is_file() or not meta.is_file(): raise FileNotFoundError(f'Missing checkpoint/metadata for {name}: {run}')
        m=json.loads(meta.read_text(encoding='utf8')); cfg=m['model_config']
        os.environ.update(SWIN_CHECKPOINT=str(ckpt.resolve()),SWIN_FEATURE_SIZE=str(cfg['feature_size']),SWIN_ROI_SIZE=str(cfg['roi']),SWIN_SUPPORT_MASK=str(cfg.get('support_mask','none')))
        predictor._MODEL=None; predictor._MODEL_KEY=None
        probability=np.asarray(predictor.predict_probabilities({'images':images,'reference':ref,'visit':sample['visit']}),np.float32)
        raw=probability>args.threshold
        labs,recs=components(raw,ref.affine)
        keep=[int(r['candidate_id']) for r in recs if float(r['volume_mm3'])>=args.min_component_mm3]
        pred=np.isin(labs,keep)
        metrics=evaluate(pred,truth,ref.affine)
        outputs.append((name,pred,metrics)); predictions.append(pred)
        metric_rows.append({'variant':name,'checkpoint':str(ckpt),'threshold':args.threshold,'min_component_mm3':args.min_component_mm3,**metrics})
        del probability,raw,labs,recs,pred
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # One shared axial slice: maximize reference-lesion area; if empty, use union prediction area.
    if truth.any(): z=int(np.argmax(truth.sum(axis=(0,1))))
    else: z=int(np.argmax(np.logical_or.reduce(predictions).sum(axis=(0,1))))
    t1c=ref.get_fdata(dtype=np.float32)
    panels=[('T1c · input',np.zeros_like(truth))]+[(n,p) for n,p,_ in outputs]
    rendered=[make_panel(t1c,truth,p,title,z) for title,p in panels]
    cellw,cellh=rendered[0][1].size; cols=2; rows=(len(rendered)+1)//2; head=116; pad=28; legend_h=84
    canvas=Image.new('RGB',(cols*cellw+3*pad,rows*(cellh+head)+(rows+1)*pad+legend_h),(248,250,253)); d=ImageDraw.Draw(canvas)
    try:
        title_font=ImageFont.truetype('arial.ttf',30); metric_font=ImageFont.truetype('arial.ttf',22); legend_font=ImageFont.truetype('arial.ttf',23)
    except OSError:
        title_font=metric_font=legend_font=ImageFont.load_default()
    for i,(title,im) in enumerate(rendered):
        x=pad+(i%cols)*(cellw+pad); y=pad+(i//cols)*(cellh+head+pad)
        d.text((x,y+7),title,fill=(7,31,74),font=title_font); canvas.paste(im,(x,y+head))
        if i>0:
            met=outputs[i-1][2]
            d.text((x,y+51),f"Dice {met['dice']:.3f}  |  Lesion sensitivity {met['lesion_sensitivity']:.3f}  |  FP/scan {met['false_positives']}",fill=(45,55,70),font=metric_font)
    # High-contrast, labeled legend beneath the image grid.
    y=canvas.height-legend_h+12
    d.text((pad,y),'LEGEND',fill=(7,31,74),font=legend_font)
    x=pad+150; swatch=28
    d.rectangle((x,y,x+swatch,y+swatch),fill=(0,200,70)); d.text((x+swatch+10,y+2),'Reference enhancing tumor (label 3)',fill=(30,40,50),font=legend_font)
    x+=500; d.rectangle((x,y,x+swatch,y+swatch),fill=(235,40,40)); d.text((x+swatch+10,y+2),'Prediction only',fill=(30,40,50),font=legend_font)
    x+=250; d.rectangle((x,y,x+swatch,y+swatch),fill=(255,210,0)); d.text((x+swatch+10,y+2),'Overlap',fill=(30,40,50),font=legend_font)
    args.output.mkdir(parents=True); canvas.save(args.output/'test_variant_comparison.png')
    with (args.output/'test_metrics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(metric_rows[0])); w.writeheader(); w.writerows(metric_rows)
    (args.output/'test_metrics.json').write_text(json.dumps({'exam_id':args.exam_id,'patient_id':visit['patient_id'],'partition':args.partition,'slice_index':z,'threshold':args.threshold,'minimum_component_mm3':args.min_component_mm3,'variants':metric_rows,'note':'Single-visit illustration; do not interpret as cohort performance or tune on test.'},indent=2)+'\n',encoding='utf8')
    for n,p,_ in outputs: save_mask(p,ref,args.output/f'{n}_prediction.nii.gz')
    print(json.dumps({'image':str(args.output/'test_variant_comparison.png'),'metrics':str(args.output/'test_metrics.csv'),'variants':len(outputs),'slice_index':z},indent=2))

if __name__=='__main__': main()

