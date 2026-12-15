"""All fixtures are synthetic. No weights, patient data, network or GPU access."""
import gzip, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pack, worker

HERE=Path(__file__).resolve().parent

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.rows=[]
        self.raw=np.zeros((13,16,19),np.uint8)
        self.raw[4:7,8:10,10:12]=3
        self.raw[1,1,:4]=[1,2,4,0]
        for i in range(2):
            x=self.save('image'+str(i),np.arange(self.raw.size,dtype=np.int16).reshape(self.raw.shape))
            gt=self.save('reference'+str(i),self.raw)
            self.rows.append(dict(day=i*42,t1c=x,gt=gt,t1=x,t2=x,flair=x))
        self.out=self.root/'demo.mscase'
    def save(self,tag,data,origin=(0,0,0)):
        im=sitk.GetImageFromArray(data);im.SetSpacing((.5,1.,2.));im.SetOrigin(origin)
        p=str(self.root/(tag+'.nii.gz'));sitk.WriteImage(im,p);return p

    def test_gt_and_js(self):
        pack.pack(self.rows,self.out)
        self.assertNotIn(b'reference0',gzip.decompress(self.out.read_bytes()))
        subprocess.run(['node',str(HERE/'test_web.cjs'),str(self.out),'gt'],check=True)
    def test_registered_grid(self):
        self.rows[1]['t1c']=self.save('off',np.arange(self.raw.size,dtype=np.int16).reshape(self.raw.shape),(1,0,0))
        self.rows[1]['gt']=self.save('off_gt',self.raw,(1,0,0))
        with self.assertRaisesRegex(ValueError,'Registered grid mismatch'):
            pack.pack(self.rows,self.out,registered=True)
        pack.pack(self.rows,self.out)
        self.assertIn(b'"registered":false',gzip.decompress(self.out.read_bytes()))
    def test_five_visits(self):
        for i in range(2,5):
            path=self.save('five'+str(i),np.arange(self.raw.size,dtype=np.int16).reshape(self.raw.shape))
            self.rows.append(dict(day=i*42,t1c=path,gt=self.rows[0]['gt']))
        pack.pack(self.rows,self.out,registered=True)
        subprocess.run(['node','-e', '''const s=require('./web/engine.js').parse(new Uint8Array(require('zlib').gunzipSync(require('fs').readFileSync(process.argv[1]))));
if(!s.registered||s.visits.length!==5||s.visits[4].day!==168)process.exit(2)''',str(self.out)],cwd=HERE,check=True)
    def test_geometry(self):
        self.rows[1]['gt']=self.save('off',self.raw,(2,0,0))
        with self.assertRaisesRegex(ValueError,'Grid mismatch'):
            pack.pack(self.rows,self.out)
        self.assertFalse(self.out.exists())
    def test_nonbinary_prediction(self):
        for row in self.rows: row['prediction']=row['gt']
        with self.assertRaisesRegex(ValueError,'labels'):
            pack.pack(self.rows,self.out)
    def test_order(self):
        self.rows[1]['day']=0
        with self.assertRaisesRegex(ValueError,'order'):
            pack.pack(self.rows,self.out)
    def test_empty(self):
        blank=self.save('empty',self.raw*0)
        for row in self.rows:row.update(gt=blank,prediction=blank)
        pack.pack(self.rows,self.out)
        subprocess.run(['node',str(HERE/'test_web.cjs'),str(self.out),'empty'],check=True)
    def test_no_gt_input(self):
        _,a=worker.prepare_job(self.rows,0,self.root)
        _,b=worker.prepare_job(self.rows,1,self.root)
        self.assertIsNone(a['previous_t1c'])
        self.assertEqual(b['previous_t1c'],self.rows[0]['t1c'])
        self.assertEqual(list(a['paths']),['T1','T1c','T2','FLAIR'])
        self.assertNotIn('reference',json.dumps([a,b]))
    def test_member_validation(self):
        path=self.root/'out.npz'
        for pos,logits,device in [([2,1],[8,7],'cpu'),([0,9],[1,2],'cpu'),([1],[np.nan],'cpu'),([1],[7],'cuda')]:
            np.savez(path,shape=(2,2,2),pos=pos,logit=logits,device=device)
            with self.assertRaises(ValueError):
                worker.fuse({k:path for k in worker.MEMBERS},(2,2,2),'cpu')
    def test_fusion(self):
        path=self.root/'view.npz'
        np.savez(path,shape=(4,4,4),pos=[0,21,63],logit=[6,0,0],device='cpu')
        m=worker.fuse({k:path for k in worker.MEMBERS},(4,4,4),'cpu')
        self.assertEqual(np.flatnonzero(m).tolist(),[0,21])
    def test_pipeline_and_recovery(self):
        kit=self.root/'tools/met_seg/kit';kit.mkdir(parents=True)
        # Fake member subprocess exercises native-grid fusion and the cache protocol only.
        (kit/'member_worker.py').write_text("""import sys,json,numpy as np
from pathlib import Path
job=json.loads(Path(sys.argv[1]).read_text())
assert set(job['paths'])=={'T1','T1c','T2','FLAIR'} and 'gt' not in job
with open('calls.log','a') as fp:fp.write(sys.argv[2]+'\\n')
if sys.argv[2]=='sag' and not Path('resume').exists():sys.exit(7)
np.savez(sys.argv[3],shape=(19,16,13),pos=[np.ravel_multi_index((10,8,4),(19,16,13))],logit=[6],device='cpu')
""")
        args=(self.root,self.root/'cache','cpu',{'type':'synthetic'})
        with self.assertRaises(subprocess.CalledProcessError):
            worker.run(self.rows,*args)
        (kit.parent/'resume').touch()
        rows=worker.run(self.rows,*args)
        pack.pack(rows,self.out)
        subprocess.run(['node',str(HERE/'test_web.cjs'),str(self.out),'pred'],check=True)
        worker.run([{k:v for k,v in r.items() if k!='prediction'} for r in self.rows],*args)
        self.assertEqual((kit.parent/'calls.log').read_text().splitlines(),['v3','cor','sag','sag','v3','cor','sag'])
        for p in (self.root/'cache').glob('*/v3.npz'):p.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'Invalid cached'):
            worker.run([{k:v for k,v in r.items() if k!='prediction'} for r in self.rows],*args)
if __name__=='__main__':unittest.main()
