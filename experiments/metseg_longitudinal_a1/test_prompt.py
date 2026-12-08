from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
import nibabel as nib
from runner import canonical, digest, hash_file, validate, forward_identity, result_keys, SOURCE_LABELS, ORACLE, ZERO, WORKER_ENUM
from runner import DirectoryStore, run_task
from dispatch_prompt import dispatch
from prompt import prompts
from freeze import freeze
from package_prompt import package


class PromptReadiness(unittest.TestCase):
    def test_conditions_identity_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            shape=(11,11,11); aff=np.diag([.5,1.,2.,1.])
            label=np.zeros(shape,np.uint8);label[5,5,5]=3
            mask,_=prompts(label,aff)
            self.assertTrue(mask['P1'][9,5,5]);self.assertFalse(mask['P1'][10,5,5])
            self.assertEqual(mask['P2'].sum(),1)
            files={}
            def record(k,data):
                f=d/k
                f.write_bytes(data)
                files[k]={'path':f.name,'sha256':hash_file(f)}
            for k in ('T1','T1c','T2','FLAIR','history_T1c','reviewed','P1','P2'):
                f=d/f'{k}.nii.gz'
                nib.save(nib.Nifti1Image(mask[k].astype(np.uint8) if k in mask else np.zeros(shape,np.uint8),aff),f)
                files[k]={'path':f.name,'sha256':hash_file(f)}
            for k in ('epoch04','epoch06','worker','run_config'):
                record(k,k.encode())
            record('runtime_manifest',canonical([files['worker']]))
            ids=dict(pair='dummy',patient='p',previous='0001',visit='0002',previous_order=1,visit_order=2,
                     dataset_manifest='fixture',split_sha256='fixture')
            inputs={k:v['sha256'] for k,v in files.items() if k not in ('reviewed','P1','P2')}
            record('intake',canonical(dict(**ids,partition='train',history_patient='p',inputs=inputs,
                priors={k:{'source':SOURCE_LABELS[k],'sha256':files[x]['sha256']}
                        for k,x in [('A1','reviewed'),('A2','reviewed'),('P1','P1'),('P2','P2'),('A3','P1')]})))
            common=dict(**ids,checkpoint_identity='two',source_identity='fixture',preprocessing={'precision':'fp32'},
                         review_sha256=None,intake_sha256=files['intake']['sha256'],
                         runtime_manifest_sha256=files['runtime_manifest']['sha256'],preprocessed_worker_sha256='fixture')
            tasks={}
            for k in ('A0','A1','A2','P0','P1','P2','A3'):
                vf={n:v for n,v in files.items() if n not in ('reviewed','P1','P2')}
                if k not in ZERO:vf['prior']=files[{'A1':'reviewed','A2':'reviewed','A3':'P1'}.get(k,k)]
                tasks[k]=dict(**common,condition=k,history=SOURCE_LABELS[k],oracle=k in ORACLE,files=vf)
            ids={k:forward_identity(t,validate(t,d)) for k,t in tasks.items() if k!='A3'}
            self.assertEqual(ids['P0'],ids['A0'])
            self.assertEqual(ids['A2'],ids['A0'])
            self.assertNotEqual(ids['P1'],ids['P2'])
            self.assertIn('diagnostic-oracle',result_keys(tasks['P2'])[0])
            with self.assertRaises(ValueError):validate(tasks['A3'],d)
            def infer(task,files,out,tmp):
                np.savez(out,shape=shape,pos=[0,1],logit=[0.,1.],affine=aff)
            store=DirectoryStore(d/'store')
            old=d/'P0.npz'
            infer(None,None,old,None)
            admission={'path':old.name,'sha256':hash_file(old),'forward_sha256':ids['P0'],
                       'origin_receipt_sha256':'a'*64,'origin_object':'fixture/old/P0.npz'}
            tasks['P0']['cache_admission']=admission
            self.assertEqual(run_task(tasks['P0'],d,store,lambda *_:self.fail('cache needs no forward'),dry=True),'committed')
            receipt=json.loads((store.root/result_keys(tasks['P0'])[1]).read_bytes())
            self.assertFalse(receipt['actual_forward'])
            self.assertEqual(receipt['cache_origin'],admission)

            self.assertEqual(run_task(tasks['P1'],d,store,infer,dry=True),'committed')
            self.assertEqual(run_task(tasks['P1'],d,store,lambda *_:self.fail('unexpected rerun'),dry=True),'reused')

    def test_freeze_subset_and_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            img=np.zeros((5,5,5),np.uint8)
            img[2,2,2]=1
            source={}
            for name in ('T1','T1c','T2','FLAIR','history_T1c','P1','P2','A3'):
                path=root/f'{name}.nii.gz'
                nib.save(nib.Nifti1Image(img,np.eye(4)),path)
                source[name]=path.name
            for name in ('epoch04','epoch06','run_config','worker'):
                (root/name).write_text(WORKER_ENUM if name=='worker' else name)
                source[name]=name
            (root/'runtime_manifest').write_bytes(canonical([{'path':'worker','sha256':hash_file(root/'worker')}]))
            source['runtime_manifest']='runtime_manifest'
            ids=dict(pair='fixture',patient='p',previous='0001',visit='0002',previous_order=1,
                     visit_order=2,dataset_manifest='m',split_sha256='s')
            expected={k:hash_file(root/v) for k,v in source.items() if k not in ('P1','P2','A3')}
            (root/'intake').write_bytes(canonical(dict(**ids,partition='train',history_patient='p',inputs=expected,
                priors={k:{'source':SOURCE_LABELS[k],'sha256':hash_file(root/source[k])} for k in ('P1','P2','A3')})))
            (root/'review').write_bytes(canonical({'state':'pending'}))
            source.update(intake='intake',review='review')
            pair=dict(**ids,partition='train',source_identity='fixture',input_paths=source,expected_sha256=expected,
                      estimated_seconds=1068,conditions=['P0','P1','P2','A3','A4'])
            frozen=freeze(pair,root)
            self.assertEqual(set(frozen['unavailable']),{'A3','A4'})
            forwards={task['condition']:task['forward_sha256'] for task in frozen['tasks']}
            (root/'P0-cache').write_bytes(b'fixture old object')
            pair['conditions']=['P0','P1','P2']
            pair['cache_admissions']={'P0':{'path':'P0-cache','sha256':hash_file(root/'P0-cache'),
                'forward_sha256':forwards['P0'],'origin_receipt_sha256':'a'*64,'origin_object':'fixture/old/P0.npz'}}
            plan=package({'pair_contract':pair,'forward_sha256':forwards},root,'fixture-a')
            self.assertEqual([[t['condition'] for t in wave] for wave in plan['waves']],[['P0'],['P1','P2']])

    def test_dispatch_claim_budget_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); p=d/'plan.json'; m=d/'kernel-metadata.json'; e=d/'notebook.ipynb'
            p.write_bytes(canonical({'campaign':'prompt-utilization','cap_seconds':3600}))
            m.write_bytes(canonical({'id':'owner/private','is_private':True,'enable_gpu':True,'code_file':e.name}))
            e.write_text('frozen entry')
            lease=dict(authorized=True,authorized_wall_seconds=3600,device_seconds=7200,
                      notebook='owner/private',plan_sha256=hash_file(p),metadata_sha256=hash_file(m),
                      entry_sha256=hash_file(e))
            claims={};pushes=[]
            def claim(key,data):
                if key in claims:raise FileExistsError()
                claims[key]=data
            def submit(cmd):
                pushes.append(cmd)
            with self.assertRaises(ValueError):dispatch({**lease,'authorized':False},d,claim,submit)
            with self.assertRaises(ValueError):dispatch({**lease,'device_seconds':7199},d,claim,submit)
            dispatch(lease,d,claim,submit)
            with self.assertRaises(FileExistsError):dispatch(lease,d,claim,submit)
            self.assertEqual(len(pushes),1)
            p.write_text('{}')
            with self.assertRaises(ValueError):dispatch(lease,d,claim,submit)


if __name__=='__main__':unittest.main()
