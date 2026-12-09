import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import nibabel as nib
from runner import LINKED, DirectoryStore, hash_file, result_keys, task_identity, SOURCE_LABELS, run_task
from priors import build
from session import preflight, execute


class A1DryRun(unittest.TestCase):
    def test_five_conditions_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shape=(5,5,5)
            for name in ('T1','T1c','T2','FLAIR','history_T1c','prior'):
                nib.save(nib.Nifti1Image(np.zeros(shape,np.uint8),np.eye(4)),root/f'{name}.nii.gz')
            for name in ('epoch04','epoch06','run_config','worker'):
                (root/name).write_text(name)
            files={p.name.split('.')[0]:dict(path=p.name,sha256=hash_file(p)) for p in root.iterdir()}
            manifest=root/'runtime_manifest'
            manifest.write_text(json.dumps([files['worker']]))
            files['runtime_manifest']=dict(path=manifest.name,sha256=hash_file(manifest))
            review=root/'review'
            review.write_text(json.dumps(dict(pair='dummy',patient='p',previous='01',visit='02',state='approved',
                reader_ids=['synthetic-r1','synthetic-r2'],adjudicator='fixture',
                accepted_links=[[1,1]],approved_priors={c:files['prior']['sha256'] for c in SOURCE_LABELS if c!='A0'})))
            files['review']=dict(path=review.name,sha256=hash_file(review))
            common=dict(pair='dummy',patient='p',previous='01',visit='02',visit_order=2,previous_order=1,
                checkpoint_identity='fake',source_identity='fixture',preprocessing={'precision':'fp32'},
                review_sha256=files['review']['sha256'],dataset_manifest='fixture',split_sha256='fixture',
                preprocessed_worker_sha256='fixture',runtime_manifest_sha256=files['runtime_manifest']['sha256'])
            intake=root/'intake'
            id_fields=('pair','patient','previous','visit','previous_order','visit_order','dataset_manifest','split_sha256')
            intake.write_text(json.dumps(dict(**{k:common[k] for k in id_fields},partition='train',history_patient='p',
                inputs={k:v['sha256'] for k,v in files.items()},
                priors={c:{'sha256':files['prior']['sha256'],'source':SOURCE_LABELS[c]} for c in ('A1','A2','A3','A4')})))
            files['intake']=dict(path=intake.name,sha256=hash_file(intake))
            common['intake_sha256']=files['intake']['sha256']
            tasks=[dict(common,condition=c,history=SOURCE_LABELS[c],oracle=c in LINKED,expected_seconds=8,
                        review_sha256=common['review_sha256'] if c in LINKED else None,
                        files={k:v for k,v in files.items() if (c!='A0' or k!='prior') and (c in LINKED or k!='review')})
                   for c in ('A0','A1','A2','A3','A4')]
            plan=dict(waves=[tasks[:2],tasks[2:4],tasks[4:]],reserve_seconds=10,cap_seconds=120)
            store=DirectoryStore(root/'store')
            self.assertEqual(len(preflight(plan,root)),5)
            self.assertIn('/diagnostic-oracle/',result_keys(tasks[3])[0])
            self.assertNotEqual(task_identity(tasks[1]),task_identity(tasks[2]))
            def synthetic(task,files,out,tmp,gpu,timeout):
                np.savez(out,shape=shape,pos=[0,1,2],logit=[-.2,.1,.4],affine=np.eye(4))
            execution=dict(execution_id='fixture-a1',source='fixture',attempt_id='first')
            first=execute(plan,root,store,synthetic,dry=True,execution=execution)
            self.assertEqual(len(first),5)
            self.assertEqual(set(first.values()),{'committed'})
            second=execute(plan,root,store,lambda *_:self.fail('Unexpected rerun'),dry=True)
            self.assertEqual(set(second.values()),{'reused'})
            fault_store=DirectoryStore(root/'fault-store')
            def fault(task,*args):
                if task['condition']=='A0':
                    raise RuntimeError('Injected independent worker failure')
                return synthetic(task,*args)
            partial=execute({**plan,'waves':[tasks[:2]]},root,fault_store,fault,dry=True)
            self.assertEqual([partial[task_identity(task)] for task in tasks[:2]],['failed','committed'])
            limited=execute({**plan,'waves':[[{**tasks[0],'expected_seconds':90},tasks[1]]],
                             'cap_seconds':25},root,DirectoryStore(root/'budget-store'),synthetic,dry=True)
            self.assertEqual([limited[task_identity(task)] for task in tasks[:2]],['pending','committed'])
            (store.root/result_keys(tasks[0])[1]).unlink()
            self.assertEqual(run_task(tasks[0],root,store,lambda *_:self.fail('Unexpected orphan rerun'),
                                      dry=True,execution=execution,recover_only=True),'reused')
            (store.root/result_keys(tasks[0])[0]).write_bytes(b'bad cache')
            self.assertEqual(execute(plan,root,store,synthetic,dry=True)[task_identity(tasks[0])],'failed')
            with self.assertRaises(ValueError):
                preflight({**plan,'cap_seconds':20},root)
            (root/'history_T1c.nii.gz').write_bytes(b'bad input')
            with self.assertRaises(ValueError):
                preflight(plan,root)

    def test_oracle_keeps_unlinked_and_excludes_unlinked_current(self):
        a=np.zeros((8,8,8),np.uint8); b=a.copy()
        a[1,1,1]=3; a[6,6,6]=3
        b[2,2,2]=3; b[4,4,4]=3
        masks,_=build(a,b,[(1,1)],np.eye(4))
        for k in ('A3','A4'):
            self.assertTrue(masks[k][6,6,6])
            self.assertTrue(masks[k][2,2,2])
            self.assertFalse(masks[k][4,4,4])


if __name__=='__main__':
    unittest.main()
