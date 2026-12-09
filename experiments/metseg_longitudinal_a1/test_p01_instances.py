import unittest
import numpy as np

from p01_instances import saddle, separate


class ParentSeparation(unittest.TestCase):
    def test_physical_peaks_and_support(self):
        p=np.zeros((9,3,3),np.float32)
        p[1:8,1,1]=[.91,.81,.72,.57,.74,.82,.92]
        coords=np.argwhere(p>=.5)
        identity=np.eye(4)
        np.testing.assert_allclose(saddle(p,p>=.5,(1,1,1),(7,1,1)),.57,atol=1e-6)
        result,_=separate(coords,p,identity,[],[(1,1,1),(7,1,1)])
        supply={key:len(data['seeds']) for key,(_,data) in result.items()}
        self.assertEqual(supply,{'I0':1,'I1':2,'I2':2,'I3':1,'I4':2})
        for partition,data in result.values():
            self.assertEqual(len(partition),len(coords))
            self.assertTrue(np.all(partition>=1))
        self.assertAlmostEqual(result['I2'][1]['pairs'][0]['prominence'],.34,places=6)
        scaled=np.diag([.25,1.,1.,1.])
        result,_=separate(coords,p,scaled,[],[])
        self.assertEqual(len(result['I2'][1]['seeds']),1)


if __name__=='__main__':
    unittest.main()
