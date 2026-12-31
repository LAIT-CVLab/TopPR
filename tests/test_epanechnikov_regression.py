"""Regression checks on the optional one-dimensional Epanechnikov KDE."""
import unittest
import numpy as np

def suite_for(kde):
    class TestEpanechnikov(unittest.TestCase):
        def test_center_boundary_and_outside(self):
            for h in (.2,.5,1.,2.,3.):
                data=np.array([[0.]])
                x=np.array([[0.],[h/2],[h],[2*h]])
                got=kde(data,x,h,kernel="epanechinikov")
                np.testing.assert_allclose(got,[.75/h,.75/h*.75,0.,0.],atol=1e-12)
        def test_reference_grid(self):
            for data in [np.array([[0.]]),np.array([[-.5],[.25],[1.25]]),np.array([[0.],[0.],[.75]])]:
                for h in (.2,.5,1.,2.):
                    x=np.linspace(-3,3,101)[:,None]
                    u=(x-data.T)/h
                    ref=(.75/h*np.maximum(1-u*u,0)).mean(axis=1)
                    got=kde(data,x,h,kernel="epanechinikov")
                    np.testing.assert_allclose(got,ref,atol=1e-11)
        def test_one_dimensional_unit_mass(self):
            for h in (.25,.9,2.):
                x=np.linspace(-h,h,2001)[:,None]
                v=kde(np.array([[0.]]),x,h,kernel="epanechinikov")
                self.assertGreaterEqual(float(v.min()),-1e-12)
                self.assertAlmostEqual(float(np.sum((v[:-1]+v[1:])*np.diff(x[:,0])/2)),1.,places=5)
    return unittest.defaultTestLoader.loadTestsFromTestCase(TestEpanechnikov)

if __name__=="__main__":
    from top_pr.top_pr import compact_KDE
    result=unittest.TextTestRunner(verbosity=2).run(suite_for(compact_KDE))
    raise SystemExit(not result.wasSuccessful())
