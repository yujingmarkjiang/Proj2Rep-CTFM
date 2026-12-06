import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('pearson_reporting',Path(__file__).resolve().parents[1]/'experiments/pearson_reporting/evaluate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_correlation_is_not_sqrt_r2():
    y=np.arange(20,dtype=float).reshape(10,2)
    x=3*y+100
    result=m.scores([m.sufficient(x,y)],np.ones((1,1)),'cpu')
    np.testing.assert_allclose(result['r'],1,atol=1e-14)
    assert result['r2'][0]<0


def test_signed_correlation_and_constant_features():
    y=np.column_stack([np.arange(10),np.ones(10)])
    x=np.column_stack([-np.arange(10),np.ones(10)])
    result=m.scores([m.sufficient(x,y)],np.ones((1,1)),'cpu')
    np.testing.assert_allclose(result['r'],-1)
    assert result['valid_features'][0]==1


def test_patient_resampling_matches_explicit_replication():
    rng=np.random.default_rng(42)
    y=[rng.normal(size=(n,4)) for n in (3,7,5)]
    x=[a+rng.normal(size=a.shape)*.4 for a in y]
    w=np.array([[1,1,1],[2,0,1],[0,2,1]])
    result=m.scores([m.sufficient(a,b) for a,b in zip(x,y)],w,'cpu')
    for i,weights in enumerate(w):
        xx=np.concatenate([a for a,n in zip(x,weights) for _ in range(n)])
        yy=np.concatenate([a for a,n in zip(y,weights) for _ in range(n)])
        expected=np.mean([np.corrcoef(xx[:,j],yy[:,j])[0,1] for j in range(4)])
        np.testing.assert_allclose(result['r'][i],expected,atol=1e-12)
        np.testing.assert_allclose(result['r2'][i],np.mean(1-((xx-yy)**2).sum(0)/((yy-yy.mean(0))**2).sum(0)),atol=1e-12)
