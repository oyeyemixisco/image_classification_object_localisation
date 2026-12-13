import numpy as np
import torch
from experiment import pseudo_mask,confusion,metrics,make_model,gradcam,synthetic,Images

def test_masks():
    a=np.array([[.9,.1],[.2,.7]]); b=np.array([[.1,.8],[.1,.2]])
    assert np.array_equal(pseudo_mask([a,b],[0,2],(2,2),.5),[[1,3],[0,1]])
    assert not pseudo_mask([],[],(2,2),.5).any()
def test_ignore():
    cm=confusion(np.array([[0,1],[1,1]]),np.array([[0,1],[255,0]]),2)
    assert cm.sum()==3
    assert np.allclose(metrics(cm),[.5,.5])
def test_gradcam():
    model=make_model(3).eval(); maps=gradcam(model,torch.randn(1,3,64,64),[0,2]); assert len(maps)==2; assert maps[0].shape==(64,64); assert np.isfinite(maps[0]).all()
def test_train_no_masks(tmp_path):
    synthetic(tmp_path); ds=Images(tmp_path,'train','synthetic',64); (tmp_path/'train'/'masks'/'0000.png').unlink(); x,y,m,s=ds[0]; assert x.shape==(3,64,64); assert y.sum()>=1; assert m.sum()==0
