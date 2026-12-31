"""Regression and numerical checks for V0.2 training features."""
from pathlib import Path
import math
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from pytorch_metric_learning import losses
from featflow.metric import Config, MetricModel
from featflow.metric.iresnet import IResNet, DEPTHS
from featflow.metric.models import EmbeddingModel
from featflow.metric.partial_fc import PartialFC
from featflow.metric.optimization import UpdateScheduler, normalize_and_clip
from featflow.metric.trainer import train
from featflow.metric.utils import load_checkpoint

@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)

@pytest.mark.parametrize('depth,blocks',[(18,[2,2,2,2]),(34,[3,4,6,3]),(50,[3,4,14,3]),(100,[3,13,30,3])])
def test_original_iresnet(depth,blocks):
    name='iresnet18_original' if depth==18 else f'iresnet{depth}'
    model=EmbeddingModel(Config(backbone=name,embedding_size=32,imgsz=112)).eval()
    net=model.backbone
    assert isinstance(net,IResNet)
    assert [len(getattr(net,f'layer{i}')) for i in range(1,5)]==blocks
    assert net.fc.in_features==512*7*7
    assert net.fc.bias is not None and not net.features.weight.requires_grad
    assert 'layer1.0.downsample.0.weight' in net.state_dict()
    with torch.no_grad(): z=model(torch.randn(1,3,112,112))
    assert z.shape==(1,32) and torch.isfinite(z).all()
    torch.testing.assert_close(z.norm(dim=1),torch.ones(1))

@pytest.mark.parametrize('depth',[18,34,50,100])
def test_original_rectangular_backward(depth):
    # Small rectangular image keeps CPU/memory requirements bounded; all stages execute.
    name='iresnet18_original' if depth==18 else f'iresnet{depth}'
    m=EmbeddingModel(Config(backbone=name,embedding_size=8,imgsz=(32,48)))
    assert m.backbone.fc.in_features==512*2*3
    z=m(torch.randn(2,3,32,48)); loss=z[:,0].mean(); loss.backward()
    assert z.shape==(2,8) and torch.isfinite(m.backbone.fc.weight.grad).all()
    assert torch.isfinite(m.backbone.conv1.weight.grad).all()

@pytest.mark.parametrize('kind',['arcface','cosface'])
def test_full_rate_matches_pml(kind):
    torch.manual_seed(13)
    ref=(losses.ArcFaceLoss(9,12,margin=28.6,scale=32) if kind=='arcface' else losses.CosFaceLoss(9,12,margin=.35,scale=32))
    p=PartialFC(9,12,1.,kind,scale=32)
    with torch.no_grad(): p.centers.weight.copy_(ref.W.T)
    x=torch.randn(5,12,requires_grad=True); y=torch.tensor([1,3,8,1,3]); x2=x.detach().clone().requires_grad_()
    a=p(x,y); b=ref(x2,y); a.backward(); b.backward()
    torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(x.grad,x2.grad,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(p.centers.weight.grad.to_dense(),ref.W.grad.T,atol=2e-5,rtol=2e-5)

@pytest.mark.parametrize('rate',[.01,.2,1.])
def test_sparse_center_updates(rate):
    torch.manual_seed(19)
    p=PartialFC(100,16,rate); y=torch.tensor([3,9,90,90]); z=torch.randn(4,16,requires_grad=True)
    old=p.centers.weight.detach().clone(); opt=torch.optim.SGD(p.parameters(),lr=.01)
    loss=p(z,y); loss.backward(); indices=p.last_sample
    assert set(y.tolist())<=set(indices.tolist())
    assert len(indices)==max(3,math.ceil(100*rate))
    g=p.centers.weight.grad.coalesce(); assert g.is_sparse
    assert set(g.indices()[0].tolist())==set(indices.tolist())
    opt.step(); changed=(old!=p.centers.weight).any(1)
    assert not changed[~torch.isin(torch.arange(100),indices)].any()
    assert changed[indices].any() and torch.isfinite(z.grad).all()

def test_accumulation_and_clip():
    torch.manual_seed(22)
    a=nn.Linear(5,3,bias=False); b=nn.Linear(5,3,bias=False); b.load_state_dict(a.state_dict())
    x=torch.randn(7,5); y=torch.randn(7,3)
    ((a(x)-y).square().mean()).backward()
    for sl in [slice(0,3),slice(3,6),slice(6,7)]:
        ((b(x[sl])-y[sl]).square().mean()*len(x[sl])).backward()
    norm=normalize_and_clip(list(b.parameters()),7,0)
    torch.testing.assert_close(a.weight.grad,b.weight.grad)
    assert norm>0
    normalize_and_clip(list(b.parameters()),1,.05)
    assert b.weight.grad.norm()<=.050001

def test_sparse_and_dense_global_clip():
    p=nn.Parameter(torch.zeros(2)); p.grad=torch.tensor([3.,4.])
    q=nn.Parameter(torch.zeros(5,2)); q.grad=torch.sparse_coo_tensor(torch.tensor([[1,1,3]]),torch.tensor([[2.,0.],[4.,0.],[0.,8.]]),(5,2))
    norm=normalize_and_clip([p,q],2,1.)
    assert norm.item()==pytest.approx(math.sqrt(125)/2)
    assert math.sqrt(float(p.grad.square().sum()+q.grad.values().square().sum()))==pytest.approx(1.,abs=1e-6)

@pytest.mark.parametrize('kind',['constant','cosine','linear','multistep'])
def test_scheduler(kind):
    p=nn.Parameter(torch.tensor(1.)); o=torch.optim.SGD([p],lr=1.)
    cfg=Config(epochs=4,warmup_epochs=1,scheduler=kind,min_lr_ratio=.1,lr_milestones=(2,3),lr_gamma=.1)
    s=UpdateScheduler(o,cfg,2); vals=[]
    for _ in range(8): vals.append(o.param_groups[0]['lr']); o.step(); s.step()
    assert vals[:3]==pytest.approx([.5,1.,1.])
    if kind in ('cosine','linear'): assert vals[-1]==pytest.approx(.1) and all(x>=y for x,y in zip(vals[2:],vals[3:]))
    elif kind=='multistep': assert vals[4:]==pytest.approx([.1,.1,.01,.01])
    else: assert vals[2:]==[1.]*6
    s2=UpdateScheduler(torch.optim.SGD([p],lr=1.),cfg,2); s2.load_state_dict(s.state_dict()); assert s2.updates==8

def make_data(tmp_path):
    rng=np.random.default_rng(55)
    for i in range(5):
        d=tmp_path/'train'/str(i); d.mkdir(parents=True)
        for j in range(3): Image.fromarray(rng.integers(0,255,(16,32,3),dtype=np.uint8)).save(d/f'{j}.png')
    return dict(train=str(tmp_path/'train'),backbone='tiny',imgsz=(16,32),embedding_size=8,batch=4,workers=0,device='cpu',amp=False,optimizer='sgd',partial_fc=True,sample_rate=.4,accumulate=3,grad_clip=1.,lr=.01,scheduler='cosine',warmup_epochs=1,schedule_epochs=3)

def test_partial_fc_resume_exact(tmp_path):
    opts=make_data(tmp_path)
    direct=train(Config(**opts,output=str(tmp_path/'direct'),epochs=3))
    first=train(Config(**opts,output=str(tmp_path/'resume'),epochs=1))
    rest=train(Config(**opts,output=str(tmp_path/'resume'),epochs=3,resume=first['last']))
    a,b=map(load_checkpoint,[direct['last'],rest['last']])
    for key in ('model','objective'):
        for name in a[key]: torch.testing.assert_close(a[key][name],b[key][name],rtol=0,atol=0)
    assert a['scheduler']==b['scheduler']; assert a['scheduler']['updates']==6
    assert all(row['optimizer_updates']==2 and row['images']==15 for row in b['history'])
    assert a['history'][-1]['lr']==pytest.approx(.0001)
    m=MetricModel(rest['last'],device='cpu'); assert m.embed(tmp_path/'train/0/0.png').shape==(8,)

def test_config_invalid():
    for kw in [dict(partial_fc=True),dict(accumulate=0),dict(scheduler='bad'),dict(sample_rate=0),dict(grad_clip=-1),dict(warmup_epochs=30)]:
        with pytest.raises(ValueError): Config(**kw)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA GPU unavailable')
def test_cuda_amp_sparse_train(tmp_path):
    opts=make_data(tmp_path); opts.update(device='0',amp=True,backbone='iresnet18_original',imgsz=(32,48),lr=.001)
    r=train(Config(**opts,output=str(tmp_path/'cuda'),epochs=3)); st=load_checkpoint(r['last'])
    assert st['scheduler']['updates']>0
    assert torch.isfinite(st['objective']['proxy.centers.weight']).all()

def test_legacy_checkpoint_resume(tmp_path):
    opts=make_data(tmp_path)
    opts.update(partial_fc=False,accumulate=1,grad_clip=0.,scheduler='constant',warmup_epochs=0,schedule_epochs=None,epochs=1,output=str(tmp_path/'legacy'))
    r=train(Config(**opts)); st=load_checkpoint(r['last'])
    st.pop('scheduler')
    for k in ('scheduler','warmup_epochs','schedule_epochs','min_lr_ratio','lr_milestones','lr_gamma','grad_clip','accumulate','partial_fc','sample_rate','iresnet_init'):
        st['config'].pop(k)
    # A v0.1-shaped checkpoint uses default values for fields that did not exist.
    torch.save(st,r['last'])
    opts.update(epochs=2,resume=r['last'],sample_rate=.1)
    m=MetricModel(r['last'],device='cpu'); assert m.embed(tmp_path/'train/0/0.png').shape==(8,)
    assert load_checkpoint(train(Config(**opts))['last'])['epoch']==2

def test_scheduler_reject_changed_horizon():
    p=nn.Parameter(torch.tensor(1.)); opt=torch.optim.SGD([p],lr=1.)
    a=UpdateScheduler(opt,Config(epochs=3,scheduler='cosine'),2)
    b=UpdateScheduler(opt,Config(epochs=4,scheduler='cosine'),2)
    # Recreate optimizer with original base LR for real resume (scheduler initialized before optimizer load).
    with pytest.raises(ValueError,match='total'): b.load_state_dict(a.state_dict())


def test_single_positive_still_has_negative():
    p=PartialFC(100,8,.001)
    y=torch.tensor([9,9]); z=torch.randn(2,8,requires_grad=True)
    loss=p(z,y); loss.backward()
    assert len(p.last_sample)==2 and 9 in p.last_sample and loss>0


def test_original_backbone_full_training(tmp_path):
    opts=make_data(tmp_path)
    opts.update(backbone='iresnet18_original',imgsz=(32,48),batch=4,lr=.001,output=str(tmp_path/'original'),epochs=1)
    # Independent validation data with distinct identity labels.
    rng=np.random.default_rng(6)
    for i in range(2):
        d=tmp_path/'val'/f'v{i}'; d.mkdir(parents=True)
        for j in range(2): Image.fromarray(rng.integers(0,255,(32,48,3),dtype=np.uint8)).save(d/f'{j}.png')
    opts.update(valid=str(tmp_path/'val'),val_pairs=20)
    m=MetricModel(**opts); result=m.train()
    state=load_checkpoint(result['last'])
    assert state['epoch']==1 and state['scheduler']['updates']==2
    assert state['history'][0]['validation']['images']==4
    p=tmp_path/'val/v0/0.png'
    assert abs(m.compare(p,p)-1)<1e-5
    gallery=m.gallery(str(tmp_path/'val'),tmp_path/'g.npz')
    assert len(m.search(p,gallery,topk=2))==2
