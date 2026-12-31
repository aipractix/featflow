from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from featflow.metric import Config, MetricModel
from featflow.metric.data import Letterbox
from featflow.metric.models import EmbeddingModel
from featflow.metric.losses import MetricObjective
from featflow.metric.evaluation import retrieval,verification
from featflow.metric.utils import load_checkpoint
from featflow.metric.cli import main

@pytest.fixture
def folders(tmp_path):
    rng=np.random.default_rng(7)
    for split,ids in [('train',['a','b','c','d']),('val',['x','y','z'])]:
        for i,identity in enumerate(ids):
            p=tmp_path/split/identity; p.mkdir(parents=True)
            for j in range(4):
                x=np.zeros((24,48,3),dtype=np.uint8); x[:,:,i%3]=140+i*20; x=np.clip(x.astype(int)+rng.integers(0,30,x.shape),0,255).astype('uint8'); Image.fromarray(x).save(p/f'{j}.png')
    return tmp_path

def test_letterbox():
    im=Letterbox((80,160))(Image.new('RGB',(100,20),(255,0,0)))
    assert im.size==(160,80); assert im.getpixel((80,0))==(127,127,127); assert im.getpixel((80,40))==(255,0,0)

@pytest.mark.parametrize('name',['iresnet18','resnet18','mobilenet_v3_small'])
def test_rectangular_backbone(name):
    torch.set_num_threads(2)
    m=EmbeddingModel(Config(backbone=name,imgsz=(64,128),embedding_size=32)).eval()
    with torch.no_grad(): z=m(torch.randn(2,3,64,128))
    assert z.shape==(2,32); assert torch.allclose(z.norm(dim=1),torch.ones(2),atol=1e-5)

@pytest.mark.parametrize('loss',['arcface','cosface','triplet','arcface_triplet'])
def test_loss(loss):
    torch.manual_seed(5); z=torch.randn(8,16,requires_grad=True); y=torch.tensor([0,0,1,1,2,2,3,3]); obj=MetricObjective(Config(loss=loss,embedding_size=16),4)
    v=obj(z,y); v.backward(); assert torch.isfinite(v); assert torch.isfinite(z.grad).all()
    if obj.proxy is not None: assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in obj.proxy.parameters())

def test_metrics():
    z=np.array([[1,0],[1,0],[0,1],[0,1]],dtype=np.float32); y=np.array([0,0,1,1]); assert retrieval(z,y)['recall@1']==1; assert verification(z,y,50)['auc']==1

def test_end_to_end(folders):
    torch.set_num_threads(2); root=folders; out=root/'out'; opts=dict(train=str(root/'train'),valid=str(root/'val'),output=str(out),backbone='tiny',imgsz=(32,64),embedding_size=16,batch=8,epochs=1,workers=0,device='cpu',val_pairs=50,amp=False)
    m=MetricModel(**opts); r=m.train(); assert Path(r['best']).exists(); st=load_checkpoint(r['last']); assert st['epoch']==1 and st['objective']
    opts.update(epochs=2,resume=r['last']); r=MetricModel(**opts).train(); assert load_checkpoint(r['last'])['epoch']==2
    m=MetricModel(r['best'],device='cpu'); p=root/'val/x/0.png'; assert abs(m.compare(p,p)-1)<1e-5; assert m.val(str(root/'val'),val_pairs=50)['images']==12
    gal=m.gallery(str(root/'val'),root/'gallery.npz'); assert len(m.search(p,gal,topk=2))==2
    main(['compare','--weights',r['best'],'--device','cpu','--a',str(p),'--b',str(p)])

def test_triplet_train(folders):
    torch.set_num_threads(2); root=folders
    m=MetricModel(train=str(root/'train'),valid=str(root/'val'),output=str(root/'triplet'),backbone='tiny',imgsz=(32,64),embedding_size=16,batch=8,m_per_class=2,epochs=1,workers=0,device='cpu',val_pairs=20,loss='arcface_triplet'); r=m.train(); assert Path(r['best']).exists()

def test_onnx(folders):
    pytest.importorskip('onnx'); pytest.importorskip('onnxruntime'); torch.set_num_threads(2); root=folders
    m=MetricModel(train=str(root/'train'),output=str(root/'onnxtrain'),backbone='tiny',imgsz=(32,64),embedding_size=16,batch=8,epochs=1,workers=0,device='cpu'); m.train(); p=m.export(root/'model.onnx'); assert Path(p).exists(); assert Path(p).with_suffix('.json').exists()

def test_native_training():
    torch.set_num_threads(2)
    cfg=Config(backbone='iresnet18',imgsz=(80,160),embedding_size=16)
    m=EmbeddingModel(cfg); obj=MetricObjective(cfg,2)
    opt=torch.optim.SGD(list(m.parameters())+list(obj.parameters()),lr=.001)
    old=next(obj.parameters()).detach().clone()
    loss=obj(m(torch.randn(2,3,80,160)),torch.tensor([0,1])); loss.backward(); opt.step()
    assert torch.isfinite(loss); assert not torch.equal(old,next(obj.parameters()))

def test_timm_optional():
    pytest.importorskip('timm'); torch.set_num_threads(2)
    model=EmbeddingModel(Config(backbone='timm:resnet18',embedding_size=16)).eval()
    with torch.no_grad(): assert model(torch.randn(2,3,64,128)).shape==(2,16)
