import numpy as np
import pytest
import torch
from PIL import Image
from featflow.metric import Config, MetricModel
from featflow.metric.data import transform


def sample():
    a=np.zeros((50,100,3),dtype=np.uint8)
    a[9:28,10:45]=[220,40,90]; a[15:40,55:85]=[30,230,100]
    return Image.fromarray(a)


def strong(**kwargs):
    opts=dict(imgsz=(80,160),hflip=.5,color_jitter=.25,degrees=12,translate=.04,
              scale_range=[.85,1.05],affine_p=.8,perspective=.15,perspective_p=.35,blur_p=.15,erase_p=.2)
    opts.update(kwargs); return Config(**opts)


def test_validation_inference_unchanged():
    base=Config(imgsz=(80,160)); aug=strong()
    expected=transform(base,False)(sample())
    for _ in range(4): assert torch.equal(transform(aug,False)(sample()),expected)


@pytest.mark.parametrize('backbone',['iresnet18_original','resnet50'])
def test_shape_finite_and_seed(backbone):
    fn=transform(strong(backbone=backbone),True)
    torch.manual_seed(65); a=fn(sample())
    torch.manual_seed(65); b=fn(sample())
    assert torch.equal(a,b); assert a.shape==(3,80,160); assert torch.isfinite(a).all()
    assert any(not torch.equal(a,fn(sample())) for _ in range(10))


@pytest.mark.parametrize('settings',[{'degrees':20,'affine_p':1}, {'translate':.1}, {'scale_range':[.75,.8]}, {'perspective':.3,'perspective_p':1}, {'blur_p':1}, {'erase_p':1}, {'hflip':1}])
def test_each_transform_changes_training_image(settings):
    base=Config(imgsz=(80,160),hflip=0,color_jitter=0)
    opts=base.to_dict(); opts.update(settings)
    fn=transform(Config(**opts),True); ref=transform(base,True)(sample())
    torch.manual_seed(9)
    assert any(not torch.equal(fn(sample()),ref) for _ in range(5))


@pytest.mark.parametrize('bad',[{'degrees':-1},{'translate':1.1},{'scale_range':[1,.8]},{'scale_range':[0,1]},{'perspective':2},{'blur_p':float('nan')},{'erase_p':-1},{'affine_p':2},{'perspective_p':2}])
def test_invalid_config(bad):
    with pytest.raises(ValueError): Config(**bad)


def test_old_checkpoint_and_config_roundtrip():
    fields=('degrees','translate','scale_range','affine_p','perspective','perspective_p','blur_p','erase_p')
    base=Config(); old={k:v for k,v in base.to_dict().items() if k not in fields}
    assert Config.from_checkpoint(old).to_dict()==base.to_dict()
    assert Config.from_checkpoint(strong().to_dict()).to_dict()==strong().to_dict()


def test_augmented_train_and_resume(tmp_path):
    torch.set_num_threads(2)
    for g in ('normal','smart'):
        for i in range(2):
            p=tmp_path/'train'/g/str(i); p.mkdir(parents=True)
            for j in range(3): sample().save(p/f'{j}.png')
    cfg=strong(train=str(tmp_path/'train'),output=str(tmp_path/'out'),dataset_layout='grouped',backbone='tiny',imgsz=(32,64),embedding_size=8,batch=4,epochs=1,workers=0,device='cpu',amp=False,auxiliary_heads={'glasses_type':{'type':'classification','source':'group','classes':['normal','smart'],'weight':1.0}})
    from featflow.metric.trainer import train
    result=train(cfg)
    opts=cfg.to_dict(); opts.update(epochs=2,resume=result['last'])
    result=train(Config(**opts))
    from featflow.metric.utils import load_checkpoint
    assert load_checkpoint(result['last'])['epoch']==2
