import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from featflow.metric import Config, MetricModel
from featflow.metric.data import dataset, dataset_summary
from featflow.metric.models import EmbeddingModel
from featflow.metric.tasks import auxiliary_loss,class_weights
from featflow.metric.trainer import train
from featflow.metric.utils import load_checkpoint

HEAD={'glasses_type':{'type':'classification','source':'group','classes':['normal','smart'],'balanced':True,'weight':1.}}

def make_grouped(root):
    for split in ('train','valid'):
        for group in ('normal','smart'):
            for i in range(2):
                p=root/split/group/f'{split}_{i}'; p.mkdir(parents=True)
                for j in range(3):
                    Image.new('RGB',(32,16),(i*70+30,j*50,180 if group=='smart' else 0)).save(p/f'{j}.png')
    return dict(train=str(root/'train'),valid=str(root/'valid'),output=str(root/'run'),dataset_layout='grouped',backbone='tiny',imgsz=(16,32),embedding_size=8,batch=4,workers=0,device='cpu',amp=False,val_pairs=20,epochs=1,auxiliary_heads=HEAD,seed=65)

def test_grouped_toggle(tmp_path):
    opts=make_grouped(tmp_path); cfg=Config(**opts); ds=dataset(cfg.train,cfg)
    assert ds.classes==['normal/train_0','normal/train_1','smart/train_0','smart/train_1']
    assert len(ds)==12 and len(ds[0])==3 and ds[0][2]['glasses_type']==0 and ds[-1][2]['glasses_type']==1
    assert dataset_summary(ds)['smart']=={'images':6,'identities':2}
    opts['auxiliary_heads']={}; plain=dataset(cfg.train,Config(**opts))
    assert plain.samples==ds.samples and len(plain[0])==2
    with pytest.raises(ValueError,match='Unknown config keys'): Config.load(None,data='old')

@pytest.mark.parametrize('name',['tiny','iresnet18','iresnet18_original','resnet18','resnet50','mobilenet_v3_small'])
def test_forward_tasks(name):
    torch.set_num_threads(2)
    m=EmbeddingModel(Config(backbone=name,imgsz=(32,64),embedding_size=8,dataset_layout='grouped',auxiliary_heads=HEAD)).eval(); x=torch.randn(2,3,32,64)
    with torch.no_grad():
        o=m.forward_tasks(x); assert o['glasses_type'].shape==(2,2); torch.testing.assert_close(o['embedding'],m(x))


def test_multitask_train_resume_predict(tmp_path):
    torch.set_num_threads(2); opts=make_grouped(tmp_path)
    r=train(Config(**opts)); st=load_checkpoint(r['last']); row=st['history'][0]
    assert 'glasses_type_loss' in row and 'glasses_type/balanced_accuracy' in row['validation']
    assert Path(r['last']).with_name('best_glasses_type.pt').exists()
    assert Path(opts['output'],'auxiliary_results.png').exists()
    m=MetricModel(r['best'],device='cpu'); p=tmp_path/'valid/smart/valid_0/0.png'; pred=m.predict(p)
    assert len(pred['embedding'])==8 and set(pred['glasses_type']['probabilities'])=={'normal','smart'}
    assert abs(sum(pred['glasses_type']['probabilities'].values())-1)<1e-6
    gal=m.gallery(opts['valid'],tmp_path/'gallery.npz'); assert m.search(p,gal)
    opts.update(epochs=2,resume=r['last']); r=train(Config(**opts)); assert load_checkpoint(r['last'])['epoch']==2


def test_warm_start_from_single_head(tmp_path):
    torch.set_num_threads(2); opts=make_grouped(tmp_path); plain=dict(opts,auxiliary_heads={},output=str(tmp_path/'plain'))
    r=train(Config(**plain)); st=load_checkpoint(r['last']); assert not any(k.startswith('auxiliary_heads.') for k in st['model'])
    opts.update(weights=r['last']); new=train(Config(**opts)); st2=load_checkpoint(new['last']); assert any(k.startswith('auxiliary_heads.') for k in st2['model'])
    assert st2['epoch']==1


def test_csv_mask_and_regression(tmp_path):
    opts=make_grouped(tmp_path); csv=tmp_path/'attributes.csv'; csv.write_text('identity,age\nnormal/train_0,25\nsmart/train_0,30\n')
    opts.update(attributes=str(csv),auxiliary_heads={'age':{'type':'regression','source':'csv','loss':'smooth_l1'}})
    cfg=Config(**opts); ds=dataset(cfg.train,cfg); assert torch.isnan(ds.attributes['age']).sum()==6
    m=EmbeddingModel(cfg); x=torch.randn(4,3,16,32); out=m.forward_tasks(x)
    losses=auxiliary_loss(out,{'age':torch.tensor([25.,float('nan'),30.,float('nan')])},cfg,class_weights(ds,cfg,'cpu'))
    losses['age'].backward(); assert torch.isfinite(losses['age'])
    assert m.auxiliary_heads['age'].net[-1].weight.grad is not None


def test_grouped_split(tmp_path):
    opts=make_grouped(tmp_path); dst=tmp_path/'split'
    subprocess.run([sys.executable,'examples/split_ids.py','--input',opts['train'],'--output',str(dst),'--layout','grouped','--seed','65'],check=True)
    for group in ['normal','smart']:
        a={p.name for p in (dst/'train'/group).iterdir()}; b={p.name for p in (dst/'valid'/group).iterdir()}
        assert len(a)==len(b)==1 and not a&b


def test_unknown_group(tmp_path):
    opts=make_grouped(tmp_path); (tmp_path/'train/smart').rename(tmp_path/'train/wrong')
    with pytest.raises(ValueError,match='Unknown label'): dataset(opts['train'],Config(**opts))


def test_multitask_onnx(tmp_path):
    pytest.importorskip('onnx'); pytest.importorskip('onnxruntime')
    from featflow.metric.exporter import export_onnx
    cfg=Config(backbone='tiny',imgsz=(16,32),embedding_size=8,dataset_layout='grouped',auxiliary_heads=HEAD)
    export_onnx(EmbeddingModel(cfg),cfg,tmp_path/'m.onnx')
    assert json.loads((tmp_path/'m.json').read_text())['outputs']==['embeddings','glasses_type']


def test_grouped_validation_reserves_minority():
    from featflow.metric.data import validation_indices
    labels=np.repeat(np.arange(101),2); groups=['normal']*200+['smart']*2
    indices=validation_indices(labels,4,65,groups)
    assert len(indices)==4 and set(groups[i] for i in indices)=={'normal','smart'}


def test_partial_fc_multitask(tmp_path):
    torch.set_num_threads(2); opts=make_grouped(tmp_path)
    opts.update(optimizer='sgd',partial_fc=True,sample_rate=.5,accumulate=2,grad_clip=1.)
    r=train(Config(**opts)); st=load_checkpoint(r['last']); assert st['history'][0]['optimizer_updates']==2
    assert json.loads(Path(opts['output'],'dataset_stats.json').read_text())['train']['smart']['images']==6


def test_legacy_checkpoint_config_keys(tmp_path):
    torch.set_num_threads(2); opts=make_grouped(tmp_path); opts.update(auxiliary_heads={})
    r=train(Config(**opts)); st=load_checkpoint(r['last']); st['config']['data']=st['config'].pop('train'); st['config']['val_data']=st['config'].pop('valid')
    legacy=tmp_path/'legacy.pt'; torch.save(st,legacy); m=MetricModel(legacy,device='cpu'); assert m.cfg.train==opts['train']
