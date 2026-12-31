import csv
import json
import shutil
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from featflow.metric import Config
from featflow.metric.trainer import train
from featflow.metric.utils import load_checkpoint
from featflow.metric.evaluation import verification

@pytest.fixture
def opts(tmp_path):
    torch.set_num_threads(2)
    rng=np.random.default_rng(19)
    for split in ('train','val'):
        for i in range(3):
            d=tmp_path/split/f'{split}_{i}'; d.mkdir(parents=True)
            for j in range(3):
                Image.fromarray(rng.integers(0,255,(20,40,3),dtype=np.uint8)).save(d/f'{j}.png')
    return dict(train=str(tmp_path/'train'),valid=str(tmp_path/'val'),output=str(tmp_path/'run'),backbone='tiny',imgsz=(16,32),embedding_size=8,batch=3,workers=0,device='cpu',amp=False,val_pairs=12,epochs=1)

def test_reports_and_resume(opts):
    first=train(Config(**opts)); out=Path(opts['output'])
    assert Path(first['last'])==out/'weights/last.pt'
    assert Path(first['best'])==out/'weights/best.pt'
    assert set(p.name for p in out.iterdir())=={'weights','config.yaml','train.log','history.json','results.csv','results.png','roc_curve.png','tensorboard','dataset_stats.json'}
    assert yaml.safe_load((out/'config.yaml').read_text())['batch']==3
    st=load_checkpoint(first['last']); roc=st['latest_roc']
    assert roc['epoch']==1 and roc['auc']==st['history'][0]['validation']['auc']
    assert roc['fpr'][0]==0 and roc['tpr'][-1]==1
    for name in ('results.png','roc_curve.png'):
        with Image.open(out/name) as im: im.verify()
    (out/'results.csv').write_text('invalid'); (out/'history.json').unlink()
    opts.update(epochs=2,resume=first['last']); second=train(Config(**opts))
    history=json.loads((out/'history.json').read_text()); assert [x['epoch'] for x in history]==[1,2]
    with (out/'results.csv').open() as f: rows=list(csv.DictReader(f))
    assert [r['epoch'] for r in rows]==['1','2']
    assert float(rows[1]['val/recall@1'])==history[1]['validation']['recall@1']
    log=(out/'train.log').read_text(); assert 'Epoch 1/1' in log and 'Epoch 2/2' in log and 'Batch 1/3' in log
    assert load_checkpoint(second['last'])['latest_roc']['epoch']==2
    with pytest.raises(FileExistsError): train(Config(**{**opts,'resume':''}))

def test_no_validation_no_fake_roc(opts):
    opts.update(valid=''); train(Config(**opts)); out=Path(opts['output'])
    assert not (out/'roc_curve.png').exists()
    assert (out/'results.png').is_file()
    assert load_checkpoint(out/'weights/last.pt')['latest_roc'] is None

def test_legacy_flat_checkpoint_migration(opts):
    first=train(Config(**opts)); out=Path(opts['output'])
    for n in ('best.pt','last.pt'):
        src=out/'weights'/n; st=load_checkpoint(src); st.pop('latest_roc'); torch.save(st,out/n)
    shutil.rmtree(out/'weights'); (out/'roc_curve.png').unlink()
    opts.update(epochs=2,resume=str(out/'last.pt')); result=train(Config(**opts))
    assert load_checkpoint(out/'last.pt')['epoch']==1
    assert load_checkpoint(result['last'])['epoch']==2
    assert (out/'weights/best.pt').exists() and (out/'roc_curve.png').exists()
    with pytest.raises(ValueError,match='New layout'): train(Config(**{**opts,'epochs':3}))

def test_roc_matches_metrics():
    z=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],np.float32); y=np.array([0,0,1,1]); roc={}
    a=verification(z,y,20,roc_data=roc); b=verification(z,y,20)
    assert a==b and roc['auc']==1 and len(roc['fpr'])==len(roc['tpr'])

def test_tensorboard_event_scalars(opts):
    pytest.importorskip('tensorboard')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    first=train(Config(**opts)); opts.update(epochs=2,resume=first['last']); train(Config(**opts))
    ea=EventAccumulator(str(Path(opts['output'])/'tensorboard'),size_guidance={'scalars':0}); ea.Reload()
    assert [e.step for e in ea.Scalars('train/train_loss')]==[1,2]
    assert [e.step for e in ea.Scalars('val/recall@1')]==[1,2]
