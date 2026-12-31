from pathlib import Path
import pytest
import torch
from featflow.metric import Config
from featflow.metric.losses import MetricObjective

ROOT = Path(__file__).resolve().parents[2] / 'experiments/eyewear-verification/configs'


@pytest.mark.parametrize('value', [0, -1, True, '0.01', float('inf'), float('nan')])
def test_invalid_std(value):
    with pytest.raises(ValueError, match='proxy_init_std'):
        Config(proxy_init_std=value)


def test_no_proxy():
    with pytest.raises(ValueError, match='proxy_init_std'):
        Config(loss='triplet', proxy_init_std=.01)


@pytest.mark.parametrize('loss,partial', [('arcface',False),('cosface',False),
                                          ('arcface_triplet',False),('arcface',True)])
def test_same_as_manual_initialization(loss, partial):
    cfg = Config(loss=loss, partial_fc=partial, optimizer='sgd', proxy_init_std=.01)
    obj = MetricObjective(cfg, 12)
    w = obj.proxy.centers.weight if partial else obj.proxy.W
    torch.manual_seed(65)
    expected = torch.nn.init.normal_(torch.empty_like(w), mean=0., std=.01)
    torch.manual_seed(65)
    obj.initialize_proxies(cfg)
    assert torch.equal(w, expected)
    cfg.resume = 'last.pt'
    obj.initialize_proxies(cfg)
    assert torch.equal(w, expected)


def test_default_and_recipes():
    cfg = Config.load(ROOT / 'dinov3_finetune.yaml')
    obj = MetricObjective(cfg, 8)
    initial = obj.proxy.W.detach().clone()
    obj.initialize_proxies(cfg)
    assert torch.equal(initial, obj.proxy.W)
    assert Config.from_checkpoint({'loss':'arcface'}).proxy_init_std is None
    for name,n,w in [('e04b',30,3),('e04c',80,5)]:
        cfg = Config.load(ROOT / f'dinov3_{name}.yaml')
        assert cfg.epochs == cfg.schedule_epochs == n
        assert cfg.warmup_epochs == w
        assert Config.from_checkpoint(cfg.to_dict()).proxy_init_std == .01


def test_proxy_config_persistence_and_resume(tmp_path):
    import yaml
    from PIL import Image
    from featflow.metric.trainer import train
    from featflow.metric.utils import load_checkpoint
    for label in range(2):
        folder = tmp_path / 'train' / str(label)
        folder.mkdir(parents=True)
        for i in range(4):
            Image.new('RGB', (32, 32), (label * 150, i * 50, 40)).save(folder / f'{i}.png')
    opts = dict(train=str(tmp_path / 'train'), output=str(tmp_path / 'out'),
                backbone='tiny', device='cpu', workers=0, batch=4, imgsz=32,
                embedding_size=16, epochs=1, proxy_init_std=.01, amp=False)
    run = train(Config(**opts))
    assert yaml.safe_load((tmp_path / 'out/config.yaml').read_text())['proxy_init_std'] == .01
    assert load_checkpoint(run['last'])['config']['proxy_init_std'] == .01
    opts.update(epochs=2, resume=run['last'])
    with pytest.raises(ValueError, match='Resume requires'):
        train(Config(**{**opts, 'proxy_init_std': .02}))
    run = train(Config(**opts))
    assert load_checkpoint(run['last'])['epoch'] == 2
