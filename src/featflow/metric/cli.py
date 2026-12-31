import argparse,json
import yaml
from .api import MetricModel
from .config import Config
from .trainer import train

def main(argv=None):
    p=argparse.ArgumentParser(prog='featflow'); sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train'); t.add_argument('--config'); t.add_argument('--device'); t.add_argument('--resume'); t.add_argument('--train'); t.add_argument('--valid'); t.add_argument('--weights'); t.add_argument('--output'); t.add_argument('overrides',nargs='*',help='YAML-valued key=value (imgsz=[80,160])')
    for name in ('val','embed','predict','compare','gallery','search','export'):
        q=sub.add_parser(name); q.add_argument('--weights',required=True); q.add_argument('--device',default='auto')
        if name=='val': q.add_argument('--data',required=True); q.add_argument('--pairs',type=int); q.add_argument('--max-images',type=int)
        elif name in ('embed','predict'): q.add_argument('--image',required=True)
        elif name=='compare': q.add_argument('--a',required=True); q.add_argument('--b',required=True)
        elif name=='gallery': q.add_argument('--data',required=True); q.add_argument('--output',required=True)
        elif name=='search': q.add_argument('--image',required=True); q.add_argument('--gallery',required=True); q.add_argument('--topk',type=int,default=5); q.add_argument('--threshold',type=float)
        else: q.add_argument('--output',default='model.onnx'); q.add_argument('--no-verify',action='store_true')
    a=p.parse_args(argv)
    if a.cmd=='train':
        d={k:getattr(a,k) for k in ('device','resume','train','valid','output','weights') if getattr(a,k) is not None}
        for item in a.overrides:
            if '=' not in item: p.error(f'Expected key=value: {item}')
            k,v=item.split('=',1); d[k]=yaml.safe_load(v)
        result=train(Config.load(a.config,**d)); result={k:v for k,v in result.items() if k!='history'}
    else:
        m=MetricModel(a.weights,device=a.device)
        if a.cmd=='val':
            d={k:v for k,v in [('val_pairs',a.pairs),('val_max_images',a.max_images)] if v is not None}; result=m.val(a.data,**d)
        elif a.cmd=='embed': result=m.embed(a.image).tolist()
        elif a.cmd=='predict': result=m.predict(a.image)
        elif a.cmd=='compare': result={'similarity':m.compare(a.a,a.b)}
        elif a.cmd=='gallery': result={'gallery':m.gallery(a.data,a.output)}
        elif a.cmd=='search': result=m.search(a.image,a.gallery,a.topk,a.threshold)
        else: result={'onnx':m.export(a.output,verify=not a.no_verify)}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
