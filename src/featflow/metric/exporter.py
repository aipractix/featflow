from pathlib import Path
import copy
import numpy as np
import torch
from .utils import dump_json

class ExportTasks(torch.nn.Module):
    def __init__(self,model,names):
        super().__init__(); self.model=model; self.names=names
    def forward(self,x):
        out=self.model.forward_tasks(x)
        return tuple(out[n] for n in self.names)


def export_onnx(model,cfg,path,verify=True):
    try: import onnx
    except ImportError as e: raise ImportError('Install featflow[train,onnx]') from e
    if verify:
        try: import onnxruntime as ort
        except ImportError as e: raise ImportError('Install featflow[train,onnx] or explicitly disable parity verification') from e
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    model=copy.deepcopy(model).cpu().float().eval(); dummy=torch.randn(2,3,*cfg.imgsz)
    names=['embeddings',*cfg.auxiliary_heads]
    if cfg.auxiliary_heads: model=ExportTasks(model,['embedding',*cfg.auxiliary_heads]).eval()
    with torch.no_grad():
        torch.onnx.export(model,dummy,str(path),input_names=['images'],output_names=names,dynamic_axes={n:{0:'batch'} for n in ['images',*names]},opset_version=17,dynamo=False)
        onnx.checker.check_model(str(path)); max_error=None
        if verify:
            session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
            errors=[]
            for x in (dummy,dummy[:1]):
                expected=model(x); expected=expected if isinstance(expected,tuple) else (expected,)
                actual=session.run(names,{'images':x.numpy()})
                for a,e in zip(actual,expected):
                    e=e.numpy(); np.testing.assert_allclose(a,e,rtol=1e-3,atol=1e-4); errors.append(float(np.max(np.abs(a-e))))
            max_error=max(errors)
    native=cfg.backbone.startswith('iresnet') or cfg.backbone=='tiny'
    metadata={'input':'images','layout':'NCHW','color':'RGB','height':cfg.imgsz[0],'width':cfg.imgsz[1],'resize':'letterbox PIL bilinear, centered, gray 127','pixel_scale':'divide by 255','mean':[.5]*3 if native else [.485,.456,.406],'std':[.5]*3 if native else [.229,.224,.225],'output':'embeddings','embedding_size':cfg.embedding_size,'l2_normalized':True,'outputs':names,'auxiliary_heads':cfg.auxiliary_heads,'auxiliary_classification_output':'raw logits; apply softmax','opset':17,'parity_max_abs_error':max_error}
    dump_json(metadata,path.with_suffix('.json')); return str(path)
