"""Verification and leave-one-out retrieval on a held-out identity dataset."""
from collections import defaultdict
import math
import numpy as np
import torch
from sklearn.metrics import roc_curve, roc_auc_score
from torch.utils.data import DataLoader, Subset
from .data import dataset, validation_indices

@torch.inference_mode()
def extract(model, loader, device):
    model.eval(); zs=[]; ys=[]
    for batch_data in loader:
        images,labels=batch_data[:2]
        zs.append(model(images.to(device,non_blocking=True)).cpu().numpy()); ys.append(labels.numpy())
    if not zs: raise ValueError('No embeddings to evaluate')
    return np.concatenate(zs),np.concatenate(ys)

def _pair_scores(z,y,pairs,seed):
    """Sample identities uniformly, then images uniformly; pairs may repeat."""
    groups=defaultdict(list)
    for i,label in enumerate(y): groups[int(label)].append(i)
    groups=[np.asarray(v) for v in groups.values()]; eligible=[i for i,g in enumerate(groups) if len(g)>1]
    if len(groups)<2 or not eligible: raise ValueError('Need genuine and impostor pairs')
    rng=np.random.default_rng(seed); positive=np.empty(pairs,dtype=np.float32); negative=np.empty(pairs,dtype=np.float32)
    # Generate random pairs in bounded chunks to avoid N x N or massive temporary matrices.
    for start in range(0,pairs,4096):
        n=min(4096,pairs-start); a=[]; b=[]; c=[]; d=[]
        for k in rng.choice(eligible,n):
            g=groups[k]; i,j=rng.choice(len(g),2,replace=False); a.append(g[i]); b.append(g[j])
        g1=rng.integers(len(groups),size=n); g2=rng.integers(len(groups)-1,size=n); g2+=g2>=g1
        for i,j in zip(g1,g2): c.append(rng.choice(groups[i])); d.append(rng.choice(groups[j]))
        positive[start:start+n]=np.einsum('ij,ij->i',z[a],z[b]); negative[start:start+n]=np.einsum('ij,ij->i',z[c],z[d])
    return positive,negative

def verification(z,y,pairs=100000,seed=42, *, roc_data=None):
    pos,neg=_pair_scores(z,y,pairs,seed); labels=np.r_[np.ones(len(pos)),np.zeros(len(neg))]; scores=np.r_[pos,neg]
    fpr,tpr,threshold=roc_curve(labels,scores,drop_intermediate=False); fnr=1-tpr
    idx=int(np.argmin(np.abs(fpr-fnr)))
    out={'auc':float(roc_auc_score(labels,scores)), 'eer_approx':float((fpr[idx]+fnr[idx])/2),'genuine_pairs_sampled':len(pos),'impostor_pairs_sampled':len(neg)}
    for target in (.01,.001,.0001):
        key=f'{target:g}'; candidates=np.flatnonzero((fpr<=target)&np.isfinite(threshold))
        if not len(candidates):
            out[f'fmr@{key}'] = 0.; out[f'fnmr@{key}']=1.; out[f'threshold@{key}']=None
        else:
            best=candidates[np.argmax(tpr[candidates])]
            out[f'fmr@{key}']=float(fpr[best]); out[f'fnmr@{key}']=float(fnr[best]); out[f'threshold@{key}']=float(threshold[best])
    if roc_data is not None:
        # Keep actual operating points, reducing collinear points for plotting/storage.
        plot_fpr,plot_tpr,_=roc_curve(labels,scores,drop_intermediate=True)
        roc_data.update(fpr=plot_fpr.tolist(),tpr=plot_tpr.tolist(),auc=out['auc'],
                        genuine_pairs_sampled=len(pos),impostor_pairs_sampled=len(neg))
    return out

def retrieval(z,y,ks=(1,5,10),chunk=256):
    n=len(z); counts={int(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))}; eligible=np.asarray([counts[int(i)]>1 for i in y]); kmax=min(max(ks),n-1)
    if n<2 or not eligible.any(): raise ValueError('No eligible retrieval queries')
    hits={k:0 for k in ks}
    for start in range(0,n,chunk):
        end=min(n,start+chunk); s=z[start:end]@z.T; s[np.arange(end-start),np.arange(start,end)]=-np.inf
        # stable sort for reproducible tie behavior; memory bounded by chunk*n.
        nearest=np.argsort(-s,axis=1,kind='stable')[:,:kmax]; match=y[nearest]==y[start:end,None]; valid=eligible[start:end]
        for k in ks: hits[k]+=int(match[valid,:min(k,kmax)].any(axis=1).sum())
    return {**{f'recall@{k}':v/int(eligible.sum()) for k,v in hits.items()},'retrieval_queries':int(eligible.sum())}

def evaluate(model, cfg, device, path, *, roc_data=None):
    ds = dataset(path, cfg)

    # Identity validation indices.
    indices = validation_indices(
        ds.targets,
        cfg.val_max_images,
        cfg.seed,
        getattr(ds, 'groups', None)
        if cfg.dataset_layout == 'grouped'
        else None,
    )

    # Standard metric learning.
    if not cfg.auxiliary_heads:
        loader = DataLoader(
            Subset(ds, indices),
            batch_size=cfg.batch,
            num_workers=cfg.workers,
            pin_memory=device.type == 'cuda',
        )

        z, y = extract(model, loader, device)
        task_metrics = {}

    # Multi-task metric learning.
    else:
        limit = cfg.aux_val_max_images

        if limit is None:
            aux_indices = indices

        elif limit == 0 or limit >= len(ds):
            aux_indices = list(range(len(ds)))

        else:
            rng = np.random.default_rng(cfg.seed)

            aux_indices = sorted(
                rng.choice(
                    len(ds),
                    size=limit,
                    replace=False,
                ).tolist()
            )

        # Merge both validation sets to avoid duplicate inference.
        all_indices = sorted(
            set(indices) | set(aux_indices)
        )

        index_map = {
            idx: pos
            for pos, idx in enumerate(all_indices)
        }

        id_positions = [
            index_map[idx] for idx in indices
        ]

        aux_positions = [
            index_map[idx] for idx in aux_indices
        ]

        loader = DataLoader(
            Subset(ds, all_indices),
            batch_size=cfg.batch,
            num_workers=cfg.workers,
            pin_memory=device.type == 'cuda',
        )

        z_all, y_all, task_metrics = extract_tasks(
            model,
            loader,
            device,
            cfg,
            aux_positions=aux_positions,
        )

        # Only use selected identity images for verification
        # and retrieval.
        z = z_all[id_positions]
        y = y_all[id_positions]

        task_metrics['aux_val_images'] = len(aux_indices)

    return {
        **task_metrics,
        'images': len(y),
        'identities': len(np.unique(y)),
        **verification(
            z,
            y,
            cfg.val_pairs,
            cfg.seed,
            roc_data=roc_data,
        ),
        **retrieval(z, y),
    }

@torch.inference_mode()
def extract_tasks(model,loader,device,cfg, aux_positions=None):
    from sklearn.metrics import confusion_matrix, roc_auc_score
    model.eval(); zs=[]; ys=[]; pred={n:[] for n in cfg.auxiliary_heads}; truth={n:[] for n in pred}
    for images,labels,attrs in loader:
        out=model.forward_tasks(images.to(device)); zs.append(out['embedding'].cpu().numpy()); ys.append(labels.numpy())
        for name in pred:
            pred[name].append(out[name].float().cpu().numpy()); truth[name].append(attrs[name].numpy())
    metrics={}
    for name,spec in cfg.auxiliary_heads.items():
        
        x = np.concatenate(pred[name])
        y = np.concatenate(truth[name])

        if aux_positions is not None:
            x = x[aux_positions]
            y = y[aux_positions]

        mask = np.isfinite(y)

        x = x[mask]
        y = y[mask]

        prefix = name + '/'
        
        metrics[prefix+'labeled']=int(len(y))
        if not len(y): continue
        if spec.get('type','classification')=='regression':
            d=x[:,0]-y; metrics[prefix+'mae']=float(np.abs(d).mean()); metrics[prefix+'rmse']=float(np.sqrt((d*d).mean())); continue
        y=y.astype(int); n=len(spec['classes']); cm=confusion_matrix(y,x.argmax(1),labels=range(n)); support=cm.sum(1); tp=cm.diagonal(); predicted=cm.sum(0)
        recalls=np.divide(tp,support,out=np.zeros(n,dtype=float),where=support>0); precision=np.divide(tp,predicted,out=np.zeros(n,dtype=float),where=predicted>0); f1=np.divide(2*precision*recalls,precision+recalls,out=np.zeros(n,dtype=float),where=precision+recalls>0)
        metrics[prefix+'accuracy']=float(tp.sum()/len(y)); metrics[prefix+'balanced_accuracy']=float(recalls.mean()) if np.all(support>0) else None
        for i,c in enumerate(spec['classes']):
            metrics[prefix+c+'/support']=int(support[i]); metrics[prefix+c+'/recall']=float(recalls[i]) if support[i] else None; metrics[prefix+c+'/precision']=float(precision[i]) if predicted[i] else 0.; metrics[prefix+c+'/f1']=float(f1[i]) if support[i] else None
        if n==2 and len(np.unique(y))==2:
            prob=torch.from_numpy(x).softmax(1).numpy()[:,1]; metrics[prefix+'auc']=float(roc_auc_score(y,prob))
    return np.concatenate(zs),np.concatenate(ys),metrics
