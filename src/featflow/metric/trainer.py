from pathlib import Path
import time, warnings, math, shutil
from collections import Counter
import torch
from torch.utils.data import DataLoader
from pytorch_metric_learning.samplers import MPerClassSampler
from .config import Config
from .data import dataset
from .models import EmbeddingModel
from .losses import MetricObjective
from .evaluation import evaluate
from .optimization import UpdateScheduler, normalize_and_clip
from .utils import resolve_device,seed_all,atomic_checkpoint,load_checkpoint
from .monitoring import RunMonitor, atomic_text
from .tasks import class_weights, auxiliary_loss


def train(cfg: Config):
    device=resolve_device(cfg.device); seed_all(cfg.seed)
    ds=dataset(cfg.train,cfg,True)
    nclasses=len(ds.classes)
    if nclasses<2 or len(ds)<2: raise ValueError('Training needs >=2 identity folders')
    if cfg.valid:
        if Path(cfg.train).resolve()==Path(cfg.valid).resolve(): raise ValueError('Validation must be a separate dataset')
        val=dataset(cfg.valid,cfg)
        overlap=set(ds.classes)&set(val.classes)
        if overlap and cfg.require_disjoint_ids: raise ValueError(f'Train/val IDs overlap: {sorted(overlap)[:5]}. Use unseen IDs or explicitly disable require_disjoint_ids.')
    else: warnings.warn('No validation dataset: best.pt is selected by training loss, not generalization.')
    # ArcFace/CosFace work with ordinary shuffled batches. Pair-based losses require multiple IDs and positives.
    balanced=cfg.loss in ('triplet','arcface_triplet')
    if balanced:
        if cfg.m_per_class<2 or cfg.batch%cfg.m_per_class or cfg.batch//cfg.m_per_class<2 or nclasses<cfg.batch//cfg.m_per_class or len(ds)<cfg.batch:
            raise ValueError('Triplet requires batch divisible by m_per_class, >=2 classes/batch and enough IDs/images')
        if min(Counter(ds.targets).values())<2: raise ValueError('Triplet needs >=2 distinct images per identity')
        if min(Counter(ds.targets).values())<cfg.m_per_class: warnings.warn('Some IDs have fewer than m_per_class images; PML sampler can repeat images.')
    batch=min(cfg.batch,len(ds)); drop_last=balanced or len(ds)%batch==1
    out=Path(cfg.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    last=out/'weights'/'last.pt'; best=out/'weights'/'best.pt'
    legacy_last=out/'last.pt'; legacy_best=out/'best.pt'
    if not cfg.resume and any(p.exists() for p in (last,best,legacy_last,legacy_best)):
        raise FileExistsError('Output contains checkpoints; use resume or new output')
    resume_path=Path(cfg.resume).resolve() if cfg.resume else None
    if resume_path is not None and resume_path not in (last,legacy_last):
        raise ValueError('Resume from weights/last.pt (or legacy last.pt) in the same output directory')
    if resume_path == legacy_last and (last.exists() or best.exists()):
        raise ValueError('New layout checkpoints exist; resume from weights/last.pt instead')
    model=EmbeddingModel(cfg,load_pretrained=not bool(cfg.resume or cfg.weights)).to(device)
    if cfg.weights:
        st=load_checkpoint(cfg.weights); previous=Config.from_checkpoint(st['config'])
        for key in ('backbone','embedding_size','imgsz'):
            if getattr(previous,key)!=getattr(cfg,key): raise ValueError(f'Warm-start requires same {key}')
        current=model.state_dict()
        matched={k:v for k,v in st['model'].items() if k in current and current[k].shape==v.shape and not k.startswith('auxiliary_heads.')}
        if set(matched)!={k for k in current if not k.startswith('auxiliary_heads.')}: raise ValueError('Warm-start backbone/identity parameters incomplete')
        model.load_state_dict(matched,strict=False)
    weights=class_weights(ds,cfg,device)
    objective=MetricObjective(cfg,nclasses).to(device)
    objective.initialize_proxies(cfg)
    # ArcFace/CosFace own trainable class proxies; include them in optimizer and checkpoints.
    params=list(model.parameters())+list(objective.parameters())
    if cfg.optimizer=='adamw':
        groups = params
        if cfg.backbone_lr is not None:
            encoder = [p for p in model.backbone.parameters() if p.requires_grad]
            if not encoder:
                raise ValueError('backbone_lr requires a trainable backbone')
            encoder_ids = {id(p) for p in encoder}
            heads = [p for p in params if p.requires_grad and id(p) not in encoder_ids]
            groups = [{'params': heads, 'lr': cfg.lr},
                      {'params': encoder, 'lr': cfg.backbone_lr}]
        opt=torch.optim.AdamW(groups,lr=cfg.lr,weight_decay=cfg.weight_decay)
    else:
        if cfg.partial_fc:
            sparse=objective.proxy.centers.weight
            dense=[p for p in params if p is not sparse]
            opt=torch.optim.SGD([{'params':dense},{'params':[sparse],'momentum':0.,'weight_decay':0.}],lr=cfg.lr,momentum=.9,weight_decay=cfg.weight_decay,foreach=False)
        else: opt=torch.optim.SGD(params,lr=cfg.lr,momentum=.9,weight_decay=cfg.weight_decay)
    steps_per_epoch=len(ds)//batch if drop_last else math.ceil(len(ds)/batch)
    scheduler=UpdateScheduler(opt,cfg,math.ceil(steps_per_epoch/cfg.accumulate))
    amp=cfg.amp and device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start=0; best_score=None; history=[]; latest_roc=None
    # The manifest catches changes in sample paths/labels, not content modifications.
    import hashlib
    digest=hashlib.sha256()
    for path,label in ds.samples: digest.update(f'{Path(path).relative_to(Path(cfg.train))}\0{label}\n'.encode())
    if cfg.auxiliary_heads:
        for name,labels in ds.attributes.items():
            digest.update(name.encode()); digest.update(labels.numpy().tobytes())
    manifest=digest.hexdigest()
    if cfg.resume:
        st=load_checkpoint(cfg.resume)
        mutable = {
            'epochs',
            'workers',
            'device',
            'amp',
            'resume',
            'output',
            'weights',
            'aux_val_max_images',
        }
        old=Config.from_checkpoint(st['config']).to_dict(); now=cfg.to_dict()
        # Old checkpoints have no record of any local initialization override.
        # The saved proxy tensor is authoritative on resume.
        if 'proxy_init_std' not in st['config']:
            mutable.add('proxy_init_std')
        if any(old.get(k)!=v for k,v in now.items() if k not in mutable) or st['manifest']!=manifest or st['classes']!=ds.classes:
            raise ValueError('Resume requires identical training settings and sample manifest (except epochs/device/workers/AMP)')
        model.load_state_dict(st['model']); objective.load_state_dict(st['objective']); opt.load_state_dict(st['optimizer'])
        if amp and st.get('scaler'): scaler.load_state_dict(st['scaler'])
        start=st['epoch']; best_score=st['best_score']; history=st['history']; latest_roc=st.get('latest_roc')
        if 'scheduler' in st: scheduler.load_state_dict(st['scheduler'])
        else:
            scheduler.updates=start*steps_per_epoch; scheduler.apply()
        if start>=cfg.epochs: raise ValueError('epochs must exceed the completed epoch count when resuming')
    # Preserve legacy checkpoints and copy them into the new layout before training.
    if resume_path == legacy_last:
        last.parent.mkdir(parents=True,exist_ok=True)
        for src,dst in ((legacy_last,last),(legacy_best,best)):
            if src.is_file():
                tmp=dst.with_suffix('.pt.tmp'); shutil.copyfile(src,tmp); tmp.replace(dst)
    with RunMonitor(out,cfg) as monitor:
        monitor.start(history)
        from .data import dataset_summary
        import json
        stats={'train':dataset_summary(ds)}
        if cfg.valid: stats['valid']=dataset_summary(val)
        for split,summary in stats.items(): monitor.logger.info('%s dataset: %s',split,summary)
        atomic_text(out/'dataset_stats.json',lambda f:json.dump(stats,f,indent=2))
        if history: monitor.persist(history,latest_roc)
        return _train_epochs(cfg,device,ds,batch,drop_last,balanced,model,objective,params,opt,scheduler,scaler,amp,start,best_score,history,manifest,last,best,monitor,latest_roc,weights)


def _train_epochs(cfg,device,ds,batch,drop_last,balanced,model,objective,params,opt,scheduler,scaler,amp,start,best_score,history,manifest,last,best,monitor,latest_roc,weights):
    for epoch in range(start,cfg.epochs):
        seed_all(cfg.seed+epoch)
        sampler=MPerClassSampler(ds.targets,m=cfg.m_per_class,batch_size=batch,length_before_new_iter=len(ds)) if balanced else None
        loader=DataLoader(ds,batch_size=batch,shuffle=sampler is None,sampler=sampler,drop_last=drop_last,num_workers=cfg.workers,pin_memory=device.type=='cuda')
        model.train(); objective.train(); total=0.; seen=0; begin=time.perf_counter()
        updates_before=scheduler.updates; samples=0; grad_norms=[]; last_lr=opt.param_groups[0]['lr']; skipped_updates=0
        task_totals=Counter()
        opt.zero_grad(set_to_none=True)
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        with monitor.progress(loader,epoch+1) as bar:
            for micro_step,batch_data in enumerate(bar,1):
                images,labels=batch_data[:2]
                images=images.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): outputs=model.forward_tasks(images)
                id_loss=objective(outputs['embedding'].float(),labels)
                loss=id_loss
                if cfg.auxiliary_heads:
                    losses=auxiliary_loss(outputs,batch_data[2],cfg,weights)
                    task_totals['identity_loss']+=float(id_loss.detach())*len(labels)
                    for name,value in losses.items():
                        loss=loss+cfg.auxiliary_heads[name].get('weight',1.)*value
                        task_totals[f'{name}_loss']+=float(value.detach())*len(labels)
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss; check data/LR/AMP')
                scaler.scale(loss*(len(labels)/(batch*cfg.accumulate))).backward(); samples+=len(labels)
                total+=float(loss.detach())*len(labels); seen+=len(labels)
                if micro_step%cfg.accumulate==0 or micro_step==len(loader):
                    for p in params:
                        if p.grad is not None and p.grad.is_sparse: p.grad=p.grad.coalesce()
                    scaler.unscale_(opt)
                    norm=normalize_and_clip(params,samples/(batch*cfg.accumulate),cfg.grad_clip)
                    if not torch.isfinite(norm):
                        # For AMP, real elementwise overflow is already recorded by unscale_.
                        # If only the norm overflowed, fail rather than silently stepping unclipped.
                        if not amp or all(torch.isfinite(p.grad.values() if p.grad.is_sparse else p.grad).all() for p in params if p.grad is not None):
                            raise FloatingPointError('Non-finite gradient norm')
                    if torch.isfinite(norm):
                        grad_norms.append(float(norm)); last_lr=opt.param_groups[0]['lr']
                    # Advance the LR schedule only on successful parameter updates.
                    old_scale=scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    if scaler.get_scale()>=old_scale: scheduler.step()
                    else: skipped_updates+=1
                    opt.zero_grad(set_to_none=True); samples=0
                if monitor.interactive or micro_step==1 or micro_step%50==0 or micro_step==len(loader):
                    gpu_mb=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None
                    monitor.batch(bar,micro_step,len(loader),total/seen,seen/max(time.perf_counter()-begin,1e-9),opt.param_groups[0]['lr'],gpu_mb)
        if not seen: raise RuntimeError('No training batches')
        row={'epoch':epoch+1,'train_loss':total/seen,'images':seen,'seconds':time.perf_counter()-begin,'lr':last_lr,'next_lr':opt.param_groups[0]['lr'],'optimizer_updates':scheduler.updates-updates_before,'total_updates':scheduler.updates,'amp_skipped_updates':skipped_updates,'mean_grad_norm':sum(grad_norms)/len(grad_norms) if grad_norms else None}
        row.update({k:v/seen for k,v in task_totals.items()})
        if device.type=='cuda': row['peak_gpu_memory_mb']=torch.cuda.max_memory_allocated(device)/1024**2
        score=None
        if cfg.valid and ((epoch+1)%cfg.val_every==0 or epoch+1==cfg.epochs):
            latest_roc={'epoch':epoch+1}
            monitor.logger.info('Validating epoch %s',epoch+1)
            row['validation']=evaluate(model,cfg,device,cfg.valid,roc_data=latest_roc); score=row['validation'].get(cfg.best_metric)
            if score is None: raise ValueError(f'Unavailable best_metric: {cfg.best_metric}')
            if cfg.best_metric.endswith(('loss','mae','rmse','eer_approx')) or cfg.best_metric.startswith('fnmr@'): score=-score
        elif not cfg.valid: score=-row['train_loss']
        improved=score is not None and (best_score is None or score>best_score)
        if improved: best_score=score
        history.append(row)
        state={'format':1,'epoch':epoch+1,'config':cfg.to_dict(),'classes':ds.classes,'manifest':manifest,'model':model.state_dict(),'objective':objective.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'scheduler':scheduler.state_dict(),'best_score':best_score,'history':history,'latest_roc':latest_roc}
        if improved: atomic_checkpoint(state,best)
        if cfg.auxiliary_heads and 'validation' in row:
            for name,key,lower in [('identity','recall@1',False)]+[(n,f'{n}/'+('balanced_accuracy' if s.get('type','classification')=='classification' else 'mae'),s.get('type')=='regression') for n,s in cfg.auxiliary_heads.items()]:
                value=row['validation'].get(key)
                prior = []

                for r in history[:-1]:
                    previous = r.get('validation', {})

                    if name != 'identity':
                        old_count = previous.get(
                            'aux_val_images',
                            previous.get('images'),
                        )

                        new_count = row['validation'].get(
                            'aux_val_images',
                            row['validation'].get('images'),
                        )

                        if old_count != new_count:
                            continue

                    value_old = previous.get(key)

                    if value_old is not None:
                        prior.append(value_old)
                if value is not None and (not prior or (value<min(prior) if lower else value>max(prior))):
                    atomic_checkpoint(state,best.parent/f'best_{name}.pt')
        atomic_checkpoint(state,last)
        monitor.epoch(history,latest_roc)
        monitor.logger.info(f"Epoch {epoch+1}/{cfg.epochs}: loss={row['train_loss']:.5f} | lr={last_lr:.3g} | updates={row['optimizer_updates']} | {seen/max(row['seconds'],1e-9):.1f} img/s"+(f" | Recall@1={row['validation']['recall@1']:.4f}" if 'validation' in row else ''))
    return {'last':str(last),'best':str(best) if best.exists() else str(last),'history':history}
