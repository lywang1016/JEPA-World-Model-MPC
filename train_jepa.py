"""Train the visual-only JEPA world model with EMA targets, motion weighting and appearance supervision."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import DynamicJEPA, load_model
from data import RolloutDataset, histories
from utils import epoch_ids, amp, atomic_save, write_csv



def patches(frames):
    # [B,L,1,32,32] -> [B,L,64,16], row-major patches; grayscale classes
    b,l=frames.shape[:2]
    return (frames.reshape(b,l,8,4,8,4).permute(0,1,2,4,3,5).reshape(b,l,64,16).long()//85)

def weights(p,cfg):
    # p [B,H+1,T,64,16]. Compare consecutive aligned history windows.
    changed=(p[:,1:]!=p[:,:-1]).any(-1)
    dynamic=(p[:,1:]==2).any(-1)|(p[:,:-1]==2).any(-1)
    w=torch.where(dynamic,cfg['motion_weight'],torch.where(changed,cfg['change_weight'],1.)).float()
    # Latest frame is the genuinely new observation; older two overlap previous window.
    tw=torch.ones(p.shape[2],device=p.device);tw[-1]=cfg['latest_weight']
    return w*tw[None,None,:,None],dynamic,changed

def visual_ce(logits,labels):
    return F.cross_entropy(logits.float().reshape(-1,4),labels.reshape(-1),reduction='none').reshape(labels.shape).mean(-1)

def weighted_mean(x,w):return (x*w).sum()/w.sum().clamp_min(1)

def loss_terms(model,frames,actions,mask,cfg,training=True):
    B,H=actions.shape;w=histories(frames);dev=frames.device
    valid=torch.cat([torch.ones(B,1,device=dev,dtype=torch.bool),mask],1)
    with torch.no_grad():
        targets=torch.zeros(B,H+1,*model.online_encoder.latent_shape,device=dev)
        targets[valid]=torch.cat([model.target_encoder(x).float() for x in w[valid].split(cfg['target_batch_size'])])
    L=mask.sum(1);k=(torch.rand(B,device=dev)*L).long()+1 if training else L
    bi=torch.arange(B,device=dev);root=w[:,0];other=w[bi,k]
    z,zo=model.online_encoder(torch.cat([root,other])).float().chunk(2)
    pred=model.predictor.rollout(z,actions).float()
    p=patches(frames).unfold(1,3,1).movedim(-1,2) # [B,H+1,T,64,16]
    weight,dynamic,changed=weights(p,cfg);valid_tok=mask[:,:,None,None]
    err=(pred-targets[:,1:]).square().mean(-1)
    prediction=weighted_mean(err,weight*valid_tok)
    # Same-slot centering across independent histories: position-only features cannot
    # satisfy variance. Pool residuals across time/space for channel covariance.
    flat=torch.cat([z,zo]);center=flat-flat.mean(0,keepdim=True)
    c=center.reshape(-1,z.shape[-1]);std=(c.square().mean(0)+1e-4).sqrt()
    variance=F.relu(cfg['variance_floor']-std).mean()
    with torch.autocast(device_type=dev.type,enabled=False):
        cov=c.T@c/max(1,len(c)-1);covariance=(cov.square().sum()-cov.diagonal().square().sum())/c.shape[-1]
    diff=(p[:,0]!=p[bi,k]).any(-1)
    separation=weighted_mean(F.relu(cfg['separation_margin']-(z-zo).square().mean(-1)),diff)
    # Local self-supervised appearance anchor. All labels are original pixels.
    # Dynamic source/destination regions get priority; no physical state labels.
    appearance=prediction.new_zeros(());clean_app=appearance;pred_app=appearance
    if cfg['appearance_weight']>0:
        cp=torch.cat([p[:,0],p[bi,k]]);cw=torch.where((cp==2).any(-1),cfg['motion_weight'],1.).float()
        clean_app=weighted_mean(visual_ce(model.appearance(flat),cp),cw)
        pred_app=weighted_mean(visual_ce(model.appearance(pred),p[:,1:]),weight*valid_tok)
        appearance=.5*(clean_app+pred_app)
    total=prediction+cfg['variance_weight']*variance+cfg['covariance_weight']*covariance+cfg['separation_weight']*separation+cfg['appearance_weight']*appearance
    # All-token MSE + dynamic source/destination MSE separately.
    expanded=valid_tok.expand_as(err)
    parts=dict(loss=total,pred_mse=weighted_mean(err,expanded),weighted_pred=prediction,dynamic_mse=weighted_mean(err,dynamic&expanded),latest_mse=weighted_mean(err[:,:,-1],expanded[:,:,-1]),variance=variance,covariance=covariance,separation=separation,appearance=appearance,clean_appearance=clean_app,pred_appearance=pred_app,online_std=std.mean())
    return total,parts,pred,targets,w,err,z,p,dynamic

@torch.no_grad()
def evaluate(model,ds,ids,device,cfg):
    model.eval();H=cfg['horizon'];sums=np.zeros((H,11));metrics={};count=0
    # Rank over channel covariance after per-slot centering, NOT flattened 73k coordinates.
    n=0;sum_z=None;gram=None;clean_inter=0;clean_union=0;clean_gt=0
    event_sums={k:[0,0.,0.,0.] for k in ('collision','vertex','edge','bounce','stop','conflict')}
    for start in range(0,len(ids),cfg['batch_size']):
        frames,act,mask,col,ev=ds.batch(ids[start:start+cfg['batch_size']],device)
        with amp(device,cfg):total,parts,pred,target,w,err,z,p,dyn=loss_terms(model,frames,act,mask,cfg,False)
        B=len(frames);count+=B
        for k,v in parts.items():metrics[k]=metrics.get(k,0.)+float(v)*B
        # Accumulate exact across-batch, per-slot centered channel Gram.
        zz=z.float();s=zz.sum(0);g=zz.reshape(-1,zz.shape[-1]).T@zz.reshape(-1,zz.shape[-1]);sum_z=s if sum_z is None else sum_z+s;gram=g if gram is None else gram+g;n+=B
        e=err.mean((2,3));pe=(target[:,:1]-target[:,1:]).square().mean((2,3,4));valid=torch.cat([torch.ones(B,1,device=device,dtype=torch.bool),mask],1)
        # Distance via batched dot product, no [B,H,H,T,64,D] broadcast.
        q=pred.flatten(2);r=target.flatten(2);dist=(q.square().mean(-1)[:,:,None]+r.square().mean(-1)[:,None,:]-2*(q@r.transpose(1,2))/q.shape[-1]).clamp_min(0)
        nearest=dist.masked_fill(~valid[:,None,:],float('inf')).argmin(-1);picked=w[torch.arange(B,device=device)[:,None],nearest];correct=(picked==w[:,1:]).flatten(2).all(-1)
        distinct=(w[:,1:,None]!=w[:,None,:]).flatten(3).any(-1);informative=(distinct&valid[:,None,:]).any(-1)&mask
        dm=dyn&mask[:,:,None,None]
        for j,v in enumerate((mask,e*mask,pe*mask,informative,correct&informative,(err*dm).sum((2,3)),dm.sum((2,3)),err[:,:,-1].mean(-1)*mask)):sums[:,j]+=v.sum(0).cpu().numpy()
        if cfg['appearance_weight']>0:
            with amp(device,cfg):
                predpix=model.appearance(pred[:,:,-1]).argmax(-1);cleanpix=model.appearance(z[:,-1]).argmax(-1)
            clean_pp=(cleanpix==2).any(-1);clean_truth=(p[:,0,-1]==2).any(-1);clean_inter+=int((clean_pp&clean_truth).sum());clean_union+=int((clean_pp|clean_truth).sum());clean_gt+=int(clean_truth.sum())
            pp=(predpix==2).any(-1);gt=(p[:,1:,-1]==2).any(-1);m=mask[:,:,None]
            for j,v in enumerate(((pp&gt)&m,(pp|gt)&m,gt&m),8):sums[:,j]+=v.sum((0,2)).cpu().numpy()
        for k,em in [('collision',col>0),('vertex',col==1),('edge',col==2),('bounce',(ev==1).any(-1)),('stop',(ev==2).any(-1)),('conflict',(ev==3).any(-1))]:
            em=em&mask;d=dm&em[:,:,None,None];event_sums[k][0]+=int(em.sum());event_sums[k][1]+=float((e*em).sum());event_sums[k][2]+=float((err*d).sum());event_sums[k][3]+=int(d.sum())
    metrics={k:v/count for k,v in metrics.items()};sz=sum_z.reshape(-1,sum_z.shape[-1]);cov=(gram-sz.T@sz/n)/max(1,n*len(sz)-1);eig=torch.linalg.eigvalsh(cov.float()).clamp_min(0);q=eig/eig.sum().clamp_min(1e-12)
    metrics['effective_rank']=float(torch.exp(-(q*q.clamp_min(1e-12).log()).sum())) if eig.sum()>1e-10 else 0.;metrics['global_std']=float(cov.diagonal().clamp_min(0).sqrt().mean())
    metrics['clean_visual_iou']=clean_inter/clean_union if clean_union else None;metrics['clean_visual_recall']=clean_inter/clean_gt if clean_gt else None
    rows=[]
    for h,(n,m,p,r,c,dm,dn,l,inter,union,gt) in enumerate(sums,1):
        rows.append(dict(horizon=h,n=int(n),mse=m/n if n else None,persistence_mse=p/n if n else None,retrieval_n=int(r),retrieval_accuracy=c/r if r else None,dynamic_mse=dm/dn if dn else None,latest_mse=l/n if n else None,visual_dynamic_iou=inter/union if union and cfg['appearance_weight']>0 else None,visual_dynamic_recall=inter/gt if gt and cfg['appearance_weight']>0 else None))
    return metrics,rows,{k:dict(n=n,mse=s/n if n else None,dynamic_mse=ds/dn if dn else None) for k,(n,s,ds,dn) in event_sums.items()}

def plot_history(path,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8));e=[r['epoch'] for r in rows]
    for a,keys in zip(ax.flat,[['train_weighted_pred','val_weighted_pred','val_dynamic_mse'],['val_pred_mse','val_latest_mse','val_appearance'],['val_clean_visual_iou','val_H1_visual_iou','val_H5_visual_iou','val_H10_visual_iou'],['val_global_std','val_online_std']]):
        for k in keys:a.plot(e,[np.nan if r[k] is None else r[k] for r in rows],label=k)
        a.set_xlabel('epoch');a.grid(alpha=.2);a.legend()
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--output-dir',type=Path,default=Path('runs/jepa'));p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    for k,v in [('epochs',100),('samples-per-epoch',32768),('batch-size',16),('accumulation',8),('target-batch-size',32),('val-samples',2048),('horizon',10),('warmup-steps',500),('seed',42),('log-every',25)]:p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',2e-4),('min-lr',2e-5),('ema',.99),('weight-decay',.01),('variance-floor',.4),('variance-weight',1.),('covariance-weight',.04),('separation-weight',1.),('separation-margin',.5),('change-weight',2.),('motion-weight',10.),('latest-weight',4.),('appearance-weight',1.)]:p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--embed-dim',type=int,default=384);p.add_argument('--depth',type=int,default=8);p.add_argument('--num-heads',type=int,default=6);p.add_argument('--no-amp',action='store_true');p.add_argument('--no-gradient-checkpointing',action='store_true');p.add_argument('--resume',type=Path);p.add_argument('--stop-after-epoch',type=int,default=None,help='Optional early stop, without changing planned schedule')
    a=p.parse_args();device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if min(a.epochs,a.samples_per_epoch,a.batch_size,a.accumulation,a.target_batch_size,a.val_samples,a.horizon,a.log_every)<1 or a.batch_size<2:p.error('positive sizes; batch size >=2 required')
    if min(a.motion_weight,a.latest_weight,a.change_weight)<1 or min(a.appearance_weight,a.variance_weight,a.covariance_weight,a.separation_weight)<0:p.error('invalid loss weights')
    if not 0<=a.ema<1 or not 0<a.min_lr<=a.lr or a.warmup_steps<0:p.error('invalid optimizer settings')
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision('high')
    cfg={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','log_every','device','no_amp','no_gradient_checkpointing','stop_after_epoch')};cfg['amp']=device.type=='cuda' and not a.no_amp and torch.cuda.is_bf16_supported();cfg['gradient_checkpointing']=not a.no_gradient_checkpointing
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    if (out/'last.pt').exists() and not a.resume:p.error('Existing checkpoint: use --resume or new --output-dir')
    print(f'PyTorch {torch.__version__} | {device} | BF16={cfg["amp"]}',flush=True)
    train=RolloutDataset(a.data_dir/'train.npz',a.horizon);val=RolloutDataset(a.data_dir/'val.npz',a.horizon,True)
    print(f'Train roots {len(train):,} | valid horizons {train.counts()} | terminal roots {train.terminal_pairs:,}',flush=True);print(f'Val roots {len(val):,} | valid horizons {val.counts()}',flush=True)
    val_ids=np.random.default_rng(a.seed+1).permutation(len(val))[:a.val_samples]
    arch=dict(embed_dim=a.embed_dim,depth=a.depth,num_heads=a.num_heads,gradient_checkpointing=cfg['gradient_checkpointing']);model=DynamicJEPA(arch,arch).to(device);params=model.trainable();opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=a.weight_decay)
    print(f'Latent shape: {model.online_encoder.latent_shape} | Encoder {sum(x.numel() for x in model.online_encoder.parameters()):,} | Predictor {sum(x.numel() for x in model.predictor.parameters()):,} | Appearance head {sum(x.numel() for x in model.appearance_head.parameters()):,}',flush=True)
    print(f'Trainable {sum(x.numel() for x in params):,} | EMA target {sum(x.numel() for x in model.target_encoder.parameters()):,}',flush=True)
    batches=math.ceil(a.samples_per_epoch/a.batch_size);updates=math.ceil(batches/a.accumulation);total_steps=updates*a.epochs;warmup=min(a.warmup_steps,total_steps//10)
    def rate(step):
        if step<warmup:return a.lr*(step+1)/max(1,warmup)
        f=min(1,max(0,(step-warmup)/max(1,total_steps-warmup-1)));return a.min_lr+.5*(a.lr-a.min_lr)*(1+math.cos(math.pi*f))
    history=[];first=1;global_step=0;best=float('inf');best_motion=-1.
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False)
        if ck['config']!=cfg:raise ValueError('Resume requires identical config, including epochs and paths')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);history=ck['history'];first=ck['epoch']+1;global_step=ck['global_step'];best=ck['best'];best_motion=ck.get('best_motion',-1.);torch.set_rng_state(ck['rng_cpu'])
        if device.type=='cuda' and ck['rng_cuda'] is not None:torch.cuda.set_rng_state_all(ck['rng_cuda'])
        del ck;print(f'Resumed at epoch {first}',flush=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    for epoch in range(first,min(a.epochs,a.stop_after_epoch or a.epochs)+1):
        model.train();start=time.perf_counter();stats={};seen=0;ids=epoch_ids(len(train),a.samples_per_epoch,epoch,a.seed)
        for group in range(0,batches,a.accumulation):
            end=min(batches,group+a.accumulation);n_group=min(len(ids),end*a.batch_size)-group*a.batch_size;opt.zero_grad(set_to_none=True)
            for j in range(group,end):
                frames,act,mask=train.batch(ids[j*a.batch_size:(j+1)*a.batch_size],device)
                with amp(device,cfg):total,parts,*rest=loss_terms(model,frames,act,mask,cfg)
                if not torch.isfinite(total):raise FloatingPointError('Nonfinite loss')
                (total*len(frames)/n_group).backward();seen+=len(frames)
                for k,v in parts.items():stats[k]=stats.get(k,0.)+float(v.detach())*len(frames)
                del total,parts,rest,frames,act,mask
            norm=torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);lr=rate(global_step)
            for pg in opt.param_groups:pg['lr']=lr
            opt.step();model.update_target(a.ema);global_step+=1
            if group==0 or global_step%a.log_every==0:
                peak=f' | peak {torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB' if device.type=='cuda' else ''
                print(f'E{epoch:03d} {seen:,}/{len(ids):,} | loss {stats["loss"]/seen:.5f} pred {stats["pred_mse"]/seen:.5f} dyn {stats["dynamic_mse"]/seen:.5f} app {stats["appearance"]/seen:.5f} | std {stats["online_std"]/seen:.3f} | lr {lr:.2e} | grad {float(norm):.3f}{peak}',flush=True)
        metrics,rows,events=evaluate(model,val,val_ids,device,cfg);score=metrics['loss']
        row=dict(epoch=epoch,lr=lr,seconds=time.perf_counter()-start,**{'train_'+k:v/seen for k,v in stats.items()},**{'val_'+k:v for k,v in metrics.items()})
        for h in (1,5,10):
            row[f'val_H{h}_retrieval']=rows[h-1]['retrieval_accuracy'] if h<=len(rows) else None
            row[f'val_H{h}_visual_iou']=rows[h-1]['visual_dynamic_iou'] if h<=len(rows) else None
        motion_scores=[rows[h-1]['visual_dynamic_iou'] for h in (1,5,10) if h<=len(rows) and rows[h-1]['visual_dynamic_iou'] is not None]
        motion_score=float(np.mean(motion_scores)) if motion_scores else None
        improved_motion=motion_score is not None and motion_score>best_motion
        if improved_motion:best_motion=motion_score
        row['val_motion_score']=motion_score
        history.append(row);improved=score<best;best=min(best,score)
        ck=dict(epoch=epoch,global_step=global_step,config=cfg,encoder_config=model.online_encoder.config,predictor_config=model.predictor.config,model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,best_motion=best_motion,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
        atomic_save(ck,out/'last.pt')
        if improved:
            atomic_save({k:v for k,v in ck.items() if k not in ('optimizer','rng_cpu','rng_cuda')},out/'best.pt');write_csv(out/'best_validation_horizons.csv',rows)
        if improved_motion:
            atomic_save({k:v for k,v in ck.items() if k not in ('optimizer','rng_cpu','rng_cuda')},out/'best_motion.pt');write_csv(out/'best_motion_validation_horizons.csv',rows)
        write_csv(out/'history.csv',history);write_csv(out/'validation_horizons.csv',rows);(out/'validation_events.json').write_text(json.dumps(events,indent=2));(out/'summary.json').write_text(json.dumps(dict(epoch=epoch,best=best,best_motion=best_motion,motion_score=motion_score,metrics=metrics,horizons=rows,events=events),indent=2));plot_history(out/'training.png',history)
        print(f'Epoch {epoch} | val loss {score:.6f} | val pred {metrics["pred_mse"]:.6f} | std {metrics["global_std"]:.3f} | rank {metrics["effective_rank"]:.1f} | seconds {row["seconds"]:.1f}',flush=True);print('Validation horizons:',json.dumps(rows),flush=True);print('Validation events:',json.dumps(events),flush=True);del ck
    print(f'JEPA training complete | {out}',flush=True)

if __name__=='__main__':main()
