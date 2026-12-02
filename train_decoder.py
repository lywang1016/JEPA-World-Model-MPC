"""Train the physical decoder on clean encoded histories; evaluate clean and raw rollout latents."""
import argparse, csv, json, math, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import load_model
from decoder import StructuredPhysicalDecoder, load_decoder
from utils import atomic_save, epoch_ids, sha
from generate_dataset import DELTA as ACTION_DELTAS
DELTA=np.asarray(ACTION_DELTAS,dtype=np.int8)



TRAIN_H=(1,3,5,10)
EVAL_H=(1,3,5,10,20)
LABELS=('robot','static','direction','motion','count','collision')

def physical_labels(d,e,t):
    pos=d['positions'][e,t].astype(np.int64);robot=pos[:,1]*8+pos[:,0]
    static=d['static_maps'][d['map_ids'][e]].reshape(-1,64).astype(np.uint8)
    masks=d['dynamic_masks'][e,t].reshape(-1,2,64).astype(bool);heading=d['dynamic_directions'][e,t].astype(np.int64)
    delta=d['dynamic_deltas'][e,t-1];matches=(delta[:,:,None,:]==DELTA[None,None,:,:]).all(-1)
    present=masks.any(-1);assert ((heading[present]>=0)&(heading[present]<4)).all() and matches[present].sum(-1).min(initial=1)==1
    direction=((heading+1)[:,:,None]*masks).sum(1).astype(np.uint8)
    motion=((matches.argmax(-1)+1)[:,:,None]*masks).sum(1).astype(np.uint8)
    assert masks.sum(1).max()<=1 and ((direction>0)==(motion>0)).all()
    return dict(robot=robot.astype(np.uint8),static=static,direction=direction,motion=motion,count=(d['dynamic_count'][e]-1).astype(np.uint8),collision=d['collision_types'][e,t-1].astype(np.uint8))


def balanced(loss,mask):
    fg=mask.sum();bg=(~mask).sum();return ((loss*mask).sum()/fg.clamp_min(1)+(loss*~mask).sum()/bg.clamp_min(1))/((fg>0).float()+(bg>0).float()).clamp_min(1)


def losses(p,y):
    p={k:v.float() for k,v in p.items()};fg=y['direction']>0
    s=balanced(F.binary_cross_entropy_with_logits(p['static'],y['static'].float(),reduction='none'),y['static'].bool())
    w=torch.where(fg,4.,1.);o=(F.binary_cross_entropy_with_logits(p['dynamic'],fg.float(),reduction='none')*w).sum()/w.sum()
    d=F.cross_entropy(p['direction'].transpose(1,2),(y['direction']-1).clamp_min(0),reduction='none')
    m=F.cross_entropy(p['motion'].transpose(1,2),(y['motion']-1).clamp_min(0),reduction='none')
    return F.cross_entropy(p['robot'],y['robot'])+s+o+(d*fg).sum()/fg.sum().clamp_min(1)+(m*fg).sum()/fg.sum().clamp_min(1)+F.cross_entropy(p['count'],y['count'])

def sample_indices(d,split,pairs,seed,max_episodes=0):
    rng=np.random.default_rng(seed);clean=[];raw=[]
    episodes=np.arange(len(d['lengths']))
    if max_episodes and len(episodes)>max_episodes:episodes=np.sort(rng.choice(episodes,max_episodes,replace=False))
    for e in episodes:
        start,end=int(d['task_start_index'][e]),int(d['lengths'][e])
        if end<=start:continue
        if split=='train':
            possible=[h for h in TRAIN_H if h<=end-start];used=set()
            for _ in range(pairs):
                for attempt in range(32):
                    h=int(rng.choice(possible));t=int(rng.integers(start,end-h+1))
                    if (t,h) not in used:break
                if (t,h) in used:continue
                used.add((t,h));raw.append((e,t,h));clean.append((e,t+h))
        else:
            t=int(rng.integers(start,end));clean.append((e,t))
            for h in EVAL_H:
                if t+h<=end:raw.append((e,t,h));clean.append((e,t+h))
    if not raw:raise ValueError('No valid transitions')
    return np.unique(np.asarray(clean,np.int32),axis=0),np.asarray(raw,np.int32)

class Cache:
    def __init__(self,path,spec):
        self.spec=spec;self.z=np.load(path/'z.npy',mmap_mode='r');self.h=np.load(path/'h.npy',mmap_mode='r');self.indices=np.load(path/'indices.npy',mmap_mode='r')
        self.labels={k:np.load(path/(k+'.npy'),mmap_mode='r') for k in LABELS};n=len(self.h)
        if self.z.shape!=(n,*spec['latent_shape']) or self.z.dtype!=np.float16 or self.indices.shape!=(n,3) or any(len(v)!=n for v in self.labels.values()):raise ValueError('Bad cache shape')
        self.clean=np.flatnonzero(self.h==0);self.raw=np.flatnonzero(self.h>0)
    def batch(self,ids,device):
        z=torch.from_numpy(np.array(self.z[ids],dtype=np.float32)).to(device)
        return z,{k:torch.from_numpy(np.array(v[ids],dtype=np.int64)).to(device) for k,v in self.labels.items()}

def make_cache(path,source,model,device,args,split,wh):
    seed=args.seed+{'train':0,'val':1,'test':2}[split]
    spec=dict(version=2,max_episodes=args.max_episodes_per_split,source=str(source.resolve()),size=source.stat().st_size,mtime=source.stat().st_mtime_ns,world_hash=wh,latent_shape=list(model.online_encoder.latent_shape),split=split,seed=seed,pairs=args.pairs_per_episode,amp=args.amp)
    path.mkdir(parents=True,exist_ok=True);meta=path/'meta.json'
    if meta.exists() and json.loads(meta.read_text())==spec:
        print(f'{split}: reuse complete cache',flush=True);return Cache(path,spec)
    with np.load(source,allow_pickle=False) as f:
        d={k:f[k] for k in ('actions','positions','static_maps','map_ids','dynamic_masks','dynamic_directions','dynamic_deltas','dynamic_count','lengths','task_start_index','collision_types','valid_frames','valid_transitions','terminal_types')}
        clean,raw=sample_indices(d,split,args.pairs_per_episode,seed,args.max_episodes_per_split);nc,nr=len(clean),len(raw);n=nc+nr
        needed=n*(2*math.prod(spec['latent_shape'])+256)
        for name in ['meta.json','z.npy','h.npy','indices.npy',*[k+'.npy' for k in LABELS]]:(path/name).unlink(missing_ok=True)
        free=shutil.disk_usage(path).free
        if free<needed+(1<<30):raise RuntimeError(f'{split} requires {needed/2**30:.2f} GiB plus reserve; free {free/2**30:.2f} GiB. Use a larger disk/output directory.')
        print(f'{split}: {len(d["static_maps"]):,} maps | clean {nc:,} | raw {nr:,} | cache ~{needed/2**30:.2f} GiB',flush=True);d['observations']=f['observations']
    z=np.lib.format.open_memmap(path/'z.npy',mode='w+',dtype=np.float16,shape=(n,*spec['latent_shape']))
    np.save(path/'h.npy',np.r_[np.zeros(nc,np.uint8),raw[:,2].astype(np.uint8)])
    inds=np.concatenate([np.c_[clean,clean[:,1]],np.c_[raw[:,:2],raw[:,1]+raw[:,2]]]).astype(np.int32);np.save(path/'indices.npy',inds)
    arr={k:np.lib.format.open_memmap(path/(k+'.npy'),mode='w+',dtype=np.uint8,shape=(n,64) if k in ('static','direction','motion') else (n,)) for k in LABELS}
    bs=args.encode_batch
    def encode(e,t):
        ix=t[:,None]+np.arange(-2,1);assert (ix>=0).all() and d['valid_frames'][e[:,None],ix].all() and d['valid_transitions'][e[:,None],ix[:,:-1]].all()
        return model.online_encoder(torch.from_numpy(d['observations'][e[:,None],ix]).to(device))
    with torch.inference_mode():
        for i in range(0,n,bs*16):
            rows=inds[i:i+bs*16];e,t=rows[:,0],rows[:,2];assert d['valid_frames'][e,t].all()
            for k,v in physical_labels(d,e,t).items():arr[k][i:i+len(rows)]=v
        for i in range(0,nc,bs):
            e,t=clean[i:i+bs].T
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=args.amp):v=encode(e,t)
            z[i:i+len(e)]=v.float().cpu().numpy()
            if i%(bs*100)==0:print(f'  {split} clean {i:,}/{nc:,}',flush=True)
        # Encode root in native inference precision; cached FP16 never feeds JEPA.
        roots,inverse=np.unique(raw[:,:2],axis=0,return_inverse=True);lookup=np.full((len(roots),max(EVAL_H)+1),-1,np.int64);lookup[inverse,raw[:,2]]=np.arange(nc,n,dtype=np.int64);assert (lookup>=0).sum()==nr
        end_h=np.max(np.where(lookup>=0,np.arange(lookup.shape[1]),0),axis=1)
        for i in range(0,len(roots),bs):
            e,t=roots[i:i+bs].T;last=end_h[i:i+len(e)];table=lookup[i:i+len(e)]
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=args.amp):
                current=encode(e,t);active=np.arange(len(e))
                for step in range(1,int(last.max())+1):
                    keep=last[active]>=step
                    if not keep.all():current=current[torch.from_numpy(keep).to(device)];active=active[keep]
                    ee,tt=e[active],t[active]+step-1
                    assert d['valid_transitions'][ee,tt].all() and d['valid_frames'][ee,tt+1].all() and ((d['terminal_types'][ee,tt]==0)|(last[active]==step)).all()
                    a=torch.from_numpy(d['actions'][ee,tt].astype(np.int64)).to(device);current=model.predictor(current,a);rows=table[active,step];save=rows>=0
                    if save.any():z[rows[save]]=current[torch.from_numpy(save).to(device)].float().cpu().numpy()
            if i%(bs*100)==0:print(f'  {split} raw {i:,}/{len(roots):,}',flush=True)
    z.flush()
    for a in arr.values():a.flush()
    del z,arr,d;tmp=meta.with_suffix('.tmp');tmp.write_text(json.dumps(spec,indent=2));tmp.replace(meta);return Cache(path,spec)

@torch.inference_mode()
def evaluate(net,cache,ids,device,args):
    if not len(ids):return None
    net.eval();sums={};n=0
    def add(k,v):sums[k]=sums.get(k,0.)+float(v)
    for i in range(0,len(ids),args.batch_size):
        z,y=cache.batch(ids[i:i+args.batch_size],device);n+=len(z)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=args.amp):p=net(z)
        add('loss',losses(p,y)*len(z));r=p['robot'].argmax(-1);s=p['static']>=0;o=p['dynamic']>=0;d=p['direction'].argmax(-1)+1;m=p['motion'].argmax(-1)+1;c=p['count'].argmax(-1);fg=y['direction']>0
        add('robot',(r==y['robot']).sum());add('robot_sq',((r%8-y['robot']%8).square()+(r//8-y['robot']//8).square()).sum());add('count',(c==y['count']).sum())
        for k,pr,gt in [('static',s,y['static'].bool()),('dynamic',o,fg)]:
            add(k+'_tp',(pr&gt).sum());add(k+'_pred',pr.sum());add(k+'_true',gt.sum());add(k+'_exact',(pr==gt).all(-1).sum())
        for k,pr in [('direction',d),('motion',m)]:
            gt=y[k];ok=(pr==gt)&fg;add(k+'_fg',fg.sum());add(k+'_correct',ok.sum());add(k+'_occupied_correct',(ok&o).sum());add(k+'_exact',((pr*o)==gt).all(-1).sum())
        for k,mask in [('moving',fg&(y['motion']!=5)),('stopped',fg&(y['motion']==5))]:add(k+'_n',mask.sum());add(k+'_correct',((d==y['direction'])&mask).sum())
        geom=(r==y['robot'])&(s==y['static'].bool()).all(-1)&(o==fg).all(-1)
        add('geometry',geom.sum());add('joint',(geom&(c==y['count'])&((d*o)==y['direction']).all(-1)&((m*o)==y['motion']).all(-1)).sum())
    out=dict(n=n,loss=sums['loss']/n,robot_accuracy=sums['robot']/n,robot_rmse=math.sqrt(sums['robot_sq']/n),count_accuracy=sums['count']/n,geometry_exact=sums['geometry']/n,joint_exact=sums['joint']/n)
    for k in ('static','dynamic'):
        tp,pp,tt=(sums[k+x] for x in ('_tp','_pred','_true'));out.update({k+'_iou':tp/max(1,pp+tt-tp),k+'_precision':tp/max(1,pp),k+'_recall':tp/max(1,tt),k+'_exact':sums[k+'_exact']/n})
    for k in ('direction','motion'):out.update({k+'_accuracy':sums[k+'_correct']/max(1,sums[k+'_fg']),k+'_occupied_accuracy':sums[k+'_occupied_correct']/max(1,sums[k+'_fg']),k+'_exact':sums[k+'_exact']/n})
    for k in ('moving','stopped'):out[k+'_direction_n']=int(sums[k+'_n']);out[k+'_direction_accuracy']=sums[k+'_correct']/sums[k+'_n'] if sums[k+'_n'] else None
    return out

def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score(r):return float(np.mean([r[k] for k in ('robot_accuracy','static_iou','dynamic_iou','direction_accuracy','motion_accuracy','count_accuracy')]))
def config(a):return {k:getattr(a,k) for k in ('epochs','samples_per_epoch','batch_size','pairs_per_episode','max_episodes_per_split','val_samples','width','depth','num_heads','lr','seed','amp')}
def val_ids(cache,h,count,seed):
    ids=np.flatnonzero(cache.h==h);return np.random.default_rng(seed+h).choice(ids,min(count,len(ids)),replace=False)

def train_one(mode,train,val,device,a,shape,wh):
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);torch.manual_seed(a.seed)
    net=StructuredPhysicalDecoder(shape[0],shape[-1],a.width,a.depth,a.num_heads).to(device);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01);best=-float('inf');start=1;history=[]
    signature=dict(train=train.spec,val=val.spec,config=config(a),world_hash=wh,mode=mode);last=out/'last.pt'
    if last.exists():
        if not a.resume:raise FileExistsError(f'{last} exists; use --resume or a new --output-dir')
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if ck['signature']!=signature or ck['decoder_config']!=net.config:raise ValueError('Resume configuration differs')
        net.load_state_dict(ck['decoder']);opt.load_state_dict(ck['optimizer']);best=ck['best'];history=ck['history'];start=ck['epoch']+1;del ck
    print(f'{mode}: {sum(p.numel() for p in net.parameters()):,} trainable parameters',flush=True)
    vc=val_ids(val,0,a.val_samples,a.seed+100);vr=[val_ids(val,h,a.val_samples,a.seed+100) for h in TRAIN_H];vr=[i for i in vr if len(i)]
    for ep in range(start,a.epochs+1):
        tick=time.monotonic();net.train();lr=a.lr*(.1+.9*(1+math.cos(math.pi*(ep-1)/max(1,a.epochs-1)))/2)
        for g in opt.param_groups:g['lr']=lr
        n=a.samples_per_epoch;ids=train.clean[epoch_ids(len(train.clean),n,ep,a.seed)]
        total=0.
        for i in range(0,n,a.batch_size):
            z,y=train.batch(ids[i:i+a.batch_size],device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=a.amp):p=net(z)
            loss=losses(p,y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(z)
        clean=evaluate(net,val,vc,device,a);raw=[evaluate(net,val,i,device,a) for i in vr];avg=lambda k:float(np.mean([r[k] for r in raw])) if raw else None
        quality=score(clean)
        row=dict(epoch=ep,train_loss=total/n,val_clean_loss=clean['loss'],val_raw_loss=avg('loss'),val_clean_dynamic_iou=clean['dynamic_iou'],val_raw_dynamic_iou=avg('dynamic_iou'),val_clean_direction=clean['direction_accuracy'],val_raw_direction=avg('direction_accuracy'),val_clean_motion=clean['motion_accuracy'],val_raw_motion=avg('motion_accuracy'),val_clean_joint=clean['joint_exact'],val_raw_joint=avg('joint_exact'),selection_score=quality,lr=lr,seconds=time.monotonic()-tick);history.append(row);improved=quality>best;best=max(best,quality)
        ck=dict(decoder=net.state_dict(),decoder_config=net.config,world_hash=wh,mode=mode,epoch=ep,best=best,history=history,signature=signature,optimizer=opt.state_dict())
        if improved:atomic_save({k:v for k,v in ck.items() if k!='optimizer'},out/'best.pt')
        atomic_save(ck,last);write_csv(out/'history.csv',history)
        print(f'{mode} E{ep:03} loss {total/n:.5f} clean/raw IoU {clean["dynamic_iou"]:.4f}/{avg("dynamic_iou") or 0:.4f} dir {clean["direction_accuracy"]:.4f}/{avg("direction_accuracy") or 0:.4f} motion {clean["motion_accuracy"]:.4f}/{avg("motion_accuracy") or 0:.4f} score {quality:.5f} | {row["seconds"]:.1f}s',flush=True)
    return load_decoder(out/'best.pt',device)[0]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--checkpoint',type=Path,default=Path('runs/jepa/best_motion.pt'));p.add_argument('--output-dir',type=Path,default=Path('runs/decoder'));p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--resume',action='store_true');p.add_argument('--no-amp',action='store_true')
    for k,v in [('epochs',40),('samples-per-epoch',65536),('batch-size',128),('encode-batch',64),('pairs-per-episode',1),('max-episodes-per-split',0),('val-samples',1024),('width',512),('depth',6),('num-heads',8),('seed',42)]:p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=3e-4);a=p.parse_args();device=torch.device(a.device);a.amp=device.type=='cuda' and not a.no_amp and torch.cuda.is_bf16_supported()
    if min(a.epochs,a.samples_per_epoch,a.batch_size,a.encode_batch,a.pairs_per_episode,a.val_samples,a.width,a.depth,a.num_heads)<1 or a.samples_per_epoch<2 or a.width%a.num_heads or a.max_episodes_per_split<0:raise ValueError('Invalid configuration')
    if device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    if device.type=='cuda':torch.set_float32_matmul_precision('high')
    a.output_dir.mkdir(parents=True,exist_ok=True);wh=sha(a.checkpoint);model,ck=load_model(a.checkpoint,device);model.requires_grad_(False).eval();shape=model.online_encoder.latent_shape
    if shape[:2]!=(3,64):raise ValueError('Expected structured latent')
    print(f'Frozen JEPA epoch {ck.get("epoch")} | latent {shape} | BF16={a.amp} | SHA256={wh}',flush=True)
    caches={s:make_cache(a.output_dir/'cache'/s,a.data_dir/(s+'.npz'),model,device,a,s,wh) for s in ('train','val','test')};del model,ck
    if device.type=='cuda':torch.cuda.empty_cache()
    (a.output_dir/'config.json').write_text(json.dumps(dict(**config(a),world_hash=wh,checkpoint=str(a.checkpoint),latent_shape=list(shape),cache_sizes={s:dict(clean=len(c.clean),raw=len(c.raw)) for s,c in caches.items()}),indent=2))
    rows=[];paired=[];modes=('CLEAN',)
    for mode in modes:
        net=train_one(mode,caches['train'],caches['val'],device,a,shape,wh)
        for split in ('val','test'):
            cache=caches[split]
            for h in (0,*EVAL_H):
                r=evaluate(net,cache,np.flatnonzero(cache.h==h),device,a)
                if r is not None:
                    rows.append(dict(mode=mode,split=split,horizon=h,**r));print(f'{mode} {split} H{h} n={r["n"]:,} robot={r["robot_accuracy"]:.2%} static={r["static_iou"]:.2%} dynamic={r["dynamic_iou"]:.2%} direction={r["direction_accuracy"]:.2%} motion={r["motion_accuracy"]:.2%} geometry={r["geometry_exact"]:.2%} joint={r["joint_exact"]:.2%}',flush=True)
            # Paired clean and raw: same physical endpoints at each horizon.
            clean_ids=cache.clean;clean_keys=cache.indices[clean_ids][:,[0,2]].astype(np.int64);clean_keys=clean_keys[:,0]*65536+clean_keys[:,1]
            for h in EVAL_H:
                raw_ids=np.flatnonzero(cache.h==h)
                if not len(raw_ids):continue
                key=cache.indices[raw_ids][:,[0,2]].astype(np.int64);key=key[:,0]*65536+key[:,1];ix=np.searchsorted(clean_keys,key);assert (ix<len(clean_keys)).all() and np.array_equal(clean_keys[ix],key)
                for name,ids in [('clean_endpoint',clean_ids[ix]),('raw',raw_ids)]:
                    r=evaluate(net,cache,ids,device,a);paired.append(dict(mode=mode,split=split,horizon=h,representation=name,**r))
        del net
    if sha(a.checkpoint)!=wh:raise RuntimeError('World checkpoint changed')
    write_csv(a.output_dir/'metrics.csv',rows);write_csv(a.output_dir/'paired_metrics.csv',paired);(a.output_dir/'summary.json').write_text(json.dumps(dict(world_hash=wh,checkpoint_unchanged=True,metrics=rows,paired_metrics=paired),indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(16,8));keys=['robot_accuracy','static_iou','dynamic_iou','direction_accuracy','motion_accuracy','count_accuracy','geometry_exact','joint_exact']
    for ax,k in zip(axes.flat,keys):
        for mode in modes:
            rr=[r for r in rows if r['mode']==mode and r['split']=='test'];ax.plot([r['horizon'] for r in rr],[r[k] for r in rr],marker='o',label=mode)
        ax.set(title=k,xlabel='Horizon (0=clean)',ylim=(0,1.02));ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(a.output_dir/'comparison.png',dpi=150);plt.close(fig);print('Physical decoder training complete | JEPA checkpoint unchanged',flush=True)
if __name__=='__main__':main()
