#!/usr/bin/env python3
"""World model evaluation: frozen JEPA + existing appearance head; NO training.
Independent test, raw/teacher-forced/persistence comparisons, matched H20 cohort,
full one-step event audit, motion and action counterfactuals. No decoder feedback.
Edge collision uses a visual occupancy-swap proxy, not instance correspondence.
"""
import argparse, hashlib, json, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from data import RolloutDataset, histories
from models import load_model
from train_jepa import patches
from generate_dataset import (CELLS, DELTA, OPP, shift, connected,
    update_dynamic, render, collision, robot_move, decode_objects, ACTIONS)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()


def write(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def div(a,b): return float(a/b) if b else None


def map_cells(mask): return frozenset((int(x),int(y)) for y,x in np.argwhere(mask))


def masks(pix):
    # [B,64,16] class pixels, exact footprint at 4x4 cell granularity.
    return tuple((pix==c).any(-1) for c in (3,1,2)) # robot, static, dynamic


def visual_collision(previous,current):
    """Vertex exact given correct masks; edge is a union-mask swap proxy.
    No object identities or true directions used. Unknown if robot ambiguous.
    """
    r0,_,d0=masks(previous);r1,_,d1=masks(current)
    valid=(r0.sum(-1)==1)&(r1.sum(-1)==1)
    vertex=(r1&d1).any(-1)
    swap=(r0&d1).any(-1)&(r1&d0).any(-1)&~(r0&r1).any(-1)
    return torch.where(valid,torch.where(vertex,1,torch.where(swap,2,0)), -1)


def visual_stats(pred,truth,previous=None,collision_gt=None):
    r,s,d=masks(pred);rt,st,dt=masks(truth)
    r_ok=(r==rt).all(-1);s_ok=(s==st).all(-1);d_ok=(d==dt).all(-1)
    out={'robot_correct':r_ok,'robot_valid':r.sum(-1)==1,'static_exact':s_ok,
         'dynamic_exact':d_ok,'joint_exact':r_ok&s_ok&d_ok,
         'pixel_correct':(pred==truth).sum((-1,-2)), 'pixel_exact':(pred==truth).all(-1).all(-1)}
    for k,p,t in [('static',s,st),('dynamic',d,dt)]:
        out.update({k+'_inter':(p&t).sum(-1),k+'_union':(p|t).sum(-1),k+'_pred':p.sum(-1),k+'_gt':t.sum(-1)})
    if previous is not None:
        c=visual_collision(previous,pred);g=collision_gt
        out['collision_unknown']=c<0
        for name,pc,gc in [('collision',c>0,g>0),('vertex',c==1,g==1),('edge',c==2,g==2)]:
            out.update({name+'_tp':pc&gc,name+'_fp':pc&~gc,name+'_fn':~pc&gc,name+'_tn':~pc&~gc})
        out['collision_type_correct']=c==g
    return out


class Metrics:
    def __init__(self): self.keys=None;self.sums=None
    def add(self,stats,select):
        keys=['n',*stats];v=torch.stack([torch.ones_like(select),*stats.values()],dim=1).float()
        # Reduce on device; avoid one CUDA synchronization for every individual metric.
        part=(v*select[:,None]).sum(0).double()
        if self.sums is None:self.keys=keys;self.sums=part
        else:
            assert self.keys==keys
            self.sums+=part
    def row(self,**meta):
        s=defaultdict(float,zip(self.keys,self.sums.cpu().tolist()));n=int(s['n']);r=dict(**meta,n=n)
        for k in ('robot_correct','robot_valid','static_exact','dynamic_exact','joint_exact','pixel_exact','prefix_joint_exact','prefix_dynamic_exact','collision_unknown','collision_type_correct','mse','persistence_mse','latest_mse','dynamic_mse'):
            if k in s:r[k]=div(s[k],n)
        r['pixel_accuracy']=div(s['pixel_correct'],1024*n)
        for k in ('static','dynamic'):
            r[k+'_iou']=div(s[k+'_inter'],s[k+'_union']);r[k+'_precision']=div(s[k+'_inter'],s[k+'_pred']);r[k+'_recall']=div(s[k+'_inter'],s[k+'_gt'])
        for k in ('collision','vertex','edge'):
            if k+'_tp' not in s:continue
            tp,fp,fn,tn=(int(s[k+'_'+v]) for v in ('tp','fp','fn','tn'))
            r.update({k+'_tp':tp,k+'_fp':fp,k+'_fn':fn,k+'_tn':tn,k+'_precision':div(tp,tp+fp),k+'_recall':div(tp,tp+fn),k+'_f1':div(2*tp,2*tp+fp+fn)})
        return r


class Eval:
    def __init__(self,model,device,bf16,batch):
        self.m=model;self.device=device;self.bf16=bf16;self.batch=batch
    def enc(self,x,target=False):
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.bf16):
            return (self.m.target_encoder if target else self.m.online_encoder)(x).float()
    def pred(self,z,a):
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.bf16):return self.m.predictor(z,a).float()
    def pix(self,z):
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.bf16):return self.m.appearance(z[:,-1]).argmax(-1)


def mse_stats(z,t,root,previous,truth):
    e=(z-t).square().mean(-1) # [B,3,64]
    dm=(previous==2).any(-1)|(truth==2).any(-1)
    return dict(mse=e.mean((1,2)),latest_mse=e[:,-1].mean(-1),
                persistence_mse=(root-t).square().mean((1,2,3)),
                dynamic_mse=(e[:,-1]*dm).sum(-1)/dm.sum(-1).clamp_min(1))


@torch.inference_mode()
def rollout(ev,ds,ids,H,cohort,teacher=True,examples=False):
    ds.horizon=H;metrics=defaultdict(Metrics);event_metrics=defaultdict(Metrics);sample=None
    for offset in range(0,len(ids),ev.batch):
        chosen=ids[offset:offset+ev.batch];frames,act,valid,col,events=ds.batch(chosen,ev.device)
        w=histories(frames);p=patches(frames);root=ev.enc(w[:,0]);z=root
        root_t=ev.enc(w[:,0],target=True);prior=p[:,2];raw_prev=prior;pers=prior
        prefix_joint=torch.ones(len(z),dtype=torch.bool,device=ev.device);prefix_dyn=prefix_joint.clone()
        full=valid[:,-1];all_rows=torch.ones(len(z),dtype=torch.bool,device=ev.device)
        clean=ev.pix(root);cs=visual_stats(clean,prior)
        for group,select in [('available',all_rows),(f'matched_H{H}',full)]:metrics[group,'clean',0].add(cs,select)
        if examples and sample is None and full.any():
            j=int(full.nonzero()[0,0]);sample={'root_id':int(chosen[j]),'truth':[prior[j].cpu().numpy()],'raw':[clean[j].cpu().numpy()],'teacher':[clean[j].cpu().numpy()]}
        else:j=None
        for h in range(1,H+1):
            if not valid[:,h-1].any():break
            truth=p[:,h+2];last=p[:,h+1];g=col[:,h-1];target=ev.enc(w[:,h],target=True)
            z=ev.pred(z,act[:,h-1]);raw=ev.pix(z)
            variants=[('raw',raw,raw_prev,z),('persistence',pers,pers,root_t)]
            if teacher:
                tz=z if h==1 else ev.pred(ev.enc(w[:,h-1]),act[:,h-1]);tf=ev.pix(tz);variants.append(('teacher_forced',tf,last,tz))
            # Check overlap reconstruction from raw structured latent is not used in feedback.
            for mode,pred,prev,lat in variants:
                stats=visual_stats(pred,truth,prev,g);stats.update(mse_stats(lat,target,root_t,last,truth))
                if mode=='raw':
                    prefix_joint &= stats['joint_exact'];prefix_dyn &= stats['dynamic_exact']
                    stats.update(prefix_joint_exact=prefix_joint.clone(),prefix_dynamic_exact=prefix_dyn.clone())
                for group,select in [('available',valid[:,h-1]),(f'matched_H{H}',full)]:metrics[group,mode,h].add(stats,select)
                if mode=='raw':
                    em=events[:,h-1];groups={'all':torch.ones_like(g,dtype=torch.bool),'collision':g>0,'vertex':g==1,'edge':g==2,'bounce':(em==1).any(-1),'stop':(em==2).any(-1),'conflict':(em==3).any(-1),'normal':(g==0)&~(em>0).any(-1)}
                    for name,select in groups.items():event_metrics[name,h].add(stats,select&valid[:,h-1])
            if j is not None and sample is not None:
                sample['truth'].append(truth[j].cpu().numpy());sample['raw'].append(raw[j].cpu().numpy());sample['teacher'].append((tf if teacher else raw)[j].cpu().numpy())
            raw_prev=raw
        if offset==0 or (offset//ev.batch)%50==0:print(f'{cohort}: {min(offset+ev.batch,len(ids)):,}/{len(ids):,} roots',flush=True)
    rows=[m.row(cohort=cohort,group=g,mode=mode,horizon=h) for (g,mode,h),m in metrics.items()]
    erows=[m.row(cohort=cohort,event=e,horizon=h) for (e,h),m in event_metrics.items()]
    return rows,erows,sample


def counterfactuals(path,n,seed):
    """Matched, collision-free simulated histories with one moving obstacle.
    Change heading only (identical current image); compare one-cell robot displacement
    and a one-cell static obstacle extension, all else held fixed. No fake time reversal."""
    rng=np.random.default_rng(seed)
    with np.load(path,allow_pickle=False) as f:maps=f['static_maps'];instances=f['static_instances']
    cells=set(CELLS);samples=[];meta=[];seen=set();order=rng.permutation(len(maps))
    for attempt in range(max(100,n*50)):
        if len(samples)>=n:break
        m=int(order[attempt%len(order)]);static=map_cells(maps[m]);d=int(rng.choice([1,3]));dx,dy=DELTA[d];g0=CELLS[int(rng.integers(64))];size=int(rng.integers(1,3))
        g=frozenset([g0]) if size==1 else frozenset([g0,(g0[0]+int(d==1),g0[1]+int(d==3))]) # transverse two-cell shape
        track=set().union(*(shift(g,(dx*k,dy*k)) for k in range(-2,3)))
        if not track<=cells-static:continue
        safe=sorted(cells-static-track);rp=[(p,q) for p in safe for dd in DELTA[:4] if (q:=(p[0]+dd[0],p[1]+dd[1])) in safe]
        if not rp:continue
        r,r2=rp[int(rng.integers(len(rp)))];add=[]
        for label in range(1,int(instances[m].max())+1):
            group=map_cells(instances[m]==label)
            if len(group)>=4:continue
            for p in sorted(set().union(*(shift(group,v) for v in DELTA[:4])) & (cells-static-track-{r,r2})):
                if connected(cells-static-{p}):add.append(p)
        if not add:continue
        s2=static|{add[int(rng.integers(len(add))) ]};key=(m,tuple(sorted(g)),d,r,r2,tuple(sorted(s2-static)))
        if key in seen:continue
        seen.add(key)
        def trajectory(st,heading,robot):
            vx,vy=DELTA[heading];ob=((shift(g,(-2*vx,-2*vy)),heading),);frames=[render(st,ob,robot)]
            for _ in range(3):
                new,ds,_=update_dynamic(st,ob);assert collision(robot,robot,ob,new,ds)==0;ob=new;frames.append(render(st,ob,robot))
            return np.stack(frames)
        a,b,c,e=trajectory(static,d,r),trajectory(static,OPP[d],r),trajectory(static,d,r2),trajectory(s2,d,r)
        assert np.array_equal(a[2],b[2]) and not np.array_equal(a[3],b[3]);assert not np.array_equal(a[:3],b[:3])
        samples.append(np.stack((a,b,c,e)));meta.append(dict(map_id=m,size=size,direction=d,robot_x=r[0],robot_y=r[1],robot_control_x=r2[0],robot_control_y=r2[1],added_static_x=next(iter(s2-static))[0],added_static_y=next(iter(s2-static))[1]))
    if not samples:raise RuntimeError('No valid counterfactuals; use more test maps.')
    return np.stack(samples),meta


@torch.inference_mode()
def motion_cf(ev,path,n,seed,out):
    x,meta=counterfactuals(path,n,seed+500);rows=[]
    for i in range(0,len(x),ev.batch):
        v=torch.from_numpy(x[i:i+ev.batch]).to(ev.device);b=len(v)
        z=ev.enc(v[:,:,:3].reshape(-1,3,1,32,32)).reshape(b,4,*ev.m.online_encoder.latent_shape)
        p=ev.pred(z[:,:2].reshape(-1,*z.shape[2:]),torch.full((b*2,),4,device=ev.device,dtype=torch.long))
        target=ev.enc(v[:,:2,1:].reshape(-1,3,1,32,32),target=True).reshape(b,2,-1)
        pv=p.reshape(b,2,-1);dist=(pv[:,:,None]-target[:,None,:]).square().mean(-1)
        true=torch.stack((dist[:,0,0],dist[:,1,1]),1);wrong=torch.stack((dist[:,0,1],dist[:,1,0]),1)
        pd=pv[:,0]-pv[:,1];td=target[:,0]-target[:,1]
        predpix=ev.pix(p).reshape(b,2,64,16);truth=patches(v[:,:2,3].reshape(b*2,1,1,32,32))[:,0].reshape(b,2,64,16)
        occ=(predpix==2).any(-1);gt=(truth==2).any(-1)
        exact=(occ==gt).all(-1);inter=(occ&gt).sum(-1);union=(occ|gt).sum(-1)
        sens=(z[:,1:]-z[:,:1]).square().flatten(2).mean(-1)
        for j in range(b):
            rows.append(dict(**meta[i+j],true_mse=float(true[j].mean()),wrong_mse=float(wrong[j].mean()),correct_queries=int((true[j]<wrong[j]).sum()),ties=int((true[j]==wrong[j]).sum()),both_correct=bool((true[j]<wrong[j]).all()),pair_assignment_correct=bool(true[j].sum()<wrong[j].sum()),pred_motion_distance=float(pd[j].square().mean()),target_motion_distance=float(td[j].square().mean()),delta_cosine=float(F.cosine_similarity(pd[j:j+1],td[j:j+1],dim=-1)[0]),motion_mse=float(sens[j,0]),robot_mse=float(sens[j,1]),static_mse=float(sens[j,2]),visual_correct_queries=int(exact[j].sum()),visual_both_correct=bool(exact[j].all()),visual_distinct=bool((occ[j,0]!=occ[j,1]).any()),visual_inter=int(inter[j].sum()),visual_union=int(union[j].sum())))
    write(out/'motion_counterfactual_cases.csv',rows);n=len(rows)
    s=dict(n=n,correct_target_rate=sum(r['correct_queries'] for r in rows)/(2*n),tie_rate=sum(r['ties'] for r in rows)/(2*n),both_correct_rate=float(np.mean([r['both_correct'] for r in rows])),pair_assignment_accuracy=float(np.mean([r['pair_assignment_correct'] for r in rows])),visual_exact_rate=sum(r['visual_correct_queries'] for r in rows)/(2*n),visual_both_correct_rate=float(np.mean([r['visual_both_correct'] for r in rows])),visual_distinct_rate=float(np.mean([r['visual_distinct'] for r in rows])),visual_dynamic_iou=div(sum(r['visual_inter'] for r in rows),sum(r['visual_union'] for r in rows)),**{k:float(np.mean([r[k] for r in rows])) for k in ('true_mse','wrong_mse','pred_motion_distance','target_motion_distance','delta_cosine','motion_mse','robot_mse','static_mse')})
    s['pred_target_distance_ratio']=div(s['pred_motion_distance'],s['target_motion_distance']);s['motion_over_robot']=div(s['motion_mse'],s['robot_mse']);s['motion_over_static']=div(s['motion_mse'],s['static_mse'])
    print('Motion counterfactual:',json.dumps(s),flush=True);return s


@torch.inference_mode()
def action_cf(ev,ds,path,ids,out):
    # Simulator used solely to label alternative actions, never fed to Predictor.
    with np.load(path,allow_pickle=False) as f:
        d={k:f[k] for k in ('static_maps','map_ids','positions','dynamic_count','dynamic_masks','dynamic_directions')}
    metrics=defaultdict(Metrics);rows=[];total=0;all_robot=all_dynamic=consistent=0;ref_collision=Metrics()
    for offset in range(0,len(ids),ev.batch):
        chosen=ids[offset:offset+ev.batch];e,t=ds.roots[chosen].T
        x=torch.from_numpy(ds.obs[e[:,None],t[:,None]+np.arange(-2,1)]).to(ev.device);b=len(x);future=[];cols=[]
        for ep,ti in zip(e,t):
            st=map_cells(d['static_maps'][d['map_ids'][ep]]);ob=decode_objects(d,int(ep),int(ti));new,delta,_=update_dynamic(st,ob);r=tuple(map(int,d['positions'][ep,ti]));fr=[];cs=[]
            for a in range(5):
                q,_=robot_move(r,a,st);fr.append(render(st,new,q));cs.append(collision(r,q,ob,new,delta))
            logged=int(ds.actions[ep,ti]);assert np.array_equal(fr[logged],ds.obs[ep,ti+1]) and cs[logged]==ds.col[ep,ti], 'Simulator/data mismatch'
            future.append(fr);cols.append(cs)
        future=torch.from_numpy(np.asarray(future)).to(ev.device);g=torch.from_numpy(np.asarray(cols)).to(ev.device)
        truth=patches(future.reshape(b*5,1,1,32,32))[:,0];prior=patches(x)[:,-1].repeat_interleave(5,0)
        z=ev.enc(x);p=ev.pred(z.repeat_interleave(5,0),torch.arange(5,device=ev.device).repeat(b));pix=ev.pix(p)
        st=visual_stats(pix,truth,prior,g.flatten());sel=torch.ones(b*5,dtype=torch.bool,device=ev.device)
        metrics['all'].add(st,sel)
        for a,name in enumerate(ACTIONS):metrics[name].add(st,torch.arange(b*5,device=ev.device)%5==a)
        # Compare the visual edge proxy with oracle image masks to expose intrinsic ambiguities.
        ref_collision.add(visual_stats(truth,truth,prior,g.flatten()),sel)
        dm=(pix==2).any(-1).reshape(b,5,64);ok=(dm==dm[:,:1]).all((1,2))
        all_robot+=int(st['robot_correct'].reshape(b,5).all(1).sum());all_dynamic+=int(st['dynamic_exact'].reshape(b,5).all(1).sum());consistent+=int(ok.sum());total+=b
    rows=[m.row(action=a) for a,m in metrics.items()];write(out/'action_counterfactual.csv',rows)
    result=dict(n_roots=total,n_transitions=total*5,all_five_robot_exact=div(all_robot,total),all_five_dynamic_exact=div(all_dynamic,total),dynamic_action_invariance=div(consistent,total),oracle_visual_collision_proxy=ref_collision.row(action='oracle_visual'),metrics=rows)
    print('Action counterfactual:',json.dumps({k:v for k,v in result.items() if k not in ('metrics','oracle_visual_collision_proxy')}),flush=True);return result


def image_array(p):return p.reshape(8,8,4,4).transpose(0,2,1,3).reshape(32,32)*85


def plot(out,rows,sample):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    matched=next((r['group'] for r in rows if r['cohort']=='rollout' and r['group'].startswith('matched_')), 'matched_H20')
    for ax,key in zip(axes.flat,('dynamic_iou','robot_correct','joint_exact','mse')):
        for mode in ('raw','teacher_forced','persistence'):
            for group,ls in [('available','-'),(matched,'--')]:
                r=sorted([r for r in rows if r['cohort']=='rollout' and r['mode']==mode and r['group']==group and r.get(key) is not None],key=lambda r:r['horizon'])
                if r:ax.plot([v['horizon'] for v in r],[v[key] for v in r],ls,label=mode+' '+group)
        ax.set_title(key);ax.set_xlabel('horizon');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'evaluation.png',dpi=150);plt.close(fig)
    if sample:
        hs=[h for h in (0,1,3,5,10,20) if h<len(sample['truth'])];fig,axes=plt.subplots(3,len(hs),figsize=(2*len(hs),6),squeeze=False)
        for i,mode in enumerate(('truth','raw','teacher')):
            for j,h in enumerate(hs):
                axes[i,j].imshow(image_array(sample[mode][h]),cmap='gray',vmin=0,vmax=255);axes[i,j].set_title(f'{mode} H{h}');axes[i,j].axis('off')
        fig.tight_layout();fig.savefig(out/'rollout_example.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--world-model',type=Path,default=Path('runs/jepa/best_motion.pt'));p.add_argument('--output-dir',type=Path,default=Path('runs/jepa_evaluation'));p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--horizon',type=int,default=20);p.add_argument('--test-samples',type=int,default=8192,help='0 = all valid test roots');p.add_argument('--counterfactual-samples',type=int,default=2048);p.add_argument('--action-samples',type=int,default=2048);p.add_argument('--seed',type=int,default=42);p.add_argument('--skip-full-h1',action='store_true');p.add_argument('--no-amp',action='store_true');a=p.parse_args()
    if min(a.batch_size,a.horizon,a.counterfactual_samples,a.action_samples)<1 or a.test_samples<0:p.error('Invalid counts')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);world_hash=sha(a.world_model);model,ck=load_model(a.world_model,device);model.requires_grad_(False).eval()
    if ck['config'].get('appearance_weight',0)<=0:raise ValueError('Requires a checkpoint with trained appearance head')
    epoch=ck['epoch'];del ck;versions=[v._version for v in model.parameters()];bf16=device.type=='cuda' and torch.cuda.is_bf16_supported() and not a.no_amp
    ev=Eval(model,device,bf16,a.batch_size);path=a.data_dir/'test.npz';ds=RolloutDataset(path,a.horizon,True)
    rng=np.random.default_rng(a.seed+1);ids=rng.permutation(len(ds))[:a.test_samples or len(ds)];np.save(out/'test_root_ids.npy',ids)
    print(f'Frozen JEPA epoch {epoch} | SHA256 {world_hash} | BF16={bf16} | test roots {len(ds):,} | sampled {len(ids):,}',flush=True)
    rows,events,sample=rollout(ev,ds,ids,a.horizon,'rollout',True,True)
    write(out/'horizon_metrics.csv',rows);write(out/'event_metrics.csv',events)
    if not a.skip_full_h1:
        h1,e1,_=rollout(ev,ds,np.arange(len(ds)),1,'full_h1',False,False)
        rows+=h1;events+=e1;write(out/'horizon_metrics.csv',rows);write(out/'event_metrics.csv',events)
    motion=motion_cf(ev,path,a.counterfactual_samples,a.seed,out);actids=np.random.default_rng(a.seed+2).permutation(len(ds))[:a.action_samples];act=action_cf(ev,ds,path,actids,out)
    assert versions==[v._version for v in model.parameters()] and sha(a.world_model)==world_hash
    for r in rows:
        if r['group']=='available' and r['mode'] in ('clean','raw','teacher_forced') and r['horizon'] in (0,1,3,5,10,20):
            print(f"{r['cohort']} {r['mode']} H{r['horizon']} n={r['n']} | dynamic IoU={r['dynamic_iou']} | robot exact={r['robot_correct']} | joint={r['joint_exact']}",flush=True)
    plot(out,rows,sample)
    result=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},checkpoint_epoch=epoch,world_hash=world_hash,checkpoint_unchanged=True,trainable=False,dynamic_mse_note='Mean per-example latest-layer MSE over union of true dynamic cells at previous/current time; different reduction from training metric.',edge_collision_note='Visual union-mask swap proxy; may disagree with instance-level swept collision. Unknown robot masks counted as missed detections for true collision. No new network trained.',horizons=rows,events=events,motion_counterfactual=motion,action_counterfactual=act)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(f'JEPA evaluation complete | frozen checkpoints unchanged | {out}',flush=True)

if __name__=='__main__':main()
