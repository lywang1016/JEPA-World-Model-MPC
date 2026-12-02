"""Evaluation-only task selection and exact ground-truth oracles. Never called by MPC."""
import argparse
import heapq
from pathlib import Path
from collections import defaultdict
import numpy as np
from generate_dataset import update_dynamic, robot_move, robot_table, safe_edges, schedule
from data import NavigationDataset
from utils import write_csv

XY=np.array([(i%8,i//8) for i in range(64)],np.int16)
MAN=np.abs(XY[:,None]-XY[None,:]).sum(-1)
CLASSES=('direct','detour','forced_away','wait_required')



def cell(p):return int(p[1])*8+int(p[0])


def oracle_actions(st,ob,r,H):
    """OFFLINE AUDIT ONLY. Earliest safe arrival by first action up to H.
    Infinity means not found within H, not proven globally unreachable.
    """
    table=robot_table(st);states,ds,_=schedule(st,ob,H);dist=np.full((5,64),np.inf);cur=np.zeros((5,64),bool)
    edges=safe_edges(table,states[0],states[1],ds[0]);acts=np.flatnonzero(edges[r]);cur[acts,table[r,acts]]=True;dist[cur]=1
    for h in range(2,H+1):
        if not cur.any():break
        edges=safe_edges(table,states[h-1],states[h],ds[h-1]);nxt=np.zeros_like(cur)
        for a in range(5):nxt[a,table[cur[a,:,None]&edges]]=True
        cur=nxt;dist[cur&~np.isfinite(dist)]=h
    return dist


def xy(i): return tuple(map(int,XY[i]))


def exact_actions(st,ob,r,cap=512,fallback=64):
    """Exact shortest arrival by first action in the finite autonomous phase graph.
    If phase enumeration is capped, report finite-horizon results, NOT unreachable.
    """
    phase=[];delta=[];seen={};o=ob
    while o not in seen and len(phase)<cap:
        seen[o]=len(phase);phase.append(o);o,ds,_=update_dynamic(st,o);delta.append(ds)
    if o not in seen:return oracle_actions(st,ob,r,fallback),False
    nxt=np.arange(1,len(phase)+1);nxt[-1]=seen[o]
    table=robot_table(st);edges=[safe_edges(table,p,phase[nxt[i]],delta[i]) for i,p in enumerate(phase)]
    dist=np.full((5,64),np.inf);visited=np.zeros((len(phase),5,64),bool)
    a=np.flatnonzero(edges[0][r]);cur=np.zeros((5,64),bool);cur[a,table[r,a]]=True
    t=1;ph=int(nxt[0]);visited[ph]=cur;dist[cur]=1
    while cur.any():
        nxtcur=np.zeros_like(cur)
        for act in range(5):nxtcur[act,table[cur[act,:,None]&edges[ph]]]=True
        ph=int(nxt[ph]);t+=1;nxtcur &= ~visited[ph];visited[ph] |= nxtcur
        dist[nxtcur & ~np.isfinite(dist)]=t;cur=nxtcur
    return dist,True


def oracle(st,ob,r,cap,H):
    d,exact=exact_actions(st,ob,r,cap,H);best=d.min(0)
    free=np.ones(64,bool);free[[cell(p) for p in st]]=False;free[r]=False
    reachable=free&np.isfinite(best)&(best<=H)
    opt=(d==best[None,:])&reachable[None,:]
    next_r=np.array([cell(robot_move(xy(r),a,st)[0]) for a in range(5)])
    away=(MAN[next_r]>MAN[r][None,:]);forced=np.all(~opt|away,axis=0)&reachable
    wait=opt[4]&(opt.sum(0)==1)
    category=np.full(64,'excluded',dtype='<U20');category[reachable]='direct'
    category[reachable&(best>MAN[r])]='detour';category[forced]='forced_away';category[wait]='wait_required'
    category[free&~reachable]='not_found_H';category[free&~reachable&np.isfinite(best)]='beyond_H'
    if exact:category[free&~np.isfinite(best)]='unreachable_exact'
    return d,best,free,reachable,opt,category,exact


def weighted_oracle(st,ob,r,ac,cap=512):
    """Evaluation only: Dijkstra on exact finite dynamic phase graph."""
    phase=[];delta=[];seen={};o=ob
    while o not in seen and len(phase)<cap:
        seen[o]=len(phase);phase.append(o);o,ds,_=update_dynamic(st,o);delta.append(ds)
    if o not in seen:return None
    nxt=np.arange(1,len(phase)+1);nxt[-1]=seen[o];tab=robot_table(st);edges=[safe_edges(tab,p,phase[nxt[i]],delta[i]) for i,p in enumerate(phase)]
    d=np.full((len(phase),64),np.inf);d[0,r]=0.;q=[(0.,0,int(r))];best=np.full(64,np.inf)
    while q:
        c,k,p=heapq.heappop(q)
        if c!=d[k,p]:continue
        best[p]=min(best[p],c);nk=int(nxt[k])
        for a in np.flatnonzero(edges[k][p]):
            np_=int(tab[p,a]);nc=c+ac[a]
            if nc<d[nk,np_]:d[nk,np_]=nc;heapq.heappush(q,(nc,nk,np_))
    return best


def make_tasks(ds, split, seed=42, tasks_per_class=128, root_limit=0, phase_cap=512, oracle_horizon=64):
    """Match the original stratified cohort protocol, without loading a neural model."""
    pool=defaultdict(list)
    roots=ds.roots(seed+{'val':1,'test':2}[split],root_limit)
    for e,t in roots:
        st,ob,p,_=ds.state(e,t)
        _,best,_,reachable,_,cat,_=oracle(st,ob,cell(p),phase_cap,oracle_horizon)
        for cls in CLASSES:
            g=np.flatnonzero(reachable & (cat==cls))
            if len(g):pool[cls].append((int(e),int(t),g,best[g].astype(int)))
    rng=np.random.default_rng(seed+701);tasks=[]
    for cls in CLASSES:
        entries=pool[cls]
        for i in rng.permutation(len(entries))[:tasks_per_class]:
            e,t,gs,dd=entries[i];k=int(rng.integers(len(gs)))
            tasks.append(dict(split=split,task_id=len(tasks),category=cls,episode=e,t=t,goal=int(gs[k]),optimal_steps=int(dd[k])))
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('benchmarks/tasks.csv'))
    p.add_argument('--split',choices=('val','test','both'),default='both')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tasks-per-class',type=int,default=128)
    p.add_argument('--root-limit',type=int,default=0)
    p.add_argument('--phase-cap',type=int,default=512)
    p.add_argument('--oracle-horizon',type=int,default=64)
    a=p.parse_args()
    if min(a.tasks_per_class,a.phase_cap,a.oracle_horizon)<1 or a.root_limit<0:p.error('Invalid task selection parameters')
    tasks=[]
    for split in ('val','test') if a.split=='both' else (a.split,):
        ds=NavigationDataset(a.data_dir/(split+'.npz'))
        rows=make_tasks(ds,split,a.seed,a.tasks_per_class,a.root_limit,a.phase_cap,a.oracle_horizon)
        print(split, len(rows), {c:sum(t['category']==c for t in rows) for c in CLASSES}, flush=True)
        tasks.extend(rows)
        del ds
    if not tasks:raise RuntimeError('No reachable benchmark tasks')
    a.output.parent.mkdir(parents=True,exist_ok=True);write_csv(a.output,tasks)
    print('Saved',a.output)

if __name__=='__main__':main()
