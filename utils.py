"""Shared training, serialization and timing utilities."""
import csv
import hashlib
import json
import numpy as np
import torch



def epoch_ids(n,count,epoch,seed):
    offset=(epoch-1)*count;parts=[];left=count
    while left:
        cycle,start=divmod(offset,n);order=np.random.default_rng(np.random.SeedSequence([seed,cycle])).permutation(n)
        take=min(left,n-start);parts.append(order[start:start+take]);left-=take;offset+=take
    return np.concatenate(parts)


def amp(device,cfg):return torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=cfg['amp'])


def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def read_tasks(path,split,limit=0):
    with open(path,newline='') as f:rows=list(csv.DictReader(f))
    out=[];counts={}
    for t in rows:
        if t['split']!=split:continue
        c=t['category'];counts[c]=counts.get(c,0)+1
        if limit and counts[c]>limit:continue
        out.append(dict(split=split,category=c,**{k:int(t[k]) for k in ('task_id','episode','t','goal','optimal_steps')}))
    if not out or len({t['task_id'] for t in out})!=len(out):raise ValueError('No tasks or duplicate task IDs')
    return out


def atomic_json(path,data):
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(data,indent=2));p.replace(path)
