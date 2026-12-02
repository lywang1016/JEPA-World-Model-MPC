"""Visual-history datasets and offline navigation benchmark states."""
import numpy as np
import torch
from torch.utils.data import Dataset
from generate_dataset import decode_objects



class TransitionDataset(Dataset):
    """Valid one-step history pairs, including terminal targets but never padding.

    Returns current [T,1,32,32] uint8, action int64, future [T,1,32,32] uint8.
    The first root is at or after task_start_index. Longer histories may start later.
    """
    def __init__(self, path, history_frames=3):
        if history_frames < 1:
            raise ValueError('history_frames must be positive')
        self.history_frames = history_frames
        with np.load(path, allow_pickle=False) as d:
            self.observations = d['observations']
            self.actions = d['actions']
            vf = d['valid_frames'].astype(bool)
            vt = d['valid_transitions'].astype(bool)
            starts = d['task_start_index'].astype(np.int64)
            ends = d['terminal_types']
        n, s = self.actions.shape
        if self.observations.shape != (n,s+1,1,32,32) or self.observations.dtype != np.uint8:
            raise ValueError('Expected uint8 observations [N,S+1,1,32,32]')
        if vf.shape != (n,s+1) or vt.shape != (n,s) or ends.shape != (n,s) or starts.shape != (n,):
            raise ValueError('Invalid mask or task_start_index shapes')
        if not np.all((self.actions[vt] >= 0) & (self.actions[vt] < 5)):
            raise ValueError('Valid actions must be in [0,4]')
        # A root at t uses frames t-T+1 .. t+1 and transitions t-T+1 .. t.
        mask = vt & (np.arange(s)[None,:] >= np.maximum(starts[:,None],history_frames-1))
        # Any earlier terminal disqualifies a root; terminal at t itself is allowed.
        past_terminal = np.cumsum((ends > 0) & vt, axis=1)
        mask &= (past_terminal - ((ends > 0) & vt)) == 0
        for offset in range(history_frames+1):
            # offsets relative to t+1, so offset=0 checks the target frame.
            indices = np.arange(s)+1-offset
            mask &= (indices[None,:] >= 0) & vf[:,np.maximum(indices,0)]
        for offset in range(1,history_frames):
            indices = np.arange(s)-offset
            mask &= (indices[None,:] >= 0) & vt[:,np.maximum(indices,0)]
        self.indices = np.argwhere(mask)
        if len(self.indices)==0:
            raise ValueError(f'No valid history pairs: {path}')
        self.terminal_pairs = int(np.count_nonzero(mask & (ends > 0)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        e,t = self.indices[index]
        start = t-self.history_frames+1
        return (torch.from_numpy(self.observations[e,start:t+1]),
                torch.tensor(int(self.actions[e,t]),dtype=torch.long),
                torch.from_numpy(self.observations[e,start+1:t+2]))


class RolloutDataset:
    def __init__(self,path,horizon=10,audit=False):
        ds=TransitionDataset(path,3)
        self.obs,self.actions=ds.observations,ds.actions
        self.roots=ds.indices.astype(np.int32);self.horizon=horizon;self.terminal_pairs=ds.terminal_pairs;del ds
        with np.load(path,allow_pickle=False) as f:
            vt=f['valid_transitions'].astype(bool);vf=f['valid_frames'].astype(bool);ends=f['terminal_types']
            self.col=f['collision_types'] if audit else None;self.ev=f['dynamic_events'] if audit else None
        self.remaining=np.zeros(vt.shape,np.int16)
        for t in range(vt.shape[1]-1,-1,-1):
            nxt=self.remaining[:,t+1] if t+1<vt.shape[1] else 0
            self.remaining[:,t]=np.where(vt[:,t]&vf[:,t]&vf[:,t+1],1+np.where(ends[:,t]>0,0,nxt),0)
        assert (self.remaining[self.roots[:,0],self.roots[:,1]]>0).all()
    def __len__(self):return len(self.roots)
    def counts(self):
        n=self.remaining[self.roots[:,0],self.roots[:,1]];return {h:int((n>=h).sum()) for h in (1,3,5,10)}
    def batch(self,ids,device):
        e,t=self.roots[ids].T;H=self.horizon;L=np.minimum(self.remaining[e,t],H)
        mask=np.arange(H)[None,:]<L[:,None]
        idx=np.minimum(t[:,None]+np.arange(-2,H+1),t[:,None]+L[:,None]);frames=self.obs[e[:,None],idx]
        ai=np.minimum(t[:,None]+np.arange(H),self.actions.shape[1]-1)
        act=np.where(mask,self.actions[e[:,None],ai],4).astype(np.int64)
        result=[torch.from_numpy(x).to(device) for x in (frames,act,mask)]
        if self.col is not None:result.extend(torch.from_numpy(x).to(device) for x in (np.where(mask,self.col[e[:,None],ai],0),np.where(mask[:,:,None],self.ev[e[:,None],ai],-1)))
        return result


def histories(frames):return frames.unfold(1,3,1).movedim(-1,2)


def map_cells(mask):return frozenset((int(x),int(y)) for y,x in np.argwhere(mask))


def sample_roots(d,seed,pairs,limit):
    rng=np.random.default_rng(seed);ep=np.arange(len(d['lengths']))
    if limit and limit<len(ep):ep=np.sort(rng.choice(ep,limit,replace=False))
    roots=[]
    for e in ep:
        ts=np.arange(int(d['task_start_index'][e]),int(d['lengths'][e]))
        ts=ts[d['valid_transitions'][e,ts]]
        if len(ts):roots.extend((int(e),int(t)) for t in sorted(rng.choice(ts,min(pairs,len(ts)),replace=False)))
    if not roots:raise ValueError('No valid roots')
    return np.asarray(roots,np.int32)


class NavigationDataset:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:self.d={k:f[k] for k in ('observations','lengths','task_start_index','valid_transitions','positions','dynamic_masks','dynamic_directions','dynamic_count','static_maps','map_ids','actions','collision_types')}
        self.st=[map_cells(m) for m in self.d['static_maps']]
    def state(self,e,t):
        d=self.d;return self.st[int(d['map_ids'][e])],decode_objects(d,int(e),int(t)),tuple(map(int,d['positions'][e,t])),d['observations'][e,t-2:t+1].copy()
    def roots(self,seed,limit):
        return sample_roots(self.d,seed,1,limit)
