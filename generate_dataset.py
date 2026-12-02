#!/usr/bin/env python3
"""Dynamic grid world: deterministic grid physics and independent data splits.
No optimal actions or BFS costs are used in the exploration trajectories.
Coordinates are (x,y); arrays use [y,x]. All data is uint8/int8 unless noted.
"""
from pathlib import Path
import argparse, json
from collections import Counter
import numpy as np

N=8; PIX=4; PAD=2
ACTIONS=('UP','DOWN','LEFT','RIGHT','WAIT')
DELTA=((0,-1),(0,1),(-1,0),(1,0),(0,0)); OPP=(1,0,3,2)
MOVE,WAIT,BOUNDARY,STATIC=range(4)
NORMAL,BOUNCE,STOP,CONFLICT=range(4)
NONE,VERTEX,EDGE=range(3)
ACTIVE,COLLISION,GOAL,TIMEOUT=range(4)
CELLS=tuple((x,y) for y in range(N) for x in range(N))

def inside(p): return 0<=p[0]<N and 0<=p[1]<N
def shift(cells,d): return frozenset((x+d[0],y+d[1]) for x,y in cells)
def occ(cells):
    m=np.zeros((N,N),np.uint8)
    for x,y in cells: m[y,x]=1
    return m

def connected(cells):
    if not cells:return False
    seen={next(iter(cells))}; todo=list(seen)
    while todo:
        x,y=todo.pop()
        for dx,dy in DELTA[:4]:
            p=(x+dx,y+dy)
            if p in cells and p not in seen:seen.add(p);todo.append(p)
    return seen==set(cells)

def pick(rng,seq): return seq[int(rng.integers(len(seq)))]
def static_map(rng):
    while True:
        groups=[]; used=set(); count=int(rng.integers(2,5))
        for _ in range(count):
            size=int(rng.integers(1,5)); free=set(CELLS)-used
            if not free:break
            g={pick(rng,sorted(free))}
            while len(g)<size:
                border=set().union(*(shift(g,d) for d in DELTA[:4])) & free - g
                if not border:break
                g.add(pick(rng,sorted(border)))
            if len(g)!=size:break
            groups.append(frozenset(g));used.update(g)
        if len(groups)==count and connected(set(CELLS)-used):return tuple(groups)

def static_cells(groups):return frozenset().union(*groups)

def sample_dynamic(rng,static):
    used=set(static); obs=[]
    for _ in range(int(rng.integers(1,3))):
        size=int(rng.integers(1,3)); free=set(CELLS)-used
        candidates=[frozenset((p,)) for p in sorted(free)] if size==1 else [frozenset((p,(p[0]+dx,p[1]+dy))) for p in sorted(free) for dx,dy in ((1,0),(0,1)) if (p[0]+dx,p[1]+dy) in free]
        if not candidates:return None
        g=pick(rng,candidates);obs.append((g,int(rng.integers(4))));used.update(g)
    return tuple(obs)

def update_dynamic(static,objects):
    """Snapshot semantics. No object may enter another's t footprint.
    One reversal per step maximum. Conflicting proposals reverse simultaneously;
    if the revised proposals still conflict, both stay. Keep reversed direction.
    Returns ((footprint,direction),...), actual deltas, event codes.
    """
    old=[g for g,d in objects]; dirs=[d for g,d in objects]; new=[]; rev=[]; events=[]
    def valid(i,g):return all(inside(p) for p in g) and not (g & static) and all(not(g & h) for j,h in enumerate(old) if i!=j)
    for i,g in enumerate(old):
        q=shift(g,DELTA[dirs[i]]);r=not valid(i,q)
        if r:
            dirs[i]=OPP[dirs[i]];q=shift(g,DELTA[dirs[i]])
        if not valid(i,q):q=g;event=STOP
        else:event=BOUNCE if r else NORMAL
        new.append(q);rev.append(r);events.append(event)
    # At most two objects by design; every proposal was checked against all old footprints.
    if len(old)==2 and new[0]&new[1]:
        for i in range(2):
            if not rev[i]:
                dirs[i]=OPP[dirs[i]]; rev[i]=True
                q=shift(old[i],DELTA[dirs[i]])
                new[i]=q if valid(i,q) else old[i]
            else:new[i]=old[i] # already reversed: do not reverse again
            events[i]=CONFLICT
        if new[0]&new[1]:new=old.copy()
    assert all(valid(i,g) for i,g in enumerate(new)) and (len(new)<2 or not(new[0]&new[1]))
    ds=tuple((0,0) if g==old[i] else DELTA[dirs[i]] for i,g in enumerate(new))
    return tuple(zip(new,dirs)),ds,tuple(events)

def robot_move(p,a,static):
    if a==4:return p,WAIT
    dx,dy=DELTA[a];q=(p[0]+dx,p[1]+dy)
    if not inside(q):return p,BOUNDARY
    if q in static:return p,STATIC
    return q,MOVE

def collision(p,q,old,new,ds):
    # Per-cell correspondence, not a test of old/new union membership alone.
    if any(q in g for g,d in new):return VERTEX
    if p!=q:
        for (g,_),(dx,dy) in zip(old,ds):
            if q in g and (q[0]+dx,q[1]+dy)==p:return EDGE
    return NONE

def render(static,objects,p):
    grid=occ(static)*85
    for g,d in objects:grid[occ(g).astype(bool)]=170
    im=np.repeat(np.repeat(grid,PIX,axis=0),PIX,axis=1)
    x,y=p;im[y*PIX:y*PIX+3,x*PIX:x*PIX+3]=255
    return im[None]

def schedule(static,objects,steps):
    states=[objects]; deltas=[]; events=[]
    for _ in range(steps):
        o,d,e=update_dynamic(static,states[-1]);states.append(o);deltas.append(d);events.append(e)
    return states,deltas,events

def robot_table(static):
    return np.array([[q[1]*N+q[0] for q,_ in (robot_move(p,a,static) for a in range(5))] for p in CELLS],np.int16)

def safe_edges(table,old,new,ds):
    """Mask [64,5] of collision-free transitions at one time layer."""
    mask=np.ones((64,5),bool)
    forbidden=[y*N+x for g,_ in new for x,y in g]
    mask &= ~np.isin(table,forbidden)
    for (g,_),(dx,dy) in zip(old,ds):
        if (dx,dy)==(0,0):continue
        for x,y in g:
            source=(y+dy)*N+x+dx; dest=y*N+x
            mask[source] &= table[source]!=dest
    return mask

def reachable(static,objects,start,horizon,table=None,precomputed=None):
    """Time-layer BFS. Return shortest safe arrival times for every cell (-1 unreachable).
    Only used for task acceptance / diagnostics, never action generation.
    """
    table=robot_table(static) if table is None else table
    states,ds,_=schedule(static,objects,horizon) if precomputed is None else precomputed
    first=np.full(64,-1,np.int16);cur=np.zeros(64,bool);idx=start[1]*N+start[0]
    if start in static or any(start in g for g,_ in objects):return first.reshape(N,N)
    first[idx]=0;cur[idx]=True
    for t in range(horizon):
        valid=safe_edges(table,states[t],states[t+1],ds[t]);ids=table[cur[:,None]&valid]
        if not ids.size:break
        cur[:]=False;cur[ids]=True;first[cur&(first<0)]=t+1
    return first.reshape(N,N)

def sample_episode(rng,groups,horizon,safe_policy,table):
    static=static_cells(groups)
    for attempt in range(200):
        objects=sample_dynamic(rng,static)
        if objects is None:continue
        start=pick(rng,sorted(set(CELLS)-static-frozenset().union(*(g for g,d in objects))))
        states,ds,events=schedule(static,objects,horizon+PAD)
        positions=[start];actions=[];robot_events=[];collisions=[];ends=[]
        # Two genuine prehistory steps, safe random actions; no repeated-frame padding.
        for t in range(PAD):
            p=positions[-1];opts=[a for a in range(5) if collision(p,robot_move(p,a,static)[0],states[t],states[t+1],ds[t])==NONE]
            if not opts:break
            a=pick(rng,opts);q,e=robot_move(p,a,static);positions.append(q);actions.append(a);robot_events.append(e);collisions.append(NONE);ends.append(ACTIVE)
        if len(actions)!=PAD:continue
        task_objects=states[PAD];task_start=positions[-1]
        times=reachable(static,task_objects,task_start,horizon,table,(states[PAD:],ds[PAD:],events[PAD:]))
        occupied=frozenset().union(*(g for g,d in task_objects))
        goals=[p for p in CELLS if p not in occupied and times[p[1],p[0]]>0]
        if not goals:continue
        goal=pick(rng,goals)
        for t in range(PAD,PAD+horizon):
            p=positions[-1]
            opts=[a for a in range(5) if collision(p,robot_move(p,a,static)[0],states[t],states[t+1],ds[t])==NONE] if safe_policy else list(range(5))
            a=pick(rng,opts or list(range(5)));q,e=robot_move(p,a,static);c=collision(p,q,states[t],states[t+1],ds[t])
            end=COLLISION if c else GOAL if q==goal else TIMEOUT if t==PAD+horizon-1 else ACTIVE
            positions.append(q);actions.append(a);robot_events.append(e);collisions.append(c);ends.append(end)
            if end:break
        L=len(actions)
        return dict(positions=positions,actions=actions,robot_events=robot_events,collisions=collisions,ends=ends,states=states[:L+1],deltas=ds[:L],dynamic_events=events[:L],goal=goal,optimal_steps=int(times[goal[1],goal[0]]),safe_policy=safe_policy,attempts=attempt+1)
    raise RuntimeError('Could not sample reachable task on map after 200 attempts')

def allocate(n,T):
    S=T+PAD; F=S+1
    def z(shape,dtype=np.uint8):return np.zeros(shape,dtype)
    def neg(shape):return np.full(shape,-1,np.int8)
    return dict(observations=z((n,F,1,32,32)),positions=neg((n,F,2)),actions=neg((n,S)),valid_frames=z((n,F),bool),valid_transitions=z((n,S),bool),robot_events=neg((n,S)),collision_types=neg((n,S)),terminal_types=neg((n,S)),dynamic_masks=z((n,F,2,N,N)),dynamic_directions=neg((n,F,2)),dynamic_deltas=neg((n,S,2,2)),dynamic_events=neg((n,S,2)),dynamic_count=z(n),dynamic_sizes=z((n,2)),map_ids=z(n,np.int32),goals=neg((n,2)),optimal_steps=z(n,np.int16),lengths=z(n,np.int16),safe_policy=z(n,bool),task_start_index=z(n)+PAD)

def store(data,i,e,groups,mapid):
    L=len(e['actions']);static=static_cells(groups);n=len(e['states'][0]);data['map_ids'][i]=mapid;data['lengths'][i]=L;data['valid_frames'][i,:L+1]=True;data['valid_transitions'][i,:L]=True;data['positions'][i,:L+1]=e['positions'];data['actions'][i,:L]=e['actions'];data['robot_events'][i,:L]=e['robot_events'];data['collision_types'][i,:L]=e['collisions'];data['terminal_types'][i,:L]=e['ends'];data['goals'][i]=e['goal'];data['optimal_steps'][i]=e['optimal_steps'];data['safe_policy'][i]=e['safe_policy'];data['dynamic_count'][i]=n;data['dynamic_sizes'][i,:n]=[len(g) for g,_ in e['states'][0]]
    for t,(objects,p) in enumerate(zip(e['states'],e['positions'])):
        data['observations'][i,t]=render(static,objects,p)
        for j,(g,d) in enumerate(objects):data['dynamic_masks'][i,t,j]=occ(g);data['dynamic_directions'][i,t,j]=d
    data['dynamic_deltas'][i,:L,:n]=e['deltas'];data['dynamic_events'][i,:L,:n]=e['dynamic_events']

def generate(rng,split,nmaps,episodes,horizon,safe_fraction,seen,out):
    n=nmaps*episodes;data=allocate(n,horizon);maps=[];instances=[];attempts=0
    for m in range(nmaps):
        while True:
            groups=static_map(rng); mask=occ(static_cells(groups));key=mask.tobytes()
            if key not in seen:seen.add(key);break
        maps.append(mask);labels=np.zeros((N,N),np.uint8)
        for j,g in enumerate(groups,1):labels[occ(g).astype(bool)]=j
        instances.append(labels);table=robot_table(static_cells(groups))
        for j in range(episodes):
            e=sample_episode(rng,groups,horizon,rng.random()<safe_fraction,table);attempts+=e['attempts'];store(data,m*episodes+j,e,groups,m)
        if (m+1)%128==0 or m+1==nmaps:print(f'{split}: {m+1}/{nmaps} maps, {(m+1)*episodes} episodes',flush=True)
    data['static_maps']=np.stack(maps);data['static_instances']=np.stack(instances)
    # Every valid transition is replay-checked, with terminal and padding invariants.
    validate(data,horizon)
    path=out/f'{split}.npz';np.savez_compressed(path,**data)
    lengths=data['lengths'];last=data['terminal_types'][np.arange(n),lengths-1];coll=data['collision_types'][data['valid_transitions']];de=data['dynamic_events'][data['dynamic_events']>=0]
    summary=dict(maps=nmaps,episodes=n,task_steps=int((lengths-PAD).sum()),mean_task_steps=float((lengths-PAD).mean()),goal=int((last==GOAL).sum()),collision=int((last==COLLISION).sum()),timeout=int((last==TIMEOUT).sum()),vertex=int((coll==VERTEX).sum()),edge=int((coll==EDGE).sum()),dynamic_event_counts={k:int((de==i).sum()) for i,k in enumerate(('normal','bounce','stop','conflict'))},one_dynamic=int((data['dynamic_count']==1).sum()),two_dynamic=int((data['dynamic_count']==2).sum()),max_optimal_steps=int(data['optimal_steps'].max()),reachable_tasks=n,sampling_attempts=attempts,valid_H1_windows=int((lengths-PAD).sum()),valid_H5_windows=int(np.maximum(lengths-PAD-4,0).sum()),valid_H10_windows=int(np.maximum(lengths-PAD-9,0).sum()),file_MB=round(path.stat().st_size/1e6,2))
    print(json.dumps(summary,indent=2),flush=True);return summary

def decode_objects(data,i,t):
    return tuple((frozenset((int(x),int(y)) for y,x in np.argwhere(data['dynamic_masks'][i,t,j])),int(data['dynamic_directions'][i,t,j])) for j in range(int(data['dynamic_count'][i])))

def validate(d,horizon):
    for m,mask in enumerate(d['static_maps']):
        labels=d['static_instances'][m];assert np.array_equal(mask,labels>0);assert 2<=labels.max()<=4
        for j in range(1,int(labels.max())+1):
            g={(int(x),int(y)) for y,x in np.argwhere(labels==j)};assert 1<=len(g)<=4 and connected(g)
    for i,L0 in enumerate(d['lengths']):
        L=int(L0);m=d['map_ids'][i];static=frozenset((int(x),int(y)) for y,x in np.argwhere(d['static_maps'][m]));goal=tuple(d['goals'][i]);assert PAD<L<=PAD+horizon
        assert d['valid_frames'][i,:L+1].all() and not d['valid_frames'][i,L+1:].any();assert d['valid_transitions'][i,:L].all() and not d['valid_transitions'][i,L:].any();assert (d['actions'][i,L:]==-1).all()
        assert 0<d['optimal_steps'][i]<=horizon and d['terminal_types'][i,L-1] in (COLLISION,GOAL,TIMEOUT) and (d['terminal_types'][i,:L-1]==ACTIVE).all()
        old=decode_objects(d,i,0);p=tuple(d['positions'][i,0]);assert not any(p in g for g,_ in old)
        assert all(len(g) in (1,2) and connected(g) and not(g&static) for g,_ in old);assert len(old)<2 or not(old[0][0]&old[1][0])
        for t in range(L):
            new,ds,events=update_dynamic(static,old);q,re=robot_move(p,int(d['actions'][i,t]),static);c=collision(p,q,old,new,ds);n=len(old)
            assert new==decode_objects(d,i,t+1) and q==tuple(d['positions'][i,t+1])
            assert np.array_equal(d['dynamic_deltas'][i,t,:n],ds) and np.array_equal(d['dynamic_events'][i,t,:n],events)
            assert c==d['collision_types'][i,t] and re==d['robot_events'][i,t]
            assert np.array_equal(d['observations'][i,t],render(static,old,p));assert c==NONE or t==L-1
            expected=COLLISION if c else GOAL if t>=PAD and q==goal else TIMEOUT if t==PAD+horizon-1 else ACTIVE
            assert d['terminal_types'][i,t]==expected
            old,p=new,q
        assert np.array_equal(d['observations'][i,L],render(static,old,p))
        # Recompute the task's reachability independently of the realized random trajectory.
        times=reachable(static,decode_objects(d,i,PAD),tuple(d['positions'][i,PAD]),horizon)
        assert int(times[goal[1],goal[0]])==d['optimal_steps'][i]
    print(f'Validation PASS: {len(d["lengths"])} episodes, replay and reachability',flush=True)


def self_test():
    obj=lambda cells,d:(frozenset(cells),d)
    empty=frozenset()
    # Straight and wall bounce, static bounce, trapped, two-cell footprint.
    for static,o,expected in [(empty,obj([(2,2)],3),obj([(3,2)],3)),(empty,obj([(7,2)],3),obj([(6,2)],2)),(frozenset({(3,2)}),obj([(2,2)],3),obj([(1,2)],2)),(frozenset({(1,2)}),obj([(0,2)],3),obj([(0,2)],2)),(frozenset({(4,2)}),obj([(2,2),(3,2)],3),obj([(1,2),(2,2)],2))]:
        assert update_dynamic(static,(o,))[0]==(expected,)
    # Adjacent head-on and conflict in a free cell; order permutation invariance.
    for pair,want in [((obj([(3,2)],3),obj([(4,2)],2)),(obj([(2,2)],2),obj([(5,2)],3))),((obj([(2,2)],3),obj([(4,2)],2)),(obj([(1,2)],2),obj([(5,2)],3)))]:
        assert update_dynamic(empty,pair)[0]==want and update_dynamic(empty,pair[::-1])[0]==want[::-1]
    # Conflict after a first reversal; already-reversed object stays; other reverses.
    pair=(obj([(1,2)],2),obj([(3,2)],2));static=frozenset({(0,2)})
    assert update_dynamic(static,pair)[0]==(obj([(1,2)],3),obj([(4,2)],3))
    # Vertex, edge, safe movement into a vacated cell, double footprint edge.
    old=(obj([(3,2)],2),);new,ds,_=update_dynamic(empty,old)
    assert collision((2,3),(2,2),old,new,ds)==VERTEX
    assert collision((2,2),(3,2),old,new,ds)==EDGE
    assert collision((3,3),(3,2),old,new,ds)==NONE
    old=(obj([(3,2),(3,3)],2),);new,ds,_=update_dynamic(empty,old);assert collision((2,3),(3,3),old,new,ds)==EDGE
    assert robot_move((0,0),2,empty)==((0,0),BOUNDARY) and robot_move((0,0),3,frozenset({(1,0)}))==((0,0),STATIC)
    # User's blocked passage: x=1 vertical wall, obstacle stuck at (0,2).
    static=frozenset({(1,y) for y in range(4)});old=(obj([(0,2)],3),)
    assert connected(set(CELLS)-static);assert reachable(static,old,(4,5),32)[0,0]==-1
    # A goal temporarily occupied becomes reachable after obstacle moves.
    assert reachable(empty,(obj([(2,0)],3),),(1,0),5)[0,2]==1
    # Compare vectorized BFS with a simple independent time-expanded set search.
    rng=np.random.default_rng(91)
    for _ in range(100):
        static=static_cells(static_map(rng));old=sample_dynamic(rng,static);assert old is not None
        start=pick(rng,sorted(set(CELLS)-static-frozenset().union(*(g for g,d in old))))
        first=np.full((N,N),-1,np.int16);first[start[1],start[0]]=0;front={start};o=old
        for t in range(10):
            no,ds,_=update_dynamic(static,o);nf=set()
            for p in front:
                for a in range(5):
                    q,_=robot_move(p,a,static)
                    if not collision(p,q,o,no,ds):nf.add(q)
            for x,y in nf:
                if first[y,x]<0:first[y,x]=t+1
            front,o=nf,no
        assert np.array_equal(first,reachable(static,old,start,10))
    print('SELF TEST PASS: motion, simultaneous conflicts, collisions, blocked target, 100 BFS cross-checks',flush=True)


def visualize(path,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter
    with np.load(path) as archive:
        d={k:archive[k] for k in ('lengths','terminal_types','collision_types','map_ids','static_maps','goals','observations','dynamic_count','dynamic_masks','positions','dynamic_directions','actions','optimal_steps')}
        lengths=d['lengths'];last=d['terminal_types'][np.arange(len(lengths)),lengths-1];chosen=[]
        for name,mask in [('edge_collision',(last==COLLISION)&(d['collision_types'][np.arange(len(lengths)),lengths-1]==EDGE)),('vertex_collision',(last==COLLISION)&(d['collision_types'][np.arange(len(lengths)),lengths-1]==VERTEX)),('long_episode',lengths==lengths.max())]:
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            i=int(ids[0]);L=int(lengths[i]);m=int(d['map_ids'][i]);static=d['static_maps'][m];goal=d['goals'][i];fig,ax=plt.subplots(1,2,figsize=(8,4.6));fig.subplots_adjust(top=.83,bottom=.12,wspace=.30)
            def frame(t):
                for a in ax:a.clear()
                ax[0].imshow(d['observations'][i,t,0],cmap='gray',vmin=0,vmax=255,interpolation='nearest');ax[0].set_title('Actual JEPA observation');ax[0].axis('off')
                rgb=np.full((N,N,3),.96);rgb[static.astype(bool)]=(.38,.44,.51)
                for j in range(int(d['dynamic_count'][i])):rgb[d['dynamic_masks'][i,t,j].astype(bool)]=[(.94,.40,.08),(.85,.57,.14)][j]
                ax[1].imshow(rgb,interpolation='nearest');ax[1].set_xticks(np.arange(-.5,N,1),minor=True);ax[1].set_yticks(np.arange(-.5,N,1),minor=True);ax[1].grid(which='minor',color='white');ax[1].tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
                ax[1].scatter(*goal,marker='*',s=170,c='green',edgecolors='white');ax[1].scatter(*d['positions'][i,t],s=100,c='royalblue',edgecolors='white')
                for j in range(int(d['dynamic_count'][i])):
                    yy,xx=np.where(d['dynamic_masks'][i,t,j]);dx,dy=DELTA[int(d['dynamic_directions'][i,t,j])];ax[1].arrow(xx.mean(),yy.mean(),dx*.38,dy*.38,head_width=.18,color='black',length_includes_head=True)
                c=NONE if t==0 else int(d['collision_types'][i,t-1]);end=ACTIVE if t==0 else int(d['terminal_types'][i,t-1]);action='initial' if t==0 else ACTIONS[int(d['actions'][i,t-1])];ax[1].set_title('Ground truth (audit only)');fig.suptitle(f'Episode {i} | t={t-PAD:+d} | {action} | {("active","collision","goal","timeout")[end]}\nshortest safe path = {d["optimal_steps"][i]} steps | {("none","vertex","edge")[c]}',fontsize=11)
            anim=FuncAnimation(fig,frame,frames=range(L+1),repeat=False);anim.save(out/f'{name}.gif',writer=PillowWriter(fps=4),dpi=85);frame(L);fig.savefig(out/f'{name}.png',dpi=120);plt.close(fig);chosen.append(name)
        print('Visualization:',', '.join(chosen),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'data');p.add_argument('--run-dir',type=Path,default=Path(__file__).resolve().parent/'runs'/'dataset');p.add_argument('--seed',type=int,default=42);p.add_argument('--train-maps',type=int,default=1024);p.add_argument('--val-maps',type=int,default=64);p.add_argument('--test-maps',type=int,default=128);p.add_argument('--episodes-per-map',type=int,default=8);p.add_argument('--steps',type=int,default=32);p.add_argument('--safe-fraction',type=float,default=.5);p.add_argument('--self-test-only',action='store_true');p.add_argument('--no-visualize',action='store_true');args=p.parse_args()
    self_test()
    if args.self_test_only:return
    if min(args.train_maps,args.val_maps,args.test_maps,args.episodes_per_map,args.steps)<1 or not 0<=args.safe_fraction<=1 or args.steps>32765:p.error('positive counts/steps, steps<=32765, safe-fraction in [0,1] required')
    args.output_dir.mkdir(parents=True,exist_ok=True);args.run_dir.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(args.seed);seen=set();summary={}
    for split,count in [('train',args.train_maps),('val',args.val_maps),('test',args.test_maps)]:summary[split]=generate(rng,split,count,args.episodes_per_map,args.steps,args.safe_fraction,seen,args.output_dir)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()};config.update(grid=N,observation_shape=[1,32,32],history_frames=3,task_start_index=PAD,actions=ACTIONS,robot_events=['move','wait','boundary','static'],dynamic_events=['normal','bounce','stop','proposal_conflict'],collision_types=['none','vertex','edge'],terminal_types=['active','collision','goal','timeout'],goal_visible=False,policy='episode-level uniform random or uniform one-step collision-free actions; no BFS action labels',padding='valid_frames and valid_transitions masks; -1 indices/labels, zero masks/images; lengths include 2 prehistory steps',dynamic_deltas='actual translation, direction stores attempted heading even when stationary')
    (args.run_dir/'config.json').write_text(json.dumps(config,indent=2));(args.run_dir/'summary.json').write_text(json.dumps(summary,indent=2));print('Distinct static maps:',len(seen),flush=True)
    if not args.no_visualize:visualize(args.output_dir/'test.npz',args.run_dir)

if __name__=='__main__':main()
