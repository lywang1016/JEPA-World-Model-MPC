"""Bounded variable-horizon JEPA MPC: shared occupancy, exact graph search and trajectory verification. No fallback."""
from collections import deque, defaultdict
import numpy as np
import torch

# UP, DOWN, LEFT, RIGHT, WAIT. Motion classes 1..4 move, 5 stays.
DELTA=np.array([(0,-1),(0,1),(-1,0),(1,0),(0,0)])
XY=np.array([(i%8,i//8) for i in range(64)],np.int16)
ACTION_COSTS=np.array([1.,1.,1.,1.,.5],dtype=np.float64)
UNITS=np.array([2,2,2,2,1],dtype=int)



class PhysicalEval:
    """Frozen neural inference interface; consumes only visual history and action IDs."""
    def __init__(self,world,decoder,device,amp,batch):
        self.world=world;self.decoder=decoder;self.device=device;self.amp=amp;self.batch=batch
    def decode_root(self,z):
        out=[]
        for b in z.split(self.batch):
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):v=self.decoder.decode(b)
            out.append(tuple(v[k].cpu().numpy() for k in ('robot_xy','dynamic_mask','static_mask')))
        r,o,s=(np.concatenate([x[i] for x in out]) for i in range(3))
        return r[:,1]*8+r[:,0],o.reshape(-1,64),s.reshape(-1,64)

    def chunks(self,f,x,*args):
        out=[]
        for k in range(0,len(x),self.batch):
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):v=f(x[k:k+self.batch],*[a[k:k+self.batch] for a in args])
            out.append(v.float())
        return torch.cat(out)

    def encode(self,h):return self.chunks(self.world.online_encoder,torch.as_tensor(np.asarray(h),device=self.device))

    def predict(self,z,a):return self.chunks(self.world.predictor,z,torch.as_tensor(a,device=self.device,dtype=torch.long))

    def decode(self,z):
        out=defaultdict(list)
        for b in z.split(self.batch):
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):v=self.decoder.decode(b)
            for k in ('robot_xy','dynamic_mask','motion'):out[k].append(v[k].cpu().numpy())
        p={k:np.concatenate(v) for k,v in out.items()};return p['robot_xy'][:,1]*8+p['robot_xy'][:,0],p['dynamic_mask'].reshape(-1,64),p['motion'].reshape(-1,64)

    def all_actions(self,z):return self.predict(z.repeat_interleave(5,0),np.tile(np.arange(5),len(z)))



def decoded_collision(r0,o0,r1,o1,m1):
    """Each occupied destination cell has actual displacement INTO that cell.
    Swap: dynamic destination at old robot cell, source at new robot cell.
    """
    idx=np.arange(len(r1));vertex=o1[idx,r1];move=m1[idx,r0];delta=np.asarray(DELTA)[np.clip(move-1,0,4)]
    # Predicted motion is masked by occupancy; old occupancy consistency is required.
    edge=(r0!=r1)&o1[idx,r0]&o0[idx,r1]&(move>0)&(move<5)&np.all(XY[r0]-delta==XY[r1],axis=1)
    return vertex|edge


def static_distance(static_mask, goal):
    """Reverse BFS on a decoded 8x8 mask; raw move units, inf if unreachable."""
    blocked=np.asarray(static_mask,dtype=bool).reshape(64)
    goal=int(goal)
    if not 0<=goal<64:raise ValueError('Invalid goal')
    dist=np.full(64,np.inf)
    if blocked[goal]:return dist
    dist[goal]=0.;q=deque([goal])
    while q:
        i=q.popleft();x,y=i%8,i//8
        for dx,dy in ((0,-1),(0,1),(-1,0),(1,0)):
            xx,yy=x+dx,y+dy
            if not (0<=xx<8 and 0<=yy<8):continue
            j=yy*8+xx
            if not blocked[j] and not np.isfinite(dist[j]):
                dist[j]=dist[i]+1.;q.append(j)
    return dist


def move_table(static):
    """Known robot kinematics on the *decoded* static map; blocked commands stay."""
    st=np.asarray(static,dtype=bool).reshape(64)
    p=np.arange(64);xy=np.stack((p%8,p//8),axis=-1)
    q=xy[:,None,:]+DELTA[None,:,:];inside=((q>=0)&(q<8)).all(-1)
    k=np.clip(q[:,:,1]*8+q[:,:,0],0,63)
    return np.where(inside&~st[k],k,p[:,None]).astype(np.int64)


def graph_search(static,root,goal,occupancies,motions,H):
    """Exact layered DAG shortest path, including per-first-action optima.
    State = (time, robot cell, first action). At equal running cost retain
    lexicographically smallest prefix. Goal is absorbing; collision wins.
    Occupancy[t] at t, motion[t] displacement into occupied cells at t.
    No neural calls. All feasible paths represented by dominance merging.
    """
    root,goal=int(root),int(goal);st=np.asarray(static,bool).reshape(64)
    occ=np.asarray(occupancies,bool).reshape(-1,64);mot=np.asarray(motions,int).reshape(-1,64)
    if H<1 or len(occ)<H+1 or len(mot)<H+1:raise ValueError('Incomplete shared forecast')
    field=static_distance(st,goal);table=move_table(st)
    best=[None]*5; first=[];edges=bad_count=state_count=goal_count=scored=invalid=deepest=0
    # value: (running half-units, tuple actions, tuple positions)
    layer={(root,-1):(0,(),(root,))} if np.isfinite(field[root]) and not occ[0,root] else {}
    for t in range(1,H+1):
        if not layer:break
        keys=list(layer);r=np.repeat([k[0] for k in keys],5);a=np.tile(np.arange(5),len(keys));q=table[r,a]
        bad=decoded_collision(r,np.broadcast_to(occ[t-1],(len(r),64)),q,np.broadcast_to(occ[t],(len(r),64)),np.broadcast_to(mot[t],(len(r),64)))
        edges+=len(r);bad_count+=int(bad.sum());next_layer={}
        for j,(p,b) in enumerate(keys):
            running,seq,pos=layer[(p,b)]
            for act in range(5):
                k=j*5+act;dest=int(q[k]);safe=not bool(bad[k]);g=act if b<0 else b
                if t==1:first.append(dict(action=act,safe=safe,predicted_robot=dest,cost=float(ACTION_COSTS[act]+field[dest]) if safe and np.isfinite(field[dest]) else None))
                if not safe:continue
                deepest=t;c=running+int(UNITS[act]);s=seq+(act,);pp=pos+(dest,)
                if dest==goal or t==H:
                    if dest==goal:goal_count+=1;terminal=0.
                    else:terminal=float(field[dest]);scored+=int(np.isfinite(terminal));invalid+=int(not np.isfinite(terminal))
                    if np.isfinite(terminal):
                        candidate=(c/2+terminal,t,s,c/2,terminal,pp)
                        if best[g] is None or candidate[:3]<best[g][:3]:best[g]=candidate
                else:
                    key=(dest,g);candidate=(c,s,pp);prev=next_layer.get(key)
                    if prev is None or candidate[:2]<prev[:2]:next_layer[key]=candidate
        state_count+=len(set(int(x) for x in q[~bad]));layer=next_layer
    valid=[b for b in best if b is not None];v=min(valid,key=lambda x:x[:3]) if valid else None
    plan=dict(action=v[2][0] if v else -1,sequence=list(v[2]) if v else [],planned_depth=v[1] if v else 0,score=v[0] if v else None,planned_action_cost=v[3] if v else None,terminal_cost=v[4] if v else None,planned_positions=list(v[5]) if v else [],graph_edges=edges,graph_states=state_count,graph_collision_pruned=bad_count,collision_pruned=bad_count,goal_nodes=goal_count,value_scored=scored,deepest_safe=deepest,bound_pruned=0,invalid_terminal=invalid)
    return plan,[b[0] if b else None for b in best],first


class SharedMPC:
    def __init__(self, ev, chunk=64, max_reference_expansions=128, max_reference_attempts=5):
        self.ev=ev; self.chunk=int(chunk); self.ac=ACTION_COSTS.copy()
        self.max_reference_expansions=int(max_reference_expansions)
        self.max_reference_attempts=int(max_reference_attempts)
        if min(self.chunk,self.max_reference_expansions,self.max_reference_attempts)<1:
            raise ValueError('Positive chunk and reference budgets required')

    def _predict(self,z,actions):
        zz=[];rr=[];oo=[];mm=[]
        for off in range(0,len(actions),self.chunk):
            q=self.ev.predict(z[off:off+self.chunk],np.asarray(actions[off:off+self.chunk],dtype=np.int64))
            r,o,m=self.ev.decode(q);zz.append(q);rr.append(r);oo.append(o);mm.append(m)
        return torch.cat(zz),np.concatenate(rr),np.concatenate(oo),np.concatenate(mm)

    @torch.inference_mode()
    def _search(self,histories,goals,H,diagnostics=False):
        H=int(H);B=len(histories);goals=np.asarray(goals,dtype=np.int64)
        if B<1 or H<1 or goals.shape!=(B,) or np.any((goals<0)|(goals>=64)):
            raise ValueError('Invalid horizon/goal')
        z0=self.ev.encode(histories);roots,obs,static=self.ev.decode_root(z0)
        roots=np.asarray(roots,int);obs=np.asarray(obs,bool);static=np.asarray(static,bool)
        fields=[static_distance(s,g) for s,g in zip(static,goals)];tables=[move_table(s) for s in static]
        # Entry: latent, robot cell, occupancy prefix, motion prefix, action prefix, cell prefix.
        starts=[(z0[i:i+1],int(roots[i]),(obs[i].copy(),),(np.zeros(64,int),),(),(int(roots[i]),)) for i in range(B)]
        stacks=[[n] for n in starts];refs=[None]*B;plans=[None]*B;costs=[[None]*5 for _ in range(B)];firsts=[[] for _ in range(B)]
        expanded=np.zeros(B,int);attempts=np.zeros(B,int);verify_samples=np.zeros(B,int)
        graph_edges=np.zeros(B,int);graph_states=np.zeros(B,int);graph_bad=np.zeros(B,int)
        expanded_prefixes=[set() for _ in range(B)];tried=[set() for _ in range(B)];accepted=[False]*B;reasons=['']*B;last=['']*B;failures=[[] for _ in range(B)]
        for i,r in enumerate(roots):
            if not np.isfinite(fields[i][r]) or obs[i,r]:reasons[i]='invalid_decoded_root'
        while True:
            pending=[i for i in range(B) if not accepted[i] and not reasons[i]]
            if not pending:break
            # Persistent DFS stacks: a failed complete reference resumes at the
            # last unused sibling, never restarts from root. Across all attempts
            # at most max_reference_expansions parents are expanded per decision.
            ready={}
            while True:
                active=[];parents=[]
                for i in pending:
                    if reasons[i] or i in ready:continue
                    if attempts[i]>=self.max_reference_attempts:
                        reasons[i]='reference_attempt_budget';continue
                    while stacks[i]:
                        n=stacks[i].pop()
                        if len(n[4])==H:
                            if n[4] in tried[i]:continue
                            ready[i]=n;break
                        if n[4] in expanded_prefixes[i]:continue
                        if expanded[i]>=self.max_reference_expansions:
                            reasons[i]='reference_expansion_budget';break
                        active.append(i);parents.append(n);expanded[i]+=1;expanded_prefixes[i].add(n[4]);break
                    else:reasons[i]='reference_search_exhausted' if attempts[i] else 'no_safe_reference'
                if not active:break
                z=torch.cat([n[0] for n in parents]).repeat_interleave(5,0)
                zz,rp,op,mp=self._predict(z,np.tile(np.arange(5),len(active)))
                r0=np.repeat([n[1] for n in parents],5);o0=np.repeat(np.stack([n[2][-1] for n in parents]),5,axis=0)
                bad=decoded_collision(r0,o0,rp,op,mp)
                for k,(i,n) in enumerate(zip(active,parents)):
                    _,r,oo,mm,ss,pp=n;valid=[]
                    for act in range(5):
                        j=5*k+act;q=int(rp[j])
                        if not bad[j] and q==tables[i][r,act]:valid.append((act,j,q))
                    valid.sort(key=lambda v:(v[0]!=4,fields[i][v[2]],v[0]),reverse=True)
                    for act,j,q in valid:
                        # Own storage rather than keeping the whole batched tensor alive.
                        stacks[i].append((zz[j:j+1].clone(),q,oo+(op[j].copy(),),mm+(mp[j].copy(),),ss+(act,),pp+(q,)))
            if not ready:continue
            verify=[]
            for i,n in ready.items():
                refs[i]=n;tried[i].add(n[4]);attempts[i]+=1
                _,_,oo,mm,ss,pp=n
                p,c,f=graph_search(static[i],roots[i],goals[i],oo,mm,H)
                plans[i]=p;costs[i]=c;firsts[i]=f
                graph_edges[i]+=p['graph_edges'];graph_states[i]+=p['graph_states'];graph_bad[i]+=p['graph_collision_pruned']
                if p['action']<0:
                    last[i]='no_graph_plan';failures[i].append(last[i]);continue
                if tuple(p['sequence'])==ss[:p['planned_depth']]:accepted[i]=True;continue
                verify.append(i)
            # Continue a mismatched but safe verification to the end, so a full
            # H-step verified trajectory can become the next reference at no
            # additional neural cost. For an early goal, extend the verified safe
            # prefix by DFS, without executing anything after goal arrival.
            branch={i:starts[i] for i in verify};mismatch={i:False for i in verify};broken=set()
            for t in range(1,H+1):
                active=[i for i in verify if i not in broken and t<=plans[i]['planned_depth']]
                if not active:break
                a=[plans[i]['sequence'][t-1] for i in active];zz,rp,op,mp=self._predict(torch.cat([branch[i][0] for i in active]),a)
                bad=decoded_collision(np.array([branch[i][1] for i in active]),np.stack([branch[i][2][-1] for i in active]),rp,op,mp)
                for j,i in enumerate(active):
                    verify_samples[i]+=1;ref=refs[i];q=int(rp[j]);o=op[j];m=mp[j];n=branch[i];act=a[j]
                    if bad[j] or q!=tables[i][n[1],act] or q!=plans[i]['planned_positions'][t]:
                        last[i]='verification_collision' if bad[j] else 'verification_robot_disagreement';broken.add(i);continue
                    if not np.array_equal(o,ref[2][t]) or not np.array_equal(m[o],ref[3][t][o]):mismatch[i]=True
                    branch[i]=(zz[j:j+1].clone(),q,n[2]+(o.copy(),),n[3]+(m.copy(),),n[4]+(act,),n[5]+(q,))
            for i in verify:
                if i not in broken and not mismatch[i]:accepted[i]=True;continue
                if i not in broken:
                    last[i]='verification_occupancy_or_motion_disagreement'
                    n=branch[i]
                    if (len(n[4])==H and n[4] not in tried[i]) or (len(n[4])<H and n[4] not in expanded_prefixes[i]):stacks[i].append(n)
                failures[i].append(last[i])
            for i in ready:
                if accepted[i]:stacks[i].clear()
        for i in range(B):
            p=plans[i] or dict(action=-1,sequence=[],planned_depth=0,score=None,planned_action_cost=None,terminal_cost=None,planned_positions=[],graph_edges=0,graph_states=0,graph_collision_pruned=0,collision_pruned=0,goal_nodes=0,value_scored=0,deepest_safe=0,bound_pruned=0,invalid_terminal=0)
            # Never leak an unverified action when the budget runs out.
            if not accepted[i]:
                p.update(action=-1,sequence=[],planned_depth=0,score=None,planned_action_cost=None,terminal_cost=None,planned_positions=[]);costs[i]=[None]*5
            ref=refs[i];p.update(nodes=int(5*expanded[i]+verify_samples[i]),reference_samples=int(5*expanded[i]),verification_samples=int(verify_samples[i]),reference_parents=int(expanded[i]),reference_attempts=int(attempts[i]),reference_expansion_limit=self.max_reference_expansions,reference_attempt_limit=self.max_reference_attempts,reference_sequence=list(ref[4]) if ref else [],reference_positions=list(ref[5]) if ref else [],graph_edges=int(graph_edges[i]),graph_states=int(graph_states[i]),graph_collision_pruned=int(graph_bad[i]),collision_pruned=int(graph_bad[i]),mode='shared_graph' if accepted[i] else 'no_plan',failure_reason=reasons[i] or None,last_reference_failure=last[i] or None,reference_failures=failures[i])
            if diagnostics:
                p.update(decoded_static=static[i].astype(int).tolist(),decoded_robot=int(roots[i]),root_field=[float(v) if np.isfinite(v) else None for v in fields[i]],first_actions=firsts[i] if accepted[i] else [],forecast_occupancy=[o.astype(int).tolist() for o in ref[2]] if ref else [],forecast_motion=[m.astype(int).tolist() for m in ref[3]] if ref else [])
            plans[i]=p
        return plans,costs

    def plan(self,histories,goals,H):return self._search(histories,goals,H)[0]
    def plan_first_costs(self,history,goal,H=15):
        p,c=self._search(history[None],np.array([goal]),H,True);return p[0],c[0]
