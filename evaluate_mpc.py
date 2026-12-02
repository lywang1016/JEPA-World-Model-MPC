"""Closed-loop benchmark of the frozen world model, decoder and shared-graph MPC."""
import argparse, json, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from generate_dataset import update_dynamic, robot_move, collision, render
from benchmark import cell, weighted_oracle, CLASSES
from data import NavigationDataset
from utils import sha, write_csv, sync, atomic_json, read_tasks
from models import load_model
from decoder import load_decoder
from planning import SharedMPC, PhysicalEval



def execute_batch(planner,ds,tasks,H,max_steps):
    states=[ds.state(t['episode'],t['t']) for t in tasks];active=list(range(len(tasks)));trace=[[] for _ in tasks];outcomes=['timeout']*len(tasks)
    stats=[dict(nodes=0,collision_pruned=0,goal_nodes=0,value_scored=0,planning_seconds=0.,decisions=0) for _ in tasks]
    for step in range(max_steps):
        if not active:break
        histories=np.stack([states[i][3] for i in active]);goals=np.array([tasks[i]['goal'] for i in active]);sync(planner.ev.device);tic=time.perf_counter()
        plans=planner.plan(histories,goals,H);sync(planner.ev.device);elapsed=time.perf_counter()-tic;remaining=[]
        for i,plan in zip(active,plans):
            st,ob,p,hist=states[i];s=stats[i];s['planning_seconds']+=elapsed/len(active);s['decisions']+=1
            for k in ('nodes','collision_pruned','goal_nodes','value_scored'):s[k]+=plan[k]
            a=plan['action']
            if a<0:
                outcomes[i]='no_feasible_prediction';trace[i].append(dict(step=step,robot_before=cell(p),**plan));continue
            # This is the only true simulator transition in deployed closed loop.
            new,delta,_=update_dynamic(st,ob);q,_=robot_move(p,a,st);c=int(collision(p,q,ob,new,delta))
            trace[i].append(dict(step=step,robot_before=cell(p),robot_after=cell(q),collision=c,dynamic_before=[sorted(g) for g,d in ob],dynamic_after=[sorted(g) for g,d in new],**plan))
            states[i]=(st,new,q,np.concatenate([hist[1:],render(st,new,q)[None]],axis=0))
            if c:outcomes[i]='collision'
            elif cell(q)==tasks[i]['goal']:outcomes[i]='success'
            else:remaining.append(i)
        active=remaining
    rows=[];traces=[]
    for t,s,outcome,tr in zip(tasks,stats,outcomes,trace):
        executed=[x for x in tr if x['action']>=0];n=len(executed)
        row=dict(**t,horizon=H,outcome=outcome,steps=n,wait_steps=sum(x['action']==4 for x in executed),stationary_steps=sum(x['robot_before']==x['robot_after'] for x in executed),efficiency=t['optimal_steps']/n if outcome=='success' and n else None,**s)
        rows.append(row);traces.append(dict(**row,trajectory=tr))
    return rows,traces


def summarize_outcomes(rows):
    out=[]
    for h in sorted({r['horizon'] for r in rows}):
        for c in ('all',*CLASSES):
            rr=[r for r in rows if r['horizon']==h and (c=='all' or r['category']==c)];n=len(rr)
            if not n:continue
            ok=[r for r in rr if r['outcome']=='success'];dec=sum(r['decisions'] for r in rr);nodes=sum(r['nodes'] for r in rr)
            out.append(dict(horizon=h,category=c,n=n,success_rate=len(ok)/n,collision_rate=sum(r['outcome']=='collision' for r in rr)/n,timeout_rate=sum(r['outcome']=='timeout' for r in rr)/n,no_feasible_rate=sum(r['outcome']=='no_feasible_prediction' for r in rr)/n,mean_success_steps=float(np.mean([r['steps'] for r in ok])) if ok else None,mean_efficiency=float(np.mean([r['efficiency'] for r in ok])) if ok else None,mean_wait_steps=float(np.mean([r['wait_steps'] for r in rr])),mean_nodes_per_decision=nodes/max(dec,1),mean_planning_ms_amortized=1000*sum(r['planning_seconds'] for r in rr)/max(dec,1),collision_pruned_fraction=sum(r['collision_pruned'] for r in rr)/max(nodes,1)))
    return out


def score_batch(planner,ds,tasks,H,max_steps):
    rows,traces=execute_batch(planner,ds,tasks,H,max_steps)
    for task,row,tr in zip(tasks,rows,traces):
        st,ob,p,_=ds.state(task['episode'],task['t']);oracle=weighted_oracle(st,ob,p[1]*8+p[0],planner.ac)
        optimal=float(oracle[task['goal']]) if oracle is not None and np.isfinite(oracle[task['goal']]) else None
        actual=float(sum(planner.ac[t['action']] for t in tr['trajectory'] if t['action']>=0));extra=dict(weighted_action_cost=actual,weighted_optimal_cost=optimal,weighted_efficiency=optimal/actual if row['outcome']=='success' and actual and optimal is not None else None)
        row.update(extra);tr.update(extra)
    return rows,traces


def summarize_weighted(rows):
    result=summarize_outcomes(rows)
    for r in result:
        rr=[x for x in rows if x['horizon']==r['horizon'] and (r['category']=='all' or r['category']==x['category']) and x['outcome']=='success'];v=[x['weighted_efficiency'] for x in rr if x['weighted_efficiency'] is not None]
        r['mean_weighted_efficiency']=float(np.mean(v)) if v else None;r['mean_success_weighted_cost']=float(np.mean([x['weighted_action_cost'] for x in rr])) if rr else None
    return result


def record_batch(planner,ds,tasks,H,max_steps):
    rows,traces=score_batch(planner,ds,tasks,H,max_steps)
    for row,tr in zip(rows,traces):
        steps=tr['trajectory'];extra={k:sum(s.get(k,0) for s in steps) for k in ('reference_samples','verification_samples','reference_parents','graph_edges','graph_states','graph_collision_pruned')}
        extra['selected_search_edges']=sum(s['graph_edges'] for s in steps)
        extra.update(shared_decisions=sum(s['mode']=='shared_graph' for s in steps),no_plan_decisions=sum(s['mode']=='no_plan' for s in steps))
        row.update(extra);tr.update(extra)
    return rows,traces


def summarize_graph(rows):
    out=summarize_weighted(rows)
    for r in out:
        rr=[x for x in rows if x['horizon']==r['horizon'] and (r['category']=='all' or x['category']==r['category'])];n=max(1,sum(x['decisions'] for x in rr))
        for k in ('reference_samples','verification_samples','graph_edges','graph_states'):
            r['mean_'+k+'_per_decision']=sum(x[k] for x in rr)/n
        r['shared_fraction']=sum(x['shared_decisions'] for x in rr)/n
        # Collision pruning is measured relative to graph edges, not neural samples.
        r['collision_pruned_fraction']=sum(x['collision_pruned'] for x in rr)/max(1,sum(x['selected_search_edges'] for x in rr))
        r['graph_collision_pruned_fraction']=sum(x['graph_collision_pruned'] for x in rr)/max(1,sum(x['graph_edges'] for x in rr))
    return out


def run_batch(planner,ds,tasks,H,max_steps):
    rows,traces=record_batch(planner,ds,tasks,H,max_steps)
    for row,tr in zip(rows,traces):
        steps=tr['trajectory'];reasons=Counter(s['failure_reason'] for s in steps if s['failure_reason'])
        extra=dict(reference_attempts=sum(s['reference_attempts'] for s in steps),retry_decisions=sum(s['reference_attempts']>1 for s in steps),reference_rejections=sum(len(s['reference_failures']) for s in steps),failure_reason=steps[-1]['failure_reason'] if steps else None,last_reference_failure=steps[-1]['last_reference_failure'] if steps else None,failure_counts=dict(reasons))
        # Include rejected-reference graph work even when no verified plan is produced.
        extra['selected_search_edges']=sum(s['graph_edges'] for s in steps)
        row.update(extra);tr.update(extra)
    return rows,traces


def summarize(rows):
    out=summarize_graph(rows)
    for r in out:
        rr=[x for x in rows if x['horizon']==r['horizon'] and (r['category']=='all' or x['category']==r['category'])];n=max(1,sum(x['decisions'] for x in rr))
        for k in ('reference_attempts','reference_parents','reference_rejections'):
            r['mean_'+k+'_per_decision']=sum(x[k] for x in rr)/n
        r['retry_fraction']=sum(x['retry_decisions'] for x in rr)/n
        for reason in ('invalid_decoded_root','reference_attempt_budget','reference_expansion_budget','reference_search_exhausted','no_safe_reference'):
            r[reason+'_count']=sum(x['failure_counts'].get(reason,0) for x in rr)
    return out


def plot(out,metrics):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(15,8));hs=sorted({r['horizon'] for r in metrics});rr=[r for r in metrics if r['category']=='all']
    for c in sorted({r['category'] for r in metrics}):
        sub=[r for r in metrics if r['category']==c];ax[0,0].plot([r['horizon'] for r in sub],[r['success_rate'] for r in sub],marker='o',label=c)
    for k in ('collision_rate','timeout_rate','no_feasible_rate'):ax[0,1].plot(hs,[r[k] for r in rr],marker='o',label=k)
    ax[0,2].plot(hs,[r['mean_weighted_efficiency'] if r['mean_weighted_efficiency'] is not None else np.nan for r in rr],marker='o')
    for k in ('mean_reference_samples_per_decision','mean_verification_samples_per_decision','mean_nodes_per_decision'):ax[1,0].plot(hs,[r[k] for r in rr],marker='o',label=k.replace('mean_','').replace('_per_decision',''))
    ax[1,1].plot(hs,[r['mean_planning_ms_amortized'] for r in rr],marker='o');ax[1,2].plot(hs,[r['retry_fraction'] for r in rr],marker='o')
    for a,t in zip(ax.ravel(),('Closed-loop success','Failure modes','Weighted efficiency (success only)','JEPA samples / decision','Planning ms (amortized)','Reference retry fraction')):a.set_title(t);a.set_xlabel('Horizon');a.set_xticks(hs);a.grid(alpha=.25)
    for a in (ax[0,0],ax[0,1],ax[1,0]):a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'mpc_comparison.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda');p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--world-model',type=Path,default=Path('runs/jepa/best_motion.pt'));p.add_argument('--decoder',type=Path,default=Path('runs/decoder/best.pt'));p.add_argument('--tasks',type=Path,default=Path('benchmarks/tasks.csv'));p.add_argument('--output-dir',type=Path,default=Path('runs/mpc'));p.add_argument('--split',choices=('val','test'),default='test');p.add_argument('--horizons',type=int,nargs='+',default=[5,10,15,20]);p.add_argument('--root-batch',type=int,default=8);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--tasks-per-class',type=int,default=0);p.add_argument('--max-steps',type=int,default=64);p.add_argument('--no-amp',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--max-reference-expansions',type=int,default=128);p.add_argument('--max-reference-attempts',type=int,default=5);p.add_argument('--task-ids',type=int,nargs='+',help='Evaluate only these original task IDs');a=p.parse_args()
    if min(a.root_batch,a.batch_size,a.max_steps,a.max_reference_expansions,a.max_reference_attempts)<1 or a.tasks_per_class<0 or any(h<1 or h>a.max_reference_expansions for h in a.horizons):p.error('Positive budgets, H <= max-reference-expansions, tasks-per-class >= 0 required')
    dev=torch.device(a.device);torch.set_float32_matmul_precision('high');amp=dev.type=='cuda' and not a.no_amp and torch.cuda.is_bf16_supported()
    if dev.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    paths=[a.world_model,a.decoder];hashes=[sha(x) for x in paths];world,wck=load_model(a.world_model,dev);decoder,_=load_decoder(a.decoder,dev,a.world_model)
    for m in (world,decoder):m.requires_grad_(False).eval()
    ev=PhysicalEval(world,decoder,dev,amp,a.batch_size);planner=SharedMPC(ev,a.batch_size,a.max_reference_expansions,a.max_reference_attempts);tasks=read_tasks(a.tasks,a.split,a.tasks_per_class);ds=NavigationDataset(a.data_dir/(a.split+'.npz'))
    if a.task_ids is not None:
        ids=set(a.task_ids);tasks=[t for t in tasks if t['task_id'] in ids]
        if {t['task_id'] for t in tasks}!=ids: p.error('Some requested task IDs are missing from selected split/tasks')
    # Verify task references before starting; true state is not passed to planner.
    for t in tasks:
        e,j=t['episode'],t['t'];d=ds.d
        if not (0<=e<len(d['lengths']) and 2<=j<d['lengths'][e] and d['valid_transitions'][e,j] and 0<=t['goal']<64 and t['optimal_steps']>0):raise ValueError(f'Invalid task {t}')
        if cell(d['positions'][e,j])==t['goal']:raise ValueError('Terminal root task')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);config=dict(split=a.split,objective="raw_action_cost_plus_reverse_bfs",action_costs=planner.ac.tolist(),world_epoch=wck.get('epoch'),hashes=dict(zip(map(str,paths),hashes)),data_dir=str(a.data_dir.resolve()),task_hash=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest(),max_steps=a.max_steps,root_batch=a.root_batch,batch_size=a.batch_size,amp=amp,device=str(dev),selection='shared occupancy graph, verified reference retries, fixed H, no fallback, safe goal early, E1',max_reference_expansions=a.max_reference_expansions,max_reference_attempts=a.max_reference_attempts)
    if (out/'config.json').exists():
        if not a.resume:raise ValueError('Output exists; use --resume or a new --output-dir')
        if json.loads((out/'config.json').read_text())!=config:raise ValueError('Resume configuration mismatch')
    else:atomic_json(out/'config.json',config)
    write_csv(out/'tasks.csv',tasks);print(f'Frozen models | {len(tasks)} {a.split} tasks | H={a.horizons} E1 | BF16={amp} | MOVE=1 WAIT=0.5',flush=True)
    for H in sorted(set(a.horizons)):
        folder=out/f'H{H}';folder.mkdir(exist_ok=True);allrows=[];alltraces=[];tic=time.perf_counter()
        for off in range(0,len(tasks),a.root_batch):
            tt=tasks[off:off+a.root_batch];path=folder/f'batch_{off:06d}.json'
            if path.exists() and a.resume:
                data=json.loads(path.read_text());rows,traces=data['rows'],data['traces']
            else:
                rows,traces=run_batch(planner,ds,tt,H,a.max_steps);atomic_json(path,dict(rows=rows,traces=traces))
            allrows+=rows;alltraces+=traces
            print(f'H{H} {len(allrows)}/{len(tasks)} | success {sum(r["outcome"]=="success" for r in allrows)/len(allrows):.2%} | collisions {sum(r["outcome"]=="collision" for r in allrows)} | nodes {sum(r["nodes"] for r in allrows):,} | elapsed {time.perf_counter()-tic:.1f}s',flush=True)
        write_csv(folder/'episodes.csv',allrows);atomic_json(folder/'traces.json',alltraces);atomic_json(folder/'complete.json',allrows)
        # Include previously completed horizons when extending a run.
        completed=[]
        for f in sorted(out.glob('H*/complete.json')):completed+=json.loads(f.read_text())
        metrics=summarize(completed);write_csv(out/'episodes.csv',completed);write_csv(out/'metrics.csv',metrics);atomic_json(out/'summary.json',dict(config=config,metrics=metrics));plot(out,metrics)
        print(json.dumps([r for r in metrics if r['horizon']==H]),flush=True)
    if [sha(x) for x in paths]!=hashes:raise RuntimeError('Checkpoint changed')
    print('Shared-graph MPC evaluation complete | frozen checkpoints unchanged | '+str(out),flush=True)

if __name__=='__main__':main()
