#!/usr/bin/env python3
"""Interactive demo: custom scene editor and interactive Dynamic JEPA / MPC (Pygame).
The shared-graph planner receives ONLY observed frames and a goal.
Simulator truth is used for initialization, rendering, and executing one action.
The offline reachability oracle is used ONLY to choose/describe demo scenarios.
No training, no latent projection, no prerecorded trajectory playback.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np
import torch
from generate_dataset import (ACTIONS, DELTA, CELLS, static_map, static_cells,
    sample_dynamic, pick, robot_move, update_dynamic, collision, render, reachable, occ, robot_table, schedule)
from benchmark import oracle, cell, xy, CLASSES
from data import NavigationDataset
from utils import sha
from planning import SharedMPC, PhysicalEval, static_distance, decoded_collision
from models import load_model
from decoder import load_decoder
from utils import read_tasks, sync, atomic_json

@dataclass
class Scene:
    static: frozenset
    objects: tuple
    robot: tuple
    history: np.ndarray
    goal: int
    optimal_steps: int
    seed: int
    category: str
    source: str = 'procedural'
    editor_setup: dict | None = None


# Free polyominoes of size 1-4. Mirror permits both handed versions of L/S.
SHAPES=(('1',((0,0),)),('2',((0,0),(1,0))),
        ('I3',((0,0),(1,0),(2,0))),('L3',((0,0),(0,1),(1,1))),
        ('I4',((0,0),(1,0),(2,0),(3,0))),('O4',((0,0),(1,0),(0,1),(1,1))),
        ('T4',((0,0),(1,0),(2,0),(1,1))),('L4',((0,0),(0,1),(0,2),(1,2))),
        ('S4',((1,0),(2,0),(0,1),(1,1))))

def normalize_shape(points):
    x0=min(x for x,y in points);y0=min(y for x,y in points)
    return tuple(sorted((x-x0,y-y0) for x,y in points))

class SceneEditor:
    """GUI-independent editor. Obstacles follow the original simulator exactly.
    Robot history is reconstructed backwards AFTER obstacle warmup, not padded.
    """
    def __init__(self,seed,max_steps):
        self.seed=int(seed);self.max_steps=max_steps;self.clear()
    def clear(self):
        self.groups=[];self.objects=[];self.phase='static';self.shape=SHAPES[0][1];self.shape_index=0;self.direction=3
        self.states=[];self.deltas=[];self.robot=None;self.goal=None;self.robot_history=None;self.times=None;self.optimal_steps=None;self.drag=False
        self._robot_options=None
        self.message='Drag shapes onto the grid (or select, then click).'
    @property
    def static(self):return frozenset().union(*self.groups)
    @property
    def current_objects(self):return self.states[-1] if self.states else tuple(self.objects)
    @property
    def occupied(self):return self.static|frozenset().union(*(g for g,d in self.current_objects))
    def select(self,i):
        if self.phase not in ('static','dynamic') or not 0<=i<(9 if self.phase=='static' else 2):return
        self.shape_index=i;self.shape=SHAPES[i][1]
    def rotate(self):self.shape=normalize_shape([(-y,x) for x,y in self.shape])
    def mirror(self):self.shape=normalize_shape([(-x,y) for x,y in self.shape])
    def footprint(self,p):return frozenset((p[0]+x,p[1]+y) for x,y in self.shape)
    def valid(self,p):
        g=self.footprint(p)
        return self.phase in ('static','dynamic') and len(self.groups if self.phase=='static' else self.objects)<(4 if self.phase=='static' else 2) and g<=set(CELLS) and not(g&self.occupied)
    def place(self,p):
        if not self.valid(p):self.message='Invalid placement: overlap, boundary or object limit.';return False
        g=self.footprint(p)
        if self.phase=='static':self.groups.append(g)
        else:self.objects.append((g,self.direction))
        self.message='Placed. Right-click an object to remove it.';return True
    def remove(self,p):
        if self.phase=='static':self.groups=[g for g in self.groups if p not in g]
        elif self.phase=='dynamic':self.objects=[(g,d) for g,d in self.objects if p not in g]
    def back(self):
        self.drag=False
        if self.phase=='dynamic':self.objects=[];self.phase='static';self.select(0)
        elif self.phase in ('warmup','robot'):self.states=[];self.deltas=[];self._robot_options=None;self.phase='dynamic';self.select(0)
        elif self.phase=='goal':self.robot=None;self.robot_history=None;self.times=None;self.phase='robot'
        elif self.phase=='ready':self.goal=None;self.optimal_steps=None;self.phase='goal'
        self.message='Edit the current stage, then continue.'
    def advance(self):
        self.drag=False
        if self.phase=='static':
            if not 1<=len(self.groups)<=4:self.message='Place 1-4 static objects first.';return
            self.phase='dynamic';self.select(0);self.message='Select shape and direction; place 1-2 objects.'
        elif self.phase=='dynamic':
            if not 1<=len(self.objects)<=2:self.message='Place 1-2 dynamic objects first.';return
            self.states=[tuple(self.objects)];self.deltas=[];self._robot_options=None;self.phase='warmup';self.message='Advance obstacles twice before placing the robot.'
        elif self.phase=='warmup':
            new,ds,_=update_dynamic(self.static,self.states[-1]);self.states.append(new);self.deltas.append(ds)
            if len(self.deltas)==2:
                self.phase='robot';self.message='Choose a green outlined robot cell.'
                if not self.robot_options():self.message='No valid robot cells. Go back and edit the obstacles.'
            else:self.message='Warmup 1/2 complete. Advance once more.'
    def prehistory(self,p):
        if p in self.occupied or p not in CELLS or len(self.states)!=3:return None
        # Enumerate predecessors. WAIT first; prefer fewest actual moves.
        old0,old1,old2=self.states;ds0,ds1=self.deltas
        best=None
        for p0 in CELLS:
            if p0 in self.static or any(p0 in g for g,d in old0):continue
            for a0 in (4,0,1,2,3):
                p1,_=robot_move(p0,a0,self.static)
                if collision(p0,p1,old0,old1,ds0):continue
                for a1 in (4,0,1,2,3):
                    p2,_=robot_move(p1,a1,self.static)
                    if p2!=p or collision(p1,p2,old1,old2,ds1):continue
                    key=(int(p0!=p1)+int(p1!=p2),int(a0!=4)+int(a1!=4),p0,p1,a0,a1)
                    if best is None or key<best[0]:best=(key,(p0,p1,p2),(a0,a1))
        return best[1:] if best else None
    def robot_options(self):
        """Cache valid robot starts and their histories/reachable goal maps.
        Same acceptance rules as choose(), computed only once per warmup.
        """
        if len(self.states)!=3:return {}
        if self._robot_options is None:
            options={};st=self.static;ob=self.current_objects;occupied=self.occupied
            table=robot_table(st);future=schedule(st,ob,self.max_steps)
            for p in CELLS:
                if p in occupied:continue
                history=self.prehistory(p)
                if history is None:continue
                times=reachable(st,ob,p,self.max_steps,table,future)
                if any(q not in occupied and times[q[1],q[0]]>0 for q in CELLS):
                    options[p]=(history,times)
            self._robot_options=options
        return self._robot_options
    def choose(self,p):
        if self.phase=='robot':
            option=self.robot_options().get(p)
            if option is None:
                self.message='Invalid robot cell: no safe history or reachable free goal.';return False
            history,times=option
            self.robot=p;self.robot_history,self.warm_actions=history;self.times=times
            self.phase='goal';self.message='Choose a reachable free goal (green outlined cells).';return True
        if self.phase in ('goal','ready'):
            if p not in CELLS or p in self.occupied or p==self.robot or self.times[p[1],p[0]]<=0:
                self.message='Goal must be free, distinct, and reachable within the step limit.';return False
            self.goal=cell(p);self.optimal_steps=int(self.times[p[1],p[0]]);self.phase='ready';self.message='Ready. Start online MPC or click another reachable goal.';return True
        return False
    def scene(self):
        if self.phase!='ready':raise ValueError('Editor not ready')
        hist=np.stack([render(self.static,ob,p) for ob,p in zip(self.states,self.robot_history)])
        setup=dict(static_groups=[sorted(g) for g in self.groups],dynamic_before_warmup=[dict(cells=sorted(g),direction=d) for g,d in self.objects],warmup_actions=list(self.warm_actions),warmup_robot_positions=list(self.robot_history))
        return Scene(self.static,self.current_objects,self.robot,hist,self.goal,self.optimal_steps,self.seed,'custom','editor',setup)


def random_scene(seed, max_steps=64, min_steps=4, category='random'):
    """Two genuine, safe warm-up steps. Goal is accepted by time-space search.
    The selected shortest distance is reference metadata, not a planner input.
    """
    rng=np.random.default_rng(seed)
    for _ in range(10000):
        st=static_cells(static_map(rng)); ob=sample_dynamic(rng,st)
        if ob is None: continue
        free=set(CELLS)-st-frozenset().union(*(g for g,d in ob))
        if not free: continue
        p=pick(rng,sorted(free)); hist=[render(st,ob,p)]
        for _ in range(2):
            new,ds,_=update_dynamic(st,ob)
            safe=[a for a in range(5) if not collision(p,robot_move(p,a,st)[0],ob,new,ds)]
            if not safe: break
            p=robot_move(p,pick(rng,safe),st)[0];ob=new;hist.append(render(st,ob,p))
        if len(hist)!=3: continue
        times=reachable(st,ob,p,max_steps).reshape(64)
        ok=(times>=max(1,min_steps))
        # Match the dataset generator: no goal occupied by a dynamic object at initialization.
        for g,d in ob:
            for q in g:ok[cell(q)]=False
        if category!='random':
            _,_,_,_,_,cats,_=oracle(st,ob,cell(p),512,max_steps)
            ok &= cats==category
        goals=np.flatnonzero(ok)
        if not len(goals): continue
        goal=int(pick(rng,goals));return Scene(st,ob,p,np.stack(hist),goal,int(times[goal]),int(seed),category)
    raise RuntimeError('Could not sample scene. Try --min-steps 1 or --category random.')


def case_scene(a):
    tasks=read_tasks(a.tasks,a.split)
    task=next((t for t in tasks if t['task_id']==a.task_id),None)
    if task is None: raise ValueError(f'Task {a.task_id} not found in {a.split}')
    ds=NavigationDataset(a.data_dir/(a.split+'.npz'))
    st,ob,p,hist=ds.state(task['episode'],task['t'])
    return Scene(st,ob,p,hist,task['goal'],task['optimal_steps'],a.seed,task['category'],f'{a.split} task {a.task_id}')


def truth_view(st,ob,p):
    dynamic=np.zeros((8,8),bool);direction=np.zeros((8,8),int)
    for g,d in ob:
        for x,y in g:dynamic[y,x]=True;direction[y,x]=d+1
    return dict(robot=cell(p),static=occ(st).astype(bool),dynamic=dynamic,direction=direction)


def plain_view(v):
    return dict(robot=int(v['robot']) if v['robot'] is not None else None,static=v['static'].astype(int).tolist(),
                dynamic=v['dynamic'].astype(int).tolist(),direction=v['direction'].astype(int).tolist())


class Engine:
    def __init__(self,ev,planner):self.ev=ev;self.planner=planner
    @torch.inference_mode()
    def decoded_view(self,z):
        with torch.autocast(self.ev.device.type,dtype=torch.bfloat16,enabled=self.ev.amp):
            q=self.ev.decoder.decode(z)
        p=q['robot_xy'][0].cpu().numpy()
        return dict(robot=cell(p),static=q['static_mask'][0].cpu().numpy(),
                    dynamic=q['dynamic_mask'][0].cpu().numpy(),direction=q['direction'][0].cpu().numpy())
    @torch.inference_mode()
    def preview(self,history,goal,H):
        ev=self.ev;sync(ev.device);tic=time.perf_counter()
        plan,costs=self.planner.plan_first_costs(history,goal,H)
        sync(ev.device);ms=(time.perf_counter()-tic)*1000
        root_cost=np.array([np.inf if v is None else v for v in plan['root_field']]);sm=np.asarray(plan['decoded_static'],bool).reshape(8,8);root=plan['decoded_robot']
        frames=[]
        if plan['mode']=='shared_graph':
            rows=[dict(**v,horizon_cost=costs[v['action']]) for v in plan['first_actions']]
        else:rows=[dict(action=a,safe=False,cost=None,predicted_robot=root,horizon_cost=None) for a in range(5)]
        # Full H-step environment forecast remains visible even if the chosen
        # trajectory reaches the goal early. No invented post-goal robot motion.
        for t in range(1,len(plan['forecast_occupancy'])):
            dynamic=np.asarray(plan['forecast_occupancy'][t],bool).reshape(8,8)
            motion=np.asarray(plan['forecast_motion'][t],int).reshape(8,8)
            active=plan['mode']=='shared_graph' and t<=len(plan['sequence'])
            r=plan['planned_positions'][t] if active else None
            frames.append(dict(robot=r,static=sm.copy(),dynamic=dynamic,direction=np.where(motion==5,0,motion),action=plan['sequence'][t-1] if active else None,collision=False if active else None,goal_cost=float(root_cost[r]) if active and np.isfinite(root_cost[r]) else None))
        plan['display_extra_samples']=0
        return dict(action_costs=self.planner.ac.tolist(),plan=plan,planning_ms=ms,extra_diagnostic_ms=None,root_cost=root_cost.reshape(8,8),decoded_static=sm,decoded_robot=root,actions=rows,frames=frames,H=H)


class Episode:
    def __init__(self,scene,max_steps):self.scene=scene;self.max_steps=max_steps;self.reset()
    def reset(self):
        s=self.scene;self.st=s.static;self.ob=s.objects;self.p=s.robot;self.hist=s.history.copy();self.goal=s.goal
        self.steps=0;self.waits=0;self.action_cost=0.;self.status='ACTIVE';self.path=[self.p];self.log=[];self.total_ms=0.;self.total_nodes=0;self.last_action=None;self.last_error=None
    def execute(self,result):
        if self.status!='ACTIVE':return
        plan=result['plan'];a=int(plan['action']);before=truth_view(self.st,self.ob,self.p)
        self.total_ms+=result['planning_ms'];self.total_nodes+=plan['nodes']
        item=dict(step=self.steps+1,horizon=result['H'],planning_ms=result['planning_ms'],plan=plan,
                  before=plain_view(before),root_cost=[[float(v) if np.isfinite(v) else None for v in row] for row in result['root_cost']],decoded_static=result['decoded_static'].astype(int).tolist(),decoded_robot=result['decoded_robot'],action_diagnostics=result['actions'],extra_diagnostic_ms=result['extra_diagnostic_ms'],
                  predicted_frames=[dict(**plain_view(v),action=v['action'],collision=v['collision'],goal_cost=v['goal_cost']) for v in result['frames']])
        if a<0:self.status='NO FEASIBLE PLAN'
        else:
            # Exactly one selected action. Collision has priority over goal arrival.
            new,ds,_=update_dynamic(self.st,self.ob);q,_=robot_move(self.p,a,self.st)
            col=collision(self.p,q,self.ob,new,ds);self.ob=new;self.p=q
            self.hist=np.concatenate([self.hist[1:],render(self.st,new,q)[None]],axis=0)
            self.steps+=1;self.waits+=a==4;self.action_cost+=result["action_costs"][a];self.last_action=a;self.path.append(q)
            actual=truth_view(self.st,self.ob,self.p);pred=result['frames'][0]
            union=np.logical_or(actual['dynamic'],pred['dynamic']).sum();inter=np.logical_and(actual['dynamic'],pred['dynamic']).sum()
            self.last_error=dict(robot_exact=actual['robot']==pred['robot'],dynamic_iou=float(inter/max(1,union)),static_exact=bool(np.array_equal(actual['static'],pred['static'])))
            item.update(collision=int(col),prediction_check=self.last_error)
            if col:self.status='COLLISION'
            elif cell(q)==self.goal:self.status='SUCCESS'
            elif self.steps>=self.max_steps:self.status='TIMEOUT'
        item.update(after=plain_view(truth_view(self.st,self.ob,self.p)),status=self.status)
        self.log.append(item)
    def report(self):
        s=self.scene
        return dict(seed=s.seed,source=s.source,category=s.category,editor_setup=s.editor_setup,goal=list(xy(s.goal)),start=list(s.robot),
            optimal_steps=s.optimal_steps,weighted_action_cost=self.action_cost,steps=self.steps,wait_steps=self.waits,status=self.status,
            efficiency=s.optimal_steps/self.steps if self.status=='SUCCESS' and self.steps else None,
            mean_planning_ms=self.total_ms/max(1,len(self.log)),total_nodes=self.total_nodes,
            initial_history=s.history.tolist(),initial_static=sorted(s.static),
            initial_dynamic=[dict(cells=sorted(g),direction=d) for g,d in s.objects],
            path=self.path,trajectory=self.log)


def export(ep,folder):
    folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'episode.json',ep.report())


# UI uses a fixed logical canvas, scaled to the resizable window. No Pygame needed in headless mode.
W,HUI=1600,940
BG=(13,20,31); PANEL=(22,34,50); GRID=(48,64,82); TEXT=(232,240,249); MUTED=(157,177,197)
BLUE=(77,163,248); ORANGE=(249,162,72); GREEN=(68,207,150); RED=(244,99,113); STATIC=(91,109,129); CYAN=(105,219,239)

class Dashboard:
    def __init__(self,pg):
        self.pg=pg;self.canvas=pg.Surface((W,HUI));self.fonts={};self.forecast_page=0
    def text(self,s,x,y,size=18,color=TEXT,bold=False,center=False):
        k=(size,bold)
        if k not in self.fonts:self.fonts[k]=self.pg.font.SysFont('dejavusans',size,bold=bold)
        image=self.fonts[k].render(str(s),True,color);rect=image.get_rect()
        if center:rect.center=(int(x),int(y))
        else:rect.topleft=(int(x),int(y))
        self.canvas.blit(image,rect)
    def rect(self,r,c,radius=0,width=0):self.pg.draw.rect(self.canvas,c,r,width,border_radius=radius)
    def line(self,c,a,b,w=1):self.pg.draw.line(self.canvas,c,a,b,w)
    def panel(self,x,y,w,h):self.rect((x,y,w,h),PANEL,12)
    def board(self,v,goal,x,y,cs,path=None,plan=None):
        pg=self.pg;pad=max(1,cs//16)
        def center(q):return (int(x+(q[0]+.5)*cs),int(y+(q[1]+.5)*cs))
        for j in range(8):
            for i in range(8):
                r=(x+i*cs+pad,y+j*cs+pad,cs-2*pad,cs-2*pad)
                self.rect(r,(31,47,65),max(1,cs//12))
                if v['static'][j,i]:self.rect(r,STATIC,max(1,cs//12))
                if v['dynamic'][j,i]:
                    self.rect(r,ORANGE,max(1,cs//12));d=int(v['direction'][j,i])-1
                    if 0<=d<4:
                        dx,dy=DELTA[d];cx,cy=center((i,j));k=cs*.23
                        tip=(int(cx+dx*k),int(cy+dy*k));start=(int(cx-dx*k),int(cy-dy*k))
                        self.line(BG,start,tip,max(1,cs//12))
                        self.line(BG,tip,(int(tip[0]-dx*k*.65+dy*k*.55),int(tip[1]-dy*k*.65-dx*k*.55)),max(1,cs//12))
                        self.line(BG,tip,(int(tip[0]-dx*k*.65-dy*k*.55),int(tip[1]-dy*k*.65+dx*k*.55)),max(1,cs//12))
        if path and len(path)>1:
            pg.draw.lines(self.canvas,(77,120,178),False,[center(q) for q in path],max(2,cs//10))
        if plan:
            prev=xy(v['robot'])
            for k,q in enumerate(plan,1):
                c=center(q);p=center(prev);self.line(CYAN,p,c,max(2,cs//10))
                pg.draw.circle(self.canvas,CYAN,c,max(3,cs//6));self.text(k,c[0],c[1],max(9,cs//4),BG,True,True);prev=q
        if goal is not None:
            gx,gy=xy(goal);r=(x+gx*cs+pad,y+gy*cs+pad,cs-2*pad,cs-2*pad)
            self.rect(r,GREEN,max(1,cs//12),max(2,cs//12));cx,cy=center((gx,gy));self.text('G',cx,cy,max(12,cs//3),GREEN,True,True)
        if v['robot'] is not None:
            rp=xy(v['robot']);c=center(rp);pg.draw.circle(self.canvas,BLUE,c,max(4,int(cs*.31)));pg.draw.circle(self.canvas,TEXT,c,max(4,int(cs*.31)),max(1,cs//25));self.text('R',*c,max(10,cs//3),BG,True,True)
    def heatmap(self,costs,st,goal,x,y,cs):
        for j in range(8):
            for i in range(8):
                v=float(costs[j,i]);r=(x+i*cs+1,y+j*cs+1,cs-2,cs-2)
                if (i,j) in st:self.rect(r,STATIC,3);self.text('X',x+i*cs+cs/2,y+j*cs+cs/2,12,BG,True,True);continue
                # Fixed display scale, saturating above 20; numeric label remains actual value.
                t=min(1.,max(0.,v/20.));c=tuple(int(a+(b-a)*t) for a,b in zip((42,145,140),(177,63,75)))
                self.rect(r,c,3);self.text(f'{v:.1f}' if np.isfinite(v) else 'INF',x+i*cs+cs/2,y+j*cs+cs/2,12,TEXT,False,True)
                if j*8+i==goal:self.rect(r,GREEN,3,3)
    # Logical hit rectangles shared by rendering and the input handler.
    BOARD=(286,142,52)
    BUTTONS={'edit':(32,144,214,32),'random':(32,182,214,32),'replay':(32,220,214,32),
             'rotate':(32,393,102,30),'mirror':(144,393,102,30),'back':(32,465,102,32),
             'clear':(144,465,102,32),'next':(32,505,214,38),
             'play':(32,263,214,34),'step':(32,305,214,34)}
    def button(self,name,label,enabled=True,accent=False):
        r=self.BUTTONS[name];self.rect(r,(33,67,73) if enabled and accent else (31,47,65) if enabled else (27,37,49),5)
        self.text(label,r[0]+r[2]/2,r[1]+r[3]/2,14,CYAN if enabled and accent else TEXT if enabled else MUTED,True,True)
    def shape_rect(self,i):return (32+(i%3)*73,245+(i//3)*46,68,42)
    def shape_icon(self,shape,r,color):
        w=max(x for x,y in shape)+1;h=max(y for x,y in shape)+1;k=min(11,(r[2]-8)//w,(r[3]-8)//h)
        ox=r[0]+(r[2]-w*k)//2;oy=r[1]+(r[3]-h*k)//2
        for x,y in shape:self.rect((ox+x*k,oy+y*k,k-1,k-1),color,1)
    def direction_rect(self,i):return (32+i*54,430,50,28)
    def hit(self,p,r):return r[0]<=p[0]<r[0]+r[2] and r[1]<=p[1]<r[1]+r[3]
    def grid_cell(self,p):
        x,y,cs=self.BOARD;q=((p[0]-x)//cs,(p[1]-y)//cs)
        return q if q in CELLS else None
    def wrapped(self,s,x,y,width=210,size=13,color=MUTED,max_lines=3):
        words=str(s).split();line='';lines=[]
        k=(size,False)
        if k not in self.fonts:self.fonts[k]=self.pg.font.SysFont('dejavusans',size,bold=False)
        for word in words:
            test=(line+' '+word).strip()
            if line and self.fonts[k].size(test)[0]>width:lines.append(line);line=word
            else:line=test
        if line:lines.append(line)
        for i,l in enumerate(lines[:max_lines]):self.text(l,x,y+i*(size+4),size,color)
    def editor_panel(self,ed,auto):
        self.panel(20,100,238,498);self.text('SCENE EDITOR',32,112,18,TEXT,True)
        self.button('edit','New custom scene',accent=ed is None);self.button('random','Random environment')
        if ed is None:
            self.button('replay','Replay current scene');self.button('play','Pause' if auto else 'Play',accent=True);self.button('step','Single step')
            self.wrapped('Create a custom map or generate a new random environment.',32,360)
            self.wrapped('All networks frozen. Only one MPC action is executed per plan.',32,425)
            return
        self.text({'static':'1 / Static obstacles','dynamic':'2 / Dynamic obstacles','warmup':'3 / Warmup','robot':'4 / Robot position','goal':'5 / Goal position','ready':'5 / Ready'}[ed.phase],32,224,15,CYAN,True)
        if ed.phase in ('static','dynamic'):
            count=len(ed.groups) if ed.phase=='static' else len(ed.objects);limit=4 if ed.phase=='static' else 2
            for i in range(9 if ed.phase=='static' else 2):
                r=self.shape_rect(i);self.rect(r,(33,67,73) if i==ed.shape_index else (31,47,65),4)
                self.shape_icon(ed.shape if i==ed.shape_index else SHAPES[i][1],r,STATIC if ed.phase=='static' else ORANGE)
            self.button('rotate','Rotate 90°');self.button('mirror','Mirror',ed.phase=='static')
            if ed.phase=='dynamic':
                self.text(f'{count}/{limit} objects  |  Direction:',32,345,13,MUTED)
                for i,label in enumerate(('↑','↓','←','→')):
                    r=self.direction_rect(i);self.rect(r,(33,67,73) if ed.direction==i else (31,47,65),4);self.text(label,r[0]+25,r[1]+14,21,CYAN if ed.direction==i else TEXT,True,True)
            else:self.text(f'{count}/{limit} objects  |  min 1',32,432,14,MUTED)
        else:
            self.wrapped({'warmup':'Advance the real obstacle dynamics twice. No robot yet.', 'robot':'Click a green outlined cell to place the robot.', 'goal':'Click a green outlined cell to set the goal.', 'ready':'Scene validated. Start MPC or change the goal.'}[ed.phase],32,270,210,16,TEXT,5)
            if ed.phase=='warmup':self.text(f'{len(ed.deltas)} / 2 steps',32,370,22,CYAN,True)
            if ed.phase=='ready':self.text(f'Optimal: {ed.optimal_steps} steps',32,370,17,GREEN,True)
        self.button('back','Back',ed.phase!='static');self.button('clear','Clear all')
        labels={'static':'Next: dynamic','dynamic':'Next: warmup','warmup':'Advance one step','robot':'Place robot on grid','goal':'Place goal on grid','ready':'Start online demo'}
        enabled=ed.phase in ('static','dynamic','warmup','ready')
        self.button('next',labels[ed.phase],enabled,True)
        self.wrapped(ed.message,32,550,214,12,ORANGE if ('Invalid' in ed.message or 'must' in ed.message or 'No collision' in ed.message) else MUTED,3)
    def draw(self,ep,res,horizon,auto,delay,planning,notice,record,ed=None,mouse=None):
        self.canvas.fill(BG);self.text('DYNAMIC JEPA  /  LIVE MPC',24,17,31,TEXT,True)
        status='EDIT SCENE' if ed else ep.status;color=CYAN if ed or status=='ACTIVE' else GREEN if status=='SUCCESS' else RED
        self.text(status,1280,20,24,color,True);self.text(f'H{horizon} / E1   |   '+('AUTO' if auto else 'PAUSED')+('  / REC' if record else ''),1280,55,15,MUTED)
        self.editor_panel(ed,auto)
        self.panel(270,100,448,498);self.text('01  LIVE ENVIRONMENT',286,112,19,TEXT,True)
        bx,by,cs=self.BOARD
        if ed:
            # No fake robot/goal is rendered before the user places them.
            v=truth_view(ed.static,ed.current_objects,ed.robot or (0,0));v['robot']=cell(ed.robot) if ed.robot is not None else None
            self.board(v,ed.goal,bx,by,cs)
            if ed.phase=='robot':
                for q in ed.robot_options():
                    self.rect((bx+q[0]*cs+4,by+q[1]*cs+4,cs-8,cs-8),GREEN,4,2)
            if ed.phase in ('goal','ready'):
                for q in CELLS:
                    if q not in ed.occupied and q!=ed.robot and ed.times[q[1],q[0]]>0:self.rect((bx+q[0]*cs+4,by+q[1]*cs+4,cs-8,cs-8),GREEN,4,1)
            q=self.grid_cell(mouse) if mouse else None
            if q is not None and ed.phase in ('static','dynamic'):
                col=GREEN if ed.valid(q) else RED
                for x,y in ed.footprint(q):
                    if (x,y) in CELLS:self.rect((bx+x*cs+3,by+y*cs+3,cs-6,cs-6),col,4,3)
            hint={'robot':'Green outline: valid robot position','goal':'Green outline: reachable goal','ready':'Green outline: reachable goal','warmup':'Advance the real obstacles twice'}.get(ed.phase,'Drag / click to place  |  Right-click to remove')
            self.text(hint,286,570,13,MUTED)
        else:
            v=truth_view(ep.st,ep.ob,ep.p);seq=[xy(f['robot']) for f in res['frames'] if f['robot'] is not None] if res and ep.status=='ACTIVE' else []
            self.board(v,ep.goal,bx,by,cs,ep.path,seq);self.text('R robot   G goal   orange obstacles   cyan plan',286,570,13,MUTED)
        self.panel(730,100,316,498);self.text('02  STATIC COST FIELD',744,112,18,TEXT,True);self.text('Each cell → fixed goal (BFS)',744,139,14,MUTED)
        if not ed and res and ep.status in ('ACTIVE','NO FEASIBLE PLAN'):
            self.heatmap(res['root_cost'],frozenset((int(x),int(y)) for y,x in np.argwhere(res['decoded_static'])),ep.goal,746,168,35);self.text(f'Robot remaining D: {res["root_cost"].reshape(-1)[res["decoded_robot"]]:.2f}',744,466,17,GREEN,True)
            self.text('Low → high cost (20+ saturated)',744,491,13,MUTED);self.text(f'Weighted cost: move 1, WAIT {res["action_costs"][4]:g}.',744,511,13,MUTED)
        else:self.text('Available after first plan',744,190,16,MUTED)
        if not ed or ed.optimal_steps is not None:
            n=ed.optimal_steps if ed else ep.scene.optimal_steps;self.text(f'Min-step reference: {n} steps',744,549,15,MUTED);self.text('Offline reference only.',744,572,12,MUTED)
        self.panel(1058,100,522,498);self.text('03  DECISION & SEARCH',1072,112,19,TEXT,True)
        if ed:
            self.text('MPC starts after scene validation',1072,148,16,MUTED)
            self.wrapped('1. Static shapes   2. Dynamic shapes and directions   3. Advance twice   4. Place robot   5. Place reachable goal',1072,190,480,17,TEXT,5)
            self.wrapped('The two real obstacle transitions are preserved. The robot is placed only after warmup; a legal two-step robot history is reconstructed for its chosen cell.',1072,305,480,16,MUTED,5)
            if ed.robot_history:self.text('Robot history: '+' → '.join(map(str,ed.robot_history)),1072,445,15,CYAN)
            if ed.robot_history:self.text('Warmup actions: '+' / '.join(ACTIONS[i] for i in ed.warm_actions),1072,470,15,MUTED)
        else:
            self.text(f'Seed {ep.scene.seed} | {ep.scene.category}',1072,140,14,MUTED)
            self.text(f'Steps {ep.steps:02d}/{ep.max_steps}    WAIT {ep.waits}    Last '+(ACTIONS[ep.last_action] if ep.last_action is not None else '--'),1072,164,17,TEXT,True)
            self.text(f'First-action costs | H1 vs H{horizon}',1072,196,15,MUTED)
            if res and ep.status in ('ACTIVE','NO FEASIBLE PLAN'):
                p=res['plan'];self.text('ACTION',1076,222,13,MUTED,True);self.text('H1 GRAPH' if p['mode']=='shared_graph' else 'H1 FILTER',1210,222,13,MUTED,True);self.text('H1 COST',1340,222,13,MUTED,True);self.text(f'H{horizon} COST',1465,222,13,MUTED,True)
                for i,row in enumerate(res['actions']):
                    y=245+i*30;chosen=row['action']==p['action'];self.rect((1070,y-2,496,27),(33,67,73) if chosen else (28,43,60),5)
                    self.text(('> ' if chosen else '  ')+ACTIONS[i],1078,y,15,CYAN if chosen else TEXT,chosen);self.text('SAFE' if row['safe'] else 'REJECT',1210,y,15,GREEN if row['safe'] else RED,True);self.text(f'{row["cost"]:.2f}' if row['cost'] is not None else '--',1340,y,15,TEXT);self.text(f'{row["horizon_cost"]:.2f}' if row['horizon_cost'] is not None else '--',1465,y,15,CYAN if chosen else TEXT)
                # Compact preview; full sequence in five-frame forecast pages and export.
                seq=' '.join('UDLRW'[a] for a in p['sequence'][:30]) or 'NO VERIFIED PLAN'
                if len(p['sequence'])>30:seq+=' ...'
                self.text(f'Selected H{horizon} sequence ({len(p["sequence"])} actions)',1072,402,14,MUTED);self.wrapped(seq,1072,425,485,16,CYAN,1)
                self.text(f'Plan J: {p["score"]:.3f}' if p['score'] is not None else 'Plan J: --',1072,451,17,TEXT)
                self.text(f'JEPA samples: {p["nodes"]:,} | Graph edges: {p["graph_edges"]:,}',1072,475,15,TEXT)
                self.text(f'MPC latency: {res["planning_ms"]:.1f} ms (single root)',1072,498,15,MUTED)
                if p['score'] is not None:self.text(f'J = {p["planned_action_cost"]:.1f} + {p["terminal_cost"]:.1f} | {p["mode"]}',1072,520,13,MUTED)
                else:self.wrapped(str(p['failure_reason'])+' / '+str(p['last_reference_failure'] or ''),1072,520,485,12,ORANGE,2)
                self.text(f'Ref attempts: {p["reference_attempts"]}/{p["reference_attempt_limit"]} | Expansions: {p["reference_parents"]}/{p["reference_expansion_limit"]}',1072,575,13,MUTED)
            elif planning:self.text('Predicting reference and searching graph...',1072,252,19,CYAN)
            else:self.text('Episode ended. Replay or choose a new scene.',1072,252,16,color)
            if ep.last_error:
                e=ep.last_error;self.text(f'Last H1 vs truth: robot {"OK" if e["robot_exact"] else "MISS"} | dynamic IoU {e["dynamic_iou"]:.1%}',1072,553,14,GREEN if e['robot_exact'] and e['dynamic_iou']>.99 else ORANGE)
            if ep.status=='SUCCESS':self.text(f'Path efficiency: {ep.scene.optimal_steps/ep.steps:.1%}',1072,470,23,GREEN,True)
        self.panel(20,610,1560,262)
        if ed:
            self.text('04  INITIAL HISTORY  /  real simulator warmup',34,623,19,TEXT,True);self.text('These are observations, not JEPA predictions. Robot history appears after placement.',34,651,14,MUTED)
            for i in range(3):
                x=36+i*310;y=687;self.text(f't−{2-i}' if i<2 else 't (start)',x,y-17,14,MUTED,True)
                if i<len(ed.states):
                    rp=ed.robot_history[i] if ed.robot_history else None;vv=truth_view(ed.static,ed.states[i],rp or (0,0));vv['robot']=cell(rp) if rp is not None else None;self.board(vv,ed.goal if i==2 else None,x,y,20)
                else:self.rect((x,y,160,160),(28,43,60),6);self.text('not advanced',x+80,y+80,13,MUTED,center=True)
            self.wrapped('Static count 1–4. Training maps used 2–4; one static obstacle is a new test distribution. Goals must be reachable within the execution limit.',1010,700,510,15,MUTED,5)
        else:
            pages=(horizon+4)//5;page=max(0,min(self.forecast_page,pages-1));start=page*5
            self.text('04  SHARED SPACE-TIME FORECAST  /  selected trajectory',34,623,19,TEXT,True)
            self.text(f'Page {page+1}/{pages}  |  H{start+1}-H{min(horizon,start+5)}  |  [ / ] to browse',1030,625,15,CYAN,True)
            self.text('Arrows = decoded motion. After goal: environment forecast only. Failed plan: reference only.',34,651,14,MUTED)
            for i in range(5):
                t=start+i;x=36+i*310;y=687
                if t>=horizon:continue
                self.text(f'H{t+1}',x,y-17,14,CYAN if t==0 else MUTED,True)
                if res and ep.status in ('ACTIVE','NO FEASIBLE PLAN') and t<len(res['frames']):
                    f=res['frames'][t];self.board(f,ep.goal,x,y,20)
                    if f['action'] is not None:
                        self.text(ACTIONS[f['action']],x+174,y+6,14,TEXT,True);self.text('SAFE*',x+174,y+30,13,GREEN);self.text(f'D {f["goal_cost"]:.2f}' if f['goal_cost'] is not None else 'D INF',x+174,y+52,13,MUTED)
                        if t==0:self.text('EXECUTE',x+174,y+83,13,CYAN,True)
                    else:self.text('AFTER GOAL' if res['plan']['action']>=0 else 'REF ONLY',x+174,y+6,13,MUTED)
                    ref=res['plan']['reference_sequence']
                    if t<len(ref):self.text('Ref: '+ACTIONS[ref[t]],x+174,y+110,13,MUTED)
                else:self.rect((x,y,160,160),(28,43,60),6);self.text('not planned',x+80,y+80,13,MUTED,center=True)
        self.text('EDITOR: drag/click, R rotate, F mirror | LIVE: SPACE play, N step, G random, R replay, 1-5 / +/- H, [ ] pages, , . speed, S screenshot, L export',24,882,14,TEXT)
        self.text(notice or ('Editing: no model inference' if ed else 'Planning...' if planning else f'Playback interval: {delay:.2f}s | *Predicted safe, not guaranteed.'),24,909,14,MUTED)
        return self.canvas


def load_engine(a):
    dev=torch.device(a.device)
    if dev.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.set_float32_matmul_precision('high')
    paths=[a.world_model,a.decoder];hashes=[sha(p) for p in paths]
    world,_=load_model(a.world_model,dev);decoder,_=load_decoder(a.decoder,dev,a.world_model)
    for m in (world,decoder):m.requires_grad_(False).eval()
    amp=dev.type=='cuda' and not a.no_amp and torch.cuda.is_bf16_supported()
    ev=PhysicalEval(world,decoder,dev,amp,a.batch_size)
    return Engine(ev,SharedMPC(ev,a.batch_size,a.max_reference_expansions,a.max_reference_attempts)),paths,hashes


def gui(a,engine,scene,session):
    try:import pygame as pg
    except ImportError:raise SystemExit('Pygame missing. Install with: python -m pip install pygame')
    pg.init();pg.display.set_caption('JEPA World Model MPC | Dynamic JEPA - Scene Editor & Live MPC')
    screen=pg.display.set_mode((a.width,a.height),pg.RESIZABLE);dash=Dashboard(pg);clock=pg.time.Clock()
    ep=Episode(scene,a.max_steps) if scene else None;ed=None if scene else SceneEditor(a.seed,a.max_steps)
    H=a.horizon;delay=a.interval;auto=a.auto and ep is not None;pending_step=False;res=None;notice='';serial=0;seed=a.seed
    folder=session/f'episode_{serial:03d}';running=True;future=None;ready_at=0.;recorded=False
    pool=ThreadPoolExecutor(max_workers=1)
    def save_frame(tag):
        folder.mkdir(parents=True,exist_ok=True);p=folder/f'{tag}.png';pg.image.save(dash.canvas,str(p));return p
    def logical(p):
        sw,sh=screen.get_size();scale=min(sw/W,sh/HUI);ww,hh=int(W*scale),int(HUI*scale);ox=(sw-ww)//2;oy=(sh-hh)//2
        return (int((p[0]-ox)*W/max(1,ww)),int((p[1]-oy)*HUI/max(1,hh)))
    def switch(new_scene=None,new_editor=None,play=False):
        nonlocal ep,ed,auto,pending_step,res,recorded,notice,serial,folder
        if ep is not None:export(ep,folder);serial+=1;folder=session/f'episode_{serial:03d}'
        ep=Episode(new_scene,a.max_steps) if new_scene else None;ed=new_editor;auto=play and ep is not None;pending_step=False;res=None;recorded=False;notice='';dash.forecast_page=0
    def new_random():
        nonlocal seed,notice
        seed+=1
        try:switch(new_scene=random_scene(seed,a.max_steps,a.min_steps,a.category))
        except RuntimeError as ex:notice=str(ex)
    def new_editor():
        nonlocal seed
        seed+=1;switch(new_editor=SceneEditor(seed,a.max_steps))
    def blocked():
        nonlocal notice
        if future is not None:notice='Current inference is finishing. Try again when the plan appears.';return True
        return False
    try:
        while running:
            for e in pg.event.get():
                if e.type==pg.QUIT:running=False;continue
                if e.type==pg.VIDEORESIZE:screen=pg.display.set_mode((max(640,e.w),max(420,e.h)),pg.RESIZABLE);continue
                if e.type==pg.MOUSEBUTTONDOWN:
                    p=logical(e.pos);q=dash.grid_cell(p)
                    if e.button==3:
                        if ed and q is not None:ed.remove(q);ed.drag=False
                        continue
                    if e.button!=1:continue
                    if dash.hit(p,dash.BUTTONS['edit']):
                        if not blocked():new_editor()
                        continue
                    if dash.hit(p,dash.BUTTONS['random']):
                        if not blocked():new_random()
                        continue
                    if ed:
                        if dash.hit(p,dash.BUTTONS['back']):ed.back();continue
                        if dash.hit(p,dash.BUTTONS['clear']):ed.clear();continue
                        if dash.hit(p,dash.BUTTONS['next']):
                            if ed.phase=='ready':switch(new_scene=ed.scene(),play=False)
                            else:ed.advance()
                            continue
                        if ed.phase in ('static','dynamic'):
                            if dash.hit(p,dash.BUTTONS['rotate']):ed.rotate();continue
                            if ed.phase=='static' and dash.hit(p,dash.BUTTONS['mirror']):ed.mirror();continue
                            chosen=False
                            for i in range(9 if ed.phase=='static' else 2):
                                if dash.hit(p,dash.shape_rect(i)):
                                    if i!=ed.shape_index:ed.select(i)
                                    ed.drag=True;chosen=True;break
                            if chosen:continue
                            if ed.phase=='dynamic':
                                for i in range(4):
                                    if dash.hit(p,dash.direction_rect(i)):ed.direction=i;chosen=True;break
                            if chosen:continue
                            if q is not None:ed.drag=True
                        elif q is not None:ed.choose(q)
                    elif ep is not None:
                        if dash.hit(p,dash.BUTTONS['replay']):
                            if not blocked():switch(new_scene=ep.scene)
                        elif dash.hit(p,dash.BUTTONS['play']):auto=not auto;pending_step=False;notice=''
                        elif dash.hit(p,dash.BUTTONS['step']):auto=False;pending_step=True;notice=''
                    continue
                if e.type==pg.MOUSEBUTTONUP and e.button==1:
                    if ed and ed.drag:
                        q=dash.grid_cell(logical(e.pos));ed.drag=False
                        if q is not None:ed.place(q)
                    continue
                if e.type!=pg.KEYDOWN:continue
                k=e.key
                if k==pg.K_ESCAPE:running=False;continue
                if k==pg.K_s:notice='Saved '+str(save_frame(f'screenshot_{time.time_ns()}'));continue
                if k==pg.K_g:
                    if not blocked():new_random()
                    continue
                if ed:
                    if ed.phase in ('static','dynamic'):
                        if k==pg.K_r:ed.rotate()
                        elif k==pg.K_f and ed.phase=='static':ed.mirror()
                        elif ed.phase=='dynamic' and k in (pg.K_UP,pg.K_DOWN,pg.K_LEFT,pg.K_RIGHT):ed.direction=(pg.K_UP,pg.K_DOWN,pg.K_LEFT,pg.K_RIGHT).index(k)
                    continue
                if k==pg.K_SPACE:auto=not auto;pending_step=False;notice=''
                elif k in (pg.K_n,pg.K_RIGHT):auto=False;pending_step=True;notice=''
                elif k in (pg.K_EQUALS,pg.K_PLUS,pg.K_KP_PLUS,pg.K_MINUS,pg.K_KP_MINUS):
                    if ep.status in ('ACTIVE','NO FEASIBLE PLAN') and not blocked():
                        ep.status='ACTIVE'  # explicit manual experiment, never automatic fallback
                        delta=-1 if k in (pg.K_MINUS,pg.K_KP_MINUS) else 1
                        H=max(1,min(a.max_reference_expansions,H+delta));auto=False;pending_step=False;res=None;recorded=False;notice='';dash.forecast_page=0
                elif k==pg.K_LEFTBRACKET:dash.forecast_page=max(0,dash.forecast_page-1)
                elif k==pg.K_RIGHTBRACKET:dash.forecast_page=min((H-1)//5,dash.forecast_page+1)
                elif k==pg.K_PERIOD:delay=max(.05,delay/1.4);notice=''
                elif k==pg.K_COMMA:delay=min(8,delay*1.4);notice='' 
                elif k==pg.K_l:export(ep,folder);notice='Exported '+str(folder/'episode.json')
                elif k==pg.K_r:
                    if not blocked():switch(new_scene=ep.scene)
                elif k in (pg.K_1,pg.K_2,pg.K_3,pg.K_4,pg.K_5):
                    if ep.status in ('ACTIVE','NO FEASIBLE PLAN') and not blocked():ep.status='ACTIVE';H=min(a.max_reference_expansions,k-pg.K_1+1);auto=False;pending_step=False;res=None;recorded=False;notice='';dash.forecast_page=0
            if not running:break
            if future is not None and future.done():
                res=future.result();future=None;ready_at=time.monotonic();recorded=False
                if res['plan']['action']<0:
                    auto=False;pending_step=False;notice='Planning stopped: '+str(res['plan']['failure_reason'])+' (L export, R replay or manually change H)'
                    # Record failure without executing any robot action. Keep the failed forecast visible.
                    ep.execute(res);export(ep,folder)
            if ep is not None and res is None and future is None and ep.status=='ACTIVE':
                future=pool.submit(engine.preview,ep.hist.copy(),ep.goal,H);recorded=False
            canvas=dash.draw(ep,res,H,auto,delay,future is not None,notice,a.record,ed,logical(pg.mouse.get_pos()))
            sw,sh=screen.get_size();scale=min(sw/W,sh/HUI);size=(int(W*scale),int(HUI*scale));screen.fill(BG)
            screen.blit(pg.transform.smoothscale(canvas,size),((sw-size[0])//2,(sh-size[1])//2));pg.display.flip()
            if ep is not None:
                if a.record and res is not None and ep.status=='ACTIVE' and not recorded:
                    save_frame(f'plan_{ep.steps:03d}_H{H}');recorded=True
                if ep.status=='ACTIVE' and res is not None and (pending_step or (auto and time.monotonic()-ready_at>=delay)):
                    ep.execute(res);pending_step=False;res=None;recorded=False;export(ep,folder)
                    print(f'step {ep.steps} | {ACTIONS[ep.last_action] if ep.last_action is not None else "--"} | {ep.p} | {ep.status}',flush=True)
                    if ep.status!='ACTIVE':
                        auto=False;dash.draw(ep,None,H,auto,delay,False,'',a.record)
                        if a.record:save_frame('final')
                if ep.status!='ACTIVE':pending_step=False
            clock.tick(30)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        if ep is not None:export(ep,folder)
        pg.quit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda');p.add_argument('--world-model',type=Path,default=Path('runs/jepa/best_motion.pt'));p.add_argument('--decoder',type=Path,default=Path('runs/decoder/best.pt'))
    p.add_argument('--horizon',type=int,default=15);p.add_argument('--max-reference-expansions',type=int,default=128);p.add_argument('--max-reference-attempts',type=int,default=5);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--no-amp',action='store_true');p.add_argument('--seed',type=int,default=None);p.add_argument('--category',choices=('random',*CLASSES),default='random');p.add_argument('--min-steps',type=int,default=4);p.add_argument('--max-steps',type=int,default=64)
    p.add_argument('--task-id',type=int,default=None);p.add_argument('--tasks',type=Path,default=Path('benchmarks/tasks.csv'));p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--split',choices=('val','test'),default='test')
    p.add_argument('--random-start',action='store_true',help='Start directly in a random scene rather than the editor');p.add_argument('--width',type=int,default=1600);p.add_argument('--height',type=int,default=940);p.add_argument('--interval',type=float,default=.6);p.add_argument('--auto',action='store_true');p.add_argument('--record',action='store_true');p.add_argument('--headless',action='store_true');p.add_argument('--output-dir',type=Path,default=Path('runs/demo'));a=p.parse_args()
    if a.seed is None:a.seed=int(np.random.SeedSequence().generate_state(1)[0])
    if not (1<=a.horizon<=a.max_reference_expansions and a.max_reference_attempts>=1):p.error('Require positive H <= max-reference-expansions and positive max-reference-attempts')
    if not (0<=a.seed and 1<=a.min_steps<=a.max_steps and a.batch_size>0 and a.interval>=0 and a.width>=640 and a.height>=420):p.error('Invalid seed, step limits, batch size, interval or window size')
    if not a.headless:
        try:import pygame
        except ImportError:p.error('Pygame required: python -m pip install pygame')
    engine,paths,hashes=load_engine(a)
    scene=case_scene(a) if a.task_id is not None else random_scene(a.seed,a.max_steps,a.min_steps,a.category) if (a.headless or a.random_start or a.auto or a.category!='random') else None
    session=a.output_dir/f'session_{time.strftime("%Y%m%d_%H%M%S")}_{time.time_ns()%1000000000:09d}';session.mkdir(parents=True)
    atomic_json(session/'config.json',dict(seed=a.seed,horizon=a.horizon,objective="raw_action_cost_plus_reverse_bfs",action_costs=engine.planner.ac.tolist(),execution_horizon=1,max_reference_expansions=a.max_reference_expansions,max_reference_attempts=a.max_reference_attempts,amp=engine.ev.amp,checkpoints=dict(zip(map(str,paths),hashes))))
    print(f'JEPA World Model MPC | H{a.horizon} E1 | {session}',flush=True)
    if scene:print(f'seed={scene.seed} | goal={xy(scene.goal)} | reference={scene.optimal_steps}',flush=True)
    else:print('Custom scene editor ready. No model inference until Start online demo.',flush=True)
    try:
        if a.headless:
            ep=Episode(scene,a.max_steps)
            while ep.status=='ACTIVE':
                res=engine.preview(ep.hist,ep.goal,a.horizon);ep.execute(res)
                print(f'step {ep.steps}: {res["plan"]["sequence"]} | {ep.p} | {ep.status}',flush=True)
                export(ep,session/'episode_000')
        else:gui(a,engine,scene,session)
    finally:
        if [sha(p) for p in paths]!=hashes:raise RuntimeError('Checkpoint changed during demo')
        print('Frozen checkpoint hashes verified unchanged.',flush=True)

if __name__=='__main__':main()
