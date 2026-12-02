"""Small CPU regression tests. No dataset or pretrained weights required."""
import unittest
import numpy as np
import torch
from models import DynamicJEPA
from decoder import StructuredPhysicalDecoder
from planning import SharedMPC, graph_search, decoded_collision, move_table, static_distance


class ExactEmptyModel:
    """Deterministic test double; never used by the deployed planner."""
    device = torch.device('cpu')

    def encode(self, history):
        return torch.as_tensor(history, dtype=torch.long)

    def decode_root(self, z):
        r, occ, _ = self.decode(z)
        return r, occ, np.zeros_like(occ)

    def predict(self, z, actions):
        t, r = z.numpy().T
        return torch.as_tensor(np.stack([t+1, move_table(np.zeros(64,bool))[r,actions]], 1))

    def decode(self, z):
        return z.numpy()[:,1], np.zeros((len(z),64),bool), np.zeros((len(z),64),int)


class CoreTests(unittest.TestCase):
    def test_models(self):
        torch.set_num_threads(2)
        cfg=dict(embed_dim=24,depth=1,num_heads=4)
        model=DynamicJEPA(cfg,cfg).eval()
        decoder=StructuredPhysicalDecoder(embed_dim=24,width=32,depth=1,num_heads=4).eval()
        with torch.inference_mode():
            z=model.online_encoder(torch.zeros((2,3,1,32,32),dtype=torch.uint8))
            self.assertEqual(tuple(z.shape),(2,3,64,24))
            p=model.predictor.rollout(z,torch.zeros((2,3),dtype=torch.long))
            self.assertEqual(tuple(p.shape),(2,3,3,64,24))
            self.assertEqual(tuple(decoder.decode(p[:,-1])['dynamic_mask'].shape),(2,8,8))

    def test_static_detour(self):
        st=np.zeros(64,bool);st[np.arange(7)*8+1]=True
        self.assertEqual(static_distance(st,0)[2],16.)

    def test_vertex_and_edge(self):
        prev=np.zeros((2,64),bool);nxt=prev.copy();motion=np.zeros((2,64),int)
        # Robot moves 0 -> 1. Case 0: occupied destination. Case 1: object swaps 1 -> 0.
        nxt[0,1]=True;prev[1,1]=True;nxt[1,0]=True;motion[1,0]=3
        self.assertTrue(decoded_collision(np.array([0,0]),prev,np.array([1,1]),nxt,motion).all())

    def test_variable_horizon(self):
        for h in (1,5,15,20):
            occ=np.zeros((h+1,64),bool);mot=np.zeros((h+1,64),int)
            p,_,_=graph_search(np.zeros(64,bool),0,2,occ,mot,h)
            self.assertEqual(p['action'],3);self.assertEqual(p['score'],2.)
            planner=SharedMPC(ExactEmptyModel())
            q=planner.plan(np.array([[0,0]]),[2],h)[0]
            self.assertEqual(q['score'],p['score']);self.assertEqual(q['sequence'],p['sequence'])
            self.assertEqual(q['mode'],'shared_graph')
            self.assertLessEqual(q['nodes'],6*h)

    def test_budget_exhaustion(self):
        planner=SharedMPC(ExactEmptyModel(),max_reference_expansions=2)
        p=planner.plan(np.array([[0,0]]),[7],15)[0]
        self.assertEqual(p['action'],-1)
        self.assertEqual(p['failure_reason'],'reference_expansion_budget')
        self.assertEqual(p['reference_parents'],2)
        self.assertEqual(p['nodes'],10)


if __name__=='__main__':unittest.main()
