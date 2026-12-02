"""Structured spatio-temporal JEPA encoder, action-conditioned predictor and EMA target."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint



class TransformerBlock(nn.Module):
    """Pre-LN, joint multi-head self-attention, GELU FFN, residual connections."""
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        if dim % heads:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.heads = heads
        self.head_dim = dim//heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim,3*dim)
        self.proj = nn.Linear(dim,dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim,dim*mlp_ratio),nn.GELU(),nn.Linear(dim*mlp_ratio,dim))

    def forward(self, x):
        b,n,d = x.shape
        q,k,v = self.qkv(self.norm1(x)).reshape(b,n,3,self.heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False)
        x = x + self.proj(y.transpose(1,2).reshape(b,n,d))
        return x + self.ffn(self.norm2(x))


def init_weights(m):
    if isinstance(m,(nn.Linear,nn.Conv2d)):
        nn.init.trunc_normal_(m.weight,std=.02)
        if m.bias is not None:nn.init.zeros_(m.bias)


class Encoder(nn.Module):
    def __init__(self, history_frames=3, embed_dim=384, depth=8, num_heads=6,
                 mlp_ratio=4, gradient_checkpointing=False):
        super().__init__()
        if min(history_frames,embed_dim,depth,num_heads,mlp_ratio)<1 or embed_dim%num_heads:
            raise ValueError('Invalid encoder dimensions')
        self.history_frames=history_frames; self.embed_dim=embed_dim
        self.latent_shape=(history_frames,64,embed_dim)
        self.gradient_checkpointing=gradient_checkpointing
        self.config=dict(history_frames=history_frames,embed_dim=embed_dim,depth=depth,num_heads=num_heads,mlp_ratio=mlp_ratio,gradient_checkpointing=gradient_checkpointing)
        self.patch_embed=nn.Conv2d(1,embed_dim,4,4)
        self.spatial_pos=nn.Parameter(torch.empty(1,1,64,embed_dim))
        self.temporal_pos=nn.Parameter(torch.empty(1,history_frames,1,embed_dim))
        self.blocks=nn.ModuleList(TransformerBlock(embed_dim,num_heads,mlp_ratio) for _ in range(depth))
        self.norm=nn.LayerNorm(embed_dim,elementwise_affine=False)
        self.apply(init_weights)
        for p in (self.spatial_pos,self.temporal_pos):nn.init.trunc_normal_(p,std=.02)
    def forward(self,history):
        if history.ndim==4: history=history.unsqueeze(2)
        if history.ndim!=5 or tuple(history.shape[1:])!=(self.history_frames,1,32,32):raise ValueError('Expected [B,T,1,32,32]')
        if history.dtype==torch.uint8:history=history.float()/255
        elif not history.is_floating_point():raise TypeError('Expected uint8 or normalized float')
        b,t=history.shape[:2]
        x=self.patch_embed(history.to(self.patch_embed.weight.dtype).reshape(b*t,1,32,32)).flatten(2).transpose(1,2).reshape(b,t,64,self.embed_dim)
        x=(x+self.spatial_pos.to(x.dtype)+self.temporal_pos.to(x.dtype)).reshape(b,t*64,self.embed_dim)
        for block in self.blocks:
            x=checkpoint(block,x,use_reentrant=False) if self.gradient_checkpointing and self.training and torch.is_grad_enabled() else block(x)
        return self.norm(x).reshape(b,*self.latent_shape)


class Predictor(nn.Module):
    def __init__(self,history_frames=3,embed_dim=384,depth=8,num_heads=6,mlp_ratio=4,action_dim=5,gradient_checkpointing=False):
        super().__init__()
        if min(history_frames,embed_dim,depth,num_heads,mlp_ratio,action_dim)<1 or embed_dim%num_heads:raise ValueError('Invalid predictor dimensions')
        self.latent_shape=(history_frames,64,embed_dim);self.action_dim=action_dim;self.gradient_checkpointing=gradient_checkpointing
        self.config=dict(history_frames=history_frames,embed_dim=embed_dim,depth=depth,num_heads=num_heads,mlp_ratio=mlp_ratio,action_dim=action_dim,gradient_checkpointing=gradient_checkpointing)
        self.action_embed=nn.Embedding(action_dim,embed_dim)
        self.spatial_pos=nn.Parameter(torch.empty(1,1,64,embed_dim));self.temporal_pos=nn.Parameter(torch.empty(1,history_frames,1,embed_dim))
        self.blocks=nn.ModuleList(TransformerBlock(embed_dim,num_heads,mlp_ratio) for _ in range(depth))
        # Each block sees an action token and receives an independent additive action projection.
        self.action_proj=nn.ModuleList(nn.Linear(embed_dim,embed_dim) for _ in range(depth))
        self.delta=nn.Linear(embed_dim,embed_dim);self.norm=nn.LayerNorm(embed_dim,elementwise_affine=False)
        self.apply(init_weights)
        for p in (self.spatial_pos,self.temporal_pos,self.action_embed.weight):nn.init.trunc_normal_(p,std=.02)
    def forward(self,z,action):
        if z.ndim!=4 or tuple(z.shape[1:])!=self.latent_shape or action.shape!=(len(z),):raise ValueError('Expected z [B,T,64,D] and action [B]')
        b=len(z);d=z.shape[-1];a=self.action_embed(action.long()).to(z.dtype)
        x=(z+self.spatial_pos.to(z.dtype)+self.temporal_pos.to(z.dtype)).reshape(b,-1,d)
        for block,proj in zip(self.blocks,self.action_proj):
            x=torch.cat([a[:,None],x+proj(a).to(x.dtype)[:,None]],dim=1)
            x=checkpoint(block,x,use_reentrant=False) if self.gradient_checkpointing and self.training and torch.is_grad_enabled() else block(x)
            x=x[:,1:]
        return self.norm(z+self.delta(x).reshape_as(z))
    def rollout(self,z,actions):
        if actions.ndim!=2 or len(actions)!=len(z) or actions.shape[1]<1:raise ValueError('Expected [B,H] actions')
        states=[]
        for a in actions.unbind(1):z=self(z,a);states.append(z)
        return torch.stack(states,1)
    def all_actions(self,z):
        b=len(z);a=torch.arange(self.action_dim,device=z.device).expand(b,-1).reshape(-1)
        return self(z.repeat_interleave(self.action_dim,0),a).reshape(b,self.action_dim,*self.latent_shape)


class DynamicJEPA(nn.Module):
    def __init__(self,encoder_config=None,predictor_config=None):
        super().__init__(); self.online_encoder=Encoder(**(encoder_config or {}));self.predictor=Predictor(**(predictor_config or {}))
        if self.online_encoder.latent_shape!=self.predictor.latent_shape:raise ValueError('Latent shape mismatch')
        self.target_encoder=copy.deepcopy(self.online_encoder).requires_grad_(False).eval()
        # Recover per-pixel grayscale class (0/85/170/255) from each token locally.
        self.appearance_head=nn.Sequential(nn.Linear(self.online_encoder.embed_dim,256),nn.GELU(),nn.Linear(256,16*4))
    def train(self,mode=True):super().train(mode);self.target_encoder.eval();return self
    def forward(self,history,actions):return self.predictor.rollout(self.online_encoder(history),actions)
    def appearance(self,z):return self.appearance_head(z).reshape(*z.shape[:-1],16,4)
    def trainable(self):return list(self.online_encoder.parameters())+list(self.predictor.parameters())+list(self.appearance_head.parameters())
    @torch.no_grad()
    def update_target(self,momentum):
        for t,o in zip(self.target_encoder.parameters(),self.online_encoder.parameters()):t.lerp_(o,1-momentum)


def load_model(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=False);m=DynamicJEPA(ck['encoder_config'],ck['predictor_config']);m.load_state_dict(ck['model']);return m.to(device).eval(),ck
