"""Physical decoder for structured JEPA latents. No latent correction or feedback."""
import torch
from torch import nn
from models import TransformerBlock
from utils import sha



class StructuredPhysicalDecoder(nn.Module):
    def __init__(self,history_frames=3,embed_dim=384,width=512,depth=6,num_heads=8):
        super().__init__()
        self.config=dict(history_frames=history_frames,embed_dim=embed_dim,width=width,depth=depth,num_heads=num_heads)
        self.latent_shape=(history_frames,64,embed_dim)
        self.fusion=nn.Sequential(nn.Linear(history_frames*embed_dim,width),nn.GELU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.pos=nn.Parameter(torch.empty(1,64,width));nn.init.trunc_normal_(self.pos,std=.02)
        self.blocks=nn.ModuleList(TransformerBlock(width,num_heads,4) for _ in range(depth))
        self.norm=nn.LayerNorm(width)
        self.heads=nn.ModuleDict({k:nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,n)) for k,n in [('robot',1),('static',1),('dynamic',1),('direction',4),('motion',5)]})
        self.count=nn.Sequential(nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,z):
        if z.ndim!=4 or tuple(z.shape[1:])!=self.latent_shape:raise ValueError(f'Expected [B,{self.latent_shape}]')
        local=self.fusion(z.transpose(1,2).reshape(len(z),64,-1).to(self.fusion[0].weight.dtype))
        x=local+self.pos.to(local.dtype)
        for block in self.blocks:x=block(x)
        f=torch.cat([local,self.norm(x)],-1)
        p={k:head(f) for k,head in self.heads.items()}
        for k in ('robot','static','dynamic'):p[k]=p[k].squeeze(-1)
        p['count']=self.count(torch.cat([f.mean(1),f.amax(1)],-1))
        return p
    @torch.no_grad()
    def decode(self,z):
        p=self(z);r=p['robot'].argmax(-1);o=p['dynamic']>=0;grid=lambda x:x.reshape(-1,8,8)
        return dict(robot_xy=torch.stack([r%8,r//8],-1),robot_probability=grid(p['robot'].float().softmax(-1)),static_mask=grid(p['static']>=0),dynamic_mask=grid(o),dynamic_probability=grid(p['dynamic'].float().sigmoid()),direction=grid((p['direction'].argmax(-1)+1)*o),motion=grid((p['motion'].argmax(-1)+1)*o),direction_probability=p['direction'].float().softmax(-1).reshape(-1,8,8,4),motion_probability=p['motion'].float().softmax(-1).reshape(-1,8,8,5),count=p['count'].argmax(-1)+1)


def load_decoder(path,device='cpu',world_model_path=None):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if world_model_path is not None and sha(world_model_path)!=ck['world_hash']:raise ValueError('Decoder/JEPA checkpoint mismatch')
    m=StructuredPhysicalDecoder(**ck['decoder_config']);m.load_state_dict(ck['decoder']);return m.to(device).eval(),ck
