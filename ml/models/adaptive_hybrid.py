"""Frozen-XLS-R features + local spectral CNN + acoustic-aware adaptive fusion/TCN."""
import torch
from torch import nn
import torch.nn.functional as F

class ReverseGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):
        ctx.scale=scale
        return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):
        return -ctx.scale*grad,None

class MaskedConv(nn.Module):
    def __init__(self,d,k=3,dilation=1):
        super().__init__()
        self.conv=nn.Conv1d(d,d,k,padding=dilation*(k//2),dilation=dilation)
        self.norm=nn.LayerNorm(d)
    def forward(self,x,valid):
        h=self.conv((x*valid[:,:,None]).transpose(1,2)).transpose(1,2)
        return F.gelu(self.norm(h))*valid[:,:,None]

class AdaptiveHybrid(nn.Module):
    def __init__(self,ssl_dim=1024,d=256,num_languages=3):
        super().__init__()
        self.ssl=nn.Sequential(nn.LayerNorm(ssl_dim),nn.Linear(ssl_dim,d),nn.GELU(),nn.LayerNorm(d))
        self.spec=nn.Sequential(nn.Conv1d(64,96,5,padding=2),nn.GELU(),nn.Conv1d(96,d,1))
        self.spec_norm=nn.LayerNorm(d)
        # Three acoustic descriptors (relative energy, spectral flatness and flux).
        self.fusion_gate=nn.Sequential(nn.Linear(2*d+3,96),nn.GELU(),nn.Linear(96,1))
        self.contexts=nn.ModuleList([MaskedConv(d,dilation=v) for v in (1,4,16)])
        self.temporal_gate=nn.Sequential(nn.Linear(d+3,96),nn.GELU(),nn.Linear(96,3))
        self.refine=MaskedConv(d,dilation=1)
        self.norm=nn.LayerNorm(d)
        self.drop=nn.Dropout(.15)
        self.frame=nn.Linear(d,1)
        self.pool=nn.Linear(d,1)
        self.utt=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,1))
        self.language=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,num_languages))
    def forward(self,ssl,mel,acoustic,valid,grl_scale=0.0):
        # ssl [B,T,1024], mel [B,T,64], acoustic [B,T,3], valid [B,T]
        m=valid[:,:,None]
        a=self.ssl(ssl)*m
        b=self.spec_norm(self.spec((mel*m).transpose(1,2)).transpose(1,2))*m
        g=torch.sigmoid(self.fusion_gate(torch.cat((a,b,acoustic),dim=-1)))
        x=(g*a+(1-g)*b)*m
        # Individual context modules span 3, 9 and 33 frames at 20 ms spacing.
        contexts=torch.stack([branch(x,valid) for branch in self.contexts],dim=2)
        w=self.temporal_gate(torch.cat((x,acoustic),dim=-1)).float().softmax(dim=-1)
        z=self.norm(x+(contexts*w.to(contexts.dtype)[:,:,:,None]).sum(dim=2))*m
        z=(z+self.drop(self.refine(z,valid)))*m
        frame=self.frame(z).squeeze(-1)
        attn=self.pool(z).squeeze(-1).float().masked_fill(~valid,-1e9).softmax(dim=1)
        pooled=(z.float()*attn[:,:,None]).sum(dim=1)
        utt=self.utt(pooled).squeeze(-1)
        lang=self.language(ReverseGrad.apply(pooled,float(grl_scale)))
        # gates for analysis only; padding excluded by callers.
        return frame,utt,lang,g.squeeze(-1),w
