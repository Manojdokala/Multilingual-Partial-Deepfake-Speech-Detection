"""Matched frozen XLS-R-only control: no spectral or acoustic input."""
import torch
from models.adaptive_hybrid import AdaptiveHybrid, ReverseGrad

class SSLOnlyControl(AdaptiveHybrid):
    def __init__(self):
        # Same initialization order and weights for all shared layers as full model.
        super().__init__()
        # These modules are deliberately unused. Retain tensor layout for explicit
        # shape matching; freeze their weights and exclude them from the optimizer.
        for module in (self.spec,self.spec_norm,self.fusion_gate):
            module.requires_grad_(False)

    def forward(self,ssl,mel,acoustic,valid,grl_scale=0.0):
        # mel and acoustic are accepted only to keep the shared evaluation API;
        # neither is read. Temporal gating uses three constant zeros instead.
        m=valid[:,:,None]
        x=self.ssl(ssl)*m
        zero=x.new_zeros((*x.shape[:2],3))
        contexts=torch.stack([branch(x,valid) for branch in self.contexts],dim=2)
        w=self.temporal_gate(torch.cat((x,zero),dim=-1)).float().softmax(dim=-1)
        z=self.norm(x+(contexts*w.to(contexts.dtype)[:,:,:,None]).sum(dim=2))*m
        z=(z+self.drop(self.refine(z,valid)))*m
        frame=self.frame(z).squeeze(-1)
        attn=self.pool(z).squeeze(-1).float().masked_fill(~valid,-1e9).softmax(dim=1)
        pooled=(z.float()*attn[:,:,None]).sum(dim=1)
        utt=self.utt(pooled).squeeze(-1)
        lang=self.language(ReverseGrad.apply(pooled,float(grl_scale)))
        # Unit SSL weight, independent of any Mel/acoustic input.
        return frame,utt,lang,torch.ones_like(frame),w
