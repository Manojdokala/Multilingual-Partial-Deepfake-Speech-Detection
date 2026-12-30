"""One-change-at-a-time ablations of the Phase 6 AdaptiveHybrid."""
import torch
from models.adaptive_hybrid import AdaptiveHybrid,ReverseGrad

VARIANTS=("no_localization_loss","no_grl","fixed_fusion","uniform_temporal","no_acoustic_descriptors")
DESCRIPTIONS={
    "no_localization_loss":"Remove partial balanced BCE and Dice; keep original utterance/frame task and language adversary.",
    "no_grl":"Set gradient reversal scale to zero; retain language classifier training but block its gradient to the shared representation.",
    "fixed_fusion":"Replace learned acoustic-conditioned SSL/CNN fusion weights with 0.5/0.5; retain temporal gate.",
    "uniform_temporal":"Replace learned temporal weights with equal 1/3 weights; retain all three temporal branches.",
    "no_acoustic_descriptors":"Zero energy/flatness/flux descriptors at both gates, retaining learned feature-conditioned fusion and temporal gates.",
}

class AblationHybrid(AdaptiveHybrid):
    def __init__(self,variant,**kwargs):
        if variant not in VARIANTS: raise ValueError("Unknown ablation "+variant)
        # Exactly the same initialized parameter shapes and ordering.
        super().__init__(**kwargs)
        self.variant=variant
    def forward(self,ssl,mel,acoustic,valid,grl_scale=0.):
        if self.variant=="no_grl":
            return super().forward(ssl,mel,acoustic,valid,0.)
        if self.variant=="no_localization_loss":
            return super().forward(ssl,mel,acoustic,valid,grl_scale)
        if self.variant=="no_acoustic_descriptors":
            return super().forward(ssl,mel,torch.zeros_like(acoustic),valid,grl_scale)
        m=valid[:,:,None]
        a=self.ssl(ssl)*m
        b=self.spec_norm(self.spec((mel*m).transpose(1,2)).transpose(1,2))*m
        if self.variant=="fixed_fusion":
            g=torch.full_like(a[...,:1],.5)
        else:
            g=torch.sigmoid(self.fusion_gate(torch.cat((a,b,acoustic),dim=-1)))
        x=(g*a+(1-g)*b)*m
        contexts=torch.stack([branch(x,valid) for branch in self.contexts],dim=2)
        if self.variant=="uniform_temporal":
            w=torch.full((*valid.shape,3),1/3,dtype=torch.float32,device=x.device)
        else:
            w=self.temporal_gate(torch.cat((x,acoustic),dim=-1)).float().softmax(dim=-1)
        z=self.norm(x+(contexts*w.to(contexts.dtype)[:,:,:,None]).sum(dim=2))*m
        z=(z+self.drop(self.refine(z,valid)))*m
        frame=self.frame(z).squeeze(-1)
        attn=self.pool(z).squeeze(-1).float().masked_fill(~valid,-1e9).softmax(dim=1)
        pooled=(z.float()*attn[:,:,None]).sum(dim=1)
        utt=self.utt(pooled).squeeze(-1)
        lang=self.language(ReverseGrad.apply(pooled,float(grl_scale)))
        return frame,utt,lang,g.squeeze(-1),w
