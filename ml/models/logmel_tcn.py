"""Compact fixed-scale Log-Mel + TCN baseline (not the proposed XLS-R hybrid)."""
import torch
from torch import nn

class TCNBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3,
                            dilation=dilation, padding=dilation)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(0.15)
    def forward(self, x, valid):
        h = self.conv(x * valid[:,None,:])
        h = self.norm(h.transpose(1,2)).transpose(1,2)
        return (x + self.dropout(torch.nn.functional.gelu(h))) * valid[:,None,:]

class LogMelTCN(nn.Module):
    def __init__(self, n_mels=64, channels=96):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(n_mels,channels,3,padding=1),nn.GELU())
        self.blocks=nn.ModuleList([TCNBlock(channels,d) for d in (1,2,4,8)])
        self.frame=nn.Conv1d(channels,1,1)
        self.attn=nn.Conv1d(channels,1,1)
        self.utterance=nn.Sequential(nn.Linear(channels,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
    def forward(self, mel, valid):
        """mel [B,64,T], valid [B,T] bool; output [B,T], [B]."""
        x=self.stem(mel * valid[:,None,:]) * valid[:,None,:]
        for block in self.blocks: x=block(x,valid)
        frame=self.frame(x).squeeze(1)
        weights=self.attn(x).squeeze(1).float().masked_fill(~valid,-1e9).softmax(dim=-1)
        pooled=(x.float()*weights[:,None,:]).sum(dim=2)
        return frame,self.utterance(pooled).squeeze(1)
