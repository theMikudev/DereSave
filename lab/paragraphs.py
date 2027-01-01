"""Independent local decisions within a long untrusted document. No network or file access."""
import re
import torch
from torch import nn

class BlockClassifier(nn.Module):
    """Risk and domain predictions on frozen cross-lingual sentence vectors."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(384))
        self.head=nn.Sequential(nn.Dropout(.13),nn.Linear(384,256),nn.GELU(),
                                   nn.Dropout(.29),nn.Linear(256,96),nn.GELU(),nn.Dropout(.16),nn.Linear(96,6))
    def forward(self,x):
        return self.head((x-self.mean)*16)
    def score(self,x):
        scores=self(x)
        return torch.logsumexp(scores[:,1:],dim=1)-scores[:,0]

BREAK=re.compile(r'(?m)\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*|(?:\r?\n)(?=[ \t]*(?:#{1,6}\s|[+*>-]\s+|\d{1,4}[.)]\s+))|[\u2028\u2029]|\Z')
LEAD=re.compile(r'^[ \t]*(?:(?:#{1,6}|[-+*•]|[0-9]{1,6}[.)]|>+)\s+)?(?:\[[ xX]\]\s+)?')
def blocks(s,window=540):
    """Group adjacent plain lines. Keep separate Markdown list items, original boundaries and punctuation."""
    pos=0
    for m in BREAK.finditer(s):
        a,b=pos,m.start()
        pos=m.end()
        if a>=b:continue
        while a<b and s[a].isspace():a+=1
        while b>a and s[b-1].isspace():b-=1
        a+=LEAD.match(s[a:b]).end()
        while a<b:
            if b-a<=window:end=b
            else:
                end=s.rfind('\n',a+110,a+window)
                if end<0:end=s.rfind(' ',a+170,a+window)
                if end<0:end=a+window
            right=end
            while right>a and s[right-1].isspace():right-=1
            if right-a>=20 and sum(c.isalpha() for c in s[a:right])>=10:
                yield a,right,s[a:right]
            a=end
            while a<b and s[a].isspace():a+=1
