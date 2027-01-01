"""Learn the semantic relation separately from the question 'is this a topical step?'."""
from encoder import *
from align_data import canonical
import math
from collections import Counter
import unicodedata

def words_of(s):
    return re.findall(r"[^\W\d_]+",s.lower())

def content(s):
    words=words_of(s)
    return ' '.join(w for w in words[1:] if len(w)>3) or s

def grams(s):
    w=' '.join(k for k in words_of(s) if len(k)>=4)
    return {w[k:k+4] for k in range(len(w)-3) if ' ' not in w[k:k+4]}

def overlap(a,b):
    x,y=grams(a),grams(b)
    return len(x & y)/max(1,min(len(x),len(y)))

def cos(a,b):
    return (a*b).sum(-1)
def relation_features(x,y,x_content,y_content,lex,mean):
    # Scalar similarities share weights across all languages and domains.
    centered=cos(normalize(x-mean),normalize(y-mean))
    return torch.stack([cos(x,y),centered,cos(x_content,y),cos(x,y_content),
                        cos(x_content,y_content),lex],1)
class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(384))
        self.gate=nn.Sequential(nn.Dropout(.16),nn.Linear(384,128),nn.GELU(),
                                nn.Dropout(.24),nn.Linear(128,1))
        self.match=nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,x,y,xc,yc,lex):
        rel=relation_features(x,y,xc,yc,lex,self.mean)
        ordinary=self.gate((x-self.mean)*12).flatten()
        unrelated=self.match((rel-.25)*6).flatten()
        return ordinary,unrelated
    def likelihood(self,x,y,xc,yc,lex):
        g,u=self(x,y,xc,yc,lex)
        return torch.sigmoid(g)*torch.sigmoid(u)
def featurize(pairs,embeddings):
    args=[]
    for f in (lambda s,p:s,lambda s,p:p,lambda s,p:content(s),lambda s,p:content(p)):
        args.append(torch.stack([embeddings[f(s,p)] for s,p in pairs]).to(device))
    return args+[torch.tensor([overlap(s,p) for s,p in pairs],device=device)]
def inputs(pairs):
    return {v for s,p in pairs for v in (s,p,content(s),content(p))}

class ProjectedAlignment(Alignment):
    """Compare the same phrases after downweighting language and formatting variation.
    The projections are frozen tensors fitted entirely on training examples.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(384))
        self.register_buffer('residual',torch.eye(384))
        self.register_buffer('linguistic',torch.eye(384))
        self.register_buffer('bias',torch.zeros(20))
        self.register_buffer('scale',torch.ones(20))
        self.match=nn.Sequential(nn.Linear(20,40),nn.Tanh(),nn.Dropout(.10),nn.Linear(40,1))
    def comparison(self,x,y,xc,yc,lex):
        base=relation_features(x,y,xc,yc,lex,self.mean)
        parts=[]
        center=self.center
        joined=torch.cat([x,y,xc,yc])-center
        for transform in (self.residual,self.linguistic):
            a,b,c,d=normalize(joined@transform).chunk(4)
            parts.extend([cos(a,b),cos(a,d),cos(c,b),cos(c,d),
                          cos(a,c),cos(b,d),cos(c-a,d-b)])
        return torch.cat([base,torch.stack(parts,1)],1)
    def forward(self,x,y,xc,yc,lex):
        f=self.comparison(x,y,xc,yc,lex)
        ordinary=self.gate((x-self.mean)*12).flatten()
        unrelated=self.match((f-self.bias)*self.scale).flatten()
        return ordinary,unrelated
