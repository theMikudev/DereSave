"""Multilingual semantic roles for text-only references. No text is produced by the network."""
from pi_model import PiNet,tokenize,batches,collate
from encoder import nn,torch,device
from references import ROLES
def share_frozen(branch,base):
    # All prediction branches start from exactly the same pinned encoder revision.
    # Only the last N transformer layers can differ for each fine-tuned head.
    if branch.training or base.training:raise RuntimeError('Inference only')
    fixed=len(base.encoder.layer)-branch.layers
    if fixed<0 or branch.layers<1:raise RuntimeError('Invalid encoder layers')
    branch.backbone.embeddings=base.embeddings
    for i in range(fixed):branch.backbone.encoder.layer[i]=base.encoder.layer[i]
    if getattr(branch.backbone,'pooler',None) is not None:branch.backbone.pooler=base.pooler

class RoleEncoder(PiNet):
    def __init__(self,layers=6,encoder_dir='.cache/encoder'):
        super().__init__(layers,encoder_dir)
        self.head=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.18),
                  nn.Linear(768,192),nn.GELU(),nn.Dropout(.18),nn.Linear(192,len(ROLES)))
    def forward(self,ids,mask):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            x=self.backbone(input_ids=ids,attention_mask=mask).last_hidden_state
            avg=(x.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            out=self.head(torch.cat([x[:,0].float(),avg],dim=1))
        return out.float()
    @torch.no_grad()
    def features(self,vec,texts):
        if not texts:return {}
        self.eval()
        words=sorted(texts)
        dataset=tokenize(self.tokenizer,[dict(text=s) for s in words],width=512,overlap=0)
        out={}
        for group in batches(dataset,max_tokens=3952):
            x,mask,owners,_=collate(group,self.tokenizer.pad_token_id)
            scores=self(x,mask)
            weights=x.new_zeros((len(group),1),dtype=torch.float32)
            weights.index_add_(0,owners,mask.sum(1,keepdim=True).float())
            grouped=scores.new_zeros((len(group),len(ROLES)))
            grouped.index_add_(0,owners,scores*mask.sum(1,keepdim=True))
            values=(grouped/weights).softmax(-1).cpu().tolist()
            out.update((words[item.index],value) for item,value in zip(group,values,strict=True))
        return out
