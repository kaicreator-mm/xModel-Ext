import torch
from torch import nn
import torch.nn.functional as F
class SplitEmbedding(nn.Module):
 def __init__(self,old,rows):
  super().__init__();self.old=old;self.rows=rows
 def forward(self,ids):
  k=self.old.weight.shape[0]
  return torch.where((ids>=k).unsqueeze(-1),F.embedding((ids-k).clamp_min(0),self.rows).to(self.old.weight.dtype),self.old(ids.clamp_max(k-1)))
class SplitOutput(nn.Module):
 def __init__(self,old,rows):
  super().__init__();self.old=old;self.rows=rows
 def forward(self,x):return torch.cat([self.old(x),F.linear(x,self.rows.to(x.dtype))],dim=-1)
def attach(m,rows):
 e=m.get_input_embeddings();o=m.get_output_embeddings()
 assert e.weight.data_ptr()==o.weight.data_ptr() and not e.weight.requires_grad
 r=nn.Parameter(rows.float().to(e.weight.device))
 m.set_input_embeddings(SplitEmbedding(e,r));m.set_output_embeddings(SplitOutput(o,r))
 return r
if __name__=='__main__':
 e=nn.Embedding(10,4);e.weight.requires_grad_(False);r=nn.Parameter(torch.randn(2,4))
 o=nn.Linear(4,10,bias=False);o.weight=e.weight
 x=torch.tensor([0,2,10,11]);w=torch.cat([e.weight,r])
 y=SplitOutput(o,r)(SplitEmbedding(e,r)(x))
 assert torch.allclose(y,F.linear(F.embedding(x,w),w),atol=1e-5)
 y.sum().backward();assert e.weight.grad is None and r.grad.abs().sum()>0
 print('cpu isolation OK')
