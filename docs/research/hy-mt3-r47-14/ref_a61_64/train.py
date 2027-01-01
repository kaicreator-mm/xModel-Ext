from common import *
import torch.nn.functional as F
L=layers[31]
def capture(rows):
    buf={}
    def grab(k):
        def f(mod,args,out):buf[k]=args[0]
        return f
    handles=[mod.register_forward_hook(grab(k)) for k,mod in [('a',L.self_attn.o_proj),('x',L.mlp.down_proj)]]
    out=[]
    def last(mod,args,z):buf['z']=z[0] if isinstance(z,tuple) else z
    handles.append(L.register_forward_hook(last))
    for i in range(0,len(rows),8):
        b=rows[i:i+8]
        run([p+y[:-1] for p,y in b])
        for j,(_,y) in enumerate(b):out.append([buf[k][j,-len(y):].clone() for k in ('a','x','z')]+[torch.tensor(y)])
    for h in handles:h.remove()
    return [torch.cat(q) for q in zip(*out)]
def fit(name,b,r,joint=False):
    torch.manual_seed(47)
    a,x,z,y=b
    def pair(w):return [torch.nn.Parameter(torch.empty(w,r).uniform_(-w**-.5,w**-.5)),torch.nn.Parameter(torch.zeros(r,2048))]
    A,B=pair(6144)
    params=dict(A=A,B=B)
    if joint:
        C,D=pair(2048);params.update(C=C,D=D)
        mid=z-L.mlp.down_proj(x)
    with torch.enable_grad():
        opt=torch.optim.AdamW(params.values(),lr=.003)
        for step in range(25):
            opt.zero_grad(set_to_none=True)
            if joint:
                h=mid+a@C@D
                n=L.post_attention_layernorm(h)
                x=F.silu(L.mlp.gate_proj(n))*L.mlp.up_proj(n)
                z=h+L.mlp.down_proj(x)
            logits=m.lm_head(m.model.norm(z+x@A@B))
            loss=F.cross_entropy(logits,y)
            if step%6==0:print(name,step,float(loss.detach()),int((logits.argmax(-1)==y).sum()),len(y))
            if step==24:break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
            opt.step()
    save_file(params,name+'.safetensors')
c=load_file('../a36_42/cache.safetensors')

y=c['labels']
domain=torch.tensor([i//8 for i,n in train for _ in enc(terms[i][1])+[m.generation_config.eos_token_id]])
assert y.tolist()==[v for i,n in train for v in enc(terms[i][1])+[m.generation_config.eos_token_id]]
for k,name in enumerate(['money','unit']):
    mask=domain==k
    fit(name,(None,c['xfull'][mask],c['zfull'][mask],y[mask]),1)
a,b=[load_file(n+'.safetensors') for n in ['money','unit']]
save_file({'A':torch.cat([a['A'],b['A']],1),'B':torch.cat([a['B'],b['B']],0)},'sum.safetensors')
print('DONE')
