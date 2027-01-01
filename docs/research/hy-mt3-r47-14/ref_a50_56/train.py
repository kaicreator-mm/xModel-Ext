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
for r in [1,2,4,8,16]:fit('r'+str(r),(None,c['xfull'],c['zfull'],c['labels']),r)
print('RANK_DONE')
rows=[(prefix(i,n)+enc(str(n)),enc(v)+[m.generation_config.eos_token_id]) for n in [5,25,800] for i,(u,v) in enumerate(terms)]
for i,j,n in [(0,1,20),(1,0,40),(2,4,60),(4,2,70),(3,0,90),(1,2,10)]:
    u,v=terms[i];w,q=terms[j]
    rows.append((ids(f'{u} {num(n)} မဟုတ်ဘူး၊ {w} {num(n)} ပါ။'),enc(f'不是{n}{v}，是{n}{q}。')+[m.generation_config.eos_token_id]))
    rows.append((ids(src(j,n)+' ပေးပါ။'),enc(f'请支付{n}{q}。')+[m.generation_config.eos_token_id]))
b=capture(rows)
print('cache check',torch.equal(b[-1][:len(c['labels'])],c['labels']))
fit('multi',b,4)
fit('joint',b,2,True)
assert versions==[p._version for p in m.parameters()]
print('DONE')
