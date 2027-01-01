from common import *
from pathlib import Path
import sys
cases=[
('ကျပ် ၆၅၀၀၀ ပေးပါ။','65000','缅元'),
('ဘတ် ၃,၅၀၀ ပေးရမယ်။','3500','泰铢'),
('စုစုပေါင်း ၇၅ ရူဘယ် ကျပါတယ်။','75','卢布'),
('၈၉ ရူပီး ပြန်အမ်းပေးပါ။','89','卢比'),
('လက်မှတ်ခ ၂၃၀ ယန်း ပေးရမယ်။','230','日元'),
('ဈေးနှုန်းက ၄၅ ယွမ်ပါ။','45','人民币'),
('ဒီအိတ်က ၁၂ ကီလိုဂရမ် လေးတယ်။','12','千克'),
('သူ ၁၅ ကီလိုမီတာ ပြေးတယ်။','15','公里'),
('ရေ ၃ လီတာ ဝယ်ပါ။','3','升'),
('၁၀ မိနစ် စောင့်ပေးပါ။','10','分钟'),
('၂ ရက်အတွင်း ပို့ပေးပါ။','2','天'),
('သူ ဒီမှာ ၅ နှစ် နေခဲ့တယ်။','5','年')]

extra=[('သူ့ကို ၄၂ ကျပ် ပေးလိုက်ပါ။','42','缅元'),('ပို့ခ ၁၈ ဘတ် ပေးပါ။','18','泰铢'),('ဘတ် ၂၅၀ မဟုတ်ဘူး၊ ကျပ် ၂၅၀ ပါ။','250','缅元'),('သူ ၄ နာရီ အလုပ်လုပ်တယ်။','4','小时'),('၆ မီတာ ရှည်တယ်။','6','米'),('ဒေါ်လာ ၃၀ ပေးပါ။','30','美元'),('၁၈ ယူရို ပေးပါ။','18','欧元'),('ကုန်ကျစရိတ်က ၂၈ ရူဘယ်ပါ။','28','卢布'),('လူ ၇ ယောက် ရှိတယ်။','',''),('၃၀ စက္ကန့် စောင့်ပါ။','',''),('စုစုပေါင်း ၅၅ ပေ ရှိတယ်။','',''),('ကျွန်တော် မသိပါဘူး။','',''),('သူ မလာဘူး။','',''),('ဒီနေ့ မိုးရွာတယ်။','','')]
conflict=[]
for i,j,n in [(1,0,250),(0,1,125),(2,0,350),(0,2,145),(4,1,85),(1,4,65),(3,2,48),(2,3,66),(5,6,150),(6,5,155),(7,4,180),(4,7,185)]:
    u,v=terms[i];w,q=terms[j]
    k=len(conflict)
    a,b=(u+' '+num(n),w+' '+num(n)) if k<4 else (src(i,n),src(j,n))
    s=a+' မဟုတ်ဘူး၊ '+b+' ပါ။' if k<8 else a+' မဟုတ်ပါ။ '+b+' ဖြစ်ပါတယ်။'
    conflict.append((s,str(n),v,q))
retain=['သူ့အသက် ၂၁ နှစ် ရှိပြီ။','မနက် ၈ နာရီမှာ တွေ့မယ်။','သူ နှစ်သက်တယ်။','သူ ဘတ်စ်ကား စီးတယ်။','ဘတ်စ်ကား ၃ စီး ရှိတယ်။','ကလေး ၃ ယောက် ရှိတယ်။','ရေ ဝယ်ပါ။','ကျွန်တော် ၂ ကြိမ် သွားဖူးတယ်။','မနက်ဖြန် လာပါ။','ဒီစာအုပ်ကို ဖတ်ပါ။','မိုးရွာနေတယ်။','ကျေးဇူးတင်ပါတယ်။']
group=sys.argv[1]
modes=['base','r1','r2','r4','r8','r16']
def read(name):
    if name=='base':return None
    d=load_file(name.split('_')[0]+'.safetensors')
    if name.endswith('_q4'):
        for k,h in d.items():
            v=h.reshape(-1,64)
            scale=v.abs().amax(1,keepdim=True).clamp_min(1e-12)/7
            d[k]=((v/scale).round().clamp(-7,7)*scale).reshape_as(h)
    return d
def generate(rows):
    n=len(modes)
    x,mask=batch([ids(row[0]) for row in rows])
    pos=mask.cumsum(-1).sub(1).clamp(min=0)
    cache=m(x[:,:-1],attention_mask=mask[:,:-1],position_ids=pos[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
    cache.batch_repeat_interleave(n)
    mask=mask.repeat_interleave(n,dim=0)
    current=x[:,-1:].repeat_interleave(n,dim=0)
    def hook(mod,args,out):
        z=out.clone()
        k,v=('A','B') if mod is layers[31].mlp.down_proj else ('C','D')
        for i,d in enumerate(data):
            if d is None or k not in d:continue
            u=args[0][i::n]@d[k]
            if modes[i]=='gate':
                strength=u.abs()
                u=u*(strength==strength.amax(-1,keepdim=True))
            z[i::n]+=u@d[v]
        return z
    handles=[mod.register_forward_hook(hook) for mod in [layers[31].self_attn.o_proj,layers[31].mlp.down_proj]]
    done=set(); results=[[] for _ in range(len(current))]
    try:
        for step in range(22):
            o=m(current,attention_mask=mask,position_ids=mask.sum(-1,keepdim=True)-1,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=o.past_key_values
            current=o.logits[:,-1].argmax(-1,keepdim=True)
            for j,v in enumerate(current.flatten().tolist()):
                if v==m.generation_config.eos_token_id:done.add(j)
                if j not in done:results[j].append(v)
            if len(done)==len(results):break
            mask=torch.cat([mask,torch.ones_like(current)],1)
    finally:[h.remove() for h in handles]
    out=t.batch_decode(results,skip_special_tokens=True)
    for j,row in enumerate(rows):
        ys=out[j*n:(j+1)*n]
        result=dict(case=row,outputs=dict(zip(modes,ys)),truncated=[mode for k,mode in enumerate(modes) if j*n+k not in done])
        print(row[0],ys)
        with open(sys.argv[1]+'.jsonl','a') as f:print(json.dumps(result,ensure_ascii=False),file=f)
sets={'short':[(src(i,37),str(37),v) for i,(u,v) in enumerate(terms)]+[('စုစုပေါင်း '+src(i,126)+' ပါ။','126',v) for i,(u,v) in enumerate(terms)],'dev':[(src(i,64),str(64),v) for i,(u,v) in enumerate(terms)],'sentence':cases,'extra':extra}
sets.update(rankconf=conflict,conflict=conflict,retain=[(s,'','') for s in retain],context=cases+extra[:8])
cross=[]
for i in [0,1,6,7]:
    for j in [14,15]:
        for p in [41,286]:
            a,b=src(j,41),src(i,p)
            for s in [f'{a} အတွက် {b} ပေးရမယ်။',f'{b} ပေးရင် {a} ရမယ်။']:
                cross.append((s,'41',terms[j][1],str(p),terms[i][1]))
sets.update(time=cross[:16],exchange=cross[16:],control=conflict+sets['retain'])
modes=['base','sum','orth','gate','r2']
d=read('sum')
a=d['A'].clone()
a[:,1]-=a[:,0]*(a[:,0]@a[:,1])/(a[:,0]@a[:,0])
data=[None,d,dict(A=a,B=d['B']),d,read('r2')]
rows=sets[group]
for k in range(0,len(rows),16):generate(rows[k:k+16])
assert versions==[p._version for p in m.parameters()]
print('DONE')



