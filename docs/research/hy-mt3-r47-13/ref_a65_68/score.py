import re,json
def read(k,n):
    rows=list(map(json.loads,open(k+'.jsonl')))
    assert len(rows)==n and len({r['case'][0] for r in rows})==n
    return rows
cross=read('time',16)+read('exchange',16)
stress=read('control',24)
def ok(r,k):
    if k in r['truncated']:return False
    s,n,v,*other=r['case']
    y=re.sub(r'[,\s]','',r['outputs'][k])
    if not n:return r['outputs'][k]==r['outputs']['base']
    if len(other)==1:return bool(re.fullmatch(f'(?:这)?不是{n}{v}[，。]?(?:而)?是{n}{other[0]}[。！]?',y))
    nums=re.findall('[0-9]+',y)
    if not other:return nums==[n] and n+v in y
    p,q=other
    return sorted(nums)==sorted([n,p]) and n+v in y and p+q in y
assert len(set(r['case'][0] for r in cross))==32
print('method cross/32 days/16 years/16 same/16 distinct/16 conflict/12 retain/12')
for k in cross[0]['outputs']:
    groups=[cross]+[[r for r in cross if r['case'][2]==v] for v in ['天','年']]+[cross[0::4]+cross[1::4],cross[2::4]+cross[3::4],stress[:12],stress[12:]]
    print(k,*[sum(ok(r,k) for r in g) for g in groups])
    print('errors',k,[i for i,r in enumerate(cross+stress) if not ok(r,k)])
    for i,r in enumerate(cross):
        if k=='r2' and not ok(r,k):print(i,r['case'],r['outputs'][k])

