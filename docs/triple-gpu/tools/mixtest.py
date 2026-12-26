"""Judging and writing at the same time for <seconds>: python mixtest.py <seconds> [port]. Prints writer results; run judge.py next to it."""
import json,sys,time,urllib.request,threading,random
B=f'http://127.0.0.1:{sys.argv[2] if len(sys.argv)>2 else 8090}';T=time.time()+float(sys.argv[1]);R=[];E=[];L=threading.Lock()
def w(k):
    r=random.Random(k)
    while time.time()<T:
        try:
            q=['Name the first %d noble gases, then stop.'%r.randint(2,6),'Count from 1 to %d, numbers only.'%r.randint(20,60),'What is %d plus %d? Answer with the number only.'%(r.randint(1,50),r.randint(1,50))][r.randrange(3)]
            x=json.load(urllib.request.urlopen(urllib.request.Request(B+'/v1/chat/completions',data=json.dumps(dict(messages=[dict(role='user',content=q)],max_tokens=400,reasoning_effort='low',temperature=0)).encode(),headers={'Content-Type':'application/json'}),timeout=300))
            with L:R.append((q,(x['choices'][0]['message'].get('content') or '').strip()[:70],x['usage']['completion_tokens'],x['timings']['predicted_per_second']))
        except Exception as e:
            with L:E.append(repr(e))
th=[threading.Thread(target=w,args=(k,)) for k in range(4)];[t.start() for t in th];[t.join() for t in th]
print(len(R),'chat answers,',len(E),'errors',E[:2],'| mean writing speed %.0f tok/s'%(sum(x[3] for x in R)/max(1,len(R))),'| empty answers',sum(not x[1] for x in R))
for x in R[:3]+R[-3:]:print('  ',x[0],'->',x[1])
import re
bad=[x for x in R if x[0].startswith('What is') and str(sum(map(int,re.findall(r'\d+',x[0]))))not in x[1]];print('wrong sums',len(bad),'of',sum(x[0].startswith('What is') for x in R))
