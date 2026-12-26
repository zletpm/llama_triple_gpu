"""One writes while one reads: speeds of both during the overlap. python rw1.py <port> [words]"""
import json,sys,time,urllib.request,threading,random,re
P=int(sys.argv[1]);N=int(sys.argv[2]) if len(sys.argv)>2 else 30000
W='the catalyst surface was heated slowly under dry nitrogen and the product yield rose with temperature until the copper sites began to sinter which lowered the active area'.split()
def post(body): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=900))
res={}
def writer():
    t0=time.time();x=post(dict(messages=[dict(role='user',content='Write a detailed essay of about 900 words on how catalysts lose activity over time.')],max_tokens=1200,reasoning_effort='low'));res['w']=(t0,time.time(),x['timings'])
def reader():
    r=random.Random(time.time());text='Report %d. '%r.randrange(10**9)+' '.join(r.choice(W) for _ in range(N))
    t0=time.time();x=post(dict(messages=[dict(role='user',content=text+'\n\nIn one sentence: what is this report about?')],max_tokens=60,reasoning_effort='low',cache_prompt=False));res['r']=(t0,time.time(),x['timings'])
tw=threading.Thread(target=writer);tr=threading.Thread(target=reader);tw.start();time.sleep(2);tr.start();tw.join();tr.join()
w,r=res['w'],res['r'];rd=r[2]['prompt_ms']/1000
print(f"reader: {r[2]['prompt_n']} tokens in {rd:.1f} s = {r[2]['prompt_n']/rd:.0f} tok/s | writer overall {w[2]['predicted_per_second']:.0f} tok/s, drafts {w[2].get('draft_n_accepted')}/{w[2].get('draft_n')}")
