"""Reading and writing speed of the running server: one long prompt alone, then 8 writers at once. python genspeed.py [port]"""
import json,sys,time,urllib.request,random,threading
B=f'http://127.0.0.1:{sys.argv[1] if len(sys.argv)>1 else 8090}'
def post(p,b): return json.load(urllib.request.urlopen(urllib.request.Request(B+p,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=900))
W='the catalyst surface was heated slowly under dry nitrogen and the product yield rose with temperature until the copper sites began to sinter which lowered the active area and changed the selectivity toward methane'.split();r=random.Random(int(time.time()))
def run(words,n,slot):
    x=post('/completion',dict(prompt='Report %d. '%r.randrange(10**9)+' '.join(r.choice(W) for _ in range(words))+'\n\nWrite a long, detailed summary of the report above:\n',n_predict=n,temperature=0.7,cache_prompt=False,id_slot=slot));t=x['timings'];return t['prompt_n'],t['prompt_per_second'],t['predicted_n'],t['predicted_per_second']
a=run(30000,300,0);print(f'one request alone: read {a[0]} tokens at {a[1]:.0f} tok/s, wrote {a[2]} tokens at {a[3]:.0f} tok/s')
R=[None]*8;t0=time.time();T=[threading.Thread(target=lambda k=k:R.__setitem__(k,run(300,300,k))) for k in range(8)];[t.start() for t in T];[t.join() for t in T];s=time.time()-t0
print(f'8 writers at once: {sum(x[2] for x in R)} tokens in {s:.1f} s = {sum(x[2] for x in R)/s:.0f} tok/s in total, each {sum(x[3] for x in R)/8:.0f} tok/s')
