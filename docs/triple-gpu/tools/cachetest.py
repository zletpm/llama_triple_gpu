"""Three assistants take turns on the chat slots: how long does a return take? python cachetest.py [port] [words]"""
import json,sys,time,urllib.request,random
P=int(sys.argv[1]) if len(sys.argv)>1 else 8090;N=int(sys.argv[2]) if len(sys.argv)>2 else 40000
W='the catalyst surface was heated slowly under dry nitrogen and the product yield rose with temperature until the copper sites began to sinter which lowered the active area'.split()
def conv(seed):
    r=random.Random(seed);return 'Notes of assistant %s. '%seed+' '.join(r.choice(W) for _ in range(N))
def ask(seed,q):
    t=time.time();x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}/v1/chat/completions',data=json.dumps(dict(messages=[dict(role='user',content=conv(seed)+'\n\n'+q)],max_tokens=400,reasoning_effort='low',temperature=0,cache_prompt=True)).encode(),headers={'Content-Type':'application/json'}),timeout=900))
    tm=x['timings'];print(f"  assistant {seed}: {time.time()-t:5.1f} s | prompt {x['usage']['prompt_tokens']} tokens, read new {tm['prompt_n']}, from cache {tm.get('cache_n')} | answer: {(x['choices'][0]['message'].get('content') or '').strip()[:40]!r}",flush=True)
for seed in 'ABC':
    print('first time',seed);ask(seed,'Which assistant wrote these notes? Answer with the letter only.')
for seed in 'ABCA':
    print('back again',seed);ask(seed,'Which assistant wrote these notes? Answer with the letter only.')
