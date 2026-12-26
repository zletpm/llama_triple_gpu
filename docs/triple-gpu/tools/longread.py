"""Reading speed of one long chat prompt on a chat slot, then a short answer: python longread.py <port> <words> [<words> ...]"""
import json,sys,time,urllib.request,random
P=int(sys.argv[1]);W='the catalyst surface was heated slowly under dry nitrogen and the product yield rose with temperature until the copper sites began to sinter which lowered the active area'.split()
for N in map(int,sys.argv[2:]):
    r=random.Random(time.time());text='Report %d. '%r.randrange(10**9)+' '.join(r.choice(W) for _ in range(N))
    t=time.time();x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}/v1/chat/completions',data=json.dumps(dict(messages=[dict(role='user',content=text+'\n\nIn one sentence: what is this report about?')],max_tokens=300,reasoning_effort='low',cache_prompt=False)).encode(),headers={'Content-Type':'application/json'}),timeout=900));tm=x['timings']
    print(f"{tm['prompt_n']:7d} tokens read at {tm['prompt_per_second']:5.0f} tok/s ({tm['prompt_ms']/1000:.1f} s) | wrote {tm['predicted_n']} at {tm['predicted_per_second']:.0f} tok/s, drafts {tm.get('draft_n_accepted')}/{tm.get('draft_n')} | {(x['choices'][0]['message'].get('content') or '').strip()[:60]!r}",flush=True)
