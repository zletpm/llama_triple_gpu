"""One assistant writes while another reads a long prompt: python rwtest.py <port> [words]"""
import json,sys,time,urllib.request,threading,random
P=int(sys.argv[1]);N=int(sys.argv[2]) if len(sys.argv)>2 else 60000
W='the catalyst surface was heated slowly under dry nitrogen and the product yield rose with temperature until the copper sites began to sinter which lowered the active area'.split()
def post(body):
    return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=900))
out={}
def writer(tag,n):
  try:
    x=post(dict(messages=[dict(role='user',content=f'({tag}) Write a detailed essay of about 900 words on how catalysts lose activity over time.')],max_tokens=n,reasoning_effort='low'));t=x['timings'];out[tag]=f"writer {tag}: {t['predicted_n']} tokens at {t['predicted_per_second']:.0f} tok/s, drafts {t.get('draft_n_accepted')}/{t.get('draft_n')}"
  except Exception as e: out[tag]=f'writer {tag}: FAILED {e!r}'
def reader(tag):
  try:
    r=random.Random(time.time());text='Report %d. '%r.randrange(10**9)+' '.join(r.choice(W) for _ in range(N))
    x=post(dict(messages=[dict(role='user',content=text+'\n\nIn one sentence: what is this report about?')],max_tokens=200,reasoning_effort='low',cache_prompt=False));t=x['timings'];out[tag]=f"reader {tag}: {t['prompt_n']} tokens at {t['prompt_per_second']:.0f} tok/s ({t['prompt_ms']/1000:.1f} s), answer {(x['choices'][0]['message'].get('content') or '').strip()[:50]!r}"
  except Exception as e: out[tag]=f'reader {tag}: FAILED {e!r}'
def run(name,jobs):
    out.clear();T=[threading.Thread(target=f,args=a) for f,a in jobs]
    for t in T: t.start(); time.sleep(1.0)
    for t in T: t.join()
    print('== '+name);[print('  '+out[k]) for k in sorted(out)]
run('writer alone',[(writer,('w0',700))])
run('reader alone',[(reader,('r0',))])
run('one writes, one reads',[(writer,('w1',1500)),(reader,('r1',))])
run('two write',[(writer,('w2',700)),(writer,('w3',700))])
run('two write, one reads',[(writer,('w4',1500)),(writer,('w5',1500)),(reader,('r2',))])
