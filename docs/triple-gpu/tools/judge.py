"""One-letter judging with Muse, thinking skipped. Resumes: run the same command again.
    python judge.py <items.jsonl> <out.jsonl> [--letters ABC] [--port 8090] [--limit N] [--ahead 2]
items: one JSON per line with id, prompt (must ask for one letter only) and, if there is one, qid (the question). Put the question before the
passage in the prompt: each channel of the server works through the passages of one question, so the shared start is read only once.
--ahead: requests per channel, one running and the others already waiting at the server, so the cards do not stand still between two batches.
out: id, answer, p<letter> for each letter, psum (their sum; clearly below 1 = look at it), prompt_tokens, new_tokens (really read), seconds."""
import argparse,collections,http.client,json,math,os,threading,time
a=argparse.ArgumentParser();a.add_argument('items');a.add_argument('out');a.add_argument('--letters',default='ABC');a.add_argument('--port',type=int,default=8090);a.add_argument('--limit',type=int);a.add_argument('--ahead',type=int,default=2);a.add_argument('--first-slot',type=int,default=0,help='skip the first slots (those kept for chat with the draft model)');a.add_argument('--clients',help='old option, no effect any more');a=a.parse_args()
TL=threading.local()
def call(m,p,b=None):
    for k in 0,1:
        try:
            if not getattr(TL,'c',None):TL.c=http.client.HTTPConnection('127.0.0.1',a.port,timeout=600)
            TL.c.request(m,p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'});r=TL.c.getresponse();d=r.read();break
        except (http.client.HTTPException,ConnectionError):
            TL.c=None
            if k:raise
    if r.status!=200:raise RuntimeError(f'{p}: {r.status} {d[:300]}')
    return json.loads(d)
R=[json.loads(l) for l in open(a.items,encoding='utf-8') if l.strip()][:a.limit];assert len({r['id'] for r in R})==len(R),'ids are not unique'
done={json.loads(l)['id'] for l in open(a.out,encoding='utf-8')} if os.path.exists(a.out) else set();todo=[r for r in R if r['id'] not in done]
if not todo:raise SystemExit(f'nothing to do, {len(done)} there before')
# the template puts fixed text around the prompt: taken from the server once, checked on real prompts
tpl=lambda t:call('POST','/apply-template',dict(messages=[dict(role='user',content=t)]))['prompt']
pre,post=tpl('@@PROMPT@@').split('@@PROMPT@@');assert post.endswith('<|start|>assistant'),'unexpected template'
wrap=lambda t:pre+t+post
for x in todo[:3]+todo[-3:]:assert wrap(x['prompt'])==tpl(x['prompt']),'the template changes the prompt text'
S=len(call('GET','/slots'));assert a.first_slot<S
Q=collections.OrderedDict()
for k,x in enumerate(todo):Q.setdefault(x.get('qid',0 if 'qid' not in x else None),[]).append(x)
n_new=len(todo);size=max(1,math.ceil(n_new/(S-a.first_slot))) if len(Q)<S-a.first_slot else 10**9   # fewer questions than channels: cut the questions into equal parts
jobs=collections.deque(sorted((q[i:i+size] for q in Q.values() for i in range(0,len(q),size)),key=len,reverse=True))
L=threading.Lock();n=[0,0,0];t0=time.time();f=open(a.out,'a',encoding='utf-8');err=[]
class Chan:
    def __init__(s,k):s.k=k;s.q=collections.deque()
    def next(s):
        with L:
            if not s.q:
                if jobs:s.q.extend(jobs.popleft())
                else:return None
            return s.q.popleft()
def work(ch):
    try:
        while not err:
            x=ch.next()
            if x is None:return
            t=time.time();r=call('POST','/completion',dict(prompt=wrap(x['prompt'])+' to=user<|message|>',n_predict=1,temperature=0,n_probs=20,cache_prompt=True,id_slot=ch.k))
            T=r['completion_probabilities'][0];T=T.get('top_logprobs') or T['top_probs'];v=lambda q:math.exp(q['logprob']) if 'logprob' in q else q['prob']
            P={k:sum(v(q) for q in T if q['token'].strip()==k) for k in a.letters};s=sum(P.values());new=r.get('timings',{}).get('prompt_n',0)
            line=json.dumps(dict(id=x['id'],answer=max(P,key=P.get) if s>=.5 else None,**{'p'+k:round(q,6) for k,q in P.items()},psum=round(s,6),prompt_tokens=r['tokens_evaluated'],new_tokens=new,seconds=round(time.time()-t,3)))+'\n'
            with L:
                n[0]+=1;n[1]+=s<.9;n[2]+=new;f.write(line);f.flush()
                if n[0]%1000==0:print(time.strftime('%H:%M:%S'),n[0],f'{n[0]/(time.time()-t0)*60:.0f}/min',flush=True)
    except Exception as e:err.append(repr(e))
ch=[Chan(k) for k in range(a.first_slot,S)];th=[threading.Thread(target=work,args=(c,)) for _ in range(a.ahead) for c in ch];[t.start() for t in th];[t.join() for t in th]
s=time.time()-t0;print(f'DONE {n[0]} new, {len(done)} there before, {s:.0f} s, {n[0]/s*60:.0f}/min, {n[2]/s:.0f} new tokens/s, {n[2]/max(1,n[0]):.0f} per item, letters below 0.9 in {n[1]}')
if err:raise SystemExit('STOPPED: '+err[0]+' - run the same command again to continue')
