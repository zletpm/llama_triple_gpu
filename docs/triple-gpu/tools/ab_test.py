"""Quick speed check for a running llama-server: many short one-token requests at once.
    python ab_test.py [--port 8080] [--count 600] [--words 300]
Prints requests per minute and new prompt tokens per second. Run it once with the triple-GPU switches off and once with
them on (restart the server in between) and compare. The prompts are made-up text, 10 groups that share their first half,
so the numbers say nothing about answer quality. Each server slot gets its own queue (id_slot), two requests deep."""
import argparse, collections, http.client, json, random, threading, time
a = argparse.ArgumentParser(); a.add_argument('--port', type=int, default=8080); a.add_argument('--count', type=int, default=600)
a.add_argument('--words', type=int, default=300); a = a.parse_args()
W = 'copper oxide surface reacts with carbon monoxide at low temperature and forms a stable layer that slows further change while the catalyst keeps its activity under steady flow of dry gas over many hours'.split()
rnd = random.Random(1)
text = lambda n: ' '.join(rnd.choice(W) for _ in range(n))
heads = [f'Question {g}: ' + text(a.words // 2) for g in range(10)]
items = [(k % 10, heads[k % 10] + f'\nPassage {k}: ' + text(a.words // 2) + '\nAnswer with one letter, A or B:') for k in range(a.count)]
tl = threading.local()
def call(method, path, body=None):
    if not getattr(tl, 'c', None): tl.c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=600)
    tl.c.request(method, path, None if body is None else json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = tl.c.getresponse(); d = r.read()
    if r.status != 200: raise RuntimeError(f'{path}: {r.status} {d[:200]}')
    return json.loads(d)
slots = len(call('GET', '/slots'))
groups = collections.defaultdict(list)
for g, p in items: groups[g].append(p)
size = max(1, -(-a.count // slots))
jobs = collections.deque(q[i:i + size] for q in groups.values() for i in range(0, len(q), size))
lock = threading.Lock(); done = [0, 0]; err = []
def work(slot, queue):
    try:
        while not err:
            with lock:
                if not queue:
                    if not jobs: return
                    queue.extend(jobs.popleft())
                p = queue.popleft()
            r = call('POST', '/completion', dict(prompt=p, n_predict=1, temperature=0, cache_prompt=True, id_slot=slot))
            with lock: done[0] += 1; done[1] += r.get('timings', {}).get('prompt_n', 0)
    except Exception as e: err.append(repr(e))
t0 = time.time(); th = []
for s in range(slots):
    q = collections.deque(); th += [threading.Thread(target=work, args=(s, q)) for _ in range(2)]
[t.start() for t in th]; [t.join() for t in th]; s = time.time() - t0
print(f'{done[0]} requests in {s:.0f} s: {done[0] / s * 60:.0f} requests/min, {done[1] / s:.0f} new prompt tokens/s, {slots} slots' + (f' | STOPPED: {err[0]}' if err else ''))
