"""Assistant-style checks of the running server: Anthropic and OpenAI format, tools, streaming, cancel. python apitest.py [port]"""
import json,sys,time,urllib.request,http.client
P=int(sys.argv[1]) if len(sys.argv)>1 else 8090
def post(path,body,stream=False):
    c=http.client.HTTPConnection('127.0.0.1',P,timeout=300);c.request('POST',path,json.dumps(body).encode(),{'Content-Type':'application/json','anthropic-version':'2023-06-01','x-api-key':'local'});r=c.getresponse()
    return (c,r) if stream else (r.status,json.loads(r.read() or b'{}'))
TOOLS_A=[dict(name='read_file',description='Read a text file and return its content',input_schema=dict(type='object',properties=dict(path=dict(type='string',description='absolute path')),required=['path']))]
TOOLS_O=[dict(type='function',function=dict(name='read_file',description='Read a text file and return its content',parameters=TOOLS_A[0]['input_schema']))]
ok=[]
def rep(name,good,info):ok.append(good);print(('PASS ' if good else 'FAIL ')+name+': '+str(info)[:230])
# 1 plain Anthropic message
s,d=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=300,messages=[dict(role='user',content='What is 17 plus 25? Answer with the number only.')]))
t=''.join(b.get('text','') for b in d.get('content',[]) if b.get('type')=='text');rep('anthropic plain',s==200 and '42' in t,(s,t.strip()[:60],d.get('stop_reason'),d.get('usage')))
# 2 Anthropic tool call
s,d=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=500,tools=TOOLS_A,messages=[dict(role='user',content='Use the read_file tool to read C:/data/notes.txt, then tell me what it says.')]))
tu=[b for b in d.get('content',[]) if b.get('type')=='tool_use'];rep('anthropic tool call',s==200 and tu and tu[0]['name']=='read_file' and 'notes.txt' in json.dumps(tu[0]['input']),(s,d.get('stop_reason'),[ (b['name'],b['input']) for b in tu],[b.get('type') for b in d.get('content',[])]))
# 3 tool result round
if tu:
    msgs=[dict(role='user',content='Use the read_file tool to read C:/data/notes.txt, then tell me what it says.'),dict(role='assistant',content=d['content']),dict(role='user',content=[dict(type='tool_result',tool_use_id=tu[0]['id'],content='The meeting moved to Thursday at 15:30 in room B204.')])]
    s,d2=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=400,tools=TOOLS_A,messages=msgs));t=''.join(b.get('text','') for b in d2.get('content',[]) if b.get('type')=='text');rep('anthropic tool result',s==200 and 'Thursday' in t and '15:30' in t,(s,t.strip()[:120],d2.get('stop_reason')))
# 4 Anthropic streaming with tools
c,r=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=500,stream=True,tools=TOOLS_A,messages=[dict(role='user',content='Use the read_file tool to read C:/data/todo.md.')]),stream=True)
ev=[];buf=''
for line in r:
    line=line.decode('utf-8','replace').strip()
    if line.startswith('data:'):
        try:ev.append(json.loads(line[5:]))
        except Exception:pass
c.close();types=[e.get('type') for e in ev];pj=''.join(e['delta'].get('partial_json','') for e in ev if e.get('type')=='content_block_delta' and e['delta'].get('type')=='input_json_delta')
rep('anthropic stream + tool',r.status==200 and 'message_stop' in types and 'todo.md' in pj,(r.status,len(ev),sorted(set(types)),pj[:80]))
# 5 OpenAI tools
s,d=post('/v1/chat/completions',dict(model='x',max_tokens=500,tools=TOOLS_O,messages=[dict(role='user',content='Use the read_file tool to read C:/data/notes.txt.')]))
tc=(d.get('choices') or [{}])[0].get('message',{}).get('tool_calls') or [];rep('openai tool call',s==200 and tc and 'notes.txt' in tc[0]['function']['arguments'],(s,[(x['function']['name'],x['function']['arguments']) for x in tc]))
# 6 cancel in the middle of a stream, three times, then a normal request
for k in range(3):
    c,r=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=3000,stream=True,messages=[dict(role='user',content='Write a very long essay about the history of chemistry, at least 2000 words.')]),stream=True)
    n=0
    for line in r:
        n+=1
        if n>40:break
    c.close();time.sleep(.5)
time.sleep(1);s,d=post('/v1/messages',dict(model='claude-sonnet-5-6',max_tokens=200,messages=[dict(role='user',content='What is 9 times 8? Answer with the number only.')]))
t=''.join(b.get('text','') for b in d.get('content',[]) if b.get('type')=='text');sl=json.load(urllib.request.urlopen(f'http://127.0.0.1:{P}/slots',timeout=10));busy=sum(x['is_processing'] for x in sl)
rep('cancel x3 then request',s==200 and '72' in t and busy==0,(s,t.strip()[:40],'busy slots after',busy))
# 7 count tokens endpoint used by Claude Code
s,d=post('/v1/messages/count_tokens',dict(model='claude-sonnet-5-6',messages=[dict(role='user',content='hello there')]));rep('count_tokens',s==200 and 'input_tokens' in d,(s,d))
print('RESULT',sum(ok),'of',len(ok),'passed')
