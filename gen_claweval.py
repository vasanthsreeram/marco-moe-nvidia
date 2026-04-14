import json, os, re, time, glob
import urllib.request

KEY_PATH = os.path.expanduser('~/.openclaw/agents/main/agent/auth-profiles.json')
OR_KEY = json.loads(open(KEY_PATH).read())['profiles']['openrouter:default']['key']
TASKS = '/tmp/claw-eval/tasks'
OUT = 'data/claweval'
os.makedirs(OUT, exist_ok=True)

LT = chr(60)
GT = chr(62)

def call(msgs, temp=0.7, mx=2048):
    body = json.dumps({'model':'stepfun/step-3.5-flash','messages':msgs,'temperature':temp,'max_tokens':mx}).encode()
    req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=body,
        headers={'Content-Type':'application/json','Authorization':'Bearer '+OR_KEY})
    for i in range(3):
        try:
            r = urllib.request.urlopen(req, timeout=90)
            return json.loads(r.read())['choices'][0]['message']['content']
        except Exception as e:
            print(f'  retry {i+1}: {e}')
            time.sleep(3)
    return None

def parse_yaml(p):
    t = open(p).read()
    nm = re.search(r'name:\s*(.*)', t)
    qm = re.search(r'query:\s*(.*)', t)
    tools = [m.group(1).strip() for m in re.finditer(r'-\s*name:\s*(.+)', t) if len(m.group(1).strip())<50]
    return {'name':nm.group(1).strip() if nm else '','query':qm.group(1).strip() if qm else '','tools':tools} if nm and tools else None

def gen(task, idx):
    prompt = '\n'.join([
        'Generate a training conversation for an AI assistant completing a task using tools.',
        '',
        'Task: '+task['name'],
        'Query: '+task['query'],
        'Tools: '+', '.join(task['tools']),
        '',
        'Output JSON with key "messages" containing array of message objects with roles:',
        '- system: tool definitions',
        '- user: task query',
        '- reasoning: chain of thought with '+LT+'think'+GT+'tags'+LT+'/think'+GT,
        '- tool_call: '+LT+'functioncall'+GT+' {"name":"tool","arguments":{...}} '+LT+'/functioncall'+GT,
        '- tool_output: mock response data',
        '- answer: '+LT+'answer'+GT+'final answer'+LT+'/answer'+GT,
        '',
        'Use real tool names. Make args realistic. Variation '+str(idx)+'.',
        'Output ONLY JSON, nothing else.'
    ])
    resp = call([{'role':'user','content':prompt}])
    if not resp: return None
    try:
        m = re.search(r'\{.*\}', resp, re.DOTALL)
        if m:
            d = json.loads(m.group())
            if 'messages' in d and len(d['messages'])>=3: return d
    except: pass
    return None

tasks = []
for d in sorted(glob.glob(TASKS+'/*')):
    y = os.path.join(d,'task.yaml')
    if not os.path.isfile(y): continue
    try:
        t = parse_yaml(y)
        if t: tasks.append(t)
    except: pass

print(f'Found {len(tasks)} tasks with tools')
examples = []
for i, task in enumerate(tasks):
    print(f'[{i+1}/{len(tasks)}] {task["name"]}...', end=' ', flush=True)
    for v in range(5):
        ex = gen(task, v)
        if ex:
            examples.append(ex)
            print('.', end='', flush=True)
        else:
            print('x', end='', flush=True)
        time.sleep(0.5)
    print(f' ({len(examples)})')
    if len(examples)%50==0 and examples:
        with open(os.path.join(OUT,'claweval_sft.jsonl'),'w') as f:
            for e in examples: f.write(json.dumps(e,ensure_ascii=False)+'\n')

with open(os.path.join(OUT,'claweval_sft.jsonl'),'w') as f:
    for e in examples: f.write(json.dumps(e,ensure_ascii=False)+'\n')
print(f'\nDone! {len(examples)} examples')
