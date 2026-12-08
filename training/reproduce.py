"""Established fresh training methodology. Explicit authorization required.
This script performs real downloads/training/evaluation; do not run to inspect evidence.
"""
import argparse
_parser=argparse.ArgumentParser()
_parser.add_argument("--authorize-training", action="store_true")
if not _parser.parse_args().authorize_training:
    raise SystemExit("Training is disabled. Review docs/reproduction.md; explicitly add --authorize-training only on suitable hardware.")

                                                                 
import os, sys, json, math, time, uuid, random, re, hashlib, shutil, platform
import importlib.metadata, importlib.util, subprocess, statistics
from pathlib import Path
from collections import Counter, defaultdict
INSTALL_MISSING = True
PROJECT_NAME = 'Elice_Helpy_Learning_Assistant'
default_root = Path.cwd() if Path.cwd().name==PROJECT_NAME else Path.cwd()/PROJECT_NAME
PROJECT_ROOT = Path(os.environ.get('HELPY_PROJECT_ROOT',str(default_root))).resolve()
PROJECT_ROOT.mkdir(parents=True,exist_ok=True)
if not (3,10)<=sys.version_info[:2]<=(3,12):raise RuntimeError('The pinned NumPy/PyTorch environment targets Python3.10–3.12; use the verified RunBox Python3.10 environment.')
SEED = 42
MAX_LENGTH = 512
MODEL_ID = 'Qwen/Qwen3-1.7B'
MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
RUN_ROOT = PROJECT_ROOT/'artifacts'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
RUN_ROOT.mkdir(parents=True,exist_ok=False)
PINS = {'numpy':'1.26.4','transformers':'5.20.2','datasets':'5.2.0','accelerate':'1.15.0','peft':'0.21.3','matplotlib':'3.10.9','rouge-score':'0.1.2','xgrammar':'0.2.9','jsonschema':'4.26.0'}
# Enforce every direct package version in requirements.txt.
PINS.update({'huggingface-hub':'2.5.0','safetensors':'0.8.0','psutil':'6.0.0','ipykernel':'6.29.5','ipython':'8.26.0'})
missing=[]
for package, version in PINS.items():
    try:
        current=importlib.metadata.version(package)
        if current!=version: raise RuntimeError(f'Prepare {package}=={version} before execution (found {current}), then restart the kernel. Working packages are not automatically replaced.')
    except importlib.metadata.PackageNotFoundError: missing.append(f'{package}=={version}')
if importlib.util.find_spec('torch') is None:
    if not INSTALL_MISSING: raise RuntimeError('Install PyTorch 2.8.0 for the available CPU/CUDA backend.')
    index='https://download.pytorch.org/whl/cu128' if shutil.which('nvidia-smi') else 'https://download.pytorch.org/whl/cpu'
    subprocess.check_call([sys.executable,'-m','pip','install','torch==2.8.0','--index-url',index])
if missing:
    if not INSTALL_MISSING: raise RuntimeError('Install: '+' '.join(missing))
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from IPython.display import display, Markdown
if torch.__version__.split('+')[0]!='2.8.0': raise RuntimeError('Prepare PyTorch 2.8.0 and restart; automatic replacement of a working torch installation is disabled.')
                                                                     
import importlib
for module_name in ['numpy','transformers','datasets','accelerate','peft','matplotlib','rouge_score','xgrammar','jsonschema']:
    try: importlib.import_module(module_name)
    except Exception as exc: raise RuntimeError('Dependency import failed for '+module_name+'. Resolve package/backend compatibility before training: '+str(exc)) from exc
_numpy_probe=np.array([1.,2.],dtype=np.float32)
assert np.array_equal(torch.from_numpy(_numpy_probe).numpy(),_numpy_probe)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
DTYPE=torch.bfloat16 if DEVICE=='cuda' and torch.cuda.is_bf16_supported() else torch.float16 if DEVICE=='cuda' else torch.float32
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
if DEVICE=='cuda': torch.cuda.manual_seed_all(SEED)
def canonical(value): return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value): return hashlib.sha256(canonical(value).encode()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(canonical(row)+chr(10) for row in rows),encoding='utf-8')
environment={'python':sys.version,'platform':platform.platform(),'device':DEVICE,'precision':str(DTYPE),'logical_cpus':os.cpu_count(),'disk_free_gib':shutil.disk_usage(PROJECT_ROOT).free/2**30,'seed':SEED,'model':MODEL_ID,'revision':MODEL_REVISION,'packages':{p:importlib.metadata.version(p) for p in PINS},'torch':torch.__version__}
try:
    import psutil
    environment['available_ram_gib']=psutil.virtual_memory().available/2**30
except ImportError: environment['available_ram_gib']='Not measured: optional psutil is unavailable'
if DEVICE=='cuda':
    free,total=torch.cuda.mem_get_info()
    environment.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,free_gpu_gib=free/2**30,total_gpu_gib=total/2**30,bf16=torch.cuda.is_bf16_supported())
if environment['disk_free_gib']<20:raise RuntimeError('At least20GiBfree disk required for the base model, data and new artifacts.')
write_json(RUN_ROOT/'environment.json',environment)
print(json.dumps(environment,indent=2))
print('CPU can prepare data. Step1.5checks established CUDA/BF16 training requirements before loading weights.')


                     
                                                                               
                                                                             
                                                                
                                                  
                                                  
                                                  
                             
                                 
DATASET_CANDIDATES=[
 {'name':'GSM8K main','url':'https://github.com/openai/grade-school-math','decision':'Selected: MIT-licensed educational worked mathematics and coherent problem scope.'},
 {'name':'MathQA','url':'https://huggingface.co/datasets/allenai/math_qa','decision':'Rejected: operation annotations and explanation reliability require extra verification without established benefit for this prototype.'},
 {'name':'ARC','url':'https://huggingface.co/datasets/allenai/ai2_arc','decision':'Rejected: multiple-choice science does not directly provide the worked mathematical explanations selected for training.'}]
for candidate in DATASET_CANDIDATES:print(candidate)
PROJECT_ROOT_DATA=PROJECT_ROOT/'data'
raw_dir=PROJECT_ROOT_DATA/'raw/gsm8k';raw_dir.mkdir(parents=True,exist_ok=True)
                                                                             
import urllib.request
SOURCE_REVISION="3101c7d5072418e28b9008a6636bde82a006892c"
SOURCE_SHA256="17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
LICENSE_SHA256="86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b"
raw_dir=PROJECT_ROOT_DATA/"raw/gsm8k"
for remote,filename,expected in [("grade_school_math/data/train.jsonl","train.jsonl",SOURCE_SHA256),("LICENSE","LICENSE",LICENSE_SHA256)]:
    target=raw_dir/filename
    if not target.exists():
        payload=urllib.request.urlopen(f"https://raw.githubusercontent.com/openai/grade-school-math/{SOURCE_REVISION}/{remote}",timeout=60).read()
        assert hashlib.sha256(payload).hexdigest()==expected, "Unexpected source hash"
        target.write_bytes(payload)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
with (raw_dir/"train.jsonl").open(encoding="utf-8") as f:
    dataset_records=[json.loads(line) for line in f if line.strip()]
assert len(dataset_records)==7473
assert all(set(row)>={"question","answer"} for row in dataset_records)
print("Verified source records",len(dataset_records),"revision",SOURCE_REVISION)
print("License file",(raw_dir/"LICENSE").read_text(encoding="utf-8")[:150])
for source_id in [0,204,5239]:
    print(json.dumps({"source_id":source_id,**dataset_records[source_id]},ensure_ascii=False,indent=2))
manifest={"source_revision":SOURCE_REVISION,"source_sha256":SOURCE_SHA256,"license_sha256":LICENSE_SHA256,"records":len(dataset_records),"cleaning_status":"pending in this workspace","official_test_used":False}
(raw_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


                            
                                  
                                                                       
                            
source=dataset_records
rows=[];seen=set();counts=Counter()
for sid,row in enumerate(source):
    if sid in {1073,5239}:counts["reviewed_quality_exclusions"]+=1;continue
    q=row["question"].strip();a=row["answer"]
    if not q or a.count("####")!=1:counts["invalid_source"]+=1;continue
    reasoning,response=[x.strip() for x in a.split("####")]
    reasoning=re.sub(r"<<[^<>]*>>","",reasoning).strip()
    if not reasoning or not response or "<<" in reasoning or ">>" in reasoning or any(tag in reasoning for tag in ["<reasoning>","</reasoning>","<response>","</response>"]):counts["invalid_target"]+=1;continue
    key=" ".join(q.casefold().split())
    if key in seen:counts["duplicates"]+=1;continue
    seen.add(key);rows.append({"source_id":sid,"instruction":q,"reasoning":reasoning,"response":response})
groups=defaultdict(list)
for row in rows:
    key=re.sub(r"[0-9]+(?:[,.][0-9]+)*","<number>"," ".join(row["instruction"].casefold().split()))
    for pair in [(2483,6691),(1137,5002),(1314,5162),(4997,5419)]:
        if row["source_id"] in pair:key="reviewed-pair-"+str(pair)
    groups[key].append(row)
keys=sorted(groups);random.Random(SEED).shuffle(keys);target=math.ceil(len(rows)*0.2)
train=[];validation=[]
for key in keys:
    dest=validation if len(validation)+len(groups[key])<=target else train
    dest.extend(groups[key])
assert len(validation)==target
assert not {r["source_id"] for r in train}&{r["source_id"] for r in validation}

split_lookup={r['source_id']:label for label,items in [('train',train),('validation',validation)] for r in items}
assert all(len({split_lookup[r['source_id']] for r in group})==1 for group in groups.values())
data_quality={'source':len(source),'retained':len(rows),'train':len(train),'validation':len(validation),'counts':dict(counts),'seed':SEED,'split_sha256':digest({'train':[r['source_id'] for r in train],'validation':[r['source_id'] for r in validation]}),'exclusions':{'1073':'Confirmed inconsistent explanation','5239':'Ambiguous peanut question'},'limitations':['Established source decisions reused; not an exhaustive fresh manual audit.','Number-masked grouping and reviewed pairs do not prove no semantic overlap.']}
write_json(RUN_ROOT/'data/quality.json',data_quality)
for label,items in [('train',train),('validation',validation)]:write_jsonl(RUN_ROOT/f'data/{label}_cleaned.jsonl',items)
print(json.dumps(data_quality,indent=2))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
for label,items in [('train',train),('validation',validation)]:
    axes[0].hist([len(r['instruction'].split()) for r in items],bins=35,alpha=.5,label=label)
    axes[1].hist([len(r['reasoning'].split()) for r in items],bins=35,alpha=.5,label=label)
for ax,title in zip(axes,['Question word lengths','Explanation word lengths']):ax.set(title=title,xlabel='Words',ylabel='Records');ax.legend()
fig.tight_layout();fig.savefig(RUN_ROOT/'eda_words.png',dpi=160);plt.show()
for row in random.Random(SEED).sample(rows,3):print(json.dumps(row,ensure_ascii=False,indent=2))

_source_manifest=json.loads((raw_dir/'manifest.json').read_text(encoding='utf-8'))
_source_manifest['cleaning_status']='Cleaning and seeded grouping executed; explanation quality limitations in this run data/quality.json'
_source_manifest['run_id']=RUN_ROOT.name
write_json(raw_dir/'manifest.json',_source_manifest)


                               
                                                                             
                               
                               
def to_helpy(instruction: str, reasoning: str, response: str) -> str:
    if not all(isinstance(v,str) and v.strip() for v in [instruction,reasoning,response]): raise ValueError('Nonempty strings required')
    return f'Instruction: {instruction}'+chr(10)+f'<reasoning>{reasoning}</reasoning>'+chr(10)+f'<response>{response}</response>'
def format_valid(text):return re.fullmatch(r'<reasoning>.+?</reasoning>\s*<response>.+?</response>',text.strip(),re.S) is not None
for row in rows:
    assert format_valid(f'<reasoning>{row["reasoning"]}</reasoning>'+chr(10)+f'<response>{row["response"]}</response>')
for row in random.Random(SEED).sample(rows,3):print(to_helpy(row['instruction'],row['reasoning'],row['response']))
                                                                                          
def make_authored_training_data():
    import ast,operator,json,hashlib,random,math
    from pathlib import Path
    OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    def calculate(expression):
        def visit(n):
            if isinstance(n,ast.Expression):return visit(n.body)
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):return n.value
            if isinstance(n,ast.BinOp) and type(n.op) in OPS:return OPS[type(n.op)](visit(n.left),visit(n.right))
            raise ValueError("Unsupported arithmetic")
        if len(expression)>200:raise ValueError("Expression too long")
        value=visit(ast.parse(expression,mode="eval"))
        if not math.isfinite(value) or abs(value)>1e12:raise ValueError("Out of bounds")
        return {"expression":expression,"value":value}
    FACTORS={"g":("mass",1),"kg":("mass",1000),"cm":("length",1),"m":("length",100)}
    KB=[{"id":"N01","text":"A median is the middle value after sorting. For an even number of observations, average the two central values. A mean is the sum divided by the count. Outliers can influence the mean more strongly than the median."},
        {"id":"N02","text":"A probability of an impossible event is zero. A certain event has probability one. Without an appropriate probability model, do not invent the chance of an event."}]
    def execute(name,args):
        try:
            if name=="calculator":result=calculate(args["expression"])
            elif name=="convert_units":
                a,b=FACTORS[args["from_unit"]],FACTORS[args["to_unit"]]
                if a[0]!=b[0]:raise ValueError("Incompatible dimensions")
                result={**args,"value":args["value"]*a[1]/b[1]}
            elif name=="search_knowledge_base":
                terms=set(args["query"].lower().split())
                result=[n for n in KB if terms & set(n["text"].lower().split())]
            else:raise ValueError("Unknown tool")
            return {"ok":True,"result":result}
        except (ValueError,KeyError,ZeroDivisionError) as e:return {"ok":False,"error":str(e)}
    def build_expanded_agent_candidate(execute):
        rows=[]
        def add(family, capability, variant, query, calls, reason, response, control=None):
            turns=[]
            for name,args,rationale in calls:
                observation=execute(name,args)
                turns.extend([{"kind":"action","target":{"thought":rationale,"name":name,"arguments":args}}, {"kind":"observation","value":observation}])
            name,args=control or ("final",{})
            turns.extend([{"kind":"action","target":{"thought":reason,"name":name,"arguments":args}},{"kind":"answer","target":{"reasoning":reason,"response":response}}])
            rows.append({"id":f"expanded-{family}-{variant}","family":family,"capability":capability,"query":query,"turns":turns,"provenance":"project-authored deterministic template; actual tool observations","review_status":"candidate; semantic review required"})
        for i in range(8):
            a,b,n=72+7*i,13+i,3+i%5
            cash=a if a>=n*b else n*b+20
            assert cash>=n*b                                                  
            numeric=[
              ("inventory",f"A library had {a} books, received {b}, and lent {n}. Check how many remain.",f"{a}+{b}-{n}",a+b-n,"books"),
              ("equal_groups",f"Divide {a*n} seedlings equally into {n} trays. Check seedlings per tray.",f"{a*n}/{n}",a,"seedlings per tray"),
              ("change",f"Pay {cash} dollars for {n} items costing {b} dollars each. Check the change.",f"{cash}-{n}*{b}",cash-n*b,"dollars"),
              ("average",f"Measurements are {a}, {b}, and {n}. Check their arithmetic mean.",f"({a}+{b}+{n})/3",(a+b+n)/3,""),
              ("capacity",f"A tank holds {a*n} litres and currently contains {b*n} litres. Check remaining capacity.",f"{a*n}-{b*n}",(a-b)*n,"litres")]
            for family,q,expr,value,unit in numeric:
                actual=execute("calculator",{"expression":expr});assert actual["ok"] and math.isclose(actual["result"]["value"],value)
                result=f"{value:g} {unit}".strip()
                add(family,"single_calculation",i,q,[("calculator",{"expression":expr},"Evaluate the quantities given in the question.")],f"The calculation {expr} gives {result}.",result)
            for j,(family,unit,to_unit,value,count,context) in enumerate([
              ("wire_total","cm","m",185+15*i,n,"wire segments"),
              ("liquid_total","g","kg",340+20*i,n,"samples"),
              ("fabric_total","m","cm",2+i,n,"fabric lengths"),
              ("powder_total","kg","g",2+i,n,"powder portions"),
              ("route_total","cm","m",230+10*i,n,"model route sections")]):
                if j%2==0:
                    first=execute("convert_units",{"value":value,"from_unit":unit,"to_unit":to_unit});assert first["ok"]
                    converted=first["result"]["value"];expr=f"{converted}*{count}"
                    calls=[("convert_units",{"value":value,"from_unit":unit,"to_unit":to_unit},"Convert one quantity before multiplying."),("calculator",{"expression":expr},"Multiply the observed converted quantity by the supplied count.")]
                    result=execute("calculator",{"expression":expr})["result"]["value"]
                    q=f"There are {count} identical {context}, each {value} {unit}. Use conversion for one, then a calculator for the total in {to_unit}."
                else:
                    expr=f"{value}*{count}";total=execute("calculator",{"expression":expr})["result"]["value"]
                    calls=[("calculator",{"expression":expr},"Calculate the combined quantity first."),("convert_units",{"value":total,"from_unit":unit,"to_unit":to_unit},"Convert the actual combined quantity from the calculator.")]
                    result=execute("convert_units",{"value":total,"from_unit":unit,"to_unit":to_unit})["result"]["value"]
                    q=f"There are {count} identical {context} of {value} {unit} each. Use a calculator for their total, then convert the result to {to_unit}."
                add(family,"dependent_tools",i,q,calls,f"The executed conversion and multiplication give {result:g} {to_unit}.",f"{result:g} {to_unit}")
        missing=[
          ("speed_duration","A cyclist travels at 18 kilometres per hour. What distance was covered?","How long did the cyclist travel?","Distance needs speed and duration."),
          ("density_volume","A specimen has mass 240 grams. What is its density?","What is the specimen volume?","Density requires mass and volume."),
          ("discount_original","A store offers a 15 percent discount. What is the sale price?","What is the original price?","The original price is missing."),
          ("triangle_base","A triangle has height 8 metres. What is its area?","What is the triangle base length?","Area requires half the base times the height."),
          ("mean_count","A group of measurements sums to 84. What is the arithmetic mean?","How many measurements are there?","The mean requires the sum divided by the count.")]
        unknowable=[
          ("hidden_temperature","What is the exact temperature of my unobserved room right now?","No room measurement or sensor is available."),
          ("hidden_page","What exact words are on the notebook page I have not shared?","The page has not been provided."),
          ("future_lottery","What exact numbers will a future fair lottery draw produce?","A future random draw cannot be predicted with certainty."),
          ("future_spinner","What exact angle will an unobserved random spinner stop at tomorrow?","The future random result is unavailable."),
          ("hidden_weight","What is the exact mass of an object I have not described or measured?","No description or mass measurement is available.")]
        retrieval=[
          ("median_even_note","Consult the notes: how is the median defined for an even sample?","median","Sort the observations and average the two central values."),
          ("median_odd_note","Use the notes to describe the median for an odd sample.","median","Sort the observations and take the central value."),
          ("mean_note","Find the definition of an arithmetic mean in the notes.","mean","Add the observations and divide by their count."),
          ("impossible_note","Check the notes for the probability of an impossible event.","probability","An impossible event has probability zero."),
          ("certain_note","Check the notes for the probability of a certain event.","probability","A certain event has probability one.")]
        for i,prefix in enumerate(["", "For this exercise: "]):
            for family,q,question,reason in missing:
                add(family,"clarify",i,prefix+q,[],reason,question,("clarify",{"question":question}))
            for family,q,reason in unknowable:
                add(family,"abstain",i,prefix+q,[],reason,reason,("abstain",{}))
            for family,q,term,response in retrieval:
                obs=execute("search_knowledge_base",{"query":term});assert obs["ok"] and obs["result"]
                add(family,"retrieval",i,prefix+q,[("search_knowledge_base",{"query":term},"Retrieve the relevant teaching definition.")],response,response)
            for family,expr,reason in [
              ("zero_denominator","15/0","Division by zero is undefined."),
              ("unsupported_power","3**2","This restricted calculator does not support exponentiation."),
              ("unsupported_function","sqrt(16)","This restricted calculator does not support function calls."),
              ("unsupported_modulo","17%3","This restricted calculator does not support modulo."),
              ("unsupported_floor","17//3","This restricted calculator does not support floor division.")]:
                assert not execute("calculator",{"expression":expr})["ok"]
                add(family,"error_recovery",i,prefix+f"Try the restricted calculator on {expr}; report any tool limitation without claiming execution succeeded.",[("calculator",{"expression":expr},"Attempt the explicitly requested calculator operation.")],reason,reason)
                                                                                        
        for capability in sorted({r["capability"] for r in rows}):
            families=sorted({r["family"] for r in rows if r["capability"]==capability})
            assert len(families)==5
            random.Random(42).shuffle(families);heldout=families[0]
            for row in rows:
                if row["capability"]==capability:row["split"]="validation" if row["family"]==heldout else "train"
        assert len(rows)==120 and Counter(r["split"] for r in rows)=={"train":96,"validation":24}
        assert len({r["id"] for r in rows})==len(rows)
        assert not {r["family"] for r in rows if r["split"]=="train"}&{r["family"] for r in rows if r["split"]=="validation"}
        return rows

    return build_expanded_agent_candidate(execute)

agent_trajectories=make_authored_training_data()
assert len(agent_trajectories)==120
assert Counter(t['split'] for t in agent_trajectories)=={'train':96,'validation':24}
write_jsonl(RUN_ROOT/'data/authored_trajectories.jsonl',agent_trajectories)
print('Authored trajectories:',len(agent_trajectories),'with real observations; shared templates/tool concepts limit independence.')


                                       
                                                                                 
                                           
                                       
MAX_LENGTH=512
qtokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION)
if qtokenizer.pad_token_id is None:qtokenizer.pad_token=qtokenizer.eos_token
qtokenizer.padding_side='right'
tokenizer=qtokenizer
SYSTEM='You are Helpy, a mathematics tutor. Give a concise educational explanation in <reasoning> tags and the answer in <response> tags.'
def encode_math(row):
    target=f'<reasoning>{row["reasoning"]}</reasoning>'+chr(10)+f'<response>{row["response"]}</response>'
    assert format_valid(target)
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":row["instruction"]}]
    prefix=qtokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                                                                                                          
    suffix=target+qtokenizer.eos_token
    prefix_ids=qtokenizer(prefix,add_special_tokens=False)["input_ids"]
    suffix_ids=qtokenizer(suffix,add_special_tokens=False)["input_ids"]
    ids=prefix_ids+suffix_ids
    assert qtokenizer.decode(ids,skip_special_tokens=False)==prefix+suffix
    assert suffix_ids[-1]==qtokenizer.eos_token_id
    labels=[-100]*len(prefix_ids)+suffix_ids
    assert sum(x!=-100 for x in labels)==len(suffix_ids)
    return {"source_id":row["source_id"],"input_ids":ids,"attention_mask":[1]*len(ids),"labels":labels}
encoded={};overlength=[];lengths={}
for split,items in [("train",train),("validation",validation)]:
    encoded[split]=[];lengths[split]=[]
    for row in items:
        item=encode_math(row);lengths[split].append(len(item["input_ids"]))
        if len(item["input_ids"])>MAX_LENGTH:overlength.append({"split":split,"source_id":row["source_id"],"tokens":len(item["input_ids"]),**row});continue
        encoded[split].append(item)
def qwen_collator(items):
    width=max(len(x["input_ids"]) for x in items)
    return {k:torch.tensor([x[k]+([(-100 if k=="labels" else 0 if k=="attention_mask" else qtokenizer.pad_token_id)]*(width-len(x[k]))) for x in items]) for k in ["input_ids","attention_mask","labels"]}
batch=qwen_collator([encoded["train"][0],encoded["train"][10]])
assert torch.all(batch["labels"][batch["attention_mask"]==0]==-100)

write_json(RUN_ROOT/'data/overlength_review.json',overlength)
assert not overlength,'Unexpected overlength rows: inspect and justify treatment before training; no silent truncation.'
TRAIN_TOOL_CONTRACT={
"calculator":{"expression":"string: numeric constants, parentheses and + - * / only; <=200 characters"},
"convert_units":{"value":"finite bounded number","from_unit":"one of g kg cm m","to_unit":"one of g kg cm m","dimensions":"g/kg mass; cm/m length; same dimension only"},
"search_knowledge_base":{"query":"nonempty string; searches the supplied teaching notes"},
"final":{},"clarify":{"question":"nonempty focused request for missing input"},"abstain":{}}
TRAIN_ACTION_SYSTEM="You are Helpy. Choose one next action using given facts and actual observations. Return JSON with thought (brief action rationale), name, and arguments. Never invent inputs. Reuse result units. Finish when sufficient evidence exists. Contract: "+json.dumps(TRAIN_TOOL_CONTRACT,separators=(",",":"))
TRAIN_FINAL_SYSTEM="You are Helpy. Return JSON with reasoning and response strings. Explain briefly using relevant actual evidence. Preserve units and factors. Ask for missing input or state an appropriate limitation."
agent_encoded={'train':[],'validation':[]}
for trajectory in agent_trajectories:
    history=[];turns=[]
    for turn in trajectory['turns']:
        if turn['kind']=='observation':history.append('Actual observation: '+json.dumps(turn['value'],separators=(',',':')));continue
        system=TRAIN_ACTION_SYSTEM if turn['kind']=='action' else TRAIN_FINAL_SYSTEM
        user=trajectory['query']+chr(10)+chr(10).join(history)
        prefix=tokenizer.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        target=json.dumps(turn['target'],ensure_ascii=False,separators=(',',':'))
        pids=tokenizer(prefix,add_special_tokens=False)['input_ids'];tids=tokenizer(target+tokenizer.eos_token,add_special_tokens=False)['input_ids']
        assert tokenizer.decode(pids+tids,skip_special_tokens=False)==prefix+target+tokenizer.eos_token
        turns.append({'trajectory_id':trajectory['id'],'family':trajectory['family'],'kind':turn['kind'],'input_ids':pids+tids,'attention_mask':[1]*(len(pids)+len(tids)),'labels':[-100]*len(pids)+tids})
        if turn['kind']=='action':history.append('Previous action: '+target)
    assert all(len(x['input_ids'])<=512 for x in turns),'Overlength authored trajectory: no partial target truncation'
    agent_encoded[trajectory['split']].extend(turns)
assert not {t['family'] for t in agent_trajectories if t['split']=='train'}&{t['family'] for t in agent_trajectories if t['split']=='validation'}
part1_records={split:[dict(x,component=component) for component,source in [('math',encoded),('agent',agent_encoded)] for x in source[split]] for split in ['train','validation']}
part1_tokenizer=tokenizer
def part1_collator(items):
    width=max(len(x['input_ids']) for x in items);assert width<=512
    return {key:torch.tensor([x[key]+[pad]*(width-len(x[key])) for x in items],dtype=torch.long) for key,pad in [('input_ids',tokenizer.pad_token_id),('attention_mask',0),('labels',-100)]}
for split,items in part1_records.items():
    for row in items:
        first=next(i for i,v in enumerate(row['labels']) if v!=-100)
        assert first>0 and row['labels'][first:]==row['input_ids'][first:]
        assert len(row['input_ids'])==len(row['labels'])==len(row['attention_mask'])<=512
    write_jsonl(RUN_ROOT/f'data/{split}_tokenized.jsonl',items)
probe=sorted(part1_records['train'],key=lambda x:len(x['input_ids']))
batch=part1_collator([probe[0],probe[-1]])
assert (batch['labels'][batch['attention_mask']==0]==-100).all()
assert batch['labels'][0,:len(probe[0]['labels'])].tolist()==probe[0]['labels']
assert len(encoded['train'])==5976 and len(encoded['validation'])==1495
assert len(agent_encoded['train'])==304 and len(agent_encoded['validation'])==76
part1_manifest={'model':MODEL_ID,'revision':MODEL_REVISION,'seed':SEED,'max_length':512,'artifacts':{k:{'records':len(v),'sha256':digest(v)} for k,v in part1_records.items()},'planned_updates':2*math.ceil(len(part1_records['train'])/16)}
write_json(RUN_ROOT/'data/manifest.json',part1_manifest);print(json.dumps(part1_manifest,indent=2))
fig,ax=plt.subplots(figsize=(8,3.5))
for split,values in lengths.items():ax.hist(values,bins=35,alpha=.5,label=split)
ax.axvline(512,color='red',linestyle='--');ax.set(xlabel='Full serialized tokens',ylabel='Records',title='Pinned tokenizer lengths');ax.legend();fig.tight_layout();fig.savefig(RUN_ROOT/'eda_tokens.png',dpi=160);plt.show()


                         
                                                
                                                                            
                                                               
from transformers import AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType, set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from rouge_score import rouge_scorer
if not torch.cuda.is_available():raise RuntimeError('Preparation completed on CPU. Established full training requires CUDA; no CPU training was started.')
if not torch.cuda.is_bf16_supported():raise RuntimeError('Established training requires BF16. FP16 training has not been verified; no training started.')
free,total=torch.cuda.mem_get_info()
if free<30*2**30:raise RuntimeError('Training admission requires30GiBfree GPU memory. Inspect allocations; no processes are killed.')
part1_root=RUN_ROOT
part1_run=RUN_ROOT/'models/training';part1_run.mkdir(parents=True,exist_ok=False)
part1_config={'model':MODEL_ID,'revision':MODEL_REVISION,'seed':SEED,'epochs':2,'microbatch':4,'gradient_accumulation':4,'effective_batch':16,'learning_rate':1e-5,'weight_decay':.01,'warmup_fraction':.03,'schedule':'cosine','precision':'bf16','lora_rank':16,'lora_alpha':32,'lora_dropout':.05,'target_modules':['q_proj','v_proj'],'max_length':512}
part1_sources={'raw_math':dataset_records}
part1_evaluation_cases=random.Random(SEED).sample(sorted(encoded['validation'],key=lambda x:x['source_id']),40)
write_json(part1_run/'dataset_manifest.json',part1_manifest);write_json(part1_run/'config.json',part1_config)
random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
part1_model=AutoModelForCausalLM.from_pretrained(part1_config["model"],revision=part1_config["revision"],dtype=torch.bfloat16,device_map={"":"cuda"})
assert not getattr(part1_model,"peft_config",None),"Must start from fresh original weights, not a pilot."
part1_model.eval()

def part1_validate():
    part1_model.eval();part1_model.config.use_cache=False
    losses={};counts={}
    with torch.no_grad():
        for component in ["math","agent"]:
            items=[x for x in part1_records["validation"] if x["component"]==component]
            numerator=0.;denominator=0
            for start in range(0,len(items),4):
                batch={k:v.to("cuda") for k,v in part1_collator(items[start:start+4]).items()}
                tokens=int((batch["labels"][:,1:]!=-100).sum().item());loss=part1_model(**batch).loss
                assert tokens>0 and torch.isfinite(loss).item()
                numerator+=loss.item()*tokens;denominator+=tokens
                if start%400==0:print("PART1_VALIDATION_PROGRESS",component,start,len(items))
            losses[component]=numerator/denominator;counts[component]=denominator
    objective=sum(losses[k]*counts[k] for k in losses)/sum(counts.values())
    return {"component_losses":losses,"target_tokens":counts,"joint_validation_loss":objective,"math_validation_perplexity":math.exp(losses["math"])}

MATH_SYSTEM="You are Helpy, a mathematics tutor. Give a concise educational explanation in <reasoning> tags and the answer in <response> tags."
def part1_direct_generations(condition):
    part1_model.eval();part1_model.config.use_cache=True;results=[]
    for row in part1_evaluation_cases:
        raw=part1_sources["raw_math"][row["source_id"]];reason,reference=raw["answer"].split("####")
        expected="<reasoning>"+re.sub(r"<<[^<>]*>>","",reason).strip()+"</reasoning>\n<response>"+reference.strip()+"</response>"
        prompt=part1_tokenizer.apply_chat_template([{"role":"system","content":MATH_SYSTEM},{"role":"user","content":raw["question"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=part1_tokenizer(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
        tick=time.perf_counter()
        with torch.no_grad():generated=part1_model.generate(**inputs,max_new_tokens=384,do_sample=False,pad_token_id=part1_tokenizer.pad_token_id)
        output=part1_tokenizer.decode(generated[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        match=re.fullmatch(r"\s*<reasoning>(.+?)</reasoning>\s*<response>(.+?)</response>\s*",output,re.S)
        item={"source_id":row["source_id"],"condition":condition,"instruction":raw["question"],"reference":reference.strip(),"expected":expected,"output":output,"format_ok":bool(match),"response":match.group(2).strip() if match else None,"correct":None,"explanation_review":"pending manual review","latency_s":time.perf_counter()-tick}
        results.append(item);print("PART1_DIRECT_RESULT",json.dumps(item,ensure_ascii=False))
    return results
part1_baseline_validation=part1_validate();print("PART1_BASELINE_VALIDATION",json.dumps(part1_baseline_validation))
part1_baseline_generations=part1_direct_generations("unchanged_qwen3")
(part1_run/"baseline_validation.json").write_text(json.dumps(part1_baseline_validation,indent=2),encoding="utf-8")
(part1_run/"baseline_generations.json").write_text(json.dumps(part1_baseline_generations,ensure_ascii=False,indent=2),encoding="utf-8")
_probe_batch={k:v.to("cuda") for k,v in part1_collator(part1_records["validation"][:4]).items()}
part1_model.eval();part1_model.config.use_cache=False
with torch.no_grad():_base_probe=part1_model(**_probe_batch).loss.item()
part1_model=get_peft_model(part1_model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","v_proj"]))
part1_model.eval()
with torch.no_grad():assert math.isclose(part1_model(**_probe_batch).loss.item(),_base_probe,rel_tol=1e-5,abs_tol=1e-5)
_trainable=[p for p in part1_model.parameters() if p.requires_grad]
assert _trainable and all("lora_" in name for name,p in part1_model.named_parameters() if p.requires_grad)
part1_optimizer=torch.optim.AdamW(_trainable,lr=part1_config["learning_rate"],weight_decay=part1_config["weight_decay"])
_total_updates=part1_manifest["planned_updates"];assert _total_updates==786
_warmup=max(1,math.ceil(.03*_total_updates))
part1_history=[];part1_epoch_results=[];_best=float("inf");_best_path=None;_update=0;_training_seconds=0.;_training_start=time.perf_counter();_exposures=Counter();_task_tokens=Counter()
torch.cuda.reset_peak_memory_stats()
for epoch in range(1,3):
    order=list(range(len(part1_records["train"])));random.Random(42+epoch).shuffle(order)
    _epoch_numerator=0.;_epoch_tokens=0
    for start in range(0,len(order),16):
        indices=order[start:start+16];items=[part1_records["train"][i] for i in indices]
        total_tokens=sum(sum(v!=-100 for v in x["labels"][1:]) for x in items)
        _lr_scale=(_update+1)/_warmup if _update<_warmup else .5*(1+math.cos(math.pi*(_update+1-_warmup)/(_total_updates-_warmup)))
        for group in part1_optimizer.param_groups:group["lr"]=part1_config["learning_rate"]*_lr_scale
        part1_model.train();part1_model.config.use_cache=False;part1_optimizer.zero_grad(set_to_none=True)
        tick=time.perf_counter();_group_numerator=0.
        for offset in range(0,len(items),4):
            micro=items[offset:offset+4];batch={k:v.to("cuda") for k,v in part1_collator(micro).items()}
            count=int((batch["labels"][:,1:]!=-100).sum().item());loss=part1_model(**batch).loss
            assert torch.isfinite(loss).item()
            (loss*(count/total_tokens)).backward();_group_numerator+=loss.item()*count
        norm=torch.nn.utils.clip_grad_norm_(_trainable,1.);assert torch.isfinite(norm).item()
        part1_optimizer.step();torch.cuda.synchronize();_training_seconds+=time.perf_counter()-tick;_update+=1
        for index,item in zip(indices,items):_exposures[index]+=1;_task_tokens[item["component"]]+=sum(v!=-100 for v in item["labels"][1:])
        _epoch_numerator+=_group_numerator;_epoch_tokens+=total_tokens
        point={"epoch":epoch,"update":_update,"loss":_group_numerator/total_tokens,"learning_rate":part1_optimizer.param_groups[0]["lr"]};part1_history.append(point)
        if _update%25==0:print("PART1_TRAINING_PROGRESS",json.dumps(point))
    validation=part1_validate();epoch_result={"epoch":epoch,"update":_update,"training_loss":_epoch_numerator/_epoch_tokens,**validation}
    part1_epoch_results.append(epoch_result)
    checkpoint=part1_run/("epoch_"+str(epoch));part1_model.save_pretrained(checkpoint);part1_tokenizer.save_pretrained(checkpoint)
    if validation["joint_validation_loss"]<_best:_best=validation["joint_validation_loss"];_best_path=checkpoint
    print("PART1_EPOCH_RESULT",json.dumps(epoch_result))
assert _update==786 and len(_exposures)==6280 and set(_exposures.values())=={2}
_state=load_peft_weights(str(_best_path),device="cpu");_loaded=set_peft_model_state_dict(part1_model,_state)
assert not [key for key in _loaded.missing_keys if "lora_" in key] and not _loaded.unexpected_keys
part1_selected_validation=part1_validate()
assert math.isclose(part1_selected_validation["joint_validation_loss"],_best,rel_tol=1e-5,abs_tol=1e-5)
part1_training_report={"config":part1_config,"dataset_artifacts":part1_manifest["artifacts"],"completed_epochs":2,"optimizer_updates":_update,"unique_training_turns":len(_exposures),"exposures_per_turn":2,"actual_supervised_tokens":dict(_task_tokens),"trainable_parameters":sum(p.numel() for p in _trainable),"total_parameters":sum(p.numel() for p in part1_model.parameters()),"best_checkpoint":str(_best_path),"best_checkpoint_relative":_best_path.relative_to(part1_root).as_posix(),"best_joint_validation_loss":_best,"selected_validation":part1_selected_validation,"baseline_validation":part1_baseline_validation,"epoch_results":part1_epoch_results,"training_compute_seconds":_training_seconds,"training_stage_wall_seconds":time.perf_counter()-_training_start,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"status":"training completed; generated evaluation and manual correctness review pending"}
(part1_run/"training_report.json").write_text(json.dumps(part1_training_report,indent=2),encoding="utf-8")
(part1_run/"training_steps.json").write_text(json.dumps(part1_history),encoding="utf-8")
                                                                                       
fig,axes=plt.subplots(1,2,figsize=(11,3.5))
axes[0].plot([p["update"] for p in part1_history],[p["loss"] for p in part1_history],alpha=.35,label="training effective-batch loss")
axes[0].plot([0]+[p["update"] for p in part1_epoch_results],[part1_baseline_validation["joint_validation_loss"]]+[p["joint_validation_loss"] for p in part1_epoch_results],marker="o",label="full joint validation loss")
axes[0].set(xlabel="Optimizer updates",ylabel="Assistant-token cross entropy");axes[0].legend()
for component in ["math","agent"]:axes[1].plot([0,1,2],[part1_baseline_validation["component_losses"][component]]+[p["component_losses"][component] for p in part1_epoch_results],marker="o",label=component)
axes[1].set(xlabel="Completed epoch (0=base)",ylabel="Full component validation loss");axes[1].legend();fig.tight_layout();fig.savefig(part1_run/"loss_curves.png",dpi=160);plt.show()
print("PART1_FULL_TRAINING_COMPLETE",json.dumps(part1_training_report))
                                                                                                             
fine_tuned_model=part1_model;tokenizer=part1_tokenizer;fine_tuned_model.eval();fine_tuned_model.config.use_cache=True
_pointer=part1_root/"outputs/training/part1_active_run.json";_pointer.parent.mkdir(parents=True,exist_ok=True)
_pointer.write_text(json.dumps({"run_relative":part1_run.relative_to(part1_root).as_posix(),"best_checkpoint_relative":_best_path.relative_to(part1_root).as_posix(),"criterion":"minimum full joint validation loss"},indent=2),encoding="utf-8")
print("PART1_MODEL_READY",str(_best_path),"Run Step1.6 evaluation next; no Part1 completion claimed yet.")


                                 
                                       
                                                                                  
                                   
                        
                 
                                 
part1_candidate_generations=part1_direct_generations('fresh_fine_tuned_model')
write_json(part1_run/'candidate_generations.json',part1_candidate_generations)
assert len(part1_candidate_generations)==len(part1_baseline_generations)==40
expected_ids=[x['source_id'] for x in part1_evaluation_cases]
scorer=rouge_scorer.RougeScorer(["rougeL"],use_stemmer=True)
part1_metric_summary={};part1_review_packet=[]
for label,records in [("baseline",part1_baseline_generations),("fine_tuned",part1_candidate_generations)]:
    scores=[]
    for item in records:
        score=scorer.score(item["expected"],item["output"])["rougeL"].fmeasure;scores.append(score)
        part1_review_packet.append({**item,"rouge_l":score,"output_sha256":hashlib.sha256(item["output"].encode()).hexdigest(),"primary_eligible":True,"primary_exclusion_reason":None,"mathematical_correct":None,"explanation_correct":None,"review_status":"manual review pending; do not infer correctness from ROUGE or format"})
    part1_metric_summary[label]={"n":len(records),"rouge_l_mean":statistics.mean(scores),"rouge_l_sample_std":statistics.stdev(scores),"raw_format_correct":sum(item["format_ok"] for item in records),"raw_format_rate":sum(item["format_ok"] for item in records)/len(records),"median_latency_s":statistics.median(item["latency_s"] for item in records)}
part1_evaluation_report={"checkpoint":part1_training_report["best_checkpoint_relative"],"checkpoint_criterion":"minimum assistant-token-weighted full joint validation loss across trained epoch checkpoints","full_validation":part1_training_report["selected_validation"],"baseline_full_validation":part1_training_report["baseline_validation"],"generated_evaluation":part1_metric_summary,"evaluation_source_ids":expected_ids,"evaluation_scope":"40 fixed seeded validation records; not independent Part3 test","rouge_target":"entire cleaned Helpy target including explanation and response; lexical score, not mathematical correctness","perplexity_scope":"all1495 math validation records, teacher-forced supervised assistant tokens including EOS; prompt/padding excluded","manual_review":"New80paired outputs require fresh manual review; no historical scores applied","status":"required numeric metrics executed; semantic review and Reflection1 finalization pending"}
(part1_run/"evaluation_report.json").write_text(json.dumps(part1_evaluation_report,indent=2),encoding="utf-8")
(part1_run/"manual_review_packet.json").write_text(json.dumps(part1_review_packet,ensure_ascii=False,indent=2),encoding="utf-8")
print("PART1_EVALUATION_REPORT",json.dumps(part1_evaluation_report,indent=2))
for item in part1_candidate_generations[:3]:print("PART1_REQUIRED_DEMONSTRATION",json.dumps(item,ensure_ascii=False,indent=2))
fig,axes=plt.subplots(1,2,figsize=(9,3.5));labels=["baseline","fine_tuned"]
axes[0].bar(labels,[part1_metric_summary[k]["rouge_l_mean"] for k in labels],yerr=[part1_metric_summary[k]["rouge_l_sample_std"] for k in labels],capsize=4);axes[0].set(ylabel="ROUGE-L F1",title="40 validation targets; error bars=sample SD")
axes[1].bar(labels,[part1_metric_summary[k]["raw_format_rate"] for k in labels]);axes[1].set(ylim=(0,1.05),ylabel="Raw format compliance",title="No application tag repair")
fig.tight_layout();fig.savefig(part1_run/"evaluation_metrics.png",dpi=160);plt.show()
print("PART1_EVALUATION_COMPLETE",str(part1_run),"Save notebook for independent manual review. fine_tuned_model and tokenizer reference the selected checkpoint. Fresh semantic review and reflection finalization are required.")

fine_tuned_model=part1_model;tokenizer=part1_tokenizer
selected_checkpoint=Path(part1_training_report['best_checkpoint'])
checkpoint_manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in selected_checkpoint.iterdir() if p.is_file()}
write_json(part1_run/'selected_checkpoint_manifest.json',checkpoint_manifest)
del part1_optimizer, _probe_batch, _state
import gc
gc.collect();torch.cuda.empty_cache()

def report_part1_semantic_review():
    packet_path=part1_run/'manual_review_packet.json'
    packet=json.loads(packet_path.read_text(encoding='utf-8'))
    for item in packet:
        if hashlib.sha256(item['output'].encode()).hexdigest()!=item['output_sha256']:raise ValueError('Changed Part1review output')
    if any(x['mathematical_correct'] is None or x['explanation_correct'] is None for x in packet):
        print('Part1semantic review remains pending:',str(packet_path));return
    summary={}
    for label in ['unchanged_qwen3','fresh_fine_tuned_model']:
        items=[x for x in packet if x['condition']==label]
        assert len(items)==40 and all(type(x['mathematical_correct']) is bool and type(x['explanation_correct']) is bool for x in items)
        summary[label]={'n':len(items),'mathematical_accuracy':statistics.mean(x['mathematical_correct'] for x in items),'explanation_accuracy':statistics.mean(x['explanation_correct'] for x in items)}
    write_json(part1_run/'verified_semantic_metrics.json',summary);print(json.dumps(summary,indent=2))
report_part1_semantic_review()
