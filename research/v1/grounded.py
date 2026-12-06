"""Supplementary Variant B. Build from the live assessed notebook namespace."""
import ast
import copy
import json
import re
from types import FunctionType

UNITS = {"grams":"g","gram":"g","g":"g","kilograms":"kg","kilogram":"kg","kg":"kg",
         "centimetres":"cm","centimetre":"cm","cm":"cm","metres":"m","metre":"m","m":"m"}
NUMBER = re.compile(r"(?<![\w.,/])[-+]?\d+(?:\.\d+)?(?![\w,/]|\.\d)")
REFERENCE = re.compile(r"\b[QO][1-9]\d*\b")

def quantities(query):
    facts = {}
    for match in NUMBER.finditer(query):
        unit = re.match(r"\s*([a-zA-Z]+)\b", query[match.end():])
        facts[f"Q{len(facts)+1}"] = dict(value=float(match[0]), span=match.span(),
            text=match[0], unit=UNITS.get(unit[1].lower()) if unit else None)
    return facts

def resolve(name, arguments, facts):
    args = dict(arguments)
    used = []
    def lookup(key):
        if key not in facts:
            raise ValueError(f"Unknown evidence reference {key}")
        used.append(key)
        return facts[key]
    if name == "convert_units" and isinstance(args.get("value"),str):
        fact = lookup(args["value"])
        if fact.get("unit") and fact["unit"] != args.get("from_unit"):
            raise ValueError("Source unit conflicts with referenced unit")
        args["value"] = fact["value"]
    if name == "calculator":
        expression = args["expression"]
        if len(expression)>200:
            raise ValueError("Expression too long")
        args["expression"] = REFERENCE.sub(lambda m: "("+str(lookup(m[0])["value"])+")", expression)
    literals = []
    if name == "calculator":
        tree = ast.parse(arguments["expression"],mode="eval")
        literals = [n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value) in (int,float)]
    if name == "convert_units" and not used:
        literals = [args["value"]]
    audit = [{"value":v,"status":"matches observed magnitude" if any(v==f["value"] for f in facts.values())
              else "conventional constant; purpose unverified" if v in (0,1,2,100)
              else "unverified literal"} for v in literals]
    return args, used, audit

def build(ns):
    original = ns["part2_agent"]
    schema = copy.deepcopy(ns["ACTION_SCHEMA"])
    for branch in schema["anyOf"]:
        if branch["properties"]["name"]["const"]=="convert_units":
            branch["properties"]["arguments"]["properties"]["value"]={"anyOf":[{"type":"number"},{"type":"string","pattern":"^[QO][1-9][0-9]*$"}]}
    def clone(fn, **updates):
        return FunctionType(fn.__code__,dict(fn.__globals__,**updates),fn.__name__,fn.__defaults__,fn.__closure__)
    generate = clone(ns["make_model_generator"],ACTION_SCHEMA=schema)(ns["fine_tuned_model"],ns["tokenizer"])
    prompt = ns["ACTION_SYSTEM"]+" Optional Q1 or O1 references are valid in calculator expressions and the converter value. The application resolves them. Units belong to the cited quantity. Ask when inputs are missing."
    run = clone(ns["HelpyAgent"].run,ACTION_SCHEMA=schema,ACTION_SYSTEM=prompt)
    def grounded(query,print_trace=True):
        facts = quantities(query)
        audit = []
        def execute(name,args):
            try:
                resolved,refs,literals = resolve(name,args,facts)
            except (ValueError,SyntaxError,KeyError) as exc:
                audit.append(dict(tool=name,executed=False,error=str(exc)))
                return {"ok":False,"error":str(exc),"executed":False}
            observation = original.execute(name,resolved)
            event = dict(tool=name,executed=True,resolved=resolved,references=refs,literals=literals)
            if observation["ok"] and name in ("calculator","convert_units"):
                key=f"O{1+sum(k.startswith('O') for k in facts)}"
                facts[key]=dict(value=observation["result"]["value"],unit=resolved.get("to_unit"))
                observation=dict(observation,evidence_id=key)
            audit.append(event)
            return observation
        agent=ns["HelpyAgent"](generate,execute,original.validate)
        if not isinstance(query,str) or not query.strip() or len(query)>4000:
            raise ValueError("Expected a question of 1 to 4000 characters")
        # Keep original query and baseline length guard; add annotations at generation time.
        annotations=json.dumps(facts,separators=(",",":"))
        agent.generate=lambda kind,system,user:generate(kind,system,user+"\nInput annotations: "+annotations)
        record=run(agent,query,False)
        for event in record["trace"]:
            if event.get("observation",{}).get("executed") is False:
                event["executed"]=False
        record.update(provenance=audit,evidence=facts,tool_executions=sum(e["executed"] for e in audit))
        if print_trace:
            for event in record["trace"]: print(json.dumps(event,ensure_ascii=False))
            print(record["answer"])
        return record
    return grounded
