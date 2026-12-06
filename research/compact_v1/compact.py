"""Deterministic evidence packing with whole API/section units and source IDs."""
import re
def terms(text):
    return set(re.findall(r"[a-z_]+",text.lower()))-set("the a an is are of to in on and or for with how what which why does do can be by from it its explain notes teaching search use".split())
def blocks(text):
    # Never cut a definition away from its following examples or qualifications.
    boundaries=sorted(set([0,len(text)]+[m.start() for m in re.finditer(
        r"(?m)^\.\. (?:function|method|class)::|^[^\n]+\n[-=]{4,}\n",text)]))
    return [text[a:b] for a,b in zip(boundaries,boundaries[1:]) if text[a:b].strip()]
def compact(notes,query,tokenizer,serialize,budget=500):
    candidates=[]
    for rank,note in enumerate(notes):
        for position,block in enumerate(blocks(note["text"])):
            score=len(terms(query)&terms(block))
            if score:candidates.append((score/(1+len(tokenizer.encode(block))**.5),rank,position,block))
    selected={}
    for _,rank,position,block in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        proposed={i:dict(parts) for i,parts in selected.items()}
        proposed.setdefault(rank,{})[position]=block
        packed=assemble(notes,proposed)
        if len(tokenizer.encode(serialize({"ok":True,"result":packed}),add_special_tokens=False))<=budget:
            selected=proposed
    packed=assemble(notes,selected)
    assert len(tokenizer.encode(serialize({"ok":True,"result":packed}),add_special_tokens=False))<=budget
    return packed
def assemble(notes,selected):
    # IDs link to unchanged corpus URLs and section metadata, retained in artifacts.
    return [dict(id=note["id"],title=note["title"],text="\n\n".join(selected[rank][i] for i in sorted(selected[rank])))
            for rank,note in enumerate(notes) if rank in selected]
