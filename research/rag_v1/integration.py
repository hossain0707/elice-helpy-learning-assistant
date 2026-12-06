"""Drop-in supplementary retrieval tool. Construct once with the selected index."""
import json
from pathlib import Path
class KnowledgeSearch:
    def __init__(self,retriever,method="bm25",tokenizer=None,max_context_tokens=1800):
        self.retriever=retriever
        self.method=method
        self.tokenizer=tokenizer
        self.max_context_tokens=max_context_tokens
    def __call__(self,query: str):
        if not isinstance(query,str) or not query.strip() or len(query)>500:
            raise ValueError("Search query must contain 1-500 characters")
        ranking=self.retriever.search(query)[self.method][0]
        notes=[];used=0
        for i in ranking:
            c=self.retriever.corpus[i]
            note={"id":c["id"],"title":c["title"],"text":c["text"],"source_url":c["source_url"],"section_identifier":c["section_identifier"]}
            cost=len(self.tokenizer.encode(json.dumps(note))) if self.tokenizer else len(json.dumps(note))
            budget=self.max_context_tokens if self.tokenizer else 6000
            if used+cost>budget:continue
            notes.append(note);used+=cost
            if len(notes)==3:break
        return notes
class BM25Index:
    """Small lexical index with no embedding model in the live query path."""
    def __init__(self,corpus):
        from rank_bm25 import BM25Okapi
        from retrieval import tokens
        self.corpus=corpus
        self.tokenize=tokens
        self.index=BM25Okapi([tokens(c["title"]+"\n"+c["text"]) for c in corpus])
    def search(self,query):
        import time
        start=time.perf_counter()
        scores=self.index.get_scores(self.tokenize(query))
        ranking=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        ranking=[i for i in ranking if scores[i]>0]
        return {"bm25":(ranking,time.perf_counter()-start)}
def build_supplementary_agent(namespace,search):
    """Reuse Variant A's generator and loop with a new search implementation."""
    from types import FunctionType
    tools=dict(namespace["TOOLS"])
    tools["search_knowledge_base"]=search
    original=namespace["execute_tool"]
    execute=FunctionType(original.__code__,dict(original.__globals__,TOOLS=tools),
                         original.__name__,original.__defaults__,original.__closure__)
    return namespace["HelpyAgent"](namespace["agent_generator"],execute,namespace["part2_agent"].validate)
