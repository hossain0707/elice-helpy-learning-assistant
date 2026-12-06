"""Fixed-corpus CPU retrieval benchmark. Run in the isolated .venv."""
from pathlib import Path
from collections import Counter
import json,hashlib,time,math,statistics,os,platform
os.environ["HF_HUB_DISABLE_XET"]="1"
import numpy as np
import torch,psutil
from huggingface_hub import model_info
from sentence_transformers import SentenceTransformer,CrossEncoder
from rank_bm25 import BM25Okapi
from retrieval import tokens
R=Path(__file__).parent
torch.set_num_threads(4)
def dump(name,obj):
    (R/name).write_text(json.dumps(obj,indent=2),encoding="utf8")
def order(scores):
    return np.argsort(-np.asarray(scores),kind="stable").tolist()
class Retrieval:
    def __init__(self,corpus,model,query_prefix="",passage_prefix=""):
        self.corpus=corpus
        self.model=model
        self.query_prefix=query_prefix
        self.texts=[c["title"]+"\n"+c["text"] for c in corpus]
        self.bm25=BM25Okapi([tokens(t) for t in self.texts])
        begin=time.perf_counter()
        vectors=[]
        self.window_counts=[]
        for text in self.texts:
            ids=model.tokenizer.encode(text,add_special_tokens=False)
            width=model.max_seq_length-16
            windows=[model.tokenizer.decode(ids[i:i+width]) for i in range(0,len(ids),width-32)]
            encoded=model.encode([passage_prefix+w for w in windows],batch_size=8,normalize_embeddings=True,show_progress_bar=False)
            vector=encoded.mean(axis=0)
            vectors.append(vector/np.linalg.norm(vector))
            self.window_counts.append(len(windows))
        self.vectors=np.asarray(vectors,dtype=np.float32)
        self.build_s=time.perf_counter()-begin
    def search(self,query):
        start=time.perf_counter()
        sparse=order(self.bm25.get_scores(tokens(query)))
        sparse_s=time.perf_counter()-start
        start=time.perf_counter()
        vector=self.model.encode([self.query_prefix+query],normalize_embeddings=True,show_progress_bar=False)[0]
        dense=order(self.vectors@vector)
        dense_s=time.perf_counter()-start
        start=time.perf_counter()
        scores=np.zeros(len(self.corpus))
        for ranking in (sparse[:20],dense[:20]):
            for rank,index in enumerate(ranking):scores[index]+=1/(60+rank+1)
        fusion=order(scores)
        return {"bm25":(sparse,sparse_s),"dense":(dense,dense_s),"hybrid":(fusion,sparse_s+dense_s+time.perf_counter()-start)}
def metrics(ranking,grades):
    values=[grades.get(c,0) for c in ranking]
    relevant=sum(v>0 for v in grades.values())
    result={"mrr":next((1/(i+1) for i,v in enumerate(values) if v>0),0)}
    for k in (1,3,5):
        top=values[:k]
        ideal=sorted(grades.values(),reverse=True)[:k]
        dcg=lambda vs:sum((2**v-1)/math.log2(i+2) for i,v in enumerate(vs))
        result.update({f"recall{k}":sum(v>0 for v in top)/relevant,
                       f"precision{k}":sum(v>0 for v in top)/k,
                       f"ndcg{k}":dcg(top)/dcg(ideal) if dcg(ideal) else 0})
    return result
def evaluate(corpus,queries,model,name,qp="",pp="",reranker=None):
    retriever=Retrieval(corpus,model,qp,pp)
    np.save(R/(name+"_vectors.npy"),retriever.vectors)
    records=[]
    for q in queries:
        # Warm-up does not count as measured latency.
        retriever.search(q["query"])
        timings={}
        for repeat in range(3):
            ranked=retriever.search(q["query"])
            for method,(_,seconds) in ranked.items():timings.setdefault(method,[]).append(seconds)
        if reranker:
            ids=ranked["hybrid"][0][:10]
            start=time.perf_counter()
            pairs=[];owners=[]
            width=reranker.max_length-len(reranker.tokenizer.encode(q["query"]))-16
            for candidate in ids:
                doc_ids=reranker.tokenizer.encode(retriever.texts[candidate],add_special_tokens=False)
                for offset in range(0,len(doc_ids),width-32):
                    pairs.append((q["query"],reranker.tokenizer.decode(doc_ids[offset:offset+width])))
                    owners.append(candidate)
            window_scores=reranker.predict(pairs,batch_size=8,show_progress_bar=False)
            scores=[max(float(s) for s,owner in zip(window_scores,owners) if owner==candidate) for candidate in ids]
            rerank_s=time.perf_counter()-start
            ranked["reranked"]=([ids[i] for i in order(scores)]+[i for i in ranked["hybrid"][0] if i not in ids],0)
            timings["reranked"]=[statistics.median(timings["hybrid"])+rerank_s]
        for method,(ranking,_) in ranked.items():
            records.append(dict(query=q["query"],method=method,
                ranking=[corpus[i]["id"] for i in ranking],latency_s=statistics.median(timings[method]),
                context_characters=sum(len(corpus[i]["text"]) for i in ranking[:3]),
                **metrics([corpus[i]["id"] for i in ranking],q["grades"])))
    summary={}
    for method in sorted({x["method"] for x in records}):
        subset=[x for x in records if x["method"]==method]
        summary[method]={key:statistics.mean(x[key] for x in subset) for key in subset[0] if key not in ("query","method","ranking")}
    out=dict(name=name,records=records,summary=summary,build_seconds=retriever.build_s,
        vector_bytes=retriever.vectors.nbytes,process_rss_bytes=psutil.Process().memory_info().rss,
        parameters=sum(p.numel() for p in model.parameters()),
        parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
        thread_count=torch.get_num_threads(),cpu=platform.processor(),embedding_windows=retriever.window_counts)
    dump(name+"_results.json",out)
    print(name,json.dumps(summary),flush=True)
    return retriever
if __name__=="__main__":
    corpus=json.loads((R/"corpus.json").read_text(encoding="utf8"))
    judgments=json.loads((R/"passage_judgments.json").read_text())
    assert hashlib.sha256((R/"corpus.json").read_bytes()).hexdigest()==judgments["corpus_sha256"]
    provenance=[]
    for key,model_id,qp,pp in [
        ("minilm","sentence-transformers/all-MiniLM-L6-v2","",""),
        ("e5","intfloat/e5-small-v2","query: ","passage: ")]:
        revision=model_info(model_id).sha
        provenance.append(dict(id=model_id,revision=revision))
        model=SentenceTransformer(model_id,revision=revision,device="cpu")
        max_tokens=max(len(model.tokenizer(t["text"])["input_ids"]) for t in corpus)
        provenance[-1].update(max_document_tokens=max_tokens,model_limit=model.max_seq_length,handling="overlapping token windows, normalized mean per source chunk")
        rank_id="cross-encoder/ms-marco-MiniLM-L6-v2"
        reranker=None
        if key=="minilm":
            rank_rev=model_info(rank_id).sha
            provenance.append(dict(id=rank_id,revision=rank_rev))
            reranker=CrossEncoder(rank_id,revision=rank_rev,device="cpu",max_length=512)
        retriever=evaluate(corpus,judgments["queries"],model,key,qp,pp,reranker)
        if key=="minilm":
            expanded=json.loads((R/"expanded/corpus.json").read_text(encoding="utf8"))
            eq=json.loads((R/"expanded/judgments.json").read_text())["queries"]
            evaluate(expanded,eq,model,"expanded_minilm",qp,pp)

        dump("model_revisions.json",provenance)
    dump("benchmark_environment.json",dict(python=platform.python_version(),torch=torch.__version__,platform=platform.platform(),memory_total=psutil.virtual_memory().total))

