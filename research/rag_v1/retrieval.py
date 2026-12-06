"""CPU-only licensed corpus acquisition, frozen relevance protocol and lexical evaluation."""
from pathlib import Path
import hashlib,json,re,math,time,urllib.request,statistics
ROOT=Path(__file__).parent
def fetch(url):
    req=urllib.request.Request(url,headers={"User-Agent":"Helpy-retrieval-research"})
    return urllib.request.urlopen(req,timeout=45).read()
def save(name,value):
    (ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
def tokens(text):
    return re.findall(r"[a-z_]+",text.lower())
if __name__=="__main__":
    repo=json.loads(fetch("https://api.github.com/repos/python/cpython/commits/3.10"))
    revision=repo["sha"]
    license=fetch(f"https://raw.githubusercontent.com/python/cpython/{revision}/LICENSE")
    (ROOT/"PYTHON_LICENSE.txt").write_bytes(license)
    specs=[("tutorial/datastructures.rst","data structures"),("tutorial/controlflow.rst","control flow"),
           ("tutorial/errors.rst","errors and exceptions"),("library/statistics.rst","statistics")]
    documents=[];chunks=[]
    for file,topic in specs:
        url=f"https://raw.githubusercontent.com/python/cpython/{revision}/Doc/{file}"
        raw=fetch(url);(ROOT/Path(file).name).write_bytes(raw)
        documents.append(dict(url=url,title=file,author="Python Software Foundation and contributors",
            revision=revision,license="PSF License Version 2 and applicable documentation notices; see PYTHON_LICENSE.txt",
            subject="Python and statistics",topic=topic,difficulty="introductory to intermediate",
            sha256=hashlib.sha256(raw).hexdigest()))
        # Keep code indentation and formulas; pack complete paragraphs without destructive markup stripping.
        paragraphs=re.split(r"\n\s*\n",raw.decode())
        text="";start=0
        for i,paragraph in enumerate(paragraphs+[""]):
            if len(text)+len(paragraph)>1600 or i==len(paragraphs):
                if text.strip():
                    chunks.append(dict(id=f"C{len(chunks)+1:04}",title=file,text=text,
                        source_url=url,section_identifier=f"paragraphs-{start}-{i-1}",topic=topic))
                text="";start=i
            text+=paragraph+"\n\n"
    save("corpus.json",chunks);save("manifest.json",documents)
    # Questions authored before scoring. Qrels are exact source spans, independent of ranker output.
    queries=[
      ("How can I add an item to the end of a Python list?","append", "tutorial/datastructures.rst"),
      ("How do I remove and return the last list item?","pop", "tutorial/datastructures.rst"),
      ("How does a shallow list copy differ from sharing the same list?","copy", "tutorial/datastructures.rst"),
      ("How can a for loop access both index and element?","enumerate", "tutorial/datastructures.rst"),
      ("Why should I avoid a mutable default argument?","default", "tutorial/controlflow.rst"),
      ("What do break and continue do inside loops?","break", "tutorial/controlflow.rst"),
      ("How are arbitrary positional arguments collected?","arbitrary", "tutorial/controlflow.rst"),
      ("How do I handle a division by zero exception?","ZeroDivisionError", "tutorial/errors.rst"),
      ("When is a finally block executed?","finally", "tutorial/errors.rst"),
      ("How can I deliberately raise an exception?","raise", "tutorial/errors.rst"),
      ("How does median handle an even number of observations?","median", "library/statistics.rst"),
      ("How do sample and population variance differ?","variance", "library/statistics.rst")]
    protocol=[]
    for q,anchor,title in queries:
        relevant=[c["id"] for c in chunks if c["title"]==title and re.search(r"\b"+re.escape(anchor)+r"\b",c["text"],re.I)]
        assert relevant
        protocol.append(dict(query=q,relevant=relevant,judgment="Provisional source-anchor screening; full graded relevance adjudication pending"))
    save("frozen_queries.json",protocol)
    tf=[{t:tokens(c["text"]).count(t) for t in set(tokens(c["text"]))} for c in chunks]
    lens=[sum(d.values()) for d in tf];avg=sum(lens)/len(lens);n=len(tf)
    def rank(q,mode):
        terms=set(tokens(q));scores=[]
        for i,d in enumerate(tf):
            score=0
            for t in terms:
                df=sum(t in doc for doc in tf);f=d.get(t,0)
                if f:
                    idf=math.log(1+(n-df+.5)/(df+.5))
                    score+=idf*(f*2.2/(f+1.2*(.25+.75*lens[i]/avg))) if mode=="bm25" else (1+math.log(f))*(1+math.log((1+n)/(1+df)))
            scores.append(score)
        return sorted(range(n),key=lambda i:(-scores[i],chunks[i]["id"]))
    results={}
    for mode in ("lexical","bm25"):
        records=[]
        for q in protocol:
            begin=time.perf_counter();order=rank(q["query"],mode);latency=time.perf_counter()-begin
            hits=[chunks[i]["id"] in q["relevant"] for i in order]
            dcg=sum(h/math.log2(i+2) for i,h in enumerate(hits[:3]))
            ideal=sum(1/math.log2(i+2) for i in range(min(3,len(q["relevant"]))))
            records.append(dict(query=q["query"],top3=[chunks[i]["id"] for i in order[:3]],recall3=sum(hits[:3])/len(q["relevant"]),
                precision3=sum(hits[:3])/3,mrr=1/(hits.index(True)+1),ndcg3=dcg/ideal,latency_s=latency))
        results[mode]=dict(records=records,means={k:statistics.mean(r[k] for r in records) for k in ("recall3","precision3","mrr","ndcg3","latency_s")})
    save("lexical_results.json",results)
    save("freeze.json",dict(corpus_sha256=hashlib.sha256((ROOT/"corpus.json").read_bytes()).hexdigest(),
        queries_sha256=hashlib.sha256((ROOT/"frozen_queries.json").read_bytes()).hexdigest(),
        limitations="Single assisted author; provisional binary anchor judgments overinclude mentions. Not final independent relevance gold. RST chunks may retain markup and split long code/examples."))
    print(json.dumps(dict(chunks=len(chunks),documents=len(documents),results={k:v["means"] for k,v in results.items()}),indent=2))
