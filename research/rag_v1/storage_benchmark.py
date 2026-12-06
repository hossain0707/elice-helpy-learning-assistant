"""Compare exact vector stores using identical normalized vectors and queries."""
from pathlib import Path
import time,json,statistics,tempfile
import numpy as np,psutil
import faiss
from qdrant_client import QdrantClient,models
R=Path(__file__).parent
def main():
    vectors=np.load(R/"minilm_vectors.npy").astype("float32")
    # Index equivalence probes use corpus vectors, not relevance-evaluation queries.
    probes=vectors[:12]
    results={}
    start=time.perf_counter();index=faiss.IndexFlatIP(vectors.shape[1]);index.add(vectors)
    results["faiss"]={"build_s":time.perf_counter()-start,"index_bytes":len(faiss.serialize_index(index))}
    with tempfile.TemporaryDirectory() as tmp:
        client=QdrantClient(path=tmp)
        start=time.perf_counter()
        client.create_collection("corpus",vectors_config=models.VectorParams(size=vectors.shape[1],distance=models.Distance.COSINE))
        client.upsert("corpus",points=[models.PointStruct(id=i,vector=v.tolist()) for i,v in enumerate(vectors)])
        results["qdrant"]={"build_s":time.perf_counter()-start}
        latencies={k:[] for k in ("numpy","faiss","qdrant")}
        for v in probes:
            expected=np.argsort(-(vectors@v),kind="stable")[:3]
            for repeat in range(10):
                t=time.perf_counter();a=np.argsort(-(vectors@v),kind="stable")[:3];latencies["numpy"].append(time.perf_counter()-t)
                t=time.perf_counter();_,b=index.search(v[None],3);latencies["faiss"].append(time.perf_counter()-t)
                t=time.perf_counter();hits=client.query_points("corpus",query=v.tolist(),limit=3).points;latencies["qdrant"].append(time.perf_counter()-t)
            assert set(a)==set(b[0])=={h.id for h in hits}
        client.close()
        results["qdrant"]["index_bytes"]=sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
        results["numpy"]={"index_bytes":vectors.nbytes}
        for k in latencies:results[k]["mean_query_s"]=statistics.mean(latencies[k])
    results.update(probes=12,rows=len(vectors),top3_equivalence=True,process_rss_bytes=psutil.Process().memory_info().rss)
    (R/"storage_results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()
