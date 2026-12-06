"""Offline release integrity and saved-run checks; no model execution."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=json.loads((ROOT/'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    for name,digest in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    selected=json.loads((ROOT/'selected_adapter/integrity_manifest.json').read_text(encoding='utf-8'))
    selected=selected['member_sha256']
    assert len(selected)==6
    for name,digest in selected.items():
        assert hashlib.sha256((ROOT/'selected_adapter'/name).read_bytes()).hexdigest()==digest,name
    total=0;calls=0
    for name,count,expected_calls in [('v1/paired_records.json',24,75),('rag_v1/end_to_end_records.json',36,96),('compact_v1/records.json',12,33)]:
        rows=json.loads((ROOT/'research'/name).read_text(encoding='utf-8'))
        assert len(rows)==count
        assert all(0<r['model_calls']<=6 for r in rows)
        actual=sum(r['model_calls'] for r in rows);assert actual==expected_calls
        for row in rows:
            if 'response_sha256' in row:
                assert hashlib.sha256(row['answer'].encode()).hexdigest()==row['response_sha256']
        total+=len(rows);calls+=actual
    print(f'PASS: {len(manifest)} release hashes; six checkpoint files; {total} saved runs / {calls} calls. No fresh inference.')
if __name__=='__main__':main()
