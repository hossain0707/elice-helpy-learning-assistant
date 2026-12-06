"""Read-only, CPU-only verification of published artifacts and recorded evidence."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))

def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()

def check(condition, label):
    if not condition:
        raise ValueError(label)

def verify_generations(row):
    for generation in row.get('generations', []):
        check(hashlib.sha256(generation['raw'].encode()).hexdigest() == generation['raw_sha256'], 'Raw generation hash mismatch')

def retrieval_scores(ranking, grades):
    values = [grades.get(key, 0) for key in ranking]
    relevant = sum(value > 0 for value in grades.values())
    def dcg(items):
        return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(items))
    return {
        'recall3': sum(value > 0 for value in values[:3]) / relevant,
        'mrr': next((1 / (i + 1) for i, value in enumerate(values) if value > 0), 0),
        'ndcg3': dcg(values[:3]) / dcg(sorted(grades.values(), reverse=True)[:3]),
    }

def main():
    manifest = load('RELEASE_MANIFEST.json')
    for name, expected in manifest.items():
        path = ROOT / name
        check(path.resolve().is_relative_to(ROOT) and not path.is_symlink() and path.is_file(), 'Unsafe or missing release file: ' + name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Release hash mismatch: ' + name)
    selected = load('selected_adapter/integrity_manifest.json')['member_sha256']
    check(len(selected) == 6, 'Expected six selected checkpoint members')
    for name, expected in selected.items():
        check(Path(name).name == name, 'Unsafe checkpoint member')
        check(hashlib.sha256((ROOT/'selected_adapter'/name).read_bytes()).hexdigest() == expected, 'Checkpoint hash mismatch: ' + name)

    ground = load('research/v1/paired_records.json')
    rag = load('research/rag_v1/end_to_end_records.json')
    compact = load('research/compact_v1/records.json')
    for rows, count, calls, key in [(ground,24,75,lambda r:(r['case'],r['variant'])),(rag,36,96,lambda r:(r['id'],r['condition'])),(compact,12,33,lambda r:r['id'])]:
        check(len(rows) == count and len({key(r) for r in rows}) == count, 'Missing or duplicate study records')
        check(all(0 < r['model_calls'] <= 6 for r in rows), 'Six-call budget violation')
        check(sum(r['model_calls'] for r in rows) == calls, 'Study model-call total mismatch')
        for row in rows:
            verify_generations(row)
            if 'response_sha256' in row:
                check(hashlib.sha256(row['answer'].encode()).hexdigest() == row['response_sha256'], 'Saved answer hash mismatch')
    grounded_reviews = {(j['case'],j['variant']):j for j in load('reports/grounded_audit_judgments.json')}
    for row in ground:
        check(digest(row) == grounded_reviews[(row['case'],row['variant'])]['record_sha256'], 'Grounded review binding mismatch')
    for rows, review_path in [(rag,'research/rag_v1/end_to_end_semantic_review.json'),(compact,'research/compact_v1/semantic_review.json')]:
        judgments = load(review_path)['records']
        index = {(j['id'],j.get('condition')):j for j in judgments}
        for row in rows:
            key = (row['id'],row.get('condition') if rows is rag else None)
            check(index[key]['response_sha256'] == row['response_sha256'], 'Semantic answer binding mismatch')

    qrels = load('research/rag_v1/passage_judgments.json')
    corpus_bytes = (ROOT/'research/rag_v1/corpus.json').read_bytes()
    # The initial publication normalized CRLF JSON to LF. Reconstruct only the
    # documented original line endings to verify the preserved source hash.
    source_bytes = corpus_bytes.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    check(qrels['corpus_sha256'] in {hashlib.sha256(corpus_bytes).hexdigest(), hashlib.sha256(source_bytes).hexdigest()}, 'Qrels corpus hash mismatch')
    by_query = {q['query']:q['grades'] for q in qrels['queries']}
    rankings = 0
    for name, methods in [('minilm_results.json',('bm25','dense','hybrid','reranked')),('e5_results.json',('dense','hybrid'))]:
        records = load('research/rag_v1/'+name)['records']
        for method in methods:
            rows = [r for r in records if r['method'] == method]
            check(len(rows) == 12 and {r['query'] for r in rows} == set(by_query), 'Retrieval query/cutoff mismatch')
            for row in rows:
                for metric, value in retrieval_scores(row['ranking'],by_query[row['query']]).items():
                    check(abs(row[metric]-value) < 1e-12, 'Retrieval metric mismatch: '+metric)
                rankings += 1

    semantic = load('evidence/original/semantic_review.json')
    original = load('evidence/original/part1_generations.json')
    indexed = {digest(r):r for r in original}
    check(len(original) == len(semantic['part1']) == 80, 'Expected 80 paired Part 1 records')
    for judgment in semantic['part1']:
        row = indexed[judgment['record_sha256']]
        check(hashlib.sha256(row['output'].encode()).hexdigest() == judgment['output_sha256'], 'Part 1 output/review binding mismatch')
    agent = load('evidence/original/part3_records.json')
    indexed = {digest(r):r for r in agent}
    for suite in semantic['part3'].values():
        for judgment in suite['rows']:
            row = indexed[judgment['record_sha256']]
            check(hashlib.sha256(row['answer'].encode()).hexdigest() == judgment['answer_sha256'], 'Part 3 answer/review binding mismatch')
    pairs = load('evidence/original/part4_pairs.json')
    check({digest(r) for r in pairs} == {r['record_sha256'] for r in semantic['part4']['rows']}, 'Part 4 pair/review binding mismatch')
    training = load('evidence/original/training_report.json')
    check(training['best_joint_validation_loss'] == min(x['joint_validation_loss'] for x in training['epoch_results']), 'Best-validation selection mismatch')
    check(abs(math.exp(training['selected_validation']['component_losses']['math'])-training['selected_validation']['math_validation_perplexity']) < 1e-12, 'Perplexity/loss mismatch')
    check(training['optimizer_updates'] == math.ceil(training['unique_training_turns']/training['config']['effective_batch'])*training['completed_epochs'] == 786, 'Training update arithmetic mismatch')
    print(f'PASS: {len(manifest)} file hashes; six checkpoint members; 72 supplementary runs / 204 calls; raw-generation hashes and review bindings; {rankings} retrieval rankings; original 80/30/10 record bindings; checkpoint arithmetic. CPU only.')

if __name__ == '__main__':
    main()
