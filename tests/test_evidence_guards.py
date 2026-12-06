"""Negative tests for audit integrity, not model-quality claims."""
import importlib.util
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('evidence_audit',Path(__file__).resolve().parents[1]/'scripts/verify_evidence.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class EvidenceGuards(unittest.TestCase):
    def test_corrupted_raw_generation_is_rejected(self):
        row=audit.load('research/v1/paired_records.json')[0]
        audit.verify_generations(row)
        row['generations'][0]['raw']+=' changed'
        with self.assertRaisesRegex(ValueError,'Raw generation hash mismatch'):
            audit.verify_generations(row)

    def test_independent_retrieval_score_example(self):
        values=audit.retrieval_scores(['irrelevant','relevant'],{'irrelevant':0,'relevant':1})
        self.assertEqual(values['recall3'],1)
        self.assertEqual(values['mrr'],.5)
        self.assertAlmostEqual(values['ndcg3'],1/__import__('math').log2(3))

if __name__=='__main__':unittest.main()
