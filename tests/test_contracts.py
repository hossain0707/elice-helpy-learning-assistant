import hashlib,json,tempfile,unittest
from pathlib import Path
from helpy.tools import calculate,convert_units,search_knowledge_base,execute_tool
from helpy.agent import HelpyAgent,ACTION_SCHEMA,ANSWER_SCHEMA,MAX_STEPS
from helpy.loading import verify_adapter,restore_adapter

class Contracts(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculate('(18+24)/6')['value'],7)
        for value in ['__import__("os")','2**100','x+1','1/0']:
            self.assertFalse(execute_tool('calculator',{'expression':value})['ok'])
    def test_units(self):
        self.assertEqual(convert_units(1290,'g','kg')['value'],1.29)
        self.assertFalse(execute_tool('convert_units',dict(value=12,from_unit='cm',to_unit='kg'))['ok'])
    def test_search(self):
        self.assertTrue(any(n['id']=='N01' for n in search_knowledge_base('mean median outlier')))
    def test_shared_budget_fixture(self):
        calls=[]
        def generate(kind,system,user):
            calls.append(kind)
            if kind=='action':return {'thought':'fixture','name':'calculator','arguments':{'expression':str(len(calls))}},{'kind':kind}
            return {'reasoning':'Fixture only','response':'Fixture only'},{'kind':kind}
        agent=HelpyAgent(generate,execute_tool,lambda *args:None)
        result=agent.run('Budget fixture, not a model experiment',False)
        self.assertEqual(result['model_calls'],6);self.assertEqual(calls.count('answer'),1)
    def test_selected_integrity_and_failure(self):
        root=Path(__file__).resolve().parents[1]
        manifest=json.loads((root/'selected_adapter/integrity_manifest.json').read_text())
        verify_adapter(root/'selected_adapter',manifest)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):restore_adapter(Path(tmp)/'missing',manifest)
            folder=Path(tmp)/'bad';folder.mkdir();(folder/'README.md').write_text('corrupt')
            with self.assertRaises(ValueError):verify_adapter(folder,manifest)

if __name__=='__main__':unittest.main()
