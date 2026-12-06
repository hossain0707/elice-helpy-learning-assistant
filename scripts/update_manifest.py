from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parents[1]
manifest={f.relative_to(p).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.rglob('*')) if f.is_file() and '.git' not in f.parts and '__pycache__' not in f.parts and not any(x.endswith('.egg-info') for x in f.parts) and f.name!='RELEASE_MANIFEST.json'}
(p/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
