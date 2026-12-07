"""Local publication structure checks. No network, model imports or training."""
import ast,json,re,xml.etree.ElementTree as ET,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    links=0
    for name in ['README.md','model_card.md','docs/evidence-guide.md','docs/architecture.md','docs/reproduction.md']:
        source=ROOT/name
        markdown = re.sub(r'```.*?```', '', source.read_text(encoding='utf-8'), flags=re.S)
        for raw in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', markdown):
            target=raw.split('#')[0]
            if not target or re.match(r'^[a-z]+:',target):continue
            if not (source.parent/target).exists():raise ValueError(f'Broken relative link in {name}: {target}')
            links+=1
    svg_count=0
    for path in ROOT.rglob('*.svg'):
        ET.parse(path);svg_count+=1
    readme=(ROOT/'README.md').read_text(encoding='utf-8')
    if '```mermaid\nflowchart LR' not in readme:raise ValueError('Missing architecture diagram source')
    notebook=json.loads((ROOT/'notebook/Elice_Helpy_Learning_Assistant.ipynb').read_text(encoding='utf-8'))
    if notebook['nbformat']!=4:raise ValueError('Unexpected notebook format')
    for cell in notebook['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
        if any(o.get('output_type')=='error' for o in cell.get('outputs',[])):raise ValueError('Saved notebook error')
    for path in (ROOT/'src/helpy').glob('*.py'):ast.parse(path.read_text(encoding='utf-8-sig'))
    doc=ROOT/'reports/Helpy_Supplementary_Engineering_Research_Report.docx'
    with zipfile.ZipFile(doc) as z:
        if z.testzip() is not None:raise ValueError('DOCX archive error')
        ET.fromstring(z.read('word/document.xml'))
    pdf=ROOT/'reports/Helpy_Supplementary_Engineering_Research_Report.pdf'
    if not pdf.read_bytes().startswith(b'%PDF'):raise ValueError('Missing PDF header')
    version=ast.literal_eval(next(line.split('=',1)[1].strip() for line in (ROOT/'src/helpy/__init__.py').read_text().splitlines() if line.startswith('__version__')))
    for name in ['pyproject.toml','CITATION.cff','README.md']:
        if version not in (ROOT/name).read_text(encoding='utf-8'):raise ValueError('Version mismatch: '+name)
    print(f'PASS: {links} documentation links; {svg_count} SVG XML documents; Mermaid source present; review notebook syntax and saved outputs; importable-source syntax; PDF header; editable DOCX structure; version {version}. No rendered-layout or model-semantic claim.')
if __name__=='__main__':main()
