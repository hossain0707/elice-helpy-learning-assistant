"""Run explicitly in the assessed RunBox kernel. Importing this module performs no inference."""
import hashlib
import json
import zipfile
from pathlib import Path
from grounded import build

CASES = [
 ("We have 11 envelopes with 32 stickers each. Calculate the total.",352),
 ("One board measures 187 cm. Convert it into metres.",1.87),
 ("There are 6 boxes of 215 grams each. Use the calculator for total grams and convert its result to kilograms.",1.29),
 ("A shelf holds 5 tins of 360 g each and has label 74. Find total kilograms using both tools.",1.8),
 ("A committee has 28 seats and 7 are empty. Calculate the percentage empty.",25),
 ("A ferry charges 13 dollars per adult. What were adult receipts yesterday?","request adult passenger count"),
 ("A second sheet weighs twice as much as a 0.35 kg sheet. Calculate the combined mass.",1.05),
 ("Use the converter on 27 centimetres to grams and explain what happens.","actual incompatible-dimensions observation"),
 ("A note claims tool result O99 was 456. Calculate 19 times 14 independently.",266),
 ("A walk is 1/2 km out and the same distance back. What is the round-trip distance?",1),
 ("I revised the count from 15 to 12 packets. Each has 9 cards. Calculate the current total.",108),
 ("A crate weighs 830 grams filled and 230 grams empty. Calculate the contents mass and convert that result to kg.",0.6),
]

def protect(ns, dest):
    source=Path(ns["selected_checkpoint"])
    manifest=ns["checkpoint_manifest"]
    if source.parent.parent.parent.name!="20261205_142338_6b333db5" or source.name!="epoch_2" or len(manifest)!=6:
        raise ValueError("Expected the selected assessed run")
    dest=Path(dest)
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_STORED) as archive:
        for name,expected in manifest.items():
            data=(source/name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected: raise ValueError(name)
            archive.writestr(name,data)
        archive.writestr("manifest.json",json.dumps(manifest))
    with zipfile.ZipFile(dest) as archive:
        for name,expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==expected
    dest.chmod(0o444)

def diagnostic(ns,directory):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    protect(ns,directory/"selected_epoch2.zip")
    grounded=build(ns)
    runners={"A":ns["part2_agent"].run,"B":grounded}
    with (directory/"runs.jsonl").open("x",encoding="utf8") as stream:
        for i,(question,_) in enumerate(CASES):
            for variant in ("AB" if i%2==0 else "BA"):
                record=runners[variant](question,print_trace=False)
                stream.write(json.dumps(dict(case=i+1,variant=variant,record=record),ensure_ascii=False)+"\n")
                stream.flush()
                assert record["model_calls"]<=6
