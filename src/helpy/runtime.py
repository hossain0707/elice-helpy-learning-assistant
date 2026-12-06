"""Explicit checkpoint-based startup. Never starts training or substitutes weights."""
import json
from dataclasses import dataclass
from pathlib import Path
from .agent import create_agent, format_helpy
from .innovation import revise_with_evidence
from .loading import load_selected_model

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

@dataclass
class HelpyRuntime:
    fine_tuned_model: object
    tokenizer: object
    agent: object
    environment: dict

    def run(self, query, *, revise=False, print_trace=True):
        record = self.agent.run(query, print_trace=print_trace)
        if revise:
            record["ledger_revision"] = revise_with_evidence(
                self.agent, record, self.agent.generate, format_helpy)
        return record

def load_runtime(adapter="selected_adapter", device=None):
    folder = Path(adapter).resolve()
    manifest_path = folder / "integrity_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Missing selected adapter manifest; use the repository's exact selected_adapter folder")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model, tokenizer, environment = load_selected_model(folder, manifest, MODEL_ID, MODEL_REVISION, device)
    return HelpyRuntime(model, tokenizer, create_agent(model, tokenizer), environment)
