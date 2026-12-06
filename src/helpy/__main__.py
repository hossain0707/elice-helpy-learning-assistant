"""Explicit local inference; ordinary imports are inert."""
import argparse
import json

def main():
    parser = argparse.ArgumentParser(description="Run the selected Helpy Variant A locally")
    parser.add_argument("query")
    parser.add_argument("--adapter", default="selected_adapter")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--revise", action="store_true", help="Use existing ledger revision within the same six-call budget")
    parser.add_argument("--output", help="Optional JSON trace filename")
    args = parser.parse_args()
    from .runtime import load_runtime
    runtime = load_runtime(args.adapter, args.device)
    record = runtime.run(args.query, revise=args.revise)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
