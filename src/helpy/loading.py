"""Portable checkpoint restoration and explicitly labelled evidence display.

This module is also included as readable code in the submission notebook.
No training, external publication, or base-model fallback is performed here.
"""
import base64
import gzip
import hashlib
import io
import json
import os
import stat
import zipfile
from pathlib import Path


def verify_adapter(folder, manifest):
    folder = Path(folder)
    expected = manifest["member_sha256"]
    if len(expected) != 6:
        raise ValueError("Expected the exact six-file selected checkpoint manifest")
    for name, expected_hash in expected.items():
        path = folder / name
        if Path(name).name != name or not path.is_file() or path.is_symlink():
            raise ValueError("Missing or unsafe selected checkpoint file: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Selected checkpoint integrity failure: " + name)
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError("Selected checkpoint is not a LoRA adapter")
    return folder


def restore_adapter(folder, manifest, archive=None):
    """Validate existing files; never overwrite corruption or partially restore."""
    folder = Path(folder)
    if folder.exists():
        return verify_adapter(folder, manifest)
    if archive is None:
        raise FileNotFoundError(
            "Exact selected adapter unavailable. Restore selected_adapter from the "
            "verified backup or use the intact notebook payload. Training is never automatic.")
    if hashlib.sha256(archive).hexdigest() != manifest["sha256"]:
        raise ValueError("Checkpoint archive hash mismatch; obtain the verified copy")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names = z.namelist()
        expected_members = set(manifest["member_sha256"])
        if len(names) != len(set(names)) or set(names) not in (expected_members, expected_members | {"manifest.json"}):
            raise ValueError("Unexpected or duplicate archive members")
        if sum(i.file_size for i in z.infolist()) > 64 * 1024**2:
            raise ValueError("Checkpoint archive exceeds its expected extraction bound")
        content = {}
        for info in z.infolist():
            if Path(info.filename).name != info.filename or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Unsafe checkpoint archive member")
            value = z.read(info)  # ZIP CRC also checked by the standard library.
            if info.filename == "manifest.json":
                if json.loads(value) != manifest["member_sha256"]:
                    raise ValueError("Archive's embedded manifest disagrees with selected checkpoint")
                continue
            if hashlib.sha256(value).hexdigest() != manifest["member_sha256"][info.filename]:
                raise ValueError("Checkpoint member hash mismatch: " + info.filename)
            content[info.filename] = value
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = folder.with_name(folder.name + ".restoring")
    if staging.exists():
        raise FileExistsError("Inspect an earlier incomplete restoration at " + str(staging))
    staging.mkdir()
    for name, value in content.items():
        (staging / name).write_bytes(value)
    verify_adapter(staging, manifest)
    staging.rename(folder)
    return verify_adapter(folder, manifest)


def select_inference_backend(override=None):
    import torch
    requested = override or os.environ.get("HELPY_DEVICE", "auto")
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError("HELPY_DEVICE must be auto, cuda or cpu")
    gpu_ok = torch.cuda.is_available()
    if requested == "cuda" and not gpu_ok:
        raise RuntimeError("Explicit CUDA request cannot be satisfied")
    if gpu_ok and requested != "cpu":
        free, total = torch.cuda.mem_get_info()
        if free >= 5 * 2**30:
            major, minor = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16 if major >= 7 else torch.float32
            if dtype == torch.float32 and free < 10 * 2**30:
                raise RuntimeError("Insufficient GPU memory for the FP32 fallback")
            # Verify backend arithmetic rather than relying only on a device name.
            probe = torch.ones((8, 8), device="cuda", dtype=dtype)
            assert torch.isfinite(probe @ probe).all().item()
            return "cuda", dtype, {"gpu": torch.cuda.get_device_name(), "free_bytes": free,
                                    "allocated_device_bytes": total, "capability": [major, minor]}
        if requested == "cuda":
            raise RuntimeError("At least 5 GiB free GPU memory required for this inference path")
    try:
        import psutil
        available = psutil.virtual_memory().available
    except ImportError:
        if hasattr(os, "sysconf"):
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        else:
            raise RuntimeError("Install psutil to verify available RAM before CPU loading")
    if available < 12 * 2**30:
        raise RuntimeError("CPU FP32 fallback requires at least 12 GiB available RAM")
    return "cpu", torch.float32, {"available_ram_bytes": available}


def load_selected_model(folder, manifest, model_id, revision, device_override=None):
    """Verify first, then load the public pinned base plus this exact adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    verify_adapter(folder, manifest)
    device, dtype, report = select_inference_backend(device_override)
    # Cache-first avoids needless network HEAD requests in disconnected RunBox.
    from huggingface_hub import snapshot_download
    try:
        base_path = snapshot_download(model_id, revision=revision, local_files_only=True)
    except Exception as exc:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise RuntimeError("Pinned public base is not cached. Enable networking to download it; no alternate model is used.") from exc
        base_path = snapshot_download(model_id, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype, local_files_only=True,
                                               trust_remote_code=False, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, str(folder), is_trainable=False, local_files_only=True)
    model.to(device); model.eval(); model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if not model.peft_config or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Inference must use the frozen selected LoRA adapter")
    report.update(device=device, dtype=str(dtype), model_id=model_id, revision=revision,
                  checkpoint_verified=True, training_started=False)
    return model, tokenizer, report


def show_recorded_outputs(payload, key):
    """Replay only recorded evidence. Never bind old judgments to new answers."""
    from IPython.display import display, Markdown
    evidence = json.loads(gzip.decompress(base64.b64decode(payload)))
    display(Markdown("**Recorded assessment evidence — run 20261205_142338_6b333db5. "
                     "The following outputs are historical, not newly measured.**"))
    for output in evidence[str(key)]:
        if output["output_type"] == "stream":
            print(output["text"], end="")
        elif output["output_type"] in ("display_data", "execute_result"):
            display(output["data"], raw=True, metadata=output.get("metadata", {}))
        else:
            raise ValueError("Historical evidence must contain no uncaught error outputs")
