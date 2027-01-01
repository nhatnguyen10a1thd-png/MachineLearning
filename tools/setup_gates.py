"""Chuẩn bị trọng số cho máy mới. Dùng python -m tools.setup_gates từ gốc dự án."""
import hashlib
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from petlens import clip_gate, cat_gate
from petlens.v31 import load_patch


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Sai SHA-256: {path}")
    print(f"OK  {path.name}")


def main():
    load_patch()
    print("OK  clean.pt, heads.npz (V3), white_patch.npz (V3.1)")
    clip = Path(os.environ.get("PETLENS_CLIP", clip_gate.CHECKPOINT))
    if not clip.is_file() and "PETLENS_CLIP" not in os.environ:
        hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", clip.name,
                        revision=clip.parent.name, cache_dir=clip.parents[3])
    check(clip, clip_gate.DIGEST)
    folder = cat_gate.SIGLIP
    required = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    if "PETLENS_SIGLIP" not in os.environ and any(not (folder / f).is_file() for f in required):
        snapshot_download("google/siglip2-base-patch16-224", local_dir=folder,
                          revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
                          allow_patterns=["*.json", "*.model", "model.safetensors"])
    for f in required:
        if not (folder / f).is_file():
            raise FileNotFoundError(folder / f)
    check(folder / "model.safetensors", "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b")


if __name__ == "__main__":
    main()
