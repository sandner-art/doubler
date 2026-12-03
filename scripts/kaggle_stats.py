"""Collect L1 statistics of real originals on a Kaggle GPU (or any machine that fits them).

Paste into a Kaggle notebook cell (GPU T4 x2 or P100, Internet on). For gated repos (FLUX.1,
SD 3.5) add your Hugging Face token as a Kaggle secret named HF_TOKEN, after accepting each
model's terms on the Hub with the same account. The output is a few small JSON files in
/kaggle/working: numbers only (per-block activation RMS and max |x|, output scales, latent
mean/std), from which `doubler make --level L1 --stats FILE` calibrates doubles anywhere.

    !pip install -q "doubler[all] @ git+https://github.com/sandner-art/doubler"
    %run kaggle_stats.py            # or paste this file into the cell

Sizes in bf16 and what fits a 16 GB T4 with 30 GB of RAM:
    SD 1.5, SDXL, SD 3.5 medium, FLUX.2 [klein] 4B, Qwen3, CLIP, SigLIP, DINOv2: yes (offload model)
    FLUX.1 [dev]/[schnell] (~33 GB): sequential offload, slow, RAM-bound
    Qwen-Image (~57 GB): does not fit; needs a bigger machine
"""

import os
import subprocess
import sys

REPOS = [
    # (repo, offload)
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "none"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "model"),
    ("black-forest-labs/FLUX.2-klein-4B", "model"),
    ("Qwen/Qwen3-0.6B", "none"),
    ("openai/clip-vit-large-patch14", "none"),
    ("facebook/dinov2-base", "none"),
    # gated: need HF_TOKEN with access
    # ("stabilityai/stable-diffusion-3.5-medium", "model"),
    # ("black-forest-labs/FLUX.1-dev", "sequential"),
]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "stats"


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001 - not on Kaggle, or no secret
        return None


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = token()
    env = dict(os.environ, **({"HF_TOKEN": tok} if tok else {}))
    for repo, offload in REPOS:
        out = os.path.join(OUT, repo.replace("/", "__") + ".stats.json")
        if os.path.exists(out):
            print("have", out)
            continue
        cmd = [sys.executable, "-m", "doubler.cli", "stats", repo, "-o", out, "--device", "cuda",
               "--dtype", "bfloat16", "--offload", offload]  # fmt: skip
        print("$", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, env=env)
        print(repo, "ok" if r.returncode == 0 else f"failed ({r.returncode})", flush=True)


if __name__ == "__main__":
    main()
