#!/usr/bin/env python3
"""Download + unzip m-bigearthnet and m-pv4ger (GeoBench 1.0, HF dataset recursix/geo-bench-1.0) into
$GEO_BENCH_DIR/classification_v1.0/, the layout configs/dataset/{mbigearthnet,mpv4ger}.yaml expect.
Same source and files as the loaders' own download() methods."""
import os, sys, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path(os.environ["GEO_BENCH_DIR"])
for name in ["m-pv4ger", "m-bigearthnet"]:
    target = root / "classification_v1.0" / name
    if target.is_dir() and any(target.iterdir()):
        print(f"{name}: already present at {target}, skipping", flush=True); continue
    print(f"{name}: downloading", flush=True)
    zp = Path(hf_hub_download(repo_id="recursix/geo-bench-1.0", filename=f"classification_v1.0/{name}.zip",
                              repo_type="dataset", local_dir=root))
    print(f"{name}: unzipping {zp}", flush=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(zp.parent)
    n = sum(1 for _ in target.rglob("*")) if target.exists() else 0
    print(f"{name}: done, {n} files under {target}", flush=True)
    if not target.exists():
        sys.exit(f"{name}: expected {target} after unzip -- check archive layout")
print("ALL DONE", flush=True)
