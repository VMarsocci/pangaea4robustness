#!/usr/bin/env python3
"""Parse every evaluation log under a results root into one CSV (read-only).

Usage: python tools/parse_logs.py [results_root=results] [out_csv=results/all_results.csv]

For each checkpoint dir: training-time regime (finetune, encoder_weights, AT cache) is read from the
config dump at the top of train.log-0, because simple_experiments.py overwrites configs/config.yaml
with finetune=True before every attack run (simple_experiments.py:80-81).
"""
import csv, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/all_results.csv")

def train_meta(d):
    f = d / "train.log-0"
    meta = {"finetune": "?", "encoder_weights": "?", "at_cache": "", "at_parent": ""}
    if not f.exists():
        return meta
    head = f.read_text(errors="ignore")[:60000]
    m = re.search(r"'finetune': (\w+)", head); meta["finetune"] = m.group(1) if m else "?"
    m = re.search(r"'encoder_weights': '?([^',]+)'?", head); meta["encoder_weights"] = m.group(1) if m else "?"
    m = re.search(r"'adv_cache_dir': '([^']+)'", head); meta["at_cache"] = m.group(1) if m else ""
    m = re.search(r"'ckpt_dir': '([^']+)'", head); meta["at_parent"] = m.group(1) if m and meta["at_cache"] else ""
    m = re.search(r"'seed': (\d+)", head); meta["seed"] = m.group(1) if m else "?"
    return meta

def parse_cls(txt):
    out = {}
    for metric in ["Accuracy", "F1"]:
        blocks = re.findall(rf"------- {metric} --------\s*\n\s*\[test\] Clean\s+([\d.]+)\s*\n\s*\[test\] (\S+)\s+([\d.]+)", txt)
        if blocks:
            c, atk, a = blocks[-1]
            out[f"clean_{metric}"] = float(c); out[f"adv_{metric}"] = float(a); out["attack_tag"] = atk
    m = re.findall(r"\[test\] Epsilon: ([\d.]+)", txt); out["eps"] = m[-1] if m else ""
    return out

def parse_seg(txt):
    out = {}
    m = re.findall(r"Clean mIoU:\s+([\d.]+)", txt); n = re.findall(r"Adversarial mIoU:\s+([\d.]+)", txt)
    if m and n: out["clean_mIoU"], out["adv_mIoU"] = float(m[-1]), float(n[-1])
    m = re.findall(r"Attack Name: (\S+)", txt); out["attack_tag"] = m[-1] if m else ""
    m = re.findall(r"Epsilon \(ε\): ([\d.]+)", txt); out["eps"] = m[-1] if m else ""
    if not n:  # plain (non-adversarial) eval, e.g. cache-based transfer/ablation runs
        m = re.findall(r"Mean\s+([\d.]+)", txt)
        iou = re.findall(r"------- IoU --------(.*?)Mean\s+([\d.]+)", txt, re.S)
        if iou: out["plain_mIoU"] = float(iou[-1][1])
    return out

def parse_plain_cls(txt):
    out = {}
    for k in ["Accuracy", "F1", "F1-score"]:
        m = re.findall(rf"\[test\]\s*-+\s*{k}\s*-+.*?Mean\s+([\d.]+)", txt, re.S)
    m = re.findall(r"\[test\] Mean Accuracy:\s*([\d.]+)", txt)
    if m: out["plain_acc"] = float(m[-1])
    m = re.findall(r"\[test\] Mean F1:\s*([\d.]+)|\[test\] F1:\s*([\d.]+)|F1 score:\s*([\d.]+)", txt)
    return out

rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name[:2] in ("20", "hf")):
    meta = train_meta(d)
    for log in sorted(d.iterdir()):
        if log.name.startswith("train.log") or not (".log" in log.name):
            continue
        txt = log.read_text(errors="ignore")
        r = {"ckpt": d.name, "log": log.name, **meta}
        r.update(parse_cls(txt) if "_cls_" in d.name else parse_seg(txt))
        rows.append(r)

keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("ckpt", "log"), k))
OUT.parent.mkdir(exist_ok=True, parents=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {OUT}")
