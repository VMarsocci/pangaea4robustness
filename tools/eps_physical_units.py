#!/usr/bin/env python3
"""eps in z-space -> physical units, per dataset/band. Perturbations are added after
NormalizeMeanStd (configs/preprocessing/*.yaml: ...BandFilter -> NormalizeMeanStd -> BandPadding), so
an Linf radius eps in the attacked tensor equals eps * data_std[band] in the dataset's native units."""
import sys, yaml
from pathlib import Path
EPS = [float(e) for e in (sys.argv[1:] or ["0.1", "0.03"])]
UNITS = {  # native units of each dataset's raw arrays (from DATASET_GUIDE / loaders)
  "meurosat": ("optical", "S2 DN (reflectance x 1e4)", 1e-4),
  "mbigearthnet": ("optical", "S2 DN (reflectance x 1e4)", 1e-4),
  "sen1floods11": ("optical", "S2 DN (reflectance x 1e4)", 1e-4),
  "mpv4ger": ("optical", "8-bit RGB DN (0-255)", None),
  "mados": ("optical", "reflectance", 1.0),
  "hlsburnscars": ("optical", "HLS reflectance", 1.0),
}
for name, (_, unit, to_refl) in UNITS.items():
    p = Path("configs/dataset") / f"{name}.yaml"
    if not p.exists(): continue
    c = yaml.safe_load(p.read_text())
    for mod, bands in c["bands"].items():
        std = c["data_std"][mod]
        u = "SAR backscatter, dB" if mod == "sar" else unit
        print(f"\n### {name} / {mod}  (native unit: {u})")
        print("| band | std | " + " | ".join(f"eps={e}: native" + ("" if mod == "sar" or to_refl is None else " | eps=%s: reflectance" % e) for e in EPS) + " |")
        for b, s in zip(bands, std):
            cells = []
            for e in EPS:
                cells.append(f"{e*s:.4g}")
                if mod != "sar" and to_refl is not None:
                    cells.append(f"{e*s*to_refl:.4g}")
            print(f"| {b} | {s:.4g} | " + " | ".join(cells) + " |")
