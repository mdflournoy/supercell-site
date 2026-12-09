#!/usr/bin/env python3
"""Stage 3/4: detect mid-level meso centers in every frame of one event day.

Two methods, written to the same CSV (frame, t, method, row, col, lat, lon, score):
  model     MesoNet heat-map peaks >= --min-score (keep low; the tracker applies its own thresholds)
  baseline  peaks of 3-6 km AzShear (smoothed over ~1.5 km) >= 3 with composite reflectivity >= 35 dBZ
            within 5 km; score = AzShear value. The tracker tunes the AzShear threshold on 2022.

  python ml/detect.py --tar tars/20230331.tar --model model/mesonet.pt --out detections/

Large areas are split in time across machines (automated tracks): --part i/n does every n-th block of
frames i (0-based) and writes <day>_part<i>.csv.gz; --merge then joins the parts into the usual outputs.

  python ml/detect.py --tar 20261207.tar --model model/mesonet.pt --out parts --part 2/6
  python ml/detect.py --tar 20261207.tar --merge parts --out det
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DX_AZ, LAT1, LON0  # noqa: E402
from frames import Day, extract, stack_raw, static_fields, to_input  # noqa: E402
from model import MesoNet, peaks, predict_full  # noqa: E402
from add_dbz import add_columns  # noqa: E402


def rc_to_latlon(r, c):
    return LAT1 - (np.asarray(r) + 0.5) * DX_AZ, LON0 + (np.asarray(c) + 0.5) * DX_AZ


def baseline_peaks(az36: np.ndarray, ref_up: np.ndarray, min_az: float = 3.0, nms_px: int = 6):
    a = az36.astype(np.float32)
    a[az36 == -128] = 0.0
    t = torch.from_numpy(a)[None, None]
    sm = F.avg_pool2d(t, 3, stride=1, padding=1)[0, 0]
    mx = F.max_pool2d(sm[None, None], 2 * nms_px + 1, stride=1, padding=nms_px)[0, 0]
    dbz_ok = torch.from_numpy((ref_up >= (35 + 32) * 2 + 1).astype(np.float32))[None, None]
    near = F.max_pool2d(dbz_ok, 19, stride=1, padding=9)[0, 0] > 0  # within ~5 km
    sm, mx, near = sm.numpy(), mx.numpy(), near.numpy()
    rr, cc = np.where((sm >= min_az) & (sm == mx) & near)
    return np.column_stack([rr, cc, sm[rr, cc]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--part", default=None, help="i/n: only the i-th of n contiguous blocks of frames")
    ap.add_argument("--merge", default=None, help="folder of --part outputs to join (no detection)")
    ap.add_argument("--out", default="detections")
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extracted", default=None, help="frames already extracted from --tar (parallel parts on one machine)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    day = Day(Path(a.extracted)) if a.extracted else Day(extract(Path(a.tar), Path("work-detect")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "t", "method", "row", "col", "lat", "lon", "score", "in_se"]
    if a.merge:
        parts = sorted(Path(a.merge).rglob(f"{day.file}_part*.csv.gz"))
        det = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True) if parts else pd.DataFrame(columns=cols + ["dbz5", "dbz10"])
        det = det.sort_values(["t", "method", "row", "col"], kind="stable").reset_index(drop=True)
        det.to_csv(out / f"{day.file}_detections.csv.gz", index=False)
        day.frames[["name", "t"]].to_csv(out / f"{day.file}_frames.csv", index=False)
        day.labels.to_csv(out / f"{day.file}_labels.csv.gz", index=False)
        print(f"merged {len(parts)} parts: {len(det)} detections, {det.frame.nunique()} frames with detections")
        return
    f0, f1 = 0, len(day)
    if a.part:
        i, n = (int(v) for v in a.part.split("/"))
        f0, f1 = len(day) * i // n, len(day) * (i + 1) // n
    beam, se = static_fields()
    model = MesoNet()
    model.load_state_dict(torch.load(a.model, map_location="cpu"))
    model.eval()
    rows = []
    t0 = time.time()
    skipped = []
    prog = out / f".progress_{a.part.replace('/', 'of')}" if a.part else None
    for fi in range(f0, f1):
        if prog:
            prog.write_text(str(fi - f0))   # frames done so far (read by ml/local_daily.py for the log)
        try:
            az, ref = stack_raw(day, fi)
        except (EOFError, OSError, ValueError, KeyError) as e:   # unreadable frame file: skip, don't lose the part
            skipped.append(day.frames.name.iloc[fi])
            print(f"skipping frame {fi + 1} ({day.frames.name.iloc[fi]}): {e!r}", flush=True)
            continue
        prob = predict_full(model, to_input(az, ref, beam))
        name, t = day.frames.name.iloc[fi], int(day.frames.t.iloc[fi])
        for method, pk in (("model", peaks(prob, a.min_score)), ("baseline", baseline_peaks(az[0], ref[0]))):
            la, lo = rc_to_latlon(pk[:, 0], pk[:, 1])
            for (r, c, s), y, x in zip(pk, la, lo):
                rows.append((name, t, method, int(r), int(c), round(float(y), 4), round(float(x), 4), round(float(s), 4),
                             bool(se[int(r), int(c)])))
        if (fi - f0) % 20 == 0:
            print(f"{day.file}: frame {fi + 1}/{len(day)} ({(time.time() - t0) / (fi - f0 + 1):.1f} s/frame)", flush=True)
    det = pd.DataFrame(rows, columns=cols)
    if prog:
        prog.write_text(str(f1 - f0))
    if a.part:
        add_columns(det, day).to_csv(out / f"{day.file}_part{i:02d}.csv.gz", index=False)
        print(f"part {a.part}: frames {f0}-{f1 - 1}, {len(det)} detections, {len(skipped)} unreadable frames skipped, "
              f"{(time.time() - t0) / 60:.1f} min")
        return
    add_columns(det, day).to_csv(out / f"{day.file}_detections.csv.gz", index=False)  # + dbz5, dbz10
    day.frames[["name", "t"]].to_csv(out / f"{day.file}_frames.csv", index=False)
    day.labels.to_csv(out / f"{day.file}_labels.csv.gz", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
