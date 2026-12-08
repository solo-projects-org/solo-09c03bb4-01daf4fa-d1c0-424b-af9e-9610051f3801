#!/usr/bin/env python3
"""Live HTTP verification for the batch-trial endpoint.

Used by ``run_checks.sh`` and the Docker Compose walkthrough::

    BASE_URL=http://localhost:8000 python scripts/trial_check_live.py

Checks over real HTTP/JSON:
  1. the trial at the *current* server weights (after one real SGD step)
     against an independent full-batch PyTorch reference per trainable
     scheme, for score_cap in {1, 2, 8};
  2. the skipped scheme lists every unmatched image AND text row;
  3. weights and step counter stay byte-for-byte unchanged (including
     score_cap=1), and a following train step is accepted normally.
Exit code non-zero on any failure.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TOL = 1e-6


def load(name: str) -> dict:
    data = json.loads((ROOT / "samples" / name).read_text(encoding="utf-8"))
    data.pop("_comment", None)
    for scheme in data.get("schemes", []):
        scheme.pop("_comment", None)
    return data


def corrected_text_ids(sample: dict, scheme: dict) -> list[str]:
    row_map = {int(r): str(v) for r, v in scheme.get("text_id_by_row", {}).items()}
    return [row_map.get(j, str(tid)) for j, tid in enumerate(sample["text_ids"])]


def expected_missing(sample: dict, text_ids: list[str]) -> set:
    image_ids = [str(i) for i in sample["image_ids"]]
    imgs, txts = set(image_ids), set(text_ids)
    return (
        {("image", i, iid) for i, iid in enumerate(image_ids) if iid not in txts}
        | {("text", j, tid) for j, tid in enumerate(text_ids) if tid not in imgs}
    )


def reference(sample: dict, scheme: dict, w_img: list, w_txt: list) -> dict:
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)
    s = (x @ wi.t()) @ (y @ wt.t()).t()
    m, n = s.shape
    image_ids = [str(i) for i in sample["image_ids"]]
    text_ids = corrected_text_ids(sample, scheme)
    mask = torch.tensor(
        [[text_ids[j] == image_ids[i] for j in range(n)] for i in range(m)],
        dtype=torch.bool,
    )
    li = (torch.logsumexp(s, 1)
          - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 1)).mean()
    lt = (torch.logsumexp(s, 0)
          - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 0)).mean()
    loss = 0.5 * (li + lt)
    loss.backward()
    return {"loss": float(loss), "gi": wi.grad, "gt": wt.grad, "positives": int(mask.sum())}


def mdiff_list(a: list, b: torch.Tensor) -> float:
    return float((torch.tensor(a, dtype=torch.float64) - b).abs().max())


def main() -> int:
    failures: list[str] = []
    print(f"[trial_check_live] BASE_URL={BASE_URL}")
    try:
        requests.get(f"{BASE_URL}/health", timeout=10).raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL] cannot reach server: {exc}")
        return 2

    trial = load("trial_request.json")
    cross = load("cross_block_request.json")

    requests.post(f"{BASE_URL}/v1/reset", timeout=30).raise_for_status()
    # Move the live weights so the trial must use them, not the fixed init.
    lr = 0.3
    requests.post(
        f"{BASE_URL}/v1/train/step",
        json={**cross, "score_cap": 2, "learning_rate": lr},
        timeout=120,
    ).raise_for_status()
    live = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
    w_img, w_txt = live["weights"]["image_weight"], live["weights"]["text_weight"]
    print(f"[setup] live weights after one SGD step lr={lr}, "
          f"step_count={live['step_count']}")

    refs = {
        s["name"]: reference(trial, s, w_img, w_txt)
        for s in trial["schemes"]
        if not expected_missing(trial, corrected_text_ids(trial, s))
    }
    print("[reference] " + ", ".join(f"{k}: {v['loss']:.12f}" for k, v in refs.items()))

    for cap in (1, 2, 8):
        body = copy.deepcopy(trial)
        body["score_cap"] = cap
        r = requests.post(f"{BASE_URL}/v1/train/trial", json=body, timeout=120)
        if r.status_code != 200:
            failures.append(f"cap={cap} HTTP {r.status_code}: {r.text[:200]}")
            continue
        out = r.json()
        print(f"\n[cap={cap}] trainable={out['trainable_scheme_count']} "
              f"skipped={out['skipped_scheme_count']} dots={out['scored_dot_product_count']}")
        for index, scheme in enumerate(out["schemes"]):
            req_scheme = trial["schemes"][index]
            text_ids = corrected_text_ids(trial, req_scheme)
            missing = expected_missing(trial, text_ids)
            if missing:
                got = {
                    (d["side"], d["index"], d["artifact_id"])
                    for side in ("image", "text")
                    for d in scheme["error"]["missing_pairs"][side]
                }
                ok = scheme["trainable"] is False and got == missing
                print(f"  {scheme['name']:<18} skipped, unmatched rows "
                      f"{sorted(got)} -> {'PASS' if ok else 'FAIL'}")
                if not ok:
                    failures.append(f"cap={cap} {scheme['name']} missing-row report")
                continue
            ref = refs[scheme["name"]]
            d_loss = abs(scheme["loss"] - ref["loss"])
            d_gi = mdiff_list(scheme["image_tower"]["weight_grad"], ref["gi"])
            d_gt = mdiff_list(scheme["text_tower"]["weight_grad"], ref["gt"])
            ok = max(d_loss, d_gi, d_gt) <= TOL and \
                scheme["positive_pair_count"] == ref["positives"]
            print(f"  {scheme['name']:<18} d_loss={d_loss:.3e} d_g_img={d_gi:.3e} "
                  f"d_g_txt={d_gt:.3e} pos={scheme['positive_pair_count']} "
                  f"-> {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"cap={cap} {scheme['name']} diffs")

        state = requests.get(f"{BASE_URL}/v1/state", timeout=30).json()
        if state["weights"] != live["weights"] or state["step_count"] != live["step_count"]:
            failures.append(f"cap={cap} trial mutated training state")
            print("  [FAIL] trial mutated weights/step_count")
        else:
            print(f"  [ok] weights and step_count={state['step_count']} unchanged")

    step = requests.post(
        f"{BASE_URL}/v1/train/step",
        json={**cross, "score_cap": 1, "learning_rate": 0.0},
        timeout=120,
    )
    expected = live["step_count"] + 1
    if step.status_code != 200 or step.json()["step"] != expected:
        failures.append("train step after trial mis-numbered")
        print(f"[next step] FAIL ({step.status_code})")
    else:
        print(f"[next step] accepted as step={expected} (trial consumed no step)")

    print("\nLIVE TRIAL CHECK RESULT:",
          "ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
