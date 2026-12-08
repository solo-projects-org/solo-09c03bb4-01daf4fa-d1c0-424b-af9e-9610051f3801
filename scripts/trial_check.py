#!/usr/bin/env python3
"""Per-scheme full-batch alignment check for ``POST /v1/train/trial``.

For ``samples/trial_request.json`` (same 6 images / 8 texts batch, three
description-renumbering schemes) this script:

  1. starts the real FastAPI app in-process via Starlette TestClient;
  2. fetches the fixed initial weights and optionally runs one real SGD step
     so the trial provably uses the *current* training weights (not the
     fixed init);
  3. requests the trial for several ``score_cap`` values, including cap=1;
  4. for every trainable scheme independently renumbers the text rows,
     rebuilds the same-number positive mask and computes a textbook full
     M x N matrix loss + autograd gradients at the same weights;
  5. compares the merged loss, both directional means and both tower weight
     gradients per scheme (requirement: max abs diff <= 1e-6 each);
  6. asserts the non-trainable scheme reports every unmatched row on both
     sides (image and text index + artifact number);
  7. asserts the trial left weights, step counter and parameter grads exactly
     unchanged, and that ``scored_dot_product_count`` equals the actual
     forward + backward pairwise scores.

Exit code is non-zero on any failure.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

TOL = 1e-6
SAMPLE_PATH = ROOT / "samples" / "trial_request.json"
CAPS = [1, 2, 3, 5, 8, 48]


def load_sample() -> dict:
    data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    data.pop("_comment", None)
    for scheme in data["schemes"]:
        scheme.pop("_comment", None)
    return data


def corrected_text_ids(sample: dict, scheme: dict) -> list[str]:
    row_map = {int(row): str(val) for row, val in scheme.get("text_id_by_row", {}).items()}
    return [row_map.get(j, str(tid)) for j, tid in enumerate(sample["text_ids"])]


def full_batch_reference(sample: dict, scheme: dict, w_img: list, w_txt: list) -> dict:
    """Independent full-matrix reference, exact loss definition."""
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)  # (D, Fi)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)  # (D, Ft)

    p = x @ wi.t()
    q = y @ wt.t()
    s = p @ q.t()  # full (M, N) score matrix

    image_ids = [str(i) for i in sample["image_ids"]]
    text_ids = corrected_text_ids(sample, scheme)
    m, n = s.shape
    # One M x N pair mask; the text->image direction reduces over dim=0 of it.
    mask = torch.tensor(
        [[text_ids[j] == image_ids[i] for j in range(n)] for i in range(m)],
        dtype=torch.bool,
    )
    log_z_i = torch.logsumexp(s, dim=1)
    log_p_i = torch.logsumexp(s.masked_fill(~mask, float("-inf")), dim=1)
    loss_i2t = (log_z_i - log_p_i).mean()
    log_z_j = torch.logsumexp(s, dim=0)
    log_p_j = torch.logsumexp(s.masked_fill(~mask, float("-inf")), dim=0)
    loss_t2i = (log_z_j - log_p_j).mean()
    loss = 0.5 * (loss_i2t + loss_t2i)
    loss.backward()
    return {
        "loss": float(loss.item()),
        "loss_i2t": float(loss_i2t.item()),
        "loss_t2i": float(loss_t2i.item()),
        "image_grad": wi.grad.detach().clone(),
        "text_grad": wt.grad.detach().clone(),
        "positive_pair_count": int(mask.sum().item()),
    }


def max_abs_diff(a: list, b: torch.Tensor) -> float:
    return float((torch.tensor(a, dtype=torch.float64) - b).abs().max().item())


def expected_missing(sample: dict, text_ids: list[str]) -> dict[tuple[str, int, str], None]:
    """Independent detection of every sample without a same-number counterpart."""
    image_ids = [str(i) for i in sample["image_ids"]]
    image_set, text_set = set(image_ids), set(text_ids)
    out: dict[tuple[str, int, str], None] = {}
    for i, iid in enumerate(image_ids):
        if iid not in text_set:
            out[("image", i, iid)] = None
    for j, tid in enumerate(text_ids):
        if tid not in image_set:
            out[("text", j, tid)] = None
    return out


def main() -> int:
    sample = load_sample()
    client = TestClient(create_app())

    init = client.get("/v1/initial-weights").json()["weights"]
    # Move the live weights first so the trial must use the CURRENT weights,
    # not the fixed initial ones.
    lr = 0.3
    client.post("/v1/train/step", json={
        "image_features": sample["image_features"],
        "image_ids": sample["image_ids"],
        "text_features": sample["text_features"],
        "text_ids": sample["text_ids"],
        "score_cap": 2,
        "learning_rate": lr,
    })
    live = client.get("/v1/state").json()
    w_img = live["weights"]["image_weight"]
    w_txt = live["weights"]["text_weight"]
    wi0 = torch.tensor(init["image_weight"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64)
    moved = float((wi - wi0).abs().max().item())
    print(f"[setup] one SGD step lr={lr}: max|W_img-W_init|={moved:.6f}, "
          f"step_count={live['step_count']}")
    assert moved > 1e-4, "weights did not move; trial would be at the fixed init"

    failed = False
    worst = {"loss": 0.0, "i2t": 0.0, "t2i": 0.0, "gimg": 0.0, "gtxt": 0.0}
    refs = {
        s["name"]: full_batch_reference(sample, s, w_img, w_txt)
        for s in sample["schemes"]
        if not expected_missing(sample, corrected_text_ids(sample, s))
    }
    print("[reference full-batch] " + ", ".join(
        f"{k}: loss={v['loss']:.12f} positives={v['positive_pair_count']}"
        for k, v in refs.items()
    ))

    for cap in CAPS:
        body = copy.deepcopy(sample)
        body["score_cap"] = cap
        r = client.post("/v1/train/trial", json=body)
        if r.status_code != 200:
            print(f"cap={cap}: HTTP {r.status_code}: {r.text[:300]}")
            failed = True
            continue
        out = r.json()
        print(f"\ncap={cap} ({out['trainable_scheme_count']} trainable / "
              f"{out['scheme_count']} schemes, scored dots="
              f"{out['scored_dot_product_count']})")
        dots = 0
        for index, scheme in enumerate(out["schemes"]):
            name = scheme["name"]
            request_scheme = sample["schemes"][index]
            text_ids = corrected_text_ids(sample, request_scheme)
            missing = expected_missing(sample, text_ids)
            assert scheme["name"] == (request_scheme.get("name") or f"scheme-{index}")
            assert scheme["corrected_text_ids"] == text_ids
            if missing:
                if scheme["trainable"]:
                    print(f"  {name}: expected untrainable, got trainable -> FAIL")
                    failed = True
                    continue
                report = scheme["error"]["missing_pairs"]
                got = {
                    (d["side"], d["index"], d["artifact_id"])
                    for side in ("image", "text") for d in report[side]
                }
                ok = got == set(missing)
                if not ok:
                    print(f"  {name}: missing-row report {sorted(got)} != "
                          f"{sorted(missing)} -> FAIL")
                    failed = True
                else:
                    print(f"  {name:<18} untrainable, {len(got)} unmatched rows "
                          f"reported on both sides -> PASS")
                continue

            ref = refs[name]
            d_loss = abs(scheme["loss"] - ref["loss"])
            d_i = abs(scheme["loss_image_to_text"] - ref["loss_i2t"])
            d_t = abs(scheme["loss_text_to_image"] - ref["loss_t2i"])
            d_gi = max_abs_diff(scheme["image_tower"]["weight_grad"], ref["image_grad"])
            d_gt = max_abs_diff(scheme["text_tower"]["weight_grad"], ref["text_grad"])
            worst["loss"] = max(worst["loss"], d_loss)
            worst["i2t"] = max(worst["i2t"], d_i)
            worst["t2i"] = max(worst["t2i"], d_t)
            worst["gimg"] = max(worst["gimg"], d_gi)
            worst["gtxt"] = max(worst["gtxt"], d_gt)
            ok = max(d_loss, d_i, d_t, d_gi, d_gt) <= TOL
            ok &= scheme["positive_pair_count"] == ref["positive_pair_count"]
            failed |= not ok
            dots += scheme["scored_dot_product_count"]
            print(f"  {name:<18} d_loss={d_loss:.3e} d_i2t={d_i:.3e} "
                  f"d_t2i={d_t:.3e} d_g_img={d_gi:.3e} d_g_txt={d_gt:.3e} "
                  f"pos={scheme['positive_pair_count']} -> {'PASS' if ok else 'FAIL'}")
        expected_dots = sum(2 * len(sample["image_ids"]) * len(sample["text_ids"])
                            for _ in refs)
        if out["scored_dot_product_count"] != dots or dots != expected_dots:
            print(f"  scored_dot_product_count={out['scored_dot_product_count']} "
                  f"but trainable schemes sum to {dots} (expected {expected_dots}) -> FAIL")
            failed = True

    print(f"\n=== worst max abs diff per scheme over all caps (threshold {TOL:g}) ===")
    for key, label in (
        ("loss", "loss"), ("i2t", "loss_image_to_text"),
        ("t2i", "loss_text_to_image"), ("gimg", "image grad"), ("gtxt", "text grad"),
    ):
        ok = worst[key] <= TOL
        failed |= not ok
        print(f"  {label:<18}: {worst[key]:.6e}  -> {'PASS' if ok else 'FAIL'}")

    # ---- trial must not touch the training state --------------------------
    after = client.get("/v1/state").json()
    weights_ok = (
        after["weights"]["image_weight"] == w_img
        and after["weights"]["text_weight"] == w_txt
        and after["step_count"] == live["step_count"]
    )
    print("\n=== trial leaves training state untouched ===")
    print(f"  weights identical before/after: {weights_ok}")
    print(f"  step_count {live['step_count']} -> {after['step_count']}")
    failed |= not weights_ok

    # Parameter .grad must still be None after trials (tower zeroes it at the
    # end of every training step; the trial must not repopulate it).
    from app.main import state as app_state  # module-level singleton of this app

    grads_none = (
        app_state.tower.image_proj.weight.grad is None
        and app_state.tower.text_proj.weight.grad is None
    )
    print(f"  parameter .grad is None after trial: {grads_none}")
    failed |= not grads_none

    # ---- a training step after the trial must still work normally --------
    r = client.post("/v1/train/step", json={
        "image_features": sample["image_features"],
        "image_ids": sample["image_ids"],
        "text_features": sample["text_features"],
        "text_ids": sample["text_ids"],
        "score_cap": 1,
        "learning_rate": 0.0,
    })
    ok = r.status_code == 200 and r.json()["step"] == live["step_count"] + 1
    failed |= not ok
    print(f"  next train step accepted at idx {live['step_count'] + 1}: {ok}")

    print("\nTRIAL ALIGNMENT RESULT:",
          "ALL CHECKS PASSED" if not failed else "FAILURES PRESENT")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
