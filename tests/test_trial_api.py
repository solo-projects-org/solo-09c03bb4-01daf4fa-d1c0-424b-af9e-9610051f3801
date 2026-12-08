"""End-to-end tests for the non-mutating batch-trial endpoint.

Every trainable correction scheme is compared against an independent
full-matrix PyTorch reference at the *same* weights; skipped schemes must
list every unmatched row on both sides while the remaining schemes are still
computed; the whole call must leave training state untouched.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent
TRIAL = json.loads((ROOT / "samples" / "trial_request.json").read_text())
TRIAL.pop("_comment", None)
CROSS = json.loads((ROOT / "samples" / "cross_block_request.json").read_text())
CROSS.pop("_comment", None)

TOL = 1e-6
TRAINABLE_NAMES = ("keep-original", "swap-row-0-and-3")
SKIPPED_NAME = "swap-rows-3-4-away"


@pytest.fixture()
def client():
    c = TestClient(create_app())
    c.post("/v1/reset")
    yield c
    c.post("/v1/reset")


def _corrected(sample: dict, scheme: dict) -> list[str]:
    row_map = {int(r): str(v) for r, v in scheme.get("text_id_by_row", {}).items()}
    return [row_map.get(j, str(tid)) for j, tid in enumerate(sample["text_ids"])]


def _reference(sample: dict, scheme: dict, w_img, w_txt):
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)
    s = (x @ wi.t()) @ (y @ wt.t()).t()
    m, n = s.shape
    image_ids = [str(i) for i in sample["image_ids"]]
    text_ids = _corrected(sample, scheme)
    mask = torch.tensor(
        [[text_ids[j] == image_ids[i] for j in range(n)] for i in range(m)],
        dtype=torch.bool,
    )
    li = (torch.logsumexp(s, 1) - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 1)).mean()
    lt = (torch.logsumexp(s, 0) - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 0)).mean()
    loss = 0.5 * (li + lt)
    loss.backward()
    return {
        "loss": float(loss), "i2t": float(li), "t2i": float(lt),
        "gi": wi.grad.detach(), "gt": wt.grad.detach(),
        "positives": int(mask.sum()),
    }


def _expected_missing(sample: dict, text_ids: list[str]):
    image_ids = [str(i) for i in sample["image_ids"]]
    imgs, txts = set(image_ids), set(text_ids)
    return (
        {("image", i, iid) for i, iid in enumerate(image_ids) if iid not in txts}
        | {("text", j, tid) for j, tid in enumerate(text_ids) if tid not in imgs}
    )


def _trial(client, sample=TRIAL, cap=2):
    body = copy.deepcopy(sample)
    body["score_cap"] = cap
    r = client.post("/v1/train/trial", json=body)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("cap", [1, 2, 3, 8, 48])
def test_each_scheme_matches_full_batch(client, cap):
    w0 = client.get("/v1/initial-weights").json()["weights"]
    out = _trial(client, cap=cap)
    assert out["score_cap"] == cap and out["step_count"] == 0
    assert out["trainable_scheme_count"] == 2 and out["skipped_scheme_count"] == 1
    assert out["scored_dot_product_count"] == 2 * 2 * 6 * 8

    for index, scheme in enumerate(out["schemes"]):
        request_scheme = TRIAL["schemes"][index]
        assert scheme["name"] == request_scheme["name"]
        assert scheme["corrected_text_ids"] == _corrected(TRIAL, request_scheme)
        if scheme["name"] == SKIPPED_NAME:
            assert scheme["trainable"] is False
            got = {
                (d["side"], d["index"], d["artifact_id"])
                for side in ("image", "text")
                for d in scheme["error"]["missing_pairs"][side]
            }
            assert got == _expected_missing(TRIAL, _corrected(TRIAL, request_scheme))
            assert scheme["loss"] is None and scheme["image_tower"] is None
            continue

        ref = _reference(TRIAL, request_scheme, w0["image_weight"], w0["text_weight"])
        assert abs(scheme["loss"] - ref["loss"]) <= TOL
        assert abs(scheme["loss_image_to_text"] - ref["i2t"]) <= TOL
        assert abs(scheme["loss_text_to_image"] - ref["t2i"]) <= TOL
        gi = torch.tensor(scheme["image_tower"]["weight_grad"], dtype=torch.float64)
        gt = torch.tensor(scheme["text_tower"]["weight_grad"], dtype=torch.float64)
        assert (gi - ref["gi"]).abs().max() <= TOL
        assert (gt - ref["gt"]).abs().max() <= TOL
        assert scheme["positive_pair_count"] == ref["positives"]
        assert scheme["image_tower"]["weight_shape"] == [4, 6]
        assert scheme["text_tower"]["weight_shape"] == [4, 5]
        assert scheme["scored_dot_product_count"] == 2 * 6 * 8
        assert scheme["scored_forward_pair_count"] == 48
        assert scheme["tile_count"] >= 1

    # The trial must not mutate training state.
    state = client.get("/v1/state").json()
    assert state["step_count"] == 0
    assert state["weights"] == w0


def test_trial_uses_current_weights_not_fixed_init(client):
    lr = 0.3
    body = copy.deepcopy(CROSS)
    body["score_cap"] = 2
    body["learning_rate"] = lr
    step = client.post("/v1/train/step", json=body).json()
    live = step["weights_after_update"]

    out = _trial(client, cap=1)
    assert out["weights_used"] == live
    assert out["step_count"] == 1
    ref = _reference(TRIAL, TRIAL["schemes"][0], live["image_weight"], live["text_weight"])
    trainable = out["schemes"][0]
    assert abs(trainable["loss"] - ref["loss"]) <= TOL
    gi = torch.tensor(trainable["image_tower"]["weight_grad"], dtype=torch.float64)
    assert (gi - ref["gi"]).abs().max() <= TOL

    after = client.get("/v1/state").json()
    assert after["weights"] == live and after["step_count"] == 1
    # A subsequent real step is accepted and numbered as if no trial happened.
    nxt = client.post("/v1/train/step", json={**CROSS, "learning_rate": 0.0})
    assert nxt.status_code == 200 and nxt.json()["step"] == 2


def test_empty_scheme_is_batch_as_recorded(client):
    body = copy.deepcopy(TRIAL)
    body["schemes"] = [{"name": "as-is", "text_id_by_row": {}}]
    out = client.post("/v1/train/trial", json=body).json()
    ref = _reference(
        TRIAL, body["schemes"][0],
        client.get("/v1/initial-weights").json()["weights"]["image_weight"],
        client.get("/v1/initial-weights").json()["weights"]["text_weight"],
    )
    assert len(out["schemes"]) == 1 and out["schemes"][0]["trainable"] is True
    assert abs(out["schemes"][0]["loss"] - ref["loss"]) <= TOL

    # Omitting schemes behaves like one empty scheme.
    no_schemes = {k: v for k, v in body.items() if k != "schemes"}
    out2 = client.post("/v1/train/trial", json=no_schemes).json()
    assert out2["scheme_count"] == 1
    assert out2["schemes"][0]["name"] == "scheme-0"
    assert out2["schemes"][0]["loss"] == out["schemes"][0]["loss"]


def test_corrections_report_by_row_and_keep_unlisted_rows(client):
    out = _trial(client)
    swap = out["schemes"][1]
    assert swap["corrected_text_ids"] == [
        "ART-B", "ART-A", "ART-A", "ART-A", "ART-B", "ART-C", "ART-C", "ART-C",
    ]
    changed = [c for c in swap["corrections"] if c["changed"]]
    assert [(c["text_row"], c["original_artifact_id"], c["corrected_artifact_id"])
            for c in changed] == [(0, "ART-A", "ART-B"), (3, "ART-B", "ART-A")]


def test_all_skipped_scheme_still_reports_zero_dots(client):
    body = copy.deepcopy(TRIAL)
    body["schemes"] = [{"name": "bad", "text_id_by_row": {"0": "ART-MISSING"}},
                       {"name": "bad2", "text_id_by_row": {"1": "ART-MISSING"}}]
    out = client.post("/v1/train/trial", json=body).json()
    assert out["trainable_scheme_count"] == 0
    assert out["scored_dot_product_count"] == 0
    for scheme in out["schemes"]:
        assert scheme["trainable"] is False and scheme["tile_count"] == 0
        got = {(d["side"], d["index"]) for side in ("image", "text")
               for d in scheme["error"]["missing_pairs"][side]}
        assert ("text", int(scheme["corrections"][0]["text_row"])) in got


def test_numeric_artifact_ids_in_schemes(client):
    body = copy.deepcopy(CROSS)
    body["image_ids"] = [1001, 1001, 1002, 1002, 1003, 1003]
    body["text_ids"] = [1001, 1001, 1001, 1002, 1002, 1003, 1003, 1003]
    body["schemes"] = [{"name": "swap", "text_id_by_row": {0: 1002, 3: "1001"}}]
    body["score_cap"] = 1
    out = client.post("/v1/train/trial", json=body).json()
    assert out["trainable_scheme_count"] == 1
    assert out["schemes"][0]["corrected_text_ids"] == [
        "1002", "1001", "1001", "1001", "1002", "1003", "1003", "1003",
    ]


def test_trial_validation_errors(client):
    bad_row = copy.deepcopy(TRIAL)
    bad_row["schemes"] = [{"name": "x", "text_id_by_row": {"8": "ART-A"}}]
    assert client.post("/v1/train/trial", json=bad_row).status_code == 422

    negative_row = copy.deepcopy(TRIAL)
    negative_row["schemes"] = [{"name": "x", "text_id_by_row": {"-1": "ART-A"}}]
    assert client.post("/v1/train/trial", json=negative_row).status_code == 422

    bad_cap = copy.deepcopy(TRIAL)
    bad_cap["score_cap"] = 0
    assert client.post("/v1/train/trial", json=bad_cap).status_code == 422

    bad_width = copy.deepcopy(TRIAL)
    bad_width["image_features"] = [row[:-1] for row in bad_width["image_features"]]
    r = client.post("/v1/train/trial", json=bad_width)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "FEATURE_DIM_MISMATCH"

    bad_len = copy.deepcopy(TRIAL)
    bad_len["text_ids"].pop()
    assert client.post("/v1/train/trial", json=bad_len).status_code == 422


def test_trial_does_not_leave_parameter_grads(client):
    from app.main import state

    _trial(client)
    assert state.tower.image_proj.weight.grad is None
    assert state.tower.text_proj.weight.grad is None
    # And one normal train step still produces/consumes grads as before.
    step = client.post("/v1/train/step", json={**CROSS, "learning_rate": 0.05}).json()
    assert step["ok"] is True and step["step"] == 1
    assert state.tower.image_proj.weight.grad is None
