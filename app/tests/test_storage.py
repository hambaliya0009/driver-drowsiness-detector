"""Checks the review-queue rules for both backends. Run from the app folder: python -m pytest tests -q"""
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_supabase import PUBLISHABLE, SECRET, serve  # noqa: E402
from storage import LocalStore, SupabaseStore, export_approved  # noqa: E402

JPEG = b"\xff\xd8fake-jpeg\xff\xd9"


def test_local(tmp_path):
    store = LocalStore(tmp_path / "s")
    sid, code = store.submit(JPEG, "drowsy", (0.1, 0.2, 0.5, 0.8), {"class": "awake", "conf": 0.9}, {"accepted": True})
    assert store.counts() == {"pending": 1, "approved": 0}
    assert export_approved(store, tmp_path / "e0") == 0  # nothing is training data before approval
    store.approve(sid, "drowsy", (0.1, 0.2, 0.5, 0.8))
    assert store.counts() == {"pending": 0, "approved": 1}
    assert export_approved(store, tmp_path / "e1") == 1
    assert (tmp_path / f"e1/labels/{sid}.txt").read_text() == "1 0.300000 0.500000 0.400000 0.600000\n"
    assert not store.delete_by_code(sid, "nope")
    assert store.delete_by_code(sid, code)
    assert store.counts() == {"pending": 0, "approved": 0}
    sid2, _ = store.submit(JPEG, "awake", (0, 0, 1, 1), None, {"accepted": True})
    store.reject(sid2)
    assert store.counts()["pending"] == 0 and not store.delete_by_code("../x", "y")
    sid3, _ = store.submit(JPEG, "awake", (0, 0, 1, 1), None, {"accepted": True})
    meta = json.loads((store.root / f"pending/{sid3}.json").read_text())
    meta["submitted_at"] -= 40 * 86400
    (store.root / f"pending/{sid3}.json").write_text(json.dumps(meta))
    assert store.expire_old_pending() == 1


def visitor_submit(base, sid, cls, code, box=(0.1, 0.2, 0.5, 0.8)):
    """What docs/app.js does, with the publishable key."""
    h = {"apikey": PUBLISHABLE}
    r = requests.post(f"{base}/storage/v1/object/submissions/pending/{sid}.jpg", data=JPEG,
                      headers={**h, "Content-Type": "image/jpeg", "x-upsert": "false"})
    assert r.ok, r.text
    r = requests.post(f"{base}/rest/v1/submissions", headers={**h, "Prefer": "return=minimal"}, json={
        "id": sid, "class": cls, "box_norm_xyxy": list(box), "model_guess": None, "consent": {"accepted": True},
        "delete_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    assert r.status_code == 201, r.text


def test_supabase_flow(tmp_path):
    srv, st = serve()
    base = f"http://127.0.0.1:{srv.server_port}"
    anon = {"apikey": PUBLISHABLE}
    try:
        visitor_submit(base, "20261130-120000-aaaaaaaa", "drowsy", "code-a")
        visitor_submit(base, "20261130-120001-bbbbbbbb", "awake", "code-b")
        # Visitors can't read rows or photos, approve, or write outside pending/.
        assert requests.get(f"{base}/rest/v1/submissions?select=*", headers=anon).json() == []
        assert not requests.get(f"{base}/storage/v1/object/submissions/pending/20261130-120000-aaaaaaaa.jpg", headers=anon).ok
        assert requests.post(f"{base}/storage/v1/object/submissions/approved/images/x.jpg", data=JPEG,
                             headers={**anon, "Content-Type": "image/jpeg"}).status_code == 403
        bad = requests.post(f"{base}/rest/v1/submissions", headers=anon, json={
            "id": "20261130-120002-cccccccc", "class": "awake", "box_norm_xyxy": [0, 0, 1, 1], "status": "approved",
            "consent": {"accepted": True}, "delete_code_sha256": "0" * 64})
        assert bad.status_code == 403

        store = SupabaseStore(base, SECRET)
        assert store.counts() == {"pending": 2, "approved": 0}
        assert store.pending_image("20261130-120000-aaaaaaaa") == JPEG
        store.approve("20261130-120000-aaaaaaaa", "drowsy", (0.1, 0.2, 0.5, 0.8))
        store.reject("20261130-120001-bbbbbbbb")
        assert store.counts() == {"pending": 0, "approved": 1}
        assert set(st.files) == {"approved/images/20261130-120000-aaaaaaaa.jpg"}
        assert export_approved(store, tmp_path / "e") == 1
        assert (tmp_path / "e/labels/20261130-120000-aaaaaaaa.txt").read_text() == "1 0.300000 0.500000 0.400000 0.600000\n"

        # Visitor withdraws an approved photo with their code (the page's RPC call); next review purges it.
        rpc = f"{base}/rest/v1/rpc/delete_submission"
        assert requests.post(rpc, headers=anon, json={"p_id": "20261130-120000-aaaaaaaa", "p_code": "wrong"}).json() is False
        assert requests.post(rpc, headers=anon, json={"p_id": "20261130-120000-aaaaaaaa", "p_code": "code-a"}).json() is True
        assert export_approved(store, tmp_path / "e2") == 0  # out of training data immediately
        store.refresh()
        assert st.files == {} and st.rows == {}
    finally:
        srv.shutdown()
