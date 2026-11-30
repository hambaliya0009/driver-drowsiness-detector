"""Review queue and approved training data.

Two backends with the same methods:

* LocalStore: a folder (default ./submissions). Used when you run the app on your PC without Supabase.
* SupabaseStore: the free Supabase project that the public web page (docs/) uploads corrections to.
  Set SUPABASE_URL and SUPABASE_SECRET_KEY (your project's secret / service_role key, PC only, never
  in the web page or in git) and the app's Review tab and retrain.py use it.

Folder layout (local folder and Supabase bucket "submissions" alike):
  pending/<id>.jpg            waiting for review
  approved/images/<id>.jpg    approved by the owner
In Supabase the label, box, consent and delete-code hash live in the table "submissions".
Locally they live next to the photo as JSON, and approved labels as YOLO .txt files.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from datetime import datetime
from pathlib import Path

CLASSES = ["awake", "drowsy"]
PENDING_TTL_DAYS = int(os.environ.get("PENDING_TTL_DAYS", "30"))


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(4)


def hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().encode()).hexdigest()


def yolo_line(cls: str, box_norm) -> str:
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    return f"{CLASSES.index(cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"


def _clean_id(sid: str) -> str | None:
    sid = (sid or "").strip()
    return sid if sid and all(c.isalnum() or c == "-" for c in sid) else None


def _ts(iso: str | None, default: float) -> float:
    try:
        return datetime.fromisoformat((iso or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return default


class LocalStore:
    """Plain folder on your PC."""

    def __init__(self, root: str | Path = "submissions"):
        self.root = Path(root)
        for sub in ("pending", "approved/images", "approved/labels", "approved/meta"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def refresh(self):
        pass

    def submit(self, jpeg: bytes, cls: str, box_norm, model_guess, consent) -> tuple[str, str]:
        if cls not in CLASSES:
            raise ValueError("unknown class")
        sid, code = new_id(), secrets.token_urlsafe(9)
        meta = {"id": sid, "class": cls, "box_norm_xyxy": [round(float(v), 6) for v in box_norm],
                "model_guess": model_guess, "submitted_at": time.time(),
                "delete_code_sha256": hash_code(code), "consent": consent}
        (self.root / f"pending/{sid}.jpg").write_bytes(jpeg)
        (self.root / f"pending/{sid}.json").write_text(json.dumps(meta, indent=1))
        return sid, code

    def pending(self) -> list[dict]:
        metas = [json.loads(p.read_text()) for p in (self.root / "pending").glob("*.json")]
        return sorted(metas, key=lambda m: m["submitted_at"])

    def pending_image(self, sid: str) -> bytes:
        return (self.root / f"pending/{sid}.jpg").read_bytes()

    def approve(self, sid: str, cls: str | None = None, box_norm=None):
        meta = json.loads((self.root / f"pending/{sid}.json").read_text())
        if cls:
            meta["class"] = cls
        if box_norm is not None:
            meta["box_norm_xyxy"] = [round(float(v), 6) for v in box_norm]
        meta["approved_at"] = time.time()
        (self.root / f"pending/{sid}.jpg").replace(self.root / f"approved/images/{sid}.jpg")
        (self.root / f"approved/labels/{sid}.txt").write_text(yolo_line(meta["class"], meta["box_norm_xyxy"]))
        (self.root / f"approved/meta/{sid}.json").write_text(json.dumps(meta, indent=1))
        (self.root / f"pending/{sid}.json").unlink()

    def _remove(self, sid: str):
        for rel in (f"pending/{sid}.jpg", f"pending/{sid}.json", f"approved/images/{sid}.jpg",
                    f"approved/labels/{sid}.txt", f"approved/meta/{sid}.json"):
            (self.root / rel).unlink(missing_ok=True)

    def reject(self, sid: str):
        self._remove(sid)

    def delete_by_code(self, sid: str, code: str) -> bool:
        sid = _clean_id(sid)
        if not sid:
            return False
        for rel in (f"pending/{sid}.json", f"approved/meta/{sid}.json"):
            p = self.root / rel
            if p.exists():
                if hmac.compare_digest(json.loads(p.read_text())["delete_code_sha256"], hash_code(code or "")):
                    self._remove(sid)
                    return True
                return False
        return False

    def expire_old_pending(self) -> int:
        cutoff = time.time() - PENDING_TTL_DAYS * 86400
        old = [m["id"] for m in self.pending() if m["submitted_at"] < cutoff]
        for sid in old:
            self._remove(sid)
        return len(old)

    def counts(self) -> dict:
        return {"pending": len(list((self.root / "pending").glob("*.json"))),
                "approved": len(list((self.root / "approved/labels").glob("*.txt")))}

    def iter_approved(self):
        """Yield (id, jpeg bytes, YOLO label line) for every approved photo."""
        for lab in sorted((self.root / "approved/labels").glob("*.txt")):
            yield lab.stem, (self.root / f"approved/images/{lab.stem}.jpg").read_bytes(), lab.read_text()


class SupabaseStore:
    """The free Supabase project behind the public web page. See supabase/setup.sql.

    Tested against a local imitation of Supabase's API (tests/fake_supabase.py), not the real service.
    """

    BUCKET = "submissions"

    def __init__(self, url: str, secret_key: str, session=None):
        import requests
        self.url = url.rstrip("/")
        self.s = session or requests.Session()
        self.s.headers["apikey"] = secret_key
        if secret_key.startswith("eyJ"):  # older JWT-style keys also go in Authorization
            self.s.headers["Authorization"] = f"Bearer {secret_key}"

    # --- thin API helpers ---
    def _rest(self, method, query="", **kw):
        r = self.s.request(method, f"{self.url}/rest/v1/submissions{query}", timeout=30, **kw)
        r.raise_for_status()
        return r.json() if r.content else None

    def _get_file(self, path: str) -> bytes:
        r = self.s.get(f"{self.url}/storage/v1/object/{self.BUCKET}/{path}", timeout=60)
        r.raise_for_status()
        return r.content

    def _delete_files(self, paths: list[str]):
        if paths:
            self.s.delete(f"{self.url}/storage/v1/object/{self.BUCKET}", json={"prefixes": paths},
                          timeout=30).raise_for_status()

    def _list_files(self, prefix: str) -> list[dict]:
        r = self.s.post(f"{self.url}/storage/v1/object/list/{self.BUCKET}",
                        json={"prefix": prefix, "limit": 1000, "offset": 0}, timeout=30)
        r.raise_for_status()
        return r.json()

    def _rows(self, status: str) -> list[dict]:
        return self._rest("GET", f"?status=eq.{status}&select=*&order=created_at.asc") or []

    @staticmethod
    def _meta(row: dict) -> dict:
        return {"id": row["id"], "class": row["class"], "box_norm_xyxy": row["box_norm_xyxy"],
                "model_guess": row.get("model_guess"), "submitted_at": _ts(row.get("created_at"), time.time())}

    # --- same methods as LocalStore ---
    def refresh(self):
        self.purge_user_deletions()

    def pending(self) -> list[dict]:
        return [self._meta(r) for r in self._rows("pending")]

    def pending_image(self, sid: str) -> bytes:
        return self._get_file(f"pending/{sid}.jpg")

    def approve(self, sid: str, cls: str | None = None, box_norm=None):
        self.s.post(f"{self.url}/storage/v1/object/move", timeout=30, json={
            "bucketId": self.BUCKET, "sourceKey": f"pending/{sid}.jpg",
            "destinationKey": f"approved/images/{sid}.jpg"}).raise_for_status()
        patch = {"status": "approved", "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if cls:
            patch["class"] = cls
        if box_norm is not None:
            patch["box_norm_xyxy"] = [round(float(v), 6) for v in box_norm]
        self._rest("PATCH", f"?id=eq.{sid}&status=eq.pending", json=patch)

    def reject(self, sid: str):
        self._delete_files([f"pending/{sid}.jpg"])
        self._rest("DELETE", f"?id=eq.{sid}")

    def delete_by_code(self, sid: str, code: str) -> bool:
        """Same check the web page uses (the delete_submission database function)."""
        sid = _clean_id(sid)
        if not sid:
            return False
        r = self.s.post(f"{self.url}/rest/v1/rpc/delete_submission", json={"p_id": sid, "p_code": code}, timeout=30)
        r.raise_for_status()
        ok = bool(r.json())
        if ok:
            self.purge_user_deletions()
        return ok

    def purge_user_deletions(self) -> int:
        """The web page can only *mark* a row deleted (visitors can't touch files). Erase those for real."""
        rows = self._rows("deleted_by_user")
        for row in rows:
            self._delete_files([f"pending/{row['id']}.jpg", f"approved/images/{row['id']}.jpg"])
            self._rest("DELETE", f"?id=eq.{row['id']}")
        return len(rows)

    def expire_old_pending(self) -> int:
        n = self.purge_user_deletions()
        cutoff = time.time() - PENDING_TTL_DAYS * 86400
        for m in self.pending():
            if m["submitted_at"] < cutoff:
                self.reject(m["id"])
                n += 1
        # Photos whose upload worked but whose row never arrived, older than a day.
        known = {m["id"] for m in self.pending()}
        day_ago = time.time() - 86400
        orphans = [f"pending/{f['name']}" for f in self._list_files("pending")
                   if f["name"].rsplit(".", 1)[0] not in known and _ts(f.get("created_at"), time.time()) < day_ago]
        self._delete_files(orphans)
        return n + len(orphans)

    def counts(self) -> dict:
        return {"pending": len(self._rows("pending")), "approved": len(self._rows("approved"))}

    def iter_approved(self):
        for row in self._rows("approved"):
            yield row["id"], self._get_file(f"approved/images/{row['id']}.jpg"), \
                yolo_line(row["class"], row["box_norm_xyxy"])


def open_store():
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SECRET_KEY")
    if url and key:
        return SupabaseStore(url, key)
    return LocalStore(os.environ.get("SUBMISSIONS_DIR", "submissions"))


def export_approved(store, dest: str | Path) -> int:
    """Write approved photos as dest/images/<id>.jpg + dest/labels/<id>.txt (YOLO format)."""
    dest = Path(dest)
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    n = 0
    for sid, jpeg, line in store.iter_approved():
        (dest / "images" / f"{sid}.jpg").write_bytes(jpeg)
        (dest / "labels" / f"{sid}.txt").write_text(line)
        n += 1
    return n
