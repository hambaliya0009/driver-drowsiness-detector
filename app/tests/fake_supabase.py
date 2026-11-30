"""A tiny local imitation of the parts of Supabase this project uses, for tests only.

It mimics the rules in supabase/setup.sql: the publishable key may only upload pending photos, insert
pending rows and call delete_submission; the secret key may do anything. It is NOT Supabase, so it
proves the app's calls are shaped right, not that the real policies are.

Run standalone:  python tests/fake_supabase.py 54321
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PUBLISHABLE, SECRET = "sb_publishable_test", "sb_secret_test"
ID_RE = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}"


class State:
    def __init__(self):
        self.files: dict[str, tuple[bytes, float]] = {}  # "pending/x.jpg" -> (data, created)
        self.rows: dict[str, dict] = {}
        self.lock = threading.Lock()


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "apikey, authorization, content-type, x-upsert, prefer")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")

        def _send(self, code, body=None, ctype="application/json"):
            data = b"" if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
            self.send_response(code)
            self._cors()
            if data:
                self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _role(self):
            return {PUBLISHABLE: "anon", SECRET: "service"}.get(self.headers.get("apikey", ""))

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return self.rfile.read(n) if n else b""

        def do_OPTIONS(self):
            self._send(204)

        def _route(self, method):
            role = self._role()
            if role is None:
                return self._send(401, {"message": "Invalid API key"})
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            body = self._body()
            with st.lock:
                # ---------------- storage
                m = re.fullmatch(r"/storage/v1/object/submissions/(.+)", p)
                if m and method == "POST":
                    name = m.group(1)
                    if role == "anon" and not re.fullmatch(rf"pending/{ID_RE}\.jpg", name):
                        return self._send(403, {"message": "new row violates row-level security policy"})
                    if self.headers.get("Content-Type") != "image/jpeg" or len(body) > 2 * 1024 * 1024:
                        return self._send(415 if len(body) <= 2 * 1024 * 1024 else 413, {"message": "rejected"})
                    if name in st.files:
                        return self._send(409, {"message": "The resource already exists"})
                    st.files[name] = (body, time.time())
                    return self._send(200, {"Key": f"submissions/{name}"})
                if m and method == "GET":
                    if role != "service" or m.group(1) not in st.files:
                        return self._send(400, {"message": "Object not found"})
                    return self._send(200, st.files[m.group(1)][0], "image/jpeg")
                if p == "/storage/v1/object/submissions" and method == "DELETE":
                    if role != "service":
                        return self._send(200, [])  # RLS: silently nothing
                    for name in json.loads(body)["prefixes"]:
                        st.files.pop(name, None)
                    return self._send(200, [])
                if p == "/storage/v1/object/move" and method == "POST":
                    if role != "service":
                        return self._send(400, {"message": "Object not found"})
                    b = json.loads(body)
                    st.files[b["destinationKey"]] = st.files.pop(b["sourceKey"])
                    return self._send(200, {"message": "Successfully moved"})
                if p == "/storage/v1/object/list/submissions" and method == "POST":
                    if role != "service":
                        return self._send(200, [])
                    prefix = json.loads(body)["prefix"].rstrip("/") + "/"
                    out = [{"name": k[len(prefix):], "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))}
                           for k, (_, t) in st.files.items() if k.startswith(prefix) and "/" not in k[len(prefix):]]
                    return self._send(200, out)
                # ---------------- rest
                if p == "/rest/v1/submissions":
                    if method == "POST":
                        row = json.loads(body)
                        if role == "anon":
                            ok = (row.get("status", "pending") == "pending" and row.get("approved_at") is None
                                  and (row.get("consent") or {}).get("accepted") is True
                                  and re.fullmatch(ID_RE, row.get("id", "")) and row.get("class") in ("awake", "drowsy")
                                  and re.fullmatch("[0-9a-f]{64}", row.get("delete_code_sha256", "")))
                            if not ok:
                                return self._send(403, {"message": "new row violates row-level security policy"})
                        if row["id"] in st.rows:
                            return self._send(409, {"message": "duplicate key"})
                        row.setdefault("status", "pending")
                        row.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                        st.rows[row["id"]] = row
                        return self._send(201)
                    if role != "service":
                        return self._send(200, []) if method == "GET" else self._send(204)
                    def match(r):
                        return all(str(r.get(k)) == v[3:] for k, v in q.items() if v.startswith("eq."))
                    sel = [r for r in st.rows.values() if match(r)]
                    if method == "GET":
                        return self._send(200, sorted(sel, key=lambda r: r["created_at"]))
                    if method == "PATCH":
                        for r in sel:
                            r.update(json.loads(body))
                        return self._send(204)
                    if method == "DELETE":
                        for r in sel:
                            st.rows.pop(r["id"])
                        return self._send(204)
                if p == "/rest/v1/rpc/delete_submission" and method == "POST":
                    b = json.loads(body)
                    r = st.rows.get(b.get("p_id"))
                    h = hashlib.sha256((b.get("p_code") or "").strip().encode()).hexdigest()
                    if r and r["status"] != "deleted_by_user" and r["delete_code_sha256"] == h:
                        r["status"] = "deleted_by_user"
                        return self._send(200, True)
                    return self._send(200, False)
            return self._send(404, {"message": "not found"})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PATCH(self):
            self._route("PATCH")

        def do_DELETE(self):
            self._route("DELETE")

    return H


def serve(port=0):
    st = State()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, st


if __name__ == "__main__":
    srv, st = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 54321)
    print(f"fake Supabase on http://127.0.0.1:{srv.server_port}  publishable={PUBLISHABLE} secret={SECRET}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
