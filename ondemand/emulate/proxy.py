# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Stand-in for Open OnDemand's /rnode/HOST/PORT/ proxy: strips the prefix, forwards, returns the answer as is."""
import http.client, http.server, sys
LISTEN, HOST, PORT = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
PREFIX = f"/rnode/{HOST}/{PORT}"
class H(http.server.BaseHTTPRequestHandler):
    def _go(self):
        if not self.path.startswith(PREFIX + "/") and self.path != PREFIX:
            self.send_error(404, "not below " + PREFIX); return
        path = self.path[len(PREFIX):] or "/"
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else None
        hdr = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection")}
        hdr["Host"] = f"{HOST}:{PORT}"
        hdr["X-Forwarded-Host"] = self.headers.get("host", "")
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
        c.request(self.command, path, body=body, headers=hdr)
        r = c.getresponse(); data = r.read()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data))); self.end_headers()
        if self.command != "HEAD": self.wfile.write(data)
    do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = _go
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", LISTEN), H).serve_forever()
