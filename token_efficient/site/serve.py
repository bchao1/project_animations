#!/usr/bin/env python3
"""Static server with HTTP Range support, so Chrome can seek in the mp4 clips.

python3 -m http.server has no Range support: seeks fail, clips flash or freeze.
Usage: python3 serve.py [port]   (default 8001)
Optional password (for a public tunnel): SLIDES_AUTH=user:password python3 serve.py 8001
asks for HTTP Basic Auth on every request; the browser remembers it for the whole deck.
"""
import base64
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


AUTH = os.environ.get("SLIDES_AUTH")
AUTH_OK = "Basic " + base64.b64encode(AUTH.encode()).decode() if AUTH else None


class RangeHandler(SimpleHTTPRequestHandler):
    def _authorized(self):
        if not AUTH_OK or self.headers.get("Authorization", "") == AUTH_OK:
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="slides"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        if self._authorized():
            super().do_GET()

    def do_HEAD(self):
        if self._authorized():
            super().do_HEAD()

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        a, b = m.groups()
        start = int(a) if a else max(0, size - int(b))
        end = int(b) if a and b else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._left = end - start + 1
        return f

    def copyfile(self, src, dst):
        left = getattr(self, "_left", None)
        if left is None:
            return super().copyfile(src, dst)
        while left > 0:
            buf = src.read(min(1 << 16, left))
            if not buf:
                break
            dst.write(buf)
            left -= len(buf)

    def log_message(self, fmt, *a):   # one line per request on stderr (who, what, status)
        sys.stderr.write(f"{self.address_string()} {fmt % a}\n"); sys.stderr.flush()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
    ThreadingHTTPServer(("0.0.0.0", port), RangeHandler).serve_forever()
