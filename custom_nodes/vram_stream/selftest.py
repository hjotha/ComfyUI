"""Standalone checks for the HTTP Range GGUF path (no ComfyUI/GPU needed).

    python selftest.py /path/to/model.gguf [tensors_to_hash]
"""
from __future__ import annotations

import hashlib
import http.server
import os
import socketserver
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from http_gguf import RemoteGGUF  # noqa: E402


class RangeHandler(http.server.BaseHTTPRequestHandler):
    path_served = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _size(self):
        return os.path.getsize(self.path_served)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(self._size()))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        size = self._size()
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and rng.startswith("bytes="):
            a, _, b = rng.split("=", 1)[1].partition("-")
            start = int(a or 0)
            end = int(b) if b else size - 1
            end = min(end, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(self.path_served, "rb") as fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = fh.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main():
    path = os.path.abspath(sys.argv[1])
    n_hash = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    RangeHandler.path_served = path
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RangeHandler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving {path} on :{port}")

    remote = RemoteGGUF(f"http://127.0.0.1:{port}/model.gguf", workers=8, chunk_mb=8)
    tensors = remote.reader.tensors
    print(f"size={remote.size} header_bytes={remote.header_bytes} tensors={len(tensors)}")
    print("first:", tensors[0].name, tensors[0].tensor_type, tensors[0].shape,
          "offset", tensors[0].data_offset, "n_bytes", tensors[0].n_bytes)

    sample = tensors[:n_hash]
    bufs = remote.fetch(sample)
    with open(path, "rb") as fh:
        for t in sample:
            fh.seek(t.data_offset)
            ref = fh.read(t.n_bytes)
            got = bytes(bufs[t.name])
            ok = hashlib.sha256(ref).hexdigest() == hashlib.sha256(got).hexdigest()
            print(f"verify {t.name}: {'OK' if ok else 'MISMATCH'} ({t.n_bytes} bytes)")
            if not ok:
                raise SystemExit(1)
    print(f"bytes_fetched={remote.bytes_fetched} requests={remote.requests}")
    srv.shutdown()
    print("SELFTEST_OK")


if __name__ == "__main__":
    main()
