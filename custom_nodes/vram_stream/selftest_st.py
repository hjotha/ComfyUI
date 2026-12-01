"""Standalone checks for the safetensors HTTP Range path (no ComfyUI/GPU).

    python selftest_st.py /path/to/model.safetensors [tensors_to_hash]
"""
from __future__ import annotations

import hashlib
import os
import socketserver
import struct
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safetensors_http import RemoteSafetensors  # noqa: E402
from selftest import RangeHandler  # noqa: E402


def main():
    path = os.path.abspath(sys.argv[1])
    n_hash = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    RangeHandler.path_served = path
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RangeHandler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving {path} on :{port}")

    remote = RemoteSafetensors(f"http://127.0.0.1:{port}/model.safetensors",
                               workers=8, chunk_mb=8)
    print(f"size={remote.size} header_len={remote.header_len} tensors={len(remote.tensors)}")
    small = sorted(remote.tensors.items(), key=lambda kv: kv[1]["data_offsets"][1])[:n_hash]
    names = [name for name, _ in small]
    bufs, elapsed = remote.fetch(names)
    with open(path, "rb") as fh:
        for name in names:
            begin, end = remote.tensors[name]["data_offsets"]
            fh.seek(remote.data_start + begin)
            ref = fh.read(end - begin)
            ok = hashlib.sha256(ref).hexdigest() == hashlib.sha256(bytes(bufs[name])).hexdigest()
            print(f"verify {name}: {'OK' if ok else 'MISMATCH'} ({end - begin} bytes)")
            if not ok:
                raise SystemExit(1)
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        print(f"header check: {n} bytes, metadata={('__metadata__' in remote.header)}")
    print(f"bytes_fetched={remote.bytes_fetched} requests={remote.requests} elapsed={elapsed:.1f}s")
    srv.shutdown()
    print("SELFTEST_ST_OK")


if __name__ == "__main__":
    main()
