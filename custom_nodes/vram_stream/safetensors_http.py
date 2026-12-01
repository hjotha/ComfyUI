"""Stream a safetensors file over HTTP Range requests (no local copy).

Safetensors layout: 8-byte little-endian header length, JSON header with tensor
offsets, then the raw payload. Only the header is parsed locally; tensors are
fetched in parallel chunks straight into host buffers.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import struct
import threading
import time
import urllib.error

try:  # package import inside ComfyUI
    from .http_gguf import DiskTee, RemoteGGUFError, _open
except ImportError:  # standalone selftest
    from http_gguf import DiskTee, RemoteGGUFError, _open

LOG = logging.getLogger("vram_stream")

DTYPES = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U64": "uint64",
    "U32": "uint32",
    "U16": "uint16",
    "U8": "uint8",
    "BOOL": "bool",
}


class RemoteSafetensors:
    def __init__(self, url, workers=8, chunk_mb=8, retries=4, timeout=60, cache_path=None):
        self.url = url
        self.workers = max(1, int(workers))
        self.chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
        self.retries = max(1, int(retries))
        self.timeout = timeout
        self.bytes_fetched = 0
        self.requests = 0
        self.size, self.final_url, self.etag = self._probe()
        self.cache_path = cache_path
        self.cache_hit = False
        self._tee = None
        if cache_path and os.path.exists(cache_path) and os.path.getsize(cache_path) == self.size:
            self.cache_hit = True
            LOG.info("safetensors cache hit: %s", cache_path)
        elif cache_path:
            self._tee = DiskTee(cache_path, self.size)
        self.header_len, self.header, self.data_start = self._read_header()
        self.tensors = {
            name: meta for name, meta in self.header.items() if name != "__metadata__"
        }
        LOG.info(
            "remote safetensors: %d bytes, %d tensors, header %d bytes",
            self.size, len(self.tensors), self.header_len,
        )

    def _probe(self):
        size, final, etag = 0, self.url, None
        try:
            with _open(self.url, "HEAD", timeout=self.timeout) as r:
                final = r.geturl()
                etag = r.headers.get("ETag")
                size = int(r.headers.get("Content-Length") or 0)
        except Exception as exc:  # noqa: BLE001
            LOG.debug("HEAD failed (%s)", exc)
        if not size:
            with _open(self.url, "GET", {"Range": "bytes=0-0"}, timeout=self.timeout) as r:
                final = r.geturl()
                etag = r.headers.get("ETag")
                crange = r.headers.get("Content-Range", "")
                if "/" in crange:
                    size = int(crange.rsplit("/", 1)[1])
        if not size:
            raise RemoteGGUFError(f"could not determine size of {self.url}")
        return size, final, etag

    def get_range(self, start, end):
        want = end - start + 1
        headers = {
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "ComfyUI-VRAM-Stream/0.1",
        }
        if self.etag:
            headers["If-Range"] = self.etag
        last = None
        for attempt in range(self.retries):
            try:
                with _open(self.final_url, "GET", headers, self.timeout) as r:
                    status = getattr(r, "status", 200)
                    if status == 200 and want != self.size:
                        raise RemoteGGUFError("server ignored Range request")
                    data = r.read(want + 1)
                if len(data) != want:
                    raise RemoteGGUFError(f"short read {len(data)}/{want}")
                self.bytes_fetched += want
                self.requests += 1
                return data
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (401, 403, 410) and attempt + 1 < self.retries:
                    self._refresh_url()
                    continue
                time.sleep(min(0.25 * (2**attempt), 4.0))
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(min(0.25 * (2**attempt), 4.0))
        raise RemoteGGUFError(f"range {start}-{end} failed after {self.retries}: {last}")

    def _refresh_url(self):
        size, final, etag = self._probe()
        if size != self.size:
            raise RemoteGGUFError(
                f"remote file changed during download ({self.size} -> {size})"
            )
        self.final_url = final
        self.etag = etag
        LOG.info("refreshed expiring url for %s", self.url)

    def _read_header(self):
        if self.size < 9:
            raise RemoteGGUFError("file too small to be safetensors")
        if self.cache_hit:
            with open(self.cache_path, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n).decode("utf-8"))
            return n, header, 8 + n
        raw = self.get_range(0, 7)
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > self.size - 8:
            raise RemoteGGUFError(f"invalid safetensors header length {n}")
        header_raw = self.get_range(8, 8 + n - 1)
        header = json.loads(header_raw.decode("utf-8"))
        if self._tee is not None:
            self._tee.put(0, struct.pack("<Q", n) + header_raw)
        return n, header, 8 + n

    def fetch(self, names, progress=None):
        buffers = {}
        jobs = queue.Queue()
        total = 0
        for name in names:
            meta = self.tensors[name]
            begin, end = meta["data_offsets"]
            buf = bytearray(end - begin)
            buffers[name] = buf
            off = 0
            while off < len(buf):
                ln = min(self.chunk_bytes, len(buf) - off)
                jobs.put((name, buf, begin + off, off, ln))
                off += ln
                total += 1

        done = 0
        errors = []
        lock = threading.Lock()

        def worker():
            nonlocal done
            while not errors:
                try:
                    name, buf, abs_off, rel_off, ln = jobs.get_nowait()
                except queue.Empty:
                    return
                try:
                    blob = self.get_range(abs_off + self.data_start,
                                          abs_off + self.data_start + ln - 1)
                    buf[rel_off:rel_off + ln] = blob
                    if self._tee is not None:
                        self._tee.put(self.data_start + abs_off, blob)
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors.append(exc)
                    return
                with lock:
                    done += 1

        threads = [threading.Thread(target=worker, daemon=True)
                   for _ in range(min(self.workers, max(1, total)))]
        started = time.time()
        for th in threads:
            th.start()
        shown = 0
        while any(th.is_alive() for th in threads):
            for th in threads:
                th.join(timeout=0.25)
            if progress and done - shown >= max(1, total // 200):
                shown = done
                progress(done, total)
        if errors:
            if self._tee is not None:
                self._tee.abort()
            raise errors[0]
        if progress:
            progress(total, total)
        if self._tee is not None:
            self._tee.close()
        elapsed = time.time() - started
        payload = sum(len(b) for b in buffers.values()) / 1048576.0
        LOG.info(
            "streamed %d tensors / %.1f MiB in %.1fs (%.1f MiB/s, %d requests)",
            len(buffers), payload, elapsed, payload / max(elapsed, 1e-6), self.requests,
        )
        return buffers, elapsed

    def build_state_dict(self, progress=None):
        import torch

        t0 = time.time()
        buffers, _ = self.fetch(list(self.tensors), progress=progress)
        sd = {}
        for name, meta in self.tensors.items():
            dtype_name = meta["dtype"]
            dtype = getattr(torch, DTYPES[dtype_name], None)
            if dtype is None:
                raise RemoteGGUFError(f"unsupported safetensors dtype {dtype_name} for {name}")
            buf = buffers[name]
            if len(buf) == 0:
                sd[name] = torch.empty(meta["shape"], dtype=dtype)
                continue
            tensor = torch.frombuffer(buf, dtype=dtype).view(*meta["shape"])
            sd[name] = tensor
        LOG.info("safetensors state dict built in %.1fs (%d tensors)",
                 time.time() - t0, len(sd))
        metadata = self.header.get("__metadata__", {}) or {}
        return sd, {"metadata": metadata, "arch_str": None}
