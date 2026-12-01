"""Stream a GGUF file over HTTP Range requests, without writing it to disk.

This is the ComfyUI counterpart of beellama's ``--hf-stream-vram``: the file is
never materialized on local storage, tensors are pulled in parallel chunks and
handed to ComfyUI as a normal (quantized) state dict.

Only the GGUF header is parsed locally (via a sparse temporary file), tensor
payloads are fetched into byte buffers and wrapped as ``GGMLTensor``.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import queue
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

UA = "ComfyUI-VRAM-Stream/0.1"
LOG = logging.getLogger("vram_stream")


class RemoteGGUFError(RuntimeError):
    pass


def _open(url, method="GET", headers=None, timeout=60):
    req = urllib.request.Request(
        url, method=method, headers={"User-Agent": UA, **(headers or {})}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def load_gguf_package():
    """Return the already-loaded ComfyUI-GGUF package, or import it from disk."""
    name = None
    for mod_name, mod in list(sys.modules.items()):
        path = (getattr(mod, "__file__", "") or "").replace("\\", "/")
        if path.endswith("/ComfyUI-GGUF/__init__.py"):
            name = mod_name
            break
    if name is None:
        sibling = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ComfyUI-GGUF"
        )
        init = os.path.join(sibling, "__init__.py")
        if not os.path.isfile(init):
            raise RemoteGGUFError("ComfyUI-GGUF not found next to the vram_stream node")
        name = "comfyui_gguf_vram_stream"
        spec = importlib.util.spec_from_file_location(
            name, init, submodule_search_locations=[sibling]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    for sub in ("ops", "dequant", "loader"):
        importlib.import_module(f"{name}.{sub}")
    return importlib.import_module(name)


class DiskTee:
    """Write streamed chunks to a preallocated ``.part`` file, in the background."""

    def __init__(self, path, size):
        self.path = path
        self.size = size
        self.expected = size
        self.written = 0
        self.error = None
        self.part = path + ".part"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fd = os.open(self.part, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        os.ftruncate(self._fd, size)
        self._q = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        LOG.info("disk tee: %s", path)

    def put(self, offset, blob):
        self._q.put((offset, blob))

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            if self.error is not None:
                continue
            offset, blob = item
            try:
                os.pwrite(self._fd, blob, offset)
            except OSError as exc:
                self.error = exc
                continue
            self.written += len(blob)

    def close(self):
        self._q.put(None)
        self._t.join()
        if self.error is not None or self.written != self.expected:
            LOG.warning("disk tee incomplete (%d/%d bytes, error=%s), discarding",
                        self.written, self.expected, self.error)
            self.abort()
            return
        os.fsync(self._fd)
        os.close(self._fd)
        os.replace(self.part, self.path)
        LOG.info("cached on disk: %s", self.path)

    def abort(self):
        if self._t.is_alive():
            self._q.put(None)
            self._t.join()
        try:
            os.close(self._fd)
        except OSError:
            pass
        try:
            os.unlink(self.part)
        except OSError:
            pass


class RemoteGGUF:
    """GGUF file addressed by HTTP Range requests."""

    def __init__(self, url, workers=8, chunk_mb=8, retries=4, timeout=60, cache_path=None):
        self.url = url
        self.workers = max(1, int(workers))
        self.chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
        self.retries = max(1, int(retries))
        self.timeout = timeout
        self.size, self.final_url, self.etag = self._probe()
        LOG.info("remote gguf: %s (%d bytes)", self.final_url, self.size)
        self.bytes_fetched = 0
        self.requests = 0
        self.header_bytes = 0
        self.cache_path = cache_path
        self.cache_hit = False
        self._tee = None
        if cache_path and os.path.exists(cache_path) and os.path.getsize(cache_path) == self.size:
            self.cache_hit = True
            LOG.info("gguf cache hit: %s", cache_path)
        elif cache_path:
            self._tee = DiskTee(cache_path, self.size)
        self.reader = self._open_header()
        if self._tee is not None:
            head = self._hdr_blob
            if len(head) < self.reader.data_offset:
                head = self.get_range(0, self.reader.data_offset - 1)
            self._tee.put(0, head[: self.reader.data_offset])
            # alignment gaps between tensors stay sparse zeros, same as the source
            self._tee.expected = self.reader.data_offset + sum(
                t.n_bytes for t in self.reader.tensors
            )



    # -- transport -------------------------------------------------------
    def _probe(self):
        size, final, etag = 0, self.url, None
        try:
            with _open(self.url, "HEAD", timeout=self.timeout) as r:
                final = r.geturl()
                etag = r.headers.get("ETag")
                size = int(r.headers.get("Content-Length") or 0)
        except Exception as exc:  # HEAD unsupported / blocked
            LOG.debug("HEAD failed (%s), falling back to Range probe", exc)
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
            "User-Agent": UA,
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
            except Exception as exc:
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

    # -- header ----------------------------------------------------------
    def _open_header(self):
        import gguf

        if self.cache_hit:
            return gguf.GGUFReader(self.cache_path)
        span = min(self.size, 1 << 20)
        while True:
            blob = self.get_range(0, span - 1)
            self.header_bytes = span
            try:
                reader = self._parse_header(blob)
            except Exception as exc:
                last = exc
            else:
                self._hdr_blob = blob
                return reader
            if span >= self.size:
                raise RemoteGGUFError(f"cannot parse GGUF header: {last}")
            span = min(self.size, span * 2)

    def _parse_header(self, blob):
        import gguf

        fd, path = tempfile.mkstemp(prefix="gguf-hdr-", suffix=".gguf")
        os.close(fd)
        try:
            with open(path, "r+b") as fh:
                fh.truncate(self.size)  # sparse: no payload written
                fh.seek(0)
                fh.write(blob)
            reader = gguf.GGUFReader(path)
            # keep only what we need, the mapping dies with the temp file
            meta = {t.name: (t.data_offset, t.n_bytes, t.tensor_type, t.shape, t.data.shape)
                    for t in reader.tensors}
            return _HeaderReader(reader, meta)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    # -- payload ---------------------------------------------------------
    def fetch(self, tensors, progress=None):
        """Fetch payloads for ``tensors`` (ReaderTensor) into byte buffers."""
        buffers = {}
        jobs = queue.Queue()
        total = 0
        for tensor in tensors:
            buf = bytearray(tensor.n_bytes)
            buffers[tensor.name] = buf
            off = 0
            while off < tensor.n_bytes:
                ln = min(self.chunk_bytes, tensor.n_bytes - off)
                jobs.put((tensor, buf, off, ln))
                off += ln
                total += 1

        done = 0
        errors = []
        lock = threading.Lock()

        def worker():
            nonlocal done
            while not errors:
                try:
                    tensor, buf, off, ln = jobs.get_nowait()
                except queue.Empty:
                    return
                try:
                    blob = self.get_range(
                        tensor.data_offset + off, tensor.data_offset + off + ln - 1
                    )
                    buf[off:off + ln] = blob
                    if self._tee is not None:
                        self._tee.put(tensor.data_offset + off, blob)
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
        last_report = 0.0
        while any(th.is_alive() for th in threads):
            for th in threads:
                th.join(timeout=0.25)
            now = time.time()
            if progress and now - last_report > 0.5:
                last_report = now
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
        LOG.info(
            "streamed %d tensors / %.1f MiB in %.1fs (%.1f MiB/s, %d requests)",
            len(tensors), sum(t.n_bytes for t in tensors) / 1048576.0,
            elapsed, (sum(t.n_bytes for t in tensors) / 1048576.0) / max(elapsed, 1e-6),
            self.requests,
        )
        return buffers


class _HeaderReader:
    """Whitelisted copy of gguf.GGUFReader used after the temp file is gone."""

    def __init__(self, reader, meta):
        self.path = "<remote>"
        self.fields = reader.fields
        self.tensors = list(reader.tensors)
        self.tensor_meta = meta
        self.data_offset = reader.data_offset
        self._reader = reader

    def get_field(self, name):
        return self.fields.get(name)

    def get_tensor(self, name):
        return self._reader.get_tensor(name)
