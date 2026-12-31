"""Private, bounded, content-addressed conditioning features.

The disk store is shared by the local preparation subprocess and the live
encoder. Only safetensors and cache metadata are persisted here.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
from threading import RLock
import time

log = logging.getLogger(__name__)
SCHEMA = "joi-conditioning-v1"
GIB = 1024**3


def key_for(kind, *parts):
    value = json.dumps([SCHEMA, kind, *parts], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(tensor):
    import torch

    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(repr((tuple(tensor.shape), str(tensor.dtype))).encode())
    digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def asset_version(*paths):
    """Invalidate local features upon model, tokenizer or implementation changes."""
    records = []
    for path in map(Path, paths):
        files = (
            sorted(p for p in path.rglob("*") if p.is_file()
                   and p.suffix in {".py", ".json", ".txt", ".model", ".safetensors", ".gguf", ".tiktoken"})
            if path.is_dir() else [path]
        )
        for file in files:
            try:
                stat = file.stat()
            except FileNotFoundError:
                records.append((str(file), "missing"))
                continue
            # The asset installer verifies the large model files. Including
            # their local identity avoids hashing tens of GiB on every request.
            records.append((str(file.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino))
            if file.suffix in {".py", ".json", ".txt", ".model"}:
                records.append(file_digest(file))
    versions = {}
    for package in ("torch", "tokenizers", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return key_for("assets", records, versions)


class TensorLRU:
    """Bounded process-local storage for immutable inference tensors."""

    def __init__(self, budget, count):
        self.budget = budget
        self.count = count
        self.used = 0
        self.items = OrderedDict()
        self.lock = RLock()

    def get(self, key):
        with self.lock:
            if key not in self.items:
                return None
            self.items.move_to_end(key)
            return self.items[key][1]

    def discard(self, key):
        with self.lock:
            if key in self.items:
                self.used -= self.items.pop(key)[0]

    def put(self, key, size, value):
        with self.lock:
            self.discard(key)
            if size > self.budget or self.count <= 0:
                return
            while self.items and (self.used + size > self.budget or len(self.items) >= self.count):
                self.used -= self.items.popitem(last=False)[1][0]
            self.items[key] = (size, value)
            self.used += size


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class FeatureCache:
    def __init__(self, root, *, disk_bytes=12 * GIB, ram_bytes=512 * 1024**2, entries=512):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.index = self.root / "features.sqlite3"
        self.disk_bytes, self.entries = disk_bytes, entries
        self.memory = TensorLRU(ram_bytes, entries)
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="feature-cache-io")
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS features(
                key TEXT PRIMARY KEY, digest TEXT NOT NULL, bytes INTEGER NOT NULL, last_use REAL NOT NULL
            )""")

    def connect(self):
        return sqlite3.connect(self.index, timeout=5)

    def path(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Expected a SHA-256 feature key")
        return self.root / (key + ".safetensors")

    def read(self, key):
        from safetensors.torch import load_file

        path = self.path(key)
        try:
            # Fast-path for pending async disk write: RAM copy is already authoritative.
            previous = self.memory.get(key)
            if previous is not None and previous[0] is None:
                return previous[2], "ram"
            stamp = _stamp(path)
            with closing(self.connect()) as db, db:
                row = db.execute("SELECT digest,bytes FROM features WHERE key=?", (key,)).fetchone()
                if row is None or row[1] != stamp[1]:
                    self.memory.discard(key)
                    return None
                if previous is not None and previous[0] == stamp and previous[1] == row[0]:
                    result, source = previous[2], "ram"
                else:
                    if file_digest(path) != row[0]:
                        self.memory.discard(key)
                        return None
                    # Own the CPU storage, so eviction/replacement also works
                    # on Windows where open file mappings prevent unlink.
                    mapped = load_file(str(path), device="cpu")
                    result = {name: value.clone() for name, value in mapped.items()}
                    del mapped
                    if _stamp(path) != stamp:
                        return None
                    size = sum(v.numel() * v.element_size() for v in result.values())
                    self.memory.put(key, size, (stamp, row[0], result))
                    source = "disk"
                db.execute("UPDATE features SET last_use=? WHERE key=?", (time.time(), key))
                return result, source
        except FileNotFoundError:
            self.memory.discard(key)
        except Exception as error:
            log.warning("Feature cache read failed: %s", type(error).__name__)
        return None

    def write(self, key, values):
        from safetensors.torch import save_file

        path = self.path(key)
        size = sum(v.numel() * v.element_size() for v in values.values())
        if size > self.disk_bytes or self.entries <= 0:
            return
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, suffix=".part", delete=False) as handle:
                temp = Path(handle.name)
            # Avoid shared-storage aliases in safetensors and retain only CPU values.
            owned = {name: value.detach().to("cpu", copy=True).contiguous() for name, value in values.items()}
            save_file(owned, str(temp), metadata={"schema": SCHEMA})
            bytes_written = temp.stat().st_size
            if bytes_written > self.disk_bytes:
                return
            digest = file_digest(temp)
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                os.replace(temp, path)
                db.execute("INSERT OR REPLACE INTO features VALUES (?,?,?,?)",
                           (key, digest, bytes_written, time.time()))
                count, total = db.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM features").fetchone()
                for old, old_size in db.execute("SELECT key,bytes FROM features ORDER BY last_use").fetchall():
                    if count <= self.entries and total <= self.disk_bytes:
                        break
                    try:
                        self.path(old).unlink(missing_ok=True)
                    except OSError:
                        continue
                    db.execute("DELETE FROM features WHERE key=?", (old,))
                    self.memory.discard(old)
                    count, total = count - 1, total - old_size
                if path.exists():
                    self.memory.put(key, size, (_stamp(path), digest, owned))
        except Exception as error:
            log.warning("Feature cache write failed: %s", type(error).__name__)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def write_async(self, key, values):
        """Immediately populate bounded RAM LRU and persist to disk asynchronously."""
        size = sum(v.numel() * v.element_size() for v in values.values())
        if size > self.disk_bytes or self.entries <= 0:
            return
        owned = {name: value.detach().to("cpu", copy=True).contiguous() for name, value in values.items()}
        self.memory.put(key, size, (None, None, owned))
        self._writer.submit(self.write, key, owned)

    def flush(self):
        self._writer.submit(lambda: None).result()


def default_cache():
    root = os.getenv("JOI_CONDITION_CACHE", str(Path(__file__).resolve().parents[1] / ".cache" / "conditioning"))
    if root.lower() == "off":
        return None
    try:
        entries = max(1, int(os.getenv("JOI_CONDITION_ENTRIES", "2048")))
        return FeatureCache(root, disk_bytes=int(float(os.getenv("JOI_CONDITION_DISK_GIB", "12")) * GIB),
                            ram_bytes=int(float(os.getenv("JOI_CONDITION_RAM_MIB", "512")) * 1024**2),
                            entries=entries)
    except (OSError, ValueError, sqlite3.Error) as error:
        log.warning("Feature cache unavailable: %s", type(error).__name__)
        return None
