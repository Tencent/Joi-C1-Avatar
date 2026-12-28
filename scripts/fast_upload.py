"""Eight-lane binary chunked upload (WebSocket + HTTP fallback) for JOI Studio."""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import time
import uuid

from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect

BLOCK = 512 * 1024
ALLOWED_BLOCKS = (BLOCK, BLOCK // 2, BLOCK // 4, BLOCK // 8)
IDLE_SECONDS = 900
MAX_FILE_BYTES = 96 * 1024 * 1024


class UploadStore:
    """In-memory index of chunked uploads stored in a temporary directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, dict] = {}
        self.completed: dict[str, dict] = {}

    def _cleanup_expired(self) -> None:
        now = time.monotonic()
        for key in [k for k, v in self.completed.items() if now - v["at"] > IDLE_SECONDS]:
            entry = self.completed.pop(key, None)
            if entry:
                entry["path"].unlink(missing_ok=True)

    def read(self, upload_id: str) -> tuple[bytes, str]:
        self._cleanup_expired()
        if not isinstance(upload_id, str):
            raise ValueError("invalid upload_id")
        entry = self.completed.get(upload_id)
        if entry is None or not entry["path"].is_file():
            raise ValueError("上传文件已过期或不存在，请重新上传")
        entry["at"] = time.monotonic()
        return entry["path"].read_bytes(), entry["name"]

    def close(self) -> None:
        for s in list(self.sessions.values()):
            timer = s.get("timer")
            if timer:
                timer.cancel()
            s["path"].unlink(missing_ok=True)
        self.sessions.clear()
        for entry in list(self.completed.values()):
            entry["path"].unlink(missing_ok=True)
        self.completed.clear()


def install(app, store: UploadStore, *, host_allowed, origin_allowed) -> None:
    sessions = store.sessions

    def forget(key: str) -> None:
        s = sessions.pop(key, None)
        if s:
            timer = s.get("timer")
            if timer:
                timer.cancel()
            s["path"].unlink(missing_ok=True)

    def touch(s: dict) -> None:
        timer = s.get("timer")
        if timer:
            timer.cancel()
        s["timer"] = asyncio.get_running_loop().call_later(IDLE_SECONDS, forget, s["key"])

    def lookup(key: str) -> dict:
        s = sessions.get(key)
        if s is None:
            raise HTTPException(404, "上传会话已过期，请重新选择文件")
        return s

    @app.post("/api/transfer/start")
    async def transfer_start(request: Request):
        if not host_allowed(request) or not origin_allowed(request):
            raise HTTPException(403, "Forbidden")
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(400, "JSON 格式无效") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "请求体必须是对象")
        total = body.get("total")
        block = body.get("block", BLOCK)
        name = body.get("name")
        if (
            type(total) is not int
            or total <= 0
            or total > MAX_FILE_BYTES
            or type(block) is not int
            or block not in ALLOWED_BLOCKS
            or not isinstance(name, str)
            or not name
            or len(name) > 1024
        ):
            raise HTTPException(400, "文件大小（上限 96 MiB）或分片配置无效")
        store._cleanup_expired()
        key = uuid.uuid4().hex
        path = store.root / f"parallel-{key}"
        path.touch(exist_ok=False)
        s = sessions[key] = dict(
            key=key,
            path=path,
            name=Path(name).name,
            mime=str(body.get("mime") or ""),
            total=total,
            block=block,
            count=(total + block - 1) // block,
            parts={},
            done=False,
            connections=0,
        )
        touch(s)
        return {"token": key, "count": s["count"], "block": block}

    def write_packet(s: dict, packet: bytes | bytearray) -> dict:
        if s["done"] or sessions.get(s["key"]) is not s:
            raise HTTPException(409, "上传会话已关闭")
        if len(packet) < 5:
            raise HTTPException(400, "分片数据为空")
        index = int.from_bytes(packet[:4], "big")
        pos = index * s["block"]
        data = memoryview(packet)[4:]
        if index >= s["count"] or len(data) != min(s["block"], s["total"] - pos):
            raise HTTPException(400, "分片序号或长度有误")
        digest = hashlib.sha256(data).digest()
        previous = s["parts"].get(index)
        if previous is not None and previous != digest:
            raise HTTPException(409, "重复分片的内容不一致")
        if previous is None:
            with s["path"].open("r+b", buffering=0) as dest:
                if hasattr(os, "pwrite"):
                    written = os.pwrite(dest.fileno(), data, pos)
                else:
                    dest.seek(pos)
                    written = dest.write(data)
                if written != len(data):
                    raise HTTPException(507, "临时文件写入不完整")
            s["parts"][index] = digest
        touch(s)
        return {"index": index, "bytes": len(data)}

    @app.post("/api/transfer/part")
    async def transfer_part(request: Request):
        if not host_allowed(request) or not origin_allowed(request):
            raise HTTPException(403, "Forbidden")
        s = lookup(request.headers.get("X-Upload-Token", ""))
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > s["block"] + 4:
                raise HTTPException(413, "上传分片过大")
            data.extend(chunk)
        return write_packet(s, data)

    @app.websocket("/api/transfer/ws")
    async def transfer_ws(ws: WebSocket):
        await ws.accept()
        s = None
        try:
            token = await asyncio.wait_for(ws.receive_text(), 12)
            candidate = lookup(token)
            if candidate["connections"] >= 8 or candidate["done"]:
                raise HTTPException(409, "上传通道已满或已关闭")
            s = candidate
            s["connections"] += 1
            while True:
                packet = await asyncio.wait_for(ws.receive_bytes(), 90)
                await ws.send_json(write_packet(s, packet))
        except HTTPException as exc:
            try:
                await ws.send_json({"status": exc.status_code, "detail": exc.detail})
                await ws.close(code=1008)
            except Exception:
                pass
        except (WebSocketDisconnect, OSError):
            pass
        except (asyncio.TimeoutError, KeyError):
            try:
                await ws.close(code=1001)
            except Exception:
                pass
        finally:
            if s is not None:
                s["connections"] -= 1

    @app.post("/api/transfer/finish")
    async def transfer_finish(request: Request):
        if not host_allowed(request) or not origin_allowed(request):
            raise HTTPException(403, "Forbidden")
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(400, "JSON 格式无效") from exc
        token = str(body.get("token", ""))
        if token in store.completed:
            entry = store.completed[token]
            entry["at"] = time.monotonic()
            return {"upload_id": token, "name": entry["name"], "size": entry["size"]}
        s = lookup(token)
        if len(s["parts"]) != s["count"]:
            raise HTTPException(409, "仍有分片未到达")
        actual = s["path"].stat().st_size if s["path"].is_file() else -1
        if actual != s["total"]:
            raise HTTPException(409, "文件总长度校验失败")
        s["done"] = True
        timer = s.get("timer")
        if timer:
            timer.cancel()
        sessions.pop(token, None)
        store.completed[token] = {
            "path": s["path"],
            "name": s["name"],
            "size": s["total"],
            "mime": s["mime"],
            "at": time.monotonic(),
        }
        return {"upload_id": token, "name": s["name"], "size": s["total"]}

    @app.post("/api/transfer/abort")
    async def transfer_abort(request: Request):
        if not host_allowed(request) or not origin_allowed(request):
            raise HTTPException(403, "Forbidden")
        try:
            body = await request.json()
        except Exception:
            body = {}
        token = str(body.get("token", ""))
        if token in sessions and not sessions[token]["done"]:
            forget(token)
        return {"ok": True}
