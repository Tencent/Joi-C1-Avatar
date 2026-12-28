"""Long-term memory powered by Mem0 (DeepSeek LLM + local FastEmbed ONNX + embedded Qdrant)."""

import asyncio
import logging
import os
from pathlib import Path
import threading
import time


log = logging.getLogger(__name__)
DEFAULT_EMBED_MODEL = 'BAAI/bge-small-zh-v1.5'
DEFAULT_EMBED_DIMS = 512
DEFAULT_USER_ID = 'joi-avatar-user'


class MemoryManager:
    """Thread-safe async facade around mem0.Memory with zero-block warm-up and fallback."""

    def __init__(self, root, *, api_key='', model='deepseek-flash', user_id=DEFAULT_USER_ID,
                 embed_model=None, memory_factory=None, enabled=True):
        self.root = Path(root).resolve()
        self.api_key = (api_key or '').strip()
        self.model = model
        self.user_id = user_id
        self.embed_model = embed_model or os.getenv('MEM0_EMBED_MODEL', DEFAULT_EMBED_MODEL)
        self._factory = memory_factory
        self._enabled = enabled and os.getenv('MEM0_ENABLED', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        self._lock = threading.Lock()
        self._mem = None
        self._init_task = None
        self._bg_tasks = set()
        self.status = 'disabled'
        self.error = ''
        if self._enabled and (self.api_key or self._factory is not None):
            self.status = 'idle'

    def start(self):
        if not self._enabled or (not self.api_key and self._factory is None):
            self.status = 'disabled'
            return
        if self._init_task is None or self._init_task.done():
            self._init_task = asyncio.create_task(self.ensure_ready())

    def _build_sync(self):
        if self._factory is not None:
            return self._factory()
        os.environ.setdefault('MEM0_TELEMETRY', 'False')
        from mem0 import Memory
        qdrant_dir = self.root / 'mem0_qdrant'
        qdrant_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        config = {
            'llm': {
                'provider': 'deepseek',
                'config': {
                    'model': self.model,
                    'api_key': self.api_key,
                    'temperature': 0.1,
                },
            },
            'embedder': {
                'provider': 'fastembed',
                'config': {
                    'model': self.embed_model,
                    'embedding_dims': DEFAULT_EMBED_DIMS,
                },
            },
            'vector_store': {
                'provider': 'qdrant',
                'config': {
                    'collection_name': 'joi_avatar_memories',
                    'path': str(qdrant_dir),
                    'embedding_model_dims': DEFAULT_EMBED_DIMS,
                    'on_disk': True,
                },
            },
            'history_db_path': str(self.root / 'mem0_history.db'),
        }
        return Memory.from_config(config)

    async def ensure_ready(self):
        if self._mem is not None:
            return True
        if not self._enabled or (not self.api_key and self._factory is None):
            self.status = 'disabled'
            return False
        self.status = 'loading'
        self.error = ''
        t0 = time.monotonic()
        try:
            def _init():
                with self._lock:
                    if self._mem is None:
                        self._mem = self._build_sync()
                    return self._mem
            await asyncio.to_thread(_init)
            self.status = 'ready'
            log.info('mem0.ready model=%s embed=%s ms=%d',
                     self.model, self.embed_model, int((time.monotonic() - t0) * 1000))
            return True
        except Exception as exc:
            self.status = 'error'
            self.error = str(exc)
            log.warning('mem0.init_failed err=%r', exc)
            return False

    @staticmethod
    def _extract_rows(result):
        items = result.get('results', []) if isinstance(result, dict) else (result or [])
        rows = []
        for item in items:
            if isinstance(item, dict) and item.get('memory'):
                rows.append({
                    'id': str(item.get('id') or ''),
                    'memory': str(item['memory']).strip(),
                    'created_at': str(item.get('created_at') or ''),
                    'score': item.get('score'),
                })
        return rows

    async def recall(self, query: str, *, limit=5, timeout=1.2):
        """快速检索与当前发言相关的长期记忆；未就绪或超时立即返回空列表，不拖慢首字延迟。"""
        query = (query or '').strip()
        if not query or self._mem is None:
            return []
        t0 = time.monotonic()

        def _search():
            with self._lock:
                if self._mem is None:
                    return []
                try:
                    raw = self._mem.search(query, filters={'user_id': self.user_id}, top_k=limit)
                except TypeError:
                    raw = self._mem.search(query, user_id=self.user_id, limit=limit)
                return self._extract_rows(raw)

        try:
            rows = await asyncio.wait_for(asyncio.to_thread(_search), timeout)
            texts = [row['memory'] for row in rows if row['memory']]
            if texts:
                log.info('mem0.recall count=%d ms=%d', len(texts), int((time.monotonic() - t0) * 1000))
            return texts
        except Exception as exc:
            log.warning('mem0.recall_failed err=%r', exc)
            return []

    def schedule_turn(self, user_text: str, assistant_text: str):
        """后台异步抽取并持久化本轮对话中的长期记忆（零前台延迟）。"""
        if not self._enabled or (not self.api_key and self._factory is None):
            return
        user_text = (user_text or '').strip()
        assistant_text = (assistant_text or '').strip()
        if not user_text:
            return
        task = asyncio.create_task(self.add_turn(user_text, assistant_text))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def add_turn(self, user_text: str, assistant_text: str = ''):
        if self._mem is None and not await self.ensure_ready():
            return []
        messages = [{'role': 'user', 'content': user_text[:2000]}]
        if assistant_text:
            messages.append({'role': 'assistant', 'content': assistant_text[:2000]})
        t0 = time.monotonic()

        def _add():
            with self._lock:
                if self._mem is None:
                    return []
                return self._extract_rows(self._mem.add(messages, user_id=self.user_id))

        try:
            rows = await asyncio.to_thread(_add)
            if rows:
                log.info('mem0.add_turn extracted=%d ms=%d', len(rows), int((time.monotonic() - t0) * 1000))
            return rows
        except Exception as exc:
            log.warning('mem0.add_turn_failed err=%r', exc)
            return []

    async def add_manual(self, text: str):
        text = (text or '').strip()
        if not text:
            raise ValueError('记忆内容不能为空')
        if self._mem is None and not await self.ensure_ready():
            raise RuntimeError(self.error or '长期记忆引擎未就绪，请先配置 DeepSeek API Key')

        def _add():
            with self._lock:
                return self._extract_rows(self._mem.add(text[:1000], user_id=self.user_id, infer=False))

        return await asyncio.to_thread(_add)

    async def list_all(self, *, limit=100):
        if self._mem is None:
            return []

        def _get():
            with self._lock:
                if self._mem is None:
                    return []
                try:
                    raw = self._mem.get_all(filters={'user_id': self.user_id}, top_k=limit)
                except TypeError:
                    raw = self._mem.get_all(user_id=self.user_id, limit=limit)
                return self._extract_rows(raw)

        try:
            return await asyncio.to_thread(_get)
        except Exception as exc:
            log.warning('mem0.list_failed err=%r', exc)
            return []

    async def delete(self, memory_id: str):
        memory_id = (memory_id or '').strip()
        if not memory_id:
            raise ValueError('无效的记忆 ID')
        if self._mem is None:
            return

        def _del():
            with self._lock:
                if self._mem is not None:
                    self._mem.delete(memory_id)

        await asyncio.to_thread(_del)

    def info(self):
        return {
            'backend': 'mem0',
            'status': self.status,
            'embed_model': self.embed_model,
            'error': self.error,
        }

    async def close(self):
        for task in list(self._bg_tasks):
            task.cancel()
        if self._init_task and not self._init_task.done():
            self._init_task.cancel()
        await asyncio.gather(*self._bg_tasks, *([self._init_task] if self._init_task else []), return_exceptions=True)
        self._bg_tasks.clear()

        def _close_store():
            with self._lock:
                mem, self._mem = self._mem, None
                if mem is not None:
                    vs = getattr(mem, 'vector_store', None)
                    client = getattr(vs, 'client', None)
                    if client is not None and hasattr(client, 'close'):
                        try:
                            client.close()
                        except Exception:
                            pass

        await asyncio.to_thread(_close_store)
