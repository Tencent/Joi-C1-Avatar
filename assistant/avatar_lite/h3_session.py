"""MiniMax-H3 实时视频服务的 WebSocket 会话客户端：只管协议，不管业务。

协议流程（实时视频接口 version 4）：
  连接 → session.start（模型配置 + base64 首帧 + 初始 prompt + PCM 格式）
       ← video.start / input.ready / input.credit / video.init(+binary) / video.fragment(+binary) / prompt.applied / session.done
       → audio.append（4 字节头长 + JSON 头 + 最多 100 ms 原 PCM，可附带 prompt_updates）
       → session.flow.update（每约 100 ms 汇报已消费/缓冲位置，不汇报服务就停止生产）
       → audio.end / session.stop

画面以 fMP4 分片经同一条 WS 推回调用方；一个实例同一时间只有一个会话。
本类不解码、不播放：消费位置由调用方按“实际交付给观看者的进度”提供。
"""
import asyncio
import base64
import copy
import json
import logging
import math
import struct
import time
from typing import Awaitable, Callable, Optional

log = logging.getLogger(__name__)
MAX_START_BYTES = 8 * 1024 * 1024       # 服务端实测上限：8 MB 的请求通过，9 MB 被拒（message_too_large）
MAX_MEDIA_BYTES = 32 * 1024 * 1024
PACKET_MS = 100


def model_config_has_model_path(config):
    """配置里是否带了服务器上的模型路径。两种结构都认：
    ① 平铺（MiniMaxH3_AR_Ref2VA）：顶层 model_path；
    ② 分组（MiniMaxH3_AR_Ref2VA_VSR，H3 + 超分）：models.<组>.model.model_path，至少 h3 这一组要有。"""
    if config.get('model_path'):
        return True
    models = config.get('models')
    if isinstance(models, dict):
        h3 = models.get('h3')
        return bool(isinstance(h3, dict) and isinstance(h3.get('model'), dict) and h3['model'].get('model_path'))
    return False


FIRST_FRAME_MAX_BYTES = 1_500_000        # 首帧图超过它就重新编码：VSR 1.1 的开流里首帧 base64 出现两次（image_data + vsr.hq_first_frame_path），再乘 4/3


def shrink_first_frame(image_bytes, limit=FIRST_FRAME_MAX_BYTES):
    """首帧图过大时重新编码成 JPEG（保持原尺寸，质量由高到低试，直到不超过 limit），避免开流请求超过服务端约 8 MB 的上限。
    不超过 limit 的原样返回；PIL 不可用或编码失败也原样返回（后面的总大小检查会给出明确报错）。"""
    if len(image_bytes) <= limit:
        return image_bytes
    try:
        import io
        from PIL import Image
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        for quality in (92, 88, 84, 78, 70):
            buffer = io.BytesIO()
            image.save(buffer, 'JPEG', quality=quality)
            if buffer.tell() <= limit:
                return buffer.getvalue()
        return buffer.getvalue()
    except Exception:
        return image_bytes


class H3Error(RuntimeError):
    def __init__(self, code, message='', details=None):
        super().__init__(f'{code}: {message}' if message else str(code))
        self.code = code
        self.details = details


class H3Session:
    """一条 WS 会话。events 由 run() 的单一收片循环产生并交给 on_media / on_event 回调。"""

    def __init__(self, url, model_config, image_bytes, prompt, *, audio_rate=24000, window_s=None,
                 on_media: Optional[Callable[[dict, bytes], Awaitable[None]]] = None,
                 on_event: Optional[Callable[[dict], Awaitable[None]]] = None,
                 connect=None, clock=time.monotonic, request_log=None):
        # model_config may be empty: deployments that expose a server preset
        # complete the omitted pipeline/models configuration themselves.
        model_config = {} if model_config is None else model_config
        if not isinstance(model_config, dict):
            raise ValueError('H3 模型配置必须是 JSON 对象')
        if not prompt or not prompt.strip():
            raise ValueError('prompt 不能为空')
        self.url = url
        self.audio_rate = int(audio_rate)
        self.frame_bytes = 2                       # 单声道 s16le
        self.packet_samples = self.audio_rate // 10
        self.on_media = on_media
        self.request_log = request_log          # 可选：callable(row: dict)，每条发给 H3 的消息都调用一次（见 _send）
        self.on_event = on_event
        self._connect = connect
        self.clock = clock
        image_bytes = shrink_first_frame(image_bytes)
        request = {**copy.deepcopy(model_config), 'type': 'session.start', 'prompt': prompt,
                   'image_data': base64.b64encode(image_bytes).decode('ascii'),
                   'audio_input': {'mode': 'pcm_stream', 'sample_rate': self.audio_rate, 'channels': 1, 'format': 's16le'}}
        request.pop('start_img_path', None)
        self._fill_hq_first_frame(request, request['image_data'])
        request.pop('max_activations', None)      # 持续生成，由 stop 结束
        self._payload = json.dumps(request, ensure_ascii=False)
        if len(self._payload.encode()) > MAX_START_BYTES:
            raise ValueError('H3 开流 JSON 超过 8 MiB，请压缩首帧图片')
        window = request.get('initial_window_s', 1.5)
        if isinstance(window, bool) or not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
            raise ValueError('initial_window_s 必须为有限正数')
        self.window_s = float(window if window_s is None else window_s)
        self.ws = None
        self.session_id = None
        self.max_window_s = 2.0
        self.mime_type = None
        self.init_segment = None
        self.config = {}
        # 输入
        self._credit = 0
        self._credit_changed = asyncio.Event()
        self._input_ready = asyncio.Event()
        self._samples = 0
        self._input_ended = False
        self.input_committed_until_sample = 0
        self.required_until_sample = None
        self.audio_lookahead = {}
        # 输出与流控
        self._sequence = 0
        self.received_until_s = 0.0
        self._consumed_s = 0.0
        self._buffered_s = 0.0
        self._paused = False
        self._update_id = 0
        self._tasks = []
        self._send_lock = asyncio.Lock()
        self._flow_task = None
        self._flow_trigger = asyncio.Event()
        self._session_requested = False
        self._stopping = False
        self._last_frag_log_s = -10.0
        self._last_frag_at = 0.0
        self.started = asyncio.Event()
        self.done = asyncio.Event()
        self.closed = False
        self.error = None
        self.applied = []

    HQ_FIRST_FRAME_KEY = 'hq_first_frame_path'
    FIRST_FRAME_SENTINEL = '$first_frame'

    @classmethod
    def _fill_hq_first_frame(cls, request, image_b64):
        """VSR 1.1 的 models.vsr.extra_inputs.hq_first_frame_path 要的是 H3 的首帧图，格式和 image_data 一样（base64）。
        配置里写成占位符 "$first_frame"，开流时换成本次实际使用的首帧 base64，这样首帧换了不用改配置。
        配置里写了别的值（比如服务端上的路径）则原样保留；没有这个键就什么都不加。"""
        extra = (((request.get('models') or {}).get('vsr') or {}).get('extra_inputs'))
        if isinstance(extra, dict) and extra.get(cls.HQ_FIRST_FRAME_KEY) == cls.FIRST_FRAME_SENTINEL:
            extra[cls.HQ_FIRST_FRAME_KEY] = image_b64

    # ---- 发送出口：所有发给 H3 的消息都走这里，便于完整记录请求 ------------------------
    async def _send(self, data):
        async with self._send_lock:
            if self.request_log is not None:
                try:
                    self.request_log(self._describe_outgoing(data))
                except Exception:
                    pass                                   # 记录失败绝不影响直播
            await self.ws.send(data)

    @staticmethod
    def _describe_outgoing(data):
        """把要发送的消息整理成可落盘的一行：文本消息完整保留（首帧图 base64 只记长度和 sha256，避免文件巨大）；
        二进制的 audio.append 是“4 字节头长 + JSON 头 + PCM”，JSON 头完整保留，PCM 只记字节数与 sha256。"""
        import hashlib
        row = {'utc': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()) + f'.{int(time.time() * 1000) % 1000:03d}Z', 'monotonic_ns': time.monotonic_ns()}
        if isinstance(data, bytes):
            n = struct.unpack('<I', data[:4])[0]
            header = json.loads(data[4:4 + n])
            pcm = data[4 + n:]
            row.update(kind='binary', message=header, pcm_bytes=len(pcm), pcm_sha256=hashlib.sha256(pcm).hexdigest()[:16])
            return row
        message = json.loads(data)
        if isinstance(message.get('image_data'), str):
            raw = message['image_data']
            message = {**message, 'image_data': f'<base64 {len(raw)} 字符, sha256={hashlib.sha256(raw.encode()).hexdigest()[:16]}>'}
            extra = ((message.get('models') or {}).get('vsr') or {}).get('extra_inputs')
            if isinstance(extra, dict) and extra.get('hq_first_frame_path') == raw:      # 同一张图，不再整段写一遍
                message = {**message, 'models': {**message['models'], 'vsr': {**message['models']['vsr'], 'extra_inputs': {**extra, 'hq_first_frame_path': '<同 image_data>'}}}}
        row.update(kind='text', message=message)
        return row

    # ---- 连接与收片 --------------------------------------------------------------
    async def connect(self):
        if self._connect is None:
            from websockets.asyncio.client import connect
            self._connect = lambda url: connect(url, max_size=MAX_MEDIA_BYTES, compression=None, proxy=None, ping_timeout=None)
        self._ctx = self._connect(self.url)
        self.ws = await self._ctx.__aenter__()
        log.info('h3.connect url=%s window_s=%.2f payload_bytes=%d', self.url, self.window_s, len(self._payload))
        try:
            start_prompt = json.loads(self._payload).get('prompt', '')
            if start_prompt:
                log.info('h3.start.prompt prompt=%s', start_prompt)
        except Exception:
            pass
        await self._send(self._payload)
        self._session_requested = True
        self._tasks.append(asyncio.create_task(self._reader()))

    async def _reader(self):
        pending = None
        try:
            async for message in self.ws:
                if isinstance(message, bytes):
                    if pending is None:
                        raise H3Error('protocol', 'binary 缺少对应的媒体元数据')
                    event, pending = pending, None
                    await self._on_media(event, message)
                    continue
                event = json.loads(message)
                if not isinstance(event, dict):
                    raise H3Error('protocol', '服务端 JSON 消息必须是对象')
                if pending is not None:
                    raise H3Error('protocol', '媒体元数据后必须紧跟完整 binary')
                kind = event.get('type')
                if self.session_id is not None and event.get('session_id', self.session_id) != self.session_id:
                    raise H3Error('protocol', '收到其他会话的消息')
                if kind == 'error':
                    raise H3Error(event.get('code', 'error'), event.get('message', ''), event.get('details'))
                if kind == 'video.start':
                    if self.session_id is not None or not isinstance(event.get('session_id'), str):
                        raise H3Error('protocol', '重复 video.start 或缺少会话 ID')
                    flow = (event.get('config') or {}).get('flow_control') or {}
                    if flow.get('version') != 1:
                        raise H3Error('protocol', '服务端必须提供需求窗口协议 version=1')
                    self.max_window_s = float(flow['max_window_s'])
                    if self.max_window_s <= 0:
                        raise H3Error('protocol', '服务端返回了无效的 max_window_s')
                    if self.window_s > self.max_window_s:
                        log.warning('h3.window_clamped requested=%.2f max_window_s=%.2f', self.window_s, self.max_window_s)
                        self.window_s = self.max_window_s
                    self.session_id = event['session_id']
                    self.config = event.get('config') or {}
                    log.info('h3.video.start session_id=%s max_window_s=%.2f window_s=%.2f',
                             self.session_id, self.max_window_s, self.window_s)
                    if not self._stopping:
                        self._flow_task = asyncio.create_task(self._report_flow())
                        self._tasks.append(self._flow_task)
                    self.started.set()
                elif kind in ('input.ready', 'input.credit'):
                    self._credit = max(self._credit, event['allowed_until_sample'])
                    req = event.get('required_until_sample')
                    if type(req) is int and req >= 0:
                        self.required_until_sample = req if self.required_until_sample is None else max(self.required_until_sample, req)
                    if kind == 'input.ready':
                        for k in ('audio_lookahead_s', 'audio_lookahead_tokens', 'audio_lookahead_chunks', 'audio_context_s'):
                            if event.get(k) is not None:
                                self.audio_lookahead[k] = event[k]
                        req_s = f'{self.required_until_sample / self.audio_rate:.2f}' if self.required_until_sample is not None else 'none'
                        log.info('h3.input.ready session_id=%s allowed_s=%.2f required_s=%s lookahead=%s',
                                 self.session_id, self._credit / self.audio_rate, req_s, self.audio_lookahead)
                        self._input_ready.set()
                    self._credit_changed.set()
                elif kind == 'video.chunk_metadata':
                    if event.get('input_committed_until_sample') is not None:
                        self.input_committed_until_sample = event['input_committed_until_sample']
                elif kind == 'prompt.received':
                    log.info('h3.prompt.received session_id=%s event_id=%s prompt=%s',
                             self.session_id, event.get('event_id'), event.get('prompt', ''))
                elif kind == 'prompt.applied':
                    self.applied.append(event)
                    log.info('h3.prompt.applied session_id=%s event_id=%s chunk=%s from_sample=%s effective_at_s=%s prompt=%s',
                             self.session_id, event.get('event_id'), event.get('chunk_index'),
                             event.get('from_sample'), event.get('effective_at_s'), event.get('prompt', ''))
                elif kind == 'prompt.rejected':
                    log.warning('h3.prompt.rejected session_id=%s event_id=%s code=%s message=%s prompt=%s',
                                self.session_id, event.get('event_id'), event.get('code'),
                                event.get('message'), event.get('prompt', ''))
                elif kind == 'session.done':
                    log.info('h3.session.done session_id=%s reason=%s stopping=%s',
                             self.session_id, event.get('reason'), self._stopping)
                    self.done.set()
                    await self._emit(event)
                    if not self._stopping and event.get('reason') != 'stop':
                        raise H3Error('session_done', f"会话异常结束：{event.get('reason')}")
                    return
                if kind in ('video.init', 'video.fragment'):
                    if self.session_id is None:
                        raise H3Error('protocol', '媒体先于 video.start')
                    pending = event
                    continue
                await self._emit(event)
            raise H3Error('closed', '连接在 session.done 前关闭，流可能不完整')
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            log.warning('h3.reader.error session_id=%s stopping=%s err=%r', self.session_id, self._stopping, exc)
            self.error = exc
            raise
        finally:
            self.done.set()
            self._credit_changed.set()
            self._input_ready.set()

    async def _on_media(self, event, data):
        if event['type'] == 'video.init':
            if self.init_segment is not None:
                raise H3Error('protocol', '重复媒体初始化段')
            self.init_segment = data
            self.mime_type = event.get('mime_type')
            self._last_frag_at = self.clock()
            log.info('h3.video.init session_id=%s mime=%s bytes=%d', self.session_id, self.mime_type, len(data))
        else:
            if self.init_segment is None or event.get('sequence') != self._sequence:
                raise H3Error('protocol', '媒体缺少初始化段或分片序号不连续')
            span = event.get('video_span') or event.get('audio_span')
            if span is None:
                raise H3Error('protocol', '媒体缺少时间范围')
            end = (span['offset'] + span['duration']) * span['time_base'][0] / span['time_base'][1]
            if not math.isfinite(end) or end < self.received_until_s - 1e-6:
                raise H3Error('protocol', '媒体时间范围无效或倒退')
            now = self.clock()
            gap_s = now - self._last_frag_at if self._last_frag_at else 0.0
            self._last_frag_at = now
            self.received_until_s = end
            seq = self._sequence
            self._sequence += 1
            if seq == 0 or end - self._last_frag_log_s >= 5.0 or gap_s >= 1.5:
                self._last_frag_log_s = end
                log.info('h3.fragment session_id=%s seq=%d end_s=%.2f gap_ms=%d bytes=%d played_s=%.2f sent_s=%.2f committed_s=%.2f credit_s=%.2f',
                         self.session_id, seq, end, int(gap_s * 1000), len(data),
                         self._consumed_s, self._samples / self.audio_rate,
                         self.input_committed_until_sample / self.audio_rate, self._credit / self.audio_rate)
            event = {**event, 'end_s': end}
        cb = self.on_media
        if cb:
            await cb(event, data)

    async def _emit(self, event):
        cb = self.on_event
        if cb:
            await cb(event)

    # ---- 流控：收到进度立即同步并保底每 100 ms 汇报消费 ----------------------------
    def update_consumption(self, consumed_s, buffered_s, paused=False):
        """调用方按实际交付进度更新：消费不倒退、不越过已收媒体末尾；缓冲从消费位置起连续。"""
        prev_consumed, prev_paused = self._consumed_s, self._paused
        consumed = max(self._consumed_s, min(float(consumed_s), self.received_until_s))
        self._consumed_s = consumed
        self._buffered_s = max(consumed, min(float(buffered_s), self.received_until_s))
        self._paused = bool(paused)
        if consumed > prev_consumed + 1e-4 or self._paused != prev_paused:
            self._flow_trigger.set()

    async def _report_flow(self):
        try:
            while not self.done.is_set() and not self._stopping:
                sent_at = self.clock()
                self._flow_trigger.clear()
                await self._send(json.dumps({
                    'type': 'session.flow.update', 'session_id': self.session_id, 'update_id': self._update_id,
                    'consumed_until_s': self._consumed_s, 'buffered_until_s': self._buffered_s,
                    'desired_until_s': self._consumed_s + self.window_s, 'paused': self._paused}))
                self._update_id += 1
                try:
                    await asyncio.wait_for(self._flow_trigger.wait(), 0.1)
                except asyncio.TimeoutError:
                    continue
                gap = 0.025 - (self.clock() - sent_at)
                if gap > 0:
                    await asyncio.sleep(gap)
        except asyncio.CancelledError:
            raise
        except Exception:
            return    # 连接断开由收片循环判定

    # ---- 输入 ---------------------------------------------------------------------
    @property
    def samples_sent(self):
        return self._samples

    async def wait_input_ready(self, timeout=None):
        await asyncio.wait_for(self._input_ready.wait(), timeout)
        if self.error:
            raise self.error

    async def wait_credit(self, samples):
        while True:
            if self.done.is_set() or self.closed:
                raise self.error or H3Error('closed', '会话已结束，取消 PCM 上传')
            if self._samples + samples <= self._credit:
                return
            self._credit_changed.clear()
            await self._credit_changed.wait()

    async def append_audio(self, pcm, prompt_updates=()):
        """发送一个 ≤100 ms 的原 PCM 包；额度不足时等待（只等额度，不等视频）。返回包的首个采样位置。"""
        if self._input_ended:
            raise H3Error('input_ended', 'audio.end 后不能继续上传')
        if not pcm or len(pcm) % self.frame_bytes or len(pcm) // self.frame_bytes > self.packet_samples:
            raise ValueError('PCM 包必须包含完整采样帧且不超过 100 ms')
        samples = len(pcm) // self.frame_bytes
        stop = self._samples + samples
        updates = []
        for position, prompt in prompt_updates:
            if type(position) is not int or not self._samples <= position < stop or not prompt.strip():
                raise ValueError('附带 prompt 必须非空，起点必须在当前音频包内')
            updates.append({'from_sample': position, 'prompt': prompt})
        while stop > self._credit:
            if self.done.is_set() or self.closed:
                raise self.error or H3Error('closed', '会话已结束，取消 PCM 上传')
            self._credit_changed.clear()
            await self._credit_changed.wait()
        header = {'type': 'audio.append', 'start_sample': self._samples}
        if updates:
            header['prompt_updates'] = updates
            for item in updates:
                log.info('h3.prompt_update session_id=%s start_sample=%d from_sample=%d from_s=%.3f pcm_bytes=%d prompt=%s',
                         self.session_id, self._samples, item['from_sample'],
                         item['from_sample'] / self.audio_rate, len(pcm), item['prompt'])
        meta = json.dumps(header, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        await self._send(struct.pack('<I', len(meta)) + meta + pcm)
        start, self._samples = self._samples, stop
        return start

    async def end_audio(self):
        if self._input_ended or self.ws is None or not self.started.is_set() or self.done.is_set():
            return
        self._input_ended = True
        await self._send(json.dumps({'type': 'audio.end', 'sample_count': self._samples}))

    async def stop(self):
        if self.ws is None or self.done.is_set() or self._stopping:
            return
        if not self._session_requested and not self.started.is_set():
            return
        self._stopping = True
        if self._flow_task is not None and not self._flow_task.done():
            self._flow_task.cancel()
        log.info('h3.stop.send session_id=%s started=%s samples_sent=%d',
                 self.session_id, self.started.is_set(), self._samples)
        await self._send(json.dumps({'type': 'session.stop'}))

    async def shutdown(self, timeout=5.0):
        """优雅释放 H3 会话：丢弃在途尾片、停流控、发 session.stop、等 session.done 后再断连。"""
        task = getattr(self, '_shutdown_task', None)
        if task is None:
            task = asyncio.ensure_future(self._shutdown_impl(timeout))
            self._shutdown_task = task
        await asyncio.shield(task)

    async def _shutdown_impl(self, timeout=5.0):
        self.on_media = None
        self.on_event = None
        t0 = self.clock()
        waited = False
        if self.ws is not None and not self.done.is_set() and (self._session_requested or self.started.is_set()):
            waited = True
            try:
                await asyncio.wait_for(self.stop(), min(1.5, timeout))
                await asyncio.wait_for(self.done.wait(), timeout)
            except Exception as exc:
                log.warning('h3.shutdown.wait_failed session_id=%s err=%r', self.session_id, exc)
        done_before_close = self.done.is_set()
        await self.close()
        if waited:
            log.info('h3.shutdown.done session_id=%s confirmed=%s wait_ms=%d',
                     self.session_id, done_before_close, int((self.clock() - t0) * 1000))

    async def wait_done(self, timeout=None):
        await asyncio.wait_for(self.done.wait(), timeout)
        if self.error and not isinstance(self.error, asyncio.CancelledError):
            raise self.error

    async def close(self):
        self.closed = True
        self._stopping = True
        self.on_media = None
        self.on_event = None
        for task in self._tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self._flow_task = None
        ctx, self._ctx = getattr(self, '_ctx', None), None
        self.ws = None
        if ctx is not None:
            try:
                await ctx.__aexit__(None, None, None)
            except Exception:
                pass
        self.done.set()
        self._credit_changed.set()
        self._input_ready.set()
