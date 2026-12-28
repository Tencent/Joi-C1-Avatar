import asyncio
from collections import deque
from contextlib import aclosing, suppress
import json
import logging
import math
import re
import uuid

from .deepseek import ROUTER, SPEAKER, partial_say, route_prefix, validate_route
from .h3_prompt import compose
from .voice import AudioPipe, FRAME_BYTES


log = logging.getLogger(__name__)
SAMPLE_RATE = 24000
BLOCK = 17000
STRONG_PUNCT = re.compile(r'[^。！？!?\n]*[。！？!?\n]+')
CLAUSE_PUNCT = re.compile(r'[^，,；;：:。！？!?\n]*[，,；;：:。！？!?\n]+')


def block_of(sample):
    return (sample + BLOCK // 2 - 1) // BLOCK


def split_chunks(text, *, first_chunk):
    """流式切句：首段遇到逗号/分号且 >=4 字即送 TTS 降低首字延迟；后续按句末标点或超长子句切分。"""
    chunks, offset = [], 0
    while offset < len(text):
        rest = text[offset:]
        if first_chunk and not chunks:
            m = CLAUSE_PUNCT.match(rest)
            if not m:
                break
            seg = m.group()
            if seg[-1] in '，,；;：:' and len(seg.strip()) < 4:
                m = STRONG_PUNCT.match(rest)
                if not m:
                    break
                seg = m.group()
        else:
            m = STRONG_PUNCT.match(rest)
            if m:
                seg = m.group()
            else:
                cm = CLAUSE_PUNCT.match(rest)
                if not cm or len(cm.group().strip()) < 18:
                    break
                seg = cm.group()
        offset += len(seg)
        if seg.strip():
            chunks.append(seg)
    return chunks, offset


class Dialog:
    def __init__(self, owner, send, ds, store, endpoint, h3, base_prompt, *, persona='', audio_lead_s=0.8, stall_release_s=0.5):
        self.owner, self.send, self.ds, self.store = owner, send, ds, store
        self.endpoint, self.h3, self.base_prompt = endpoint, h3, base_prompt
        self.persona = persona.strip()
        self.audio_lead_s = max(0.2, float(audio_lead_s))
        self.stall_release_s = max(0.05, float(stall_release_s))
        self.history = deque(maxlen=16)
        self.current = None
        self.pipe = None
        self.epoch = 0
        self.played = 0.0
        self.last_block = 0
        self.motion = ''
        self.owned_jobs = set()
        self.task_snapshot = None
        self.pending_pcm = bytearray()
        self.not_before = 0.0
        self.let_play_until = 0.0
        self._speech_ready = asyncio.Event()
        self._turn_t0 = 0.0
        self._turn_first_speech_logged = False

    async def interrupt(self):
        self.epoch += 1
        # The in-flight WS send can't be retracted. Stop feeding future packets.
        active = self.current
        self.pipe = self.current = None
        if active and not active.done():
            active.cancel()
            await self.send('turn.interrupted')

    def launch(self, *, audio=None, text=None, notice=None):
        self.epoch += 1
        job = asyncio.create_task(self.run_turn(self.epoch, audio=audio, text=text, notice=notice))
        self.current = job
        self.owned_jobs.add(job)
        job.add_done_callback(self.owned_jobs.discard)

    async def mic(self, data):
        if len(data) > 8192 or len(data) % 2:
            raise ValueError('无效的麦克风 PCM 帧')
        self.pending_pcm.extend(data)
        while len(self.pending_pcm) >= FRAME_BYTES:
            frame = bytes(self.pending_pcm[:FRAME_BYTES])
            del self.pending_pcm[:FRAME_BYTES]
            event, pcm = self.endpoint.push(frame, interrupt=self.current is not None)
            if event == 'start':
                log.info('vad.speech_start active=%s played_s=%.2f', self.current is not None, self.played)
                await self.interrupt()
                await self.send('input.speech_started')
            elif event == 'end':
                log.info('vad.speech_end audio_ms=%d', len(pcm) // 32)
                self.launch(audio=pcm)

    def flow(self, consumed, buffered, paused):
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (consumed, buffered)):
            return
        self.played = max(self.played, min(float(consumed), self.h3.received_until_s))
        self.h3.update_consumption(self.played, buffered, paused)

    def _silence_cap_s(self, extra_lead_s=0.0):
        window_s = float(getattr(self.h3, 'window_s', 1.2))
        committed_s = self.h3.input_committed_until_sample / SAMPLE_RATE
        base = max(
            self.played + window_s + self.audio_lead_s,
            self.h3.received_until_s + self.audio_lead_s,
            committed_s + 0.5 if committed_s > 0 else 0.0,
        )
        return base + extra_lead_s

    async def feed(self):
        await self.h3.wait_input_ready(180)
        await self.send('audio.ready')
        loop = asyncio.get_running_loop()
        clock = loop.time()
        size = self.h3.packet_samples * 2
        silence = bytes(size)
        idle = True
        extra_lead_s = 0.0
        last_received = self.h3.received_until_s
        decay_mark = last_received
        throttle_since = None
        while not self.h3.done.is_set():
            now = loop.time()
            if self.h3.received_until_s > last_received + 1e-4:
                last_received = self.h3.received_until_s
                throttle_since = None
                if extra_lead_s > 0.0 and last_received - decay_mark >= 1.5:
                    extra_lead_s = max(0.0, round(extra_lead_s - 0.2, 2))
                    decay_mark = last_received
                elif extra_lead_s == 0.0:
                    decay_mark = last_received
            pipe = self.pipe
            has_speech = bool(pipe and pipe.has_data)
            if not has_speech:
                idle = True
                # 本轮语音刚送完、H3 尚未吐出尾段视频时禁止节流，避免 wait_played() 等尾片死锁。
                flushing_speech = bool(
                    pipe and pipe.end_sample is not None
                    and self.h3.received_until_s < pipe.end_sample / SAMPLE_RATE
                )
                cap_s = self._silence_cap_s(extra_lead_s)
                sent_s = self.h3.samples_sent / SAMPLE_RATE
                if not flushing_speech and sent_s >= cap_s:
                    if throttle_since is None:
                        throttle_since = now
                    wait_limit = self.stall_release_s * 3 if self.h3.received_until_s < 1.0 else self.stall_release_s
                    if now - throttle_since >= wait_limit:
                        # H3 超过 wait_limit 未推进分片，自动放宽超前余量防死锁
                        extra_lead_s = min(extra_lead_s + 0.4, 2.0)
                        decay_mark = self.h3.received_until_s
                        throttle_since = None
                        log.info('feed.silence_stall_release sent_s=%.2f received_s=%.2f played_s=%.2f cap_s=%.2f extra_lead_s=%.2f',
                                 sent_s, self.h3.received_until_s, self.played, cap_s, extra_lead_s)
                    else:
                        self._speech_ready.clear()
                        with suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(self._speech_ready.wait(), 0.025)
                        clock = max(clock, loop.time())
                        continue
                else:
                    throttle_since = None
                delay = clock - loop.time()
                if delay > 0:
                    self._speech_ready.clear()
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._speech_ready.wait(), delay)
                    pipe = self.pipe
                    has_speech = bool(pipe and pipe.has_data)
                    if not has_speech and loop.time() < clock:
                        continue
            else:
                throttle_since = None
                if not idle:
                    delay = clock - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)
            await asyncio.wait_for(self.h3.wait_credit(self.h3.packet_samples), 30)
            pipe = self.pipe
            if pipe and pipe.has_data and not pipe.eof and pipe.buffered_bytes() < size:
                # 流式 TTS 尚未凑齐完整一包时短暂合并，避免在语流中间补零静音造成卡顿
                pipe.ready.clear()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(pipe.ready.wait(), 0.02)
            start = self.h3.samples_sent
            pcm = pipe.packet(size) if pipe else b''
            desired = pipe.motion if pipe and (pcm or pipe.end_sample is not None) else ''
            updates = ()
            # Only one condition per generated block, and only at uncommitted samples.
            pos = max(start, self.h3.input_committed_until_sample, self.last_block * BLOCK + BLOCK // 2 + 1)
            if desired != self.motion and pos < start + size // 2:
                updates = [(pos, compose(self.base_prompt, desired))]
            if pipe and pcm:
                pipe.in_flight = True
            payload = pcm.ljust(size, b'\x00') if pcm else silence
            await self.h3.append_audio(payload, updates)
            if updates:
                self.last_block, self.motion = block_of(pos), desired
            if pipe and pcm:
                if not self._turn_first_speech_logged and self._turn_t0:
                    self._turn_first_speech_logged = True
                    start_s = start / SAMPLE_RATE
                    log.info('feed.first_speech epoch=%d ms=%d start_s=%.2f played_s=%.2f received_s=%.2f lead_s=%.2f',
                             self.epoch, int((loop.time() - self._turn_t0) * 1000),
                             start_s, self.played, self.h3.received_until_s, start_s - self.played)
                pipe.end_sample = start + len(pcm) // 2
                self.let_play_until = pipe.end_sample / SAMPLE_RATE
                pipe.in_flight = False
            step_s = len(payload) / 2 / SAMPLE_RATE
            now = loop.time()
            woke_from_idle = bool(pcm) and idle
            idle = not bool(pcm)
            clock = (now + step_s) if (woke_from_idle and now < clock) else max(clock + step_s, now)
        await self.h3.wait_done()

    async def tick(self):
        while True:
            tasks = self.store.list(self.owner)
            if tasks != self.task_snapshot:
                await self.send('tasks', items=tasks)
                self.task_snapshot = tasks
            if (self.h3.init_segment is not None and self.current is None and not self.endpoint.speaking and not self.endpoint.voiced
                    and self.played >= self.let_play_until
                    and asyncio.get_running_loop().time() >= self.not_before):
                if notice := self.store.next_notice(self.owner):
                    self.launch(notice=notice)
            await asyncio.sleep(0.18)

    async def run_turn(self, epoch, *, audio, text, notice):
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        self._turn_t0 = t0
        self._turn_first_speech_logged = False
        source = 'notice' if notice else ('voice' if audio is not None else 'text')
        log.info('turn.start epoch=%d source=%s played_s=%.2f received_s=%.2f sent_s=%.2f',
                 epoch, source, self.played, self.h3.received_until_s, self.h3.samples_sent / SAMPLE_RATE)
        pipe = AudioPipe(on_ready=self._speech_ready.set)
        tts_pcm_bytes = 0
        tts_first_pcm = False

        async def on_tts_pcm(chunk):
            nonlocal tts_pcm_bytes, tts_first_pcm
            if not tts_first_pcm:
                tts_first_pcm = True
                log.info('tts.first_pcm epoch=%d ms=%d bytes=%d', epoch, int((loop.time() - t0) * 1000), len(chunk))
            tts_pcm_bytes += len(chunk)
            await pipe.put(chunk)

        async def say_stream():
            if notice:
                if hasattr(self.ds, 'warm_tts'):
                    self.ds.warm_tts()
                payload = {'external_event': notice, 'history': list(self.history)[-6:]}
                async for part in self.generate(SPEAKER, payload, pipe, route=False, preview=True):
                    yield part
                return
            if audio is not None:
                user_text = await self.ds.asr(audio)
                log.info('asr.done epoch=%d ms=%d chars=%d', epoch, int((loop.time() - t0) * 1000), len(user_text))
            else:
                user_text = text
            if not user_text:
                return
            user_text = user_text[:6000]
            self.history.append({'role': 'user', 'text': user_text})
            await self.send('user.text', text=user_text)
            if hasattr(self.ds, 'warm_tts'):
                self.ds.warm_tts()
            payload = {'user': user_text, 'history': list(self.history)[:-1], 'tasks': [
                       {k: row[k] for k in ('id', 'request', 'status')} for row in self.store.list(self.owner, 10)],
                       'dsh_available': self.store.runner is not None}
            async for part in self.generate(ROUTER, payload, pipe, route=True):
                yield part

        spoken, tts_texts = [], asyncio.Queue(maxsize=12)
        tts = None
        async def texts():
            while (item := await tts_texts.get()) is not None:
                yield item

        try:
            self.pipe = pipe
            async for part in say_stream():
                if tts is None:
                    log.info('llm.first_chunk epoch=%d ms=%d chars=%d', epoch, int((loop.time() - t0) * 1000), len(part))
                    tts = asyncio.create_task(self.ds.tts(texts(), on_tts_pcm))
                if tts.done():
                    await tts
                    raise RuntimeError('TTS 提前关闭')
                spoken.append(part)
                await asyncio.wait_for(tts_texts.put(part), 8)
                await self.send('assistant.text', text=part, notice=bool(notice))
            if tts is not None:
                await asyncio.wait_for(tts_texts.put(None), 8)
                await asyncio.wait_for(tts, 60)
                pipe.finish()
                log.info('tts.done epoch=%d ms=%d chunks=%d pcm_bytes=%d',
                         epoch, int((loop.time() - t0) * 1000), len(spoken), tts_pcm_bytes)
                # Observe playthrough of the actual speech samples, not TTS EOF.
                async def wait_played():
                    while not (pipe.end_sample is not None and not pipe.in_flight and not pipe.pending and pipe.data.empty()
                               and self.played >= pipe.end_sample / SAMPLE_RATE):
                        await asyncio.sleep(0.05)
                await asyncio.wait_for(wait_played(), 60)
                log.info('turn.played epoch=%d ms=%d end_s=%.2f played_s=%.2f',
                         epoch, int((loop.time() - t0) * 1000),
                         (pipe.end_sample or 0) / SAMPLE_RATE, self.played)
                if notice:
                    self.store.acknowledge(self.owner, notice)
                self.history.append({'role': 'assistant', 'text': ''.join(spoken)})
            elif notice:
                self.not_before = asyncio.get_running_loop().time() + 15
            await self.send('turn.done')
        except asyncio.CancelledError:
            log.info('turn.interrupted epoch=%d ms=%d', epoch, int((loop.time() - t0) * 1000))
            raise
        except Exception:
            log.exception('对话轮失败 epoch=%d ms=%d played_s=%.2f received_s=%.2f sent_s=%.2f',
                          epoch, int((loop.time() - t0) * 1000),
                          self.played, self.h3.received_until_s, self.h3.samples_sent / SAMPLE_RATE)
            if notice:
                self.not_before = asyncio.get_running_loop().time() + 15
            await self.send('turn.error', message='本轮处理失败，请重试。')
        finally:
            pipe.finish()
            if tts is not None and not tts.done():
                tts.cancel()
                await asyncio.gather(tts, return_exceptions=True)
            if tts is None and hasattr(self.ds, 'discard_warm_tts'):
                with suppress(Exception):
                    await self.ds.discard_warm_tts()
            if self.epoch == epoch:
                self.pipe = self.current = None

    async def generate(self, system, payload, pipe, *, route, preview=True):
        markup, sent = '', 0
        intent, route_end, early_route = None, 0, False
        if self.persona:
            system += ('\n\n## 数字人人设\n以下人设用于身份、背景和表达风格；不改变前面的路由、工具和输出格式规则。\n\n'
                       + self.persona)
        async with aclosing(self.ds.chat(system, payload)) as stream:
            async for chunk in stream:
                markup += chunk
                if len(markup) > 12_000:
                    raise ValueError('LLM 输出超限')
                if route and not route_end:
                    prefix, route_end = route_prefix(markup)
                    if route_end:
                        intent = validate_route(prefix)
                        early = bool(intent['kind'] in ('silent', 'task')
                                     or intent.get('search') or intent.get('memory'))
                        if self._turn_t0:
                            log.info('llm.route epoch=%d ms=%d kind=%s search=%s memory=%s early=%s',
                                     self.epoch, int((asyncio.get_running_loop().time() - self._turn_t0) * 1000),
                                     intent['kind'], bool(intent.get('search')), bool(intent.get('memory')), early)
                        if early:
                            early_route = True
                            break
                if not preview or (route and not intent):
                    continue
                reply_prefix = markup[route_end:] if route else markup
                motion = re.match(r'^\s*[,{]?\s*"motion"\s*:\s*("(?:[^"\\]|\\.)*")', reply_prefix)
                if motion:
                    pipe.motion = json.loads(motion[1])[:75]
                text = partial_say(reply_prefix)
                parts, consumed = split_chunks(text[sent:], first_chunk=(sent == 0))
                for part in parts:
                    yield part
                sent += consumed
        if route and early_route:
            if intent['kind'] == 'silent':
                return
            if intent['kind'] == 'task':
                details = intent['task']
                try:
                    receipt = self.store.action(self.owner, details, uuid.uuid4().hex)
                except ValueError as exc:
                    yield str(exc) + '。'
                    return
                # This confirms the local queue receipt, not that DSH has started.
                if details['op'] == 'create':
                    yield '好，任务已提交。'
                elif details['op'] == 'update':
                    yield '好，修改已提交。'
                elif details['op'] == 'cancel':
                    yield '好，任务已取消。'
                else:
                    async for part in self.generate(SPEAKER, {**payload, 'task_status': receipt}, pipe, route=False, preview=True):
                        yield part
                return
            results = {}
            if query := intent['search']:
                yield '我去查一下。'
                try:
                    results['search'] = await asyncio.wait_for(self.ds.search(query), 10)
                except Exception:
                    results['search'] = {'error': '暂时无法搜索'}
            if query := intent['memory']:
                results['memory'] = self.store.memory(self.owner, query)
            if results:
                async for part in self.generate(SPEAKER, {**payload, 'resolved': results}, pipe, route=False, preview=True):
                    yield part
                return
        answer = json.loads(markup)
        if not isinstance(answer, dict) or not isinstance(answer.get('say'), str) or not isinstance(answer.get('motion', ''), str):
            raise ValueError('LLM 回复格式无效')
        if route:
            if not route_end or validate_route(answer.get('route')) != intent:
                raise ValueError('不一致的 LLM 路由')
        pipe.motion = answer.get('motion', '')[:75]
        if text := answer['say'][sent:].strip():
            yield text

    async def run(self, receive, *, on_release=None):
        workers = [asyncio.create_task(work) for work in (self.feed(), self.tick(), receive())]
        try:
            done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
            for job in done:
                job.result()
        finally:
            if on_release is not None:
                on_release()
            for job in (*workers, *self.owned_jobs):
                job.cancel()
            await asyncio.gather(*workers, *self.owned_jobs, return_exceptions=True)
            if hasattr(self.h3, 'shutdown'):
                await self.h3.shutdown()
            else:
                with suppress(Exception):
                    await asyncio.wait_for(self.h3.stop(), 1)
                await self.h3.close()