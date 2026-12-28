import asyncio
from contextlib import aclosing, suppress
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import wave
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from avatar_lite.app import create_app, load_deepseek_key
from avatar_lite.deepseek import DeepSeek, ROUTER, SPEAKER, partial_say, route_prefix
from avatar_lite.dialog import Dialog, split_chunks
from avatar_lite.dsh_bridge import DshAvatar
from avatar_lite.h3_session import H3Session
from avatar_lite.tasks import Store, artifact_path
from avatar_lite.voice import AudioPipe, Endpoint, FRAME_BYTES, wav_bytes


class VAD:
    def reset(self):
        pass

    def __call__(self, pcm):
        return float(bool(pcm[0]))


class FakeH3:
    packet_samples = 2400
    input_committed_until_sample = 0
    init_segment = b'init'
    received_until_s = 120.0

    def __init__(self, media=None):
        self.done = asyncio.Event()
        self.samples_sent = 0
        self.packets = asyncio.Queue()
        self.credit = asyncio.Event()
        self.credit.set()
        self.media = media

    async def connect(self):
        if self.media:
            await self.media({'type': 'video.init', 'mime_type': 'video/mp4'}, self.init_segment)

    async def wait_input_ready(self, timeout):
        pass

    async def wait_credit(self, samples):
        await self.credit.wait()

    async def append_audio(self, pcm, updates):
        self.packets.put_nowait((self.samples_sent, pcm))
        self.samples_sent += len(pcm) // 2

    def update_consumption(self, consumed, buffered, paused):
        pass

    async def wait_done(self):
        pass

    async def end_audio(self):
        pass

    async def stop(self):
        pass

    async def close(self):
        self.done.set()


class BridgeH3:
    """Fake H3 for the DSH bridge: always ready and takes PCM into a recording."""

    packet_samples = 2400
    input_committed_until_sample = 0
    init_segment = b'init'
    received_until_s = 120.0

    def __init__(self, media=None):
        self.done = asyncio.Event()
        self.samples_sent = 0
        self.packets = []
        self.prompt_updates = []
        self.media = media

    async def connect(self):
        pass

    async def wait_input_ready(self, timeout):
        pass

    async def wait_credit(self, samples):
        pass

    async def append_audio(self, pcm, updates=()):
        self.packets.append(pcm)
        if updates:
            self.prompt_updates.extend(updates)
        self.samples_sent += len(pcm) // 2

    def update_consumption(self, consumed, buffered, paused):
        pass

    async def wait_done(self):
        await self.done.wait()

    async def stop(self):
        pass

    async def close(self):
        self.done.set()


class FakeEndpoint:
    def __init__(self):
        self.calls = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def push(self, frame):
        self.calls += 1
        if self.calls == 1:
            return 'start', None
        if self.calls == 2:
            return 'end', b'pcm-frame'
        return None, None


class FakeDeepSeek:
    def __init__(self):
        self.calls = []
        self.pcm = asyncio.Event()

    async def asr(self, audio):
        return '你好'

    async def chat(self, prompt, payload):
        self.calls.append((prompt, payload))
        if prompt.startswith(SPEAKER):
            answer = {'motion': '', 'say': '这是结果。'}
        else:
            action = payload['user']
            route = {'kind': 'answer'}
            if action == '搜索':
                route |= {'search': '开门时间', 'memory': '伦敦'}
            if action == '回忆':
                route |= {'memory': '伦敦'}
            if action == '地图':
                route = {'kind': 'task', 'task': {'op': 'create', 'request': '地图'}}
            if action == '沉默':
                route = {'kind': 'silent'}
            answer = {'route': route, 'motion': '点头', 'say': '你好。今天很好！'}
        text = json.dumps(answer, ensure_ascii=False)
        for chunk in text:
            yield chunk

    async def search(self, query):
        return [query]

    async def complete_json(self, system, messages, *, max_tokens=700):
        self.calls.append(('complete_json', messages))
        text = messages[-1]['content'] if messages else ''
        if '任务' in text:
            return {'kind': 'task', 'ack': '好的，我看看。', 'query': '完成任务', 'motion': '点头'}
        return {'kind': 'chat', 'say': '你好呀。', 'motion': '微笑'}

    async def summary_motion(self, text, persona=''):
        return '简短摘要。', '点头'

    async def tts(self, texts, feed):
        async for text in texts:
            await feed(b'\x01\x00' * 2400)
            self.pcm.set()


def event_until(ws, kind):
    for _ in range(25):
        msg = ws.receive_json()
        if msg['type'] == kind:
            return msg
    raise AssertionError(f'missing {kind}')


class ConfigTests(unittest.TestCase):
    def test_h3_session_uses_server_preset_when_model_config_is_omitted(self):
        session = H3Session('ws://example.test/v1/realtime/video', None, b'image', 'prompt')
        payload = json.loads(session._payload)
        self.assertEqual(payload['type'], 'session.start')
        self.assertNotIn('model_path', payload)
        self.assertEqual(payload['audio_input'], {
            'mode': 'pcm_stream', 'sample_rate': 24000, 'channels': 1, 'format': 's16le',
        })
        self.assertEqual(payload['image_data'], 'aW1hZ2U=')

    def test_h3_session_passes_explicit_model_config_through(self):
        model = {'pipeline': 'MiniMaxH3_AR_Ref2VA_VSR',
                 'models': {'h3': {'model': {'model_path': '/models/h3'}}}}
        session = H3Session('ws://example.test/v1/realtime/video', model, b'image', 'prompt')
        payload = json.loads(session._payload)
        self.assertEqual(payload['pipeline'], model['pipeline'])
        self.assertEqual(payload['models'], model['models'])

    def test_h3_session_rejects_non_object_model_config(self):
        with self.assertRaisesRegex(ValueError, 'JSON 对象'):
            H3Session('ws://example.test/v1/realtime/video', [], b'image', 'prompt')

    def test_deepseek_key_file_takes_priority_and_is_private(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'env-key'}):
            path = Path(tmp) / '.deepseek_api_key'
            with patch('avatar_lite.app.DEEPSEEK_KEY_FILE', path):
                self.assertEqual(load_deepseek_key(), 'env-key')
                path.write_text('file-key\n', encoding='utf-8')
                path.chmod(0o600)
                self.assertEqual(load_deepseek_key(), 'file-key')
                path.chmod(0o644)
                with self.assertRaisesRegex(ValueError, 'chmod 600'):
                    load_deepseek_key()


class AudioTests(unittest.TestCase):
    def test_endpoint_and_wav(self):
        vad = Endpoint(VAD(), silence_ms=192)
        talk, silence = b'\x01' * FRAME_BYTES, bytes(FRAME_BYTES)
        self.assertEqual([vad.push(talk)[0] for _ in range(3)], [None, None, 'start'])
        outputs = [vad.push(silence) for _ in range(6)]
        self.assertEqual(outputs[-1][0], 'end')
        with wave.open(io.BytesIO(wav_bytes(outputs[-1][1]))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()),
                             (16000, 1, 2, 8 * 512))
        self.assertFalse(vad.speaking)

    def test_split_json(self):
        sample = r'{"route":{"kind":"answer"}, "motion":"看镜头", "say":"你\u597d。末尾'
        route, end = route_prefix(sample)
        self.assertEqual(route, {'kind': 'answer'})
        self.assertEqual(partial_say(sample[end:]), '你好。末尾')
        self.assertEqual(partial_say(r', "motion":"说出\", \"say\":\"不应该输出"'), '')


class Integration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.completed = asyncio.Event()
        self.resume = []

        async def runner(task, work, _, accepted):
            self.resume.append(task['resume'])
            accepted()
            await self.completed.wait()
            (work / 'route.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
            return {'status': 'success', 'content': '详情', 'summary': ['路线做好了'], 'artifacts': ['route.svg']}

        self.store = Store(self.temp.name, runner)
        self.h3 = FakeH3()
        self.ds = FakeDeepSeek()
        self.events = []

        async def send(kind, **kw):
            self.events.append((kind, kw))

        self.dialog = Dialog('owner', send, self.ds, self.store, Endpoint(VAD()), self.h3, 'base')

    async def asyncTearDown(self):
        await self.dialog.interrupt()
        await asyncio.gather(*self.dialog.owned_jobs, return_exceptions=True)
        await self.store.close()
        self.temp.cleanup()

    async def wait_status(self, task_id, expected):
        async def until():
            while self.store.get('owner', task_id)['status'] != expected:
                await asyncio.sleep(0.01)
        await asyncio.wait_for(until(), 3)

    async def test_routing_chat_search_memory_and_silence(self):
        self.store.remember('owner', '伦敦行程偏好步行')
        async def route(text):
            return [s async for s in self.dialog.generate(ROUTER, {'user': text}, AudioPipe(), route=True)]
        self.assertEqual(await route('你好'), ['你好。', '今天很好！'])
        self.assertEqual(len(self.ds.calls), 1)
        self.assertEqual(await route('沉默'), [])
        self.assertEqual(await route('搜索'), ['我去查一下。', '这是结果。'])
        self.assertEqual(self.ds.calls[-1][1]['resolved'], {'search': ['开门时间'], 'memory': ['伦敦行程偏好步行']})
        self.assertEqual(await route('回忆'), ['这是结果。'])
        self.assertEqual(self.ds.calls[-1][1]['resolved'], {'memory': ['伦敦行程偏好步行']})
        self.assertEqual(self.store.memory('other', '伦敦'), [])

        async def failed_search(query):
            raise httpx.ConnectError('offline')

        self.ds.search = failed_search
        self.assertEqual(await route('搜索'), ['我去查一下。', '这是结果。'])
        self.assertEqual(self.ds.calls[-1][1]['resolved']['search'], {'error': '暂时无法搜索'})

    async def test_search_cue_plays_while_search_waits_and_interrupt_cancels(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def blocked_search(query):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        self.ds.search = blocked_search
        feed = asyncio.create_task(self.dialog.feed())
        try:
            self.dialog.launch(text='搜索')
            turn = self.dialog.current
            await asyncio.wait_for(started.wait(), 2)
            self.assertEqual(len(self.ds.calls), 1)
            while True:
                _, pcm = await asyncio.wait_for(self.h3.packets.get(), 2)
                if any(pcm):
                    break
            self.assertIn(('assistant.text', {'text': '我去查一下。', 'notice': False}), self.events)
            await self.dialog.interrupt()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(turn, 2)
            self.assertTrue(cancelled.is_set())
            self.assertEqual(len(self.ds.calls), 1)
            _, pcm = await asyncio.wait_for(self.h3.packets.get(), 2)
            self.assertFalse(any(pcm))
        finally:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)

    async def test_task_receipt_requires_local_acceptance(self):
        async def first_reply():
            async with aclosing(self.dialog.generate(ROUTER, {'user': '地图'}, AudioPipe(), route=True)) as reply:
                return await anext(reply)

        runner, self.store.runner = self.store.runner, None
        self.assertEqual(await first_reply(), '此部署没有启用 DSH。')
        self.assertEqual(self.store.list('owner'), [])
        self.store.runner = runner
        self.assertEqual(await first_reply(), '好，任务已提交。')
        self.assertEqual(self.store.list('owner')[0]['status'], 'queued')

    async def test_dsh_revision_idempotency_cancel_and_artifact(self):
        args = {'op': 'create', 'request': '地图'}
        one = self.store.action('owner', args, 'key')
        self.assertEqual(self.store.action('owner', args, 'key'), one)
        with self.assertRaises(ValueError):
            self.store.get('other', one['id'])
        await self.wait_status(one['id'], 'running')
        self.completed.set()
        await self.wait_status(one['id'], 'success')
        self.assertEqual(self.store.artifact('owner', one['id'], 'route.svg').suffix, '.svg')
        with self.assertRaises(ValueError):
            artifact_path(self.store.root, '../x')
        self.completed.clear()
        updated = self.store.action('owner', {'op': 'update', 'task_id': one['id'], 'request': '改用步行路线'}, 'v2')
        self.assertEqual(updated['rev'], 2)
        self.assertIsNone(self.store.next_notice('owner'))
        await self.wait_status(one['id'], 'running')
        self.assertEqual(self.resume, [0, 1])
        self.store.action('owner', {'op': 'cancel', 'task_id': one['id']}, 'cancel')
        await self.wait_status(one['id'], 'cancelled')
        self.assertIsNone(self.store.next_notice('owner'))

    async def test_interruption_feeds_silence_without_reset(self):
        feed = asyncio.create_task(self.dialog.feed())
        try:
            _, silent = await asyncio.wait_for(self.h3.packets.get(), 2)
            self.assertEqual(silent, bytes(4800))
            self.dialog.launch(text='你好')
            await asyncio.wait_for(self.ds.pcm.wait(), 2)
            start, pcm = await asyncio.wait_for(self.h3.packets.get(), 2)
            self.assertTrue(any(pcm))
            self.h3.credit.clear()
            await self.dialog.interrupt()
            self.h3.credit.set()
            after, silent = await asyncio.wait_for(self.h3.packets.get(), 2)
            self.assertEqual(after, start + 2400)
            self.assertFalse(any(silent))
        finally:
            feed.cancel()
            with suppress(asyncio.CancelledError):
                await feed

    async def test_notice_waits_for_playback_and_user_wins(self):
        feed = asyncio.create_task(self.dialog.feed())
        tick = asyncio.create_task(self.dialog.tick())
        self.dialog.persona = '你叫小舟，是一位旅行向导。'
        try:
            self.dialog.launch(text='地图')
            await asyncio.wait_for(self.ds.pcm.wait(), 2)
            task = self.store.list('owner')[0]
            self.completed.set()
            await self.wait_status(task['id'], 'success')
            await asyncio.sleep(.24)
            self.assertEqual(len(self.ds.calls), 1)
            # Pending user speech holds the idle slot even after playback.
            self.dialog.endpoint.push(b'\x01' * FRAME_BYTES)
            self.dialog.flow(15, 15, False)
            await asyncio.sleep(.3)
            self.assertEqual(len(self.ds.calls), 1)
            self.dialog.endpoint.reset()
            async def until_done():
                while self.store.next_notice('owner') is not None:
                    await asyncio.sleep(.05)
            await asyncio.wait_for(until_done(), 3)
            self.assertEqual(self.ds.calls[-1][1]['external_event']['id'], task['id'])
            self.assertTrue(self.ds.calls[0][0].startswith(ROUTER))
            self.assertTrue(self.ds.calls[-1][0].startswith(SPEAKER))
            self.assertTrue(all(prompt.endswith(self.dialog.persona) for prompt, _ in self.ds.calls))
            self.assertIn(('assistant.text', {'text': '这是结果。', 'notice': True}), self.events)
        finally:
            for job in (feed, tick): job.cancel()
            await asyncio.gather(feed, tick, return_exceptions=True)

    async def test_result_and_notice_survive_restart(self):
        tid = self.store.action('owner', {'op': 'create', 'request': '地图'}, 'stable')['id']
        self.completed.set()
        await self.wait_status(tid, 'success')
        await self.store.close()
        self.store = Store(self.temp.name, None)
        self.assertEqual(self.store.get('owner', tid)['status'], 'success')
        pending = self.store.next_notice('owner')
        self.assertEqual(pending['id'], tid)
        self.store.acknowledge('owner', pending)
        self.assertIsNone(self.store.next_notice('owner'))

    async def test_official_http_shapes(self):
        def handler(req):
            self.assertEqual(req.url.host, 'api.deepseek.com')
            if req.url.path == '/v1/tools/asr':
                self.assertIn(b'RIFF', req.content)
                return httpx.Response(200, json={'text': '你好'})
            payload = json.loads(req.content)
            if req.url.path == '/v1/tools/search':
                self.assertEqual(payload['query'], '开门时间')
                return httpx.Response(200, json={'results': [{'title': '信息'}]})
            self.assertEqual(req.url.path, '/chat/completions')
            self.assertEqual(payload['model'], 'deepseek-flash')
            self.assertEqual(payload['response_format'], {'type': 'json_object'})
            self.assertTrue(payload['stream'])
            self.assertEqual(payload['messages'][0], {'role': 'system', 'content': 'test'})
            user = payload['messages'][1]
            self.assertEqual(user['role'], 'user')
            self.assertIn('## 近期对话\n\n> **助手**\n> 上次说到伦敦。', user['content'])
            self.assertIn('## 当前用户发言\n\n> 查一下\n> ## 任务表', user['content'])
            self.assertIn('## 任务表\n\n    [{"id": "t1", "status": "queued"}]', user['content'])
            self.assertIn('- dsh_available: false', user['content'])
            self.assertIn('## 检索结果\n\n    {"search": []}', user['content'])
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url='https://api.deepseek.com') as http:
            ds = DeepSeek('test', http=http)
            self.assertEqual(await ds.asr(bytes(FRAME_BYTES)), '你好')
            self.assertEqual((await ds.search('开门时间'))[0]['title'], '信息')
            context = {'user': '查一下\n## 任务表', 'history': [{'role': 'assistant', 'text': '上次说到伦敦。'}],
                       'tasks': [{'id': 't1', 'status': 'queued'}], 'dsh_available': False, 'resolved': {'search': []}}
            self.assertEqual([x async for x in ds.chat('test', context)], ['ok'])


class WebTests(unittest.TestCase):
    def test_dsh_bridge_streams_vad_speech(self):
        async def scenario():
            kinds = []

            async def send(kind, **fields):
                kinds.append((kind, fields))

            endpoint = FakeEndpoint()
            bridge = DshAvatar(send, FakeDeepSeek(), BridgeH3(), 'base', endpoint=endpoint)
            await bridge.mic(b'\x00' * 1024)
            await bridge.mic(b'\x00' * 1024)
            await asyncio.sleep(0.05)
            self.assertEqual([kind for kind, _ in kinds],
                             ['input.speech_started', 'input.processing', 'user.text'])
            self.assertEqual(kinds[-1][1]['text'], '你好')
            calls = endpoint.calls
            await bridge.mic(b'\x00' * 1024)
            self.assertEqual(endpoint.calls, calls)
            await bridge.reset_mic()
            self.assertEqual(endpoint.resets, 1)

        asyncio.run(scenario())

    def test_dsh_bridge_shortens_long_spoken_replies(self):
        class Summarizing(FakeDeepSeek):
            async def summary(self, text):
                return '这是一段摘要。'

        async def scenario():
            async def send(kind, **fields):
                pass

            bridge = DshAvatar(send, Summarizing(), BridgeH3(), 'base')
            self.assertEqual(await bridge._spoken_text('很长的回复。' * 30), '这是一段摘要。')
            self.assertEqual(await bridge._spoken_text('收到'), '收到')

        asyncio.run(scenario())

    def test_dsh_bridge_uses_spoken_summary_motion(self):
        class Summarizing(FakeDeepSeek):
            persona = None

            async def summary_motion(self, text, persona=''):
                self.persona = persona
                return '这是一段摘要。', '点头'

        async def scenario():
            async def send(kind, **fields):
                pass

            ds = Summarizing()
            bridge = DshAvatar(send, ds, BridgeH3(), 'base', persona='这是人设')
            self.assertEqual(await bridge._summary_reply('很长的回复。' * 30), ('这是一段摘要。', '点头'))
            self.assertEqual(ds.persona, '这是人设')

        asyncio.run(scenario())

    def test_dsh_bridge_interrupts_speech(self):
        async def scenario():
            kinds = []

            async def send(kind, **fields):
                kinds.append(kind)

            bridge = DshAvatar(send, FakeDeepSeek(), BridgeH3(), 'base')
            feed = asyncio.create_task(bridge.feed())
            worker = asyncio.create_task(bridge.worker())
            try:
                bridge.flow(0, 0, False)
                bridge.speak('s1', '你好')
                await asyncio.sleep(0.2)
                await bridge.interrupt()
                await asyncio.sleep(0.05)
                self.assertIn('speech.started', kinds)
                self.assertIn('speech.interrupted', kinds)
            finally:
                feed.cancel()
                worker.cancel()
                await asyncio.gather(feed, worker, return_exceptions=True)

        asyncio.run(scenario())

    def test_dsh_bridge_interrupt_then_stop_does_not_hang_cleanup(self):
        """Regression test: interrupt right before stop/close must not swallow worker cancellation."""
        async def scenario():
            started = asyncio.Event()
            release_tts = asyncio.Event()
            kinds = []

            class SlowCancelDeepSeek(FakeDeepSeek):
                async def tts(self, chunks, on_pcm):
                    started.set()
                    try:
                        await release_tts.wait()
                    finally:
                        # Yield during cancellation cleanup to expose the interrupt+shutdown race.
                        await asyncio.sleep(0.02)

            async def send(kind, **fields):
                kinds.append(kind)

            bridge = DshAvatar(send, SlowCancelDeepSeek(), BridgeH3(), 'base')

            async def receive():
                bridge.speak('s1', '这是一段正在播报的话')
                await asyncio.wait_for(started.wait(), 2.0)
                # Interrupt while speaking, then exit immediately (simulating "打断/结束").
                await bridge.interrupt()
                return

            await asyncio.wait_for(bridge.run(receive), 2.0)
            self.assertIn('speech.interrupted', kinds)
            self.assertIsNone(bridge.current)

        asyncio.run(scenario())

        # Also verify SessionSlot is released promptly after interrupt + stop on /v1/dsh-avatar.
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(make_h3=lambda cb: (BridgeH3(cb), 'base'), ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                with client.websocket_connect('/v1/dsh-avatar', headers={'origin': 'http://127.0.0.1:8788'}) as ws:
                    ws.send_json({'type': 'speak', 'id': 's1', 'text': '正在说话测试打断后结束'})
                    ws.send_json({'type': 'interrupt'})
                    ws.send_json({'type': 'stop'})
                # A second session must acquire the single-instance lock immediately (no h3_busy).
                with client.websocket_connect('/v1/dsh-avatar', headers={'origin': 'http://127.0.0.1:8788'}) as ws2:
                    msg = ws2.receive_json()
                    self.assertNotEqual(msg.get('code'), 'h3_busy')
                    ws2.send_json({'type': 'stop'})

    def test_dsh_bridge_interrupt_reports_end_s_and_clears_pipe(self):
        async def scenario():
            events = []

            async def send(kind, **fields):
                events.append((kind, fields))

            bridge = DshAvatar(send, FakeDeepSeek(), BridgeH3(), 'base')
            feed = asyncio.create_task(bridge.feed())
            worker = asyncio.create_task(bridge.worker())
            try:
                bridge.flow(0, 0, False)
                bridge.speak('s1', '这是一段正在播报的长台词。' * 4)
                await asyncio.sleep(0.18)
                self.assertTrue(bridge.is_speaking)
                await bridge.interrupt()
                await asyncio.sleep(0.05)
                interrupted = [fields for kind, fields in events if kind == 'speech.interrupted']
                self.assertTrue(interrupted)
                self.assertIsNotNone(interrupted[-1].get('end_s'))
                self.assertGreater(interrupted[-1]['end_s'], 0)
                self.assertIsNone(bridge.pipe)
            finally:
                feed.cancel()
                worker.cancel()
                await asyncio.gather(feed, worker, return_exceptions=True)

        asyncio.run(scenario())

    def test_dsh_bridge_sends_motion_prompt_updates(self):
        async def scenario():
            async def send(kind, **fields):
                pass

            h3 = BridgeH3()
            bridge = DshAvatar(send, FakeDeepSeek(), h3, 'base prompt')
            feed = asyncio.create_task(bridge.feed())
            worker = asyncio.create_task(bridge.worker())
            try:
                await asyncio.sleep(0.05)
                bridge.flow(60, 60, False)
                bridge.speak('s1', '你好。' * 20, '点头', False)
                for _ in range(100):
                    if h3.prompt_updates:
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(any('点头' in prompt for _, prompt in h3.prompt_updates))
            finally:
                feed.cancel()
                worker.cancel()
                await asyncio.gather(feed, worker, return_exceptions=True)

        asyncio.run(scenario())

    def test_dsh_bridge_http_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / 'frame.jpg'
            frame.write_bytes(b'image-bytes')
            with patch.dict(os.environ, {'H3_FIRST_FRAME': str(frame)}):
                app = create_app(ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
                with TestClient(app) as client:
                    health = client.get('/api/dsh/health').json()
                    self.assertEqual(health['app'], 'joi-avatar-dsh')
                    self.assertTrue(health['asr'])
                    self.assertEqual(client.get('/api/dsh/first-frame').content, b'image-bytes')
                    response = client.post('/api/dsh/asr', content=b'\x00\x00')
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {'text': '你好'})

    def test_dsh_brain_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                chat = client.post('/api/dsh/brain', json={'text': '你好'}).json()
                self.assertEqual(chat, {'kind': 'chat', 'say': '你好呀。', 'motion': '微笑'})
                task = client.post('/api/dsh/brain', json={'text': '帮我做这个任务'}).json()
                self.assertEqual(task, {'kind': 'task', 'query': '完成任务',
                                        'ack': '好的，我看看。', 'motion': '点头'})
                self.assertEqual(client.post('/api/dsh/brain', json={'text': ''}).status_code, 422)

    def test_dsh_bridge_speaks_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(make_h3=lambda cb: (BridgeH3(cb), 'base'), ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                with client.websocket_connect('/v1/dsh-avatar', headers={'origin': 'http://127.0.0.1:61379'}) as ws:
                    self.assertEqual(ws.receive_json()['type'], 'audio.ready')
                    ws.send_json({'type': 'flow', 'played': 60, 'buffered': 60, 'paused': False})
                    ws.send_json({'type': 'speak', 'id': 's1', 'text': '你好'})
                    seen = []
                    for _ in range(20):
                        message = ws.receive_json()
                        seen.append(message)
                        if message['type'] == 'speech.done':
                            break
                    self.assertIn('speech.started', [message['type'] for message in seen])
                    self.assertEqual(seen[-1]['type'], 'speech.done')
                    self.assertEqual(seen[-1]['id'], 's1')

    def test_h3_environment_uses_server_preset_without_model_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, prompt = root / 'frame.jpg', root / 'prompt.txt'
            image.write_bytes(b'image')
            prompt.write_text('prompt', encoding='utf-8')
            captured = {}

            class CapturingH3(FakeH3):
                def __init__(self, url, model_config, image_bytes, base, *, on_media=None, **kwargs):
                    captured.update(url=url, model_config=model_config, image=image_bytes, prompt=base)
                    super().__init__(on_media)

            env = {
                'H3_WS_URL': 'ws://example.test/v1/realtime/video',
                'H3_FIRST_FRAME': str(image),
                'H3_PROMPT_FILE': str(prompt),
            }
            with patch.dict(os.environ, env), patch('avatar_lite.app.H3Session', CapturingH3):
                os.environ.pop('H3_MODEL_CONFIG', None)
                app = create_app(ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
                with TestClient(app) as client:
                    self.assertEqual(client.get('/avatar').status_code, 200)
                    with client.websocket_connect('/v1/avatar', headers={'origin': 'http://testserver'}) as ws:
                        self.assertEqual(ws.receive_json()['type'], 'video.init')
                        self.assertEqual(ws.receive_bytes(), b'init')
                    self.assertEqual(captured, {
                        'url': env['H3_WS_URL'], 'model_config': {}, 'image': b'image', 'prompt': 'prompt',
                    })

    def test_page_cookie_and_websocket_text(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'AVATAR_PERSONA': '你叫小舟。'}):
            ds = FakeDeepSeek()
            app = create_app(make_h3=lambda cb: (FakeH3(cb), 'base'), ds=ds, vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                self.assertEqual(client.get('/api/tasks').status_code, 403)
                self.assertEqual(client.get('/avatar').status_code, 200)
                self.assertEqual(client.get('/static/mic.js').status_code, 200)
                self.assertEqual(client.put('/api/memories', json={'text': '偏好步行'}).status_code, 403)
                origin = {'origin': 'http://testserver'}
                self.assertEqual(client.put('/api/memories', json={'text': '偏好步行'}, headers=origin).json(), ['偏好步行'])
                with client.websocket_connect('/v1/avatar', headers=origin) as ws:
                    self.assertEqual(ws.receive_json()['type'], 'video.init')
                    self.assertEqual(ws.receive_bytes(), b'init')
                    ws.send_json({'type': 'text', 'text': '你好'})
                    self.assertEqual(event_until(ws, 'user.text')['text'], '你好')
                    self.assertEqual(event_until(ws, 'assistant.text')['text'], '你好。')
                    self.assertIn('## 数字人人设', ds.calls[0][0])
                    self.assertTrue(ds.calls[0][0].endswith('你叫小舟。'))
                    ws.send_json({'type': 'flow', 'played': 30, 'buffered': 30})
                    event_until(ws, 'turn.done')
                    for _ in range(3):
                        ws.send_bytes(b'\x01' * FRAME_BYTES)
                    event_until(ws, 'input.speech_started')
                    for _ in range(24):
                        ws.send_bytes(bytes(FRAME_BYTES))
                    self.assertEqual(event_until(ws, 'user.text')['text'], '你好')
                    self.assertEqual(event_until(ws, 'assistant.text')['text'], '你好。')
                    event_until(ws, 'turn.done')


class _InMemoryH3WS:
    """模拟单会话 H3 服务端：只有收到 session.stop 并回发 session.done 后才释放。"""

    def __init__(self, server):
        self.server = server
        self.inbound = asyncio.Queue()
        self.closed = False
        self.session_id = None
        self.stopped = False
        self.flow_after_stop = 0
        self._frag_task = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        if self._frag_task and not self._frag_task.done():
            self._frag_task.cancel()
            await asyncio.gather(self._frag_task, return_exceptions=True)
        await self.inbound.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.inbound.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def send(self, data):
        if isinstance(data, bytes):
            return
        msg = json.loads(data)
        kind = msg.get('type')
        if kind == 'session.start':
            if self.server.active_session is not None:
                await self.inbound.put(json.dumps({'type': 'error', 'code': 'busy', 'message': 'session already active'}))
                return
            self.server.start_count += 1
            self.session_id = f's{self.server.start_count}'
            self.server.active_session = self.session_id
            if not self.server.hold_before_start:
                await self.inbound.put(json.dumps({
                    'type': 'video.start', 'session_id': self.session_id,
                    'config': {'flow_control': {'version': 1, 'max_window_s': 2.0}},
                }))
                await self.inbound.put(json.dumps({'type': 'input.ready', 'allowed_until_sample': 240000}))
                await self.inbound.put(json.dumps({'type': 'video.init', 'mime_type': 'video/mp4'}))
                await self.inbound.put(b'init-seg')
                self._frag_task = asyncio.create_task(self._stream_fragments())
        elif kind == 'session.flow.update':
            if self.stopped:
                self.flow_after_stop += 1
        elif kind == 'session.stop':
            self.stopped = True
            self.server.stop_count += 1
            if self._frag_task and not self._frag_task.done():
                self._frag_task.cancel()
                await asyncio.gather(self._frag_task, return_exceptions=True)
            await asyncio.sleep(self.server.release_delay)
            if self.server.active_session == self.session_id:
                self.server.active_session = None
            await self.inbound.put(json.dumps({'type': 'session.done', 'reason': 'stop'}))

    async def _stream_fragments(self):
        seq = 0
        try:
            while not self.closed and not self.stopped:
                await self.inbound.put(json.dumps({
                    'type': 'video.fragment', 'sequence': seq,
                    'video_span': {'offset': seq * 500, 'duration': 500, 'time_base': [1, 1000]},
                }))
                await self.inbound.put(f'frag-{seq}'.encode())
                seq += 1
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            pass


class _SingleSessionH3Server:
    def __init__(self, *, hold_before_start=False, release_delay=0.03):
        self.active_session = None
        self.start_count = 0
        self.stop_count = 0
        self.hold_before_start = hold_before_start
        self.release_delay = release_delay
        self.connections = []

    def connect(self, url):
        ws = _InMemoryH3WS(self)
        self.connections.append(ws)
        return ws


class H3LifecycleTests(unittest.IsolatedAsyncioTestCase):
    def _make_session(self, server, on_media=None):
        return H3Session(
            'ws://fake-h3/v1/realtime/video',
            {'model_path': '/models/h3', 'initial_window_s': 1.0},
            b'img', 'prompt',
            on_media=on_media,
            connect=server.connect,
        )

    async def test_h3_shutdown_sends_stop_waits_done_and_allows_restart(self):
        server = _SingleSessionH3Server()
        got_frag = asyncio.Event()

        async def on_media(meta, data):
            if meta['type'] == 'video.fragment':
                got_frag.set()

        s1 = self._make_session(server, on_media=on_media)
        await s1.connect()
        await asyncio.wait_for(got_frag.wait(), 2)
        await s1.shutdown(timeout=2)
        self.assertIsNone(server.active_session)
        self.assertEqual(server.stop_count, 1)
        self.assertEqual(server.connections[0].flow_after_stop, 0)

        s2 = self._make_session(server)
        await s2.connect()
        await asyncio.wait_for(s2.started.wait(), 2)
        self.assertEqual(s2.session_id, 's2')
        await s2.shutdown(timeout=2)
        self.assertIsNone(server.active_session)
        self.assertEqual(server.stop_count, 2)

    async def test_h3_shutdown_before_video_start_releases_server(self):
        server = _SingleSessionH3Server(hold_before_start=True)
        s1 = self._make_session(server)
        await s1.connect()
        await asyncio.sleep(0.02)
        self.assertFalse(s1.started.is_set())
        await s1.shutdown(timeout=2)
        self.assertIsNone(server.active_session)
        self.assertEqual(server.stop_count, 1)

        server.hold_before_start = False
        s2 = self._make_session(server)
        await s2.connect()
        await asyncio.wait_for(s2.started.wait(), 2)
        await s2.shutdown(timeout=2)

    def test_dsh_overlay_disconnect_and_stop_release_h3_for_restart(self):
        server = _SingleSessionH3Server(release_delay=0.05)

        def make_h3(cb):
            return self._make_session(server, on_media=cb), 'prompt'

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(make_h3=make_h3, ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                origin = {'origin': 'http://127.0.0.1:61379'}
                # 1) 播流中途直接断连，仍正确发 session.stop 并释放 H3
                with client.websocket_connect('/v1/dsh-avatar', headers=origin) as ws:
                    while True:
                        msg = ws.receive_json()
                        if msg['type'] in ('video.init', 'video.fragment'):
                            ws.receive_bytes()
                        if msg['type'] == 'video.fragment':
                            break
                self.assertEqual(server.stop_count, 1)
                self.assertIsNone(server.active_session)

                # 2) 立刻在同一 H3 服务上重连并发送 stop 退出，再重连第三次
                with client.websocket_connect('/v1/dsh-avatar', headers=origin) as ws:
                    while True:
                        msg = ws.receive_json()
                        if msg['type'] in ('video.init', 'video.fragment'):
                            ws.receive_bytes()
                        if msg['type'] == 'video.init':
                            break
                    ws.send_json({'type': 'stop'})
                self.assertEqual(server.stop_count, 2)
                self.assertIsNone(server.active_session)

                with client.websocket_connect('/v1/dsh-avatar', headers=origin) as ws:
                    while True:
                        msg = ws.receive_json()
                        if msg['type'] in ('video.init', 'video.fragment'):
                            ws.receive_bytes()
                        if msg['type'] == 'video.init':
                            break
                self.assertEqual(server.stop_count, 3)

            log_text = (Path(tmp) / 'avatar.log').read_text(encoding='utf-8')
            for marker in ('app.start', 'ws.dsh.connect', 'h3.video.start', 'h3.stop.send', 'h3.session.done', 'ws.dsh.released'):
                self.assertIn(marker, log_text)


class LatencyAndAntiDeadlockTests(unittest.IsolatedAsyncioTestCase):
    def test_split_chunks_clause_strategy(self):
        chunks, consumed = split_chunks('北京今天晴天，适合出门。', first_chunk=True)
        self.assertEqual(chunks, ['北京今天晴天，', '适合出门。'])
        self.assertEqual(consumed, len('北京今天晴天，适合出门。'))
        chunks, _ = split_chunks('你好。今天很好！', first_chunk=True)
        self.assertEqual(chunks, ['你好。', '今天很好！'])

    async def test_dsh_bridge_silence_cap_and_stall_auto_release(self):
        async def send(kind, **kw):
            pass

        h3 = BridgeH3()
        h3.received_until_s = 0.0
        h3.window_s = 0.2
        bridge = DshAvatar(send, FakeDeepSeek(), h3, 'base', audio_lead_s=0.2, stall_release_s=0.12)
        feed = asyncio.create_task(bridge.feed())
        try:
            async def until_released():
                while h3.samples_sent <= 12000:
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(until_released(), 2)
            self.assertGreater(h3.samples_sent, 12000)
        finally:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)

    async def test_warm_tts_reuses_connection_and_discards_unused(self):
        opened, closed = [], []

        class FakeTTSWS:
            def __init__(self, idx):
                self.idx = idx
                self.closed = False
                self._q = asyncio.Queue()

            async def __aenter__(self):
                opened.append(self.idx)
                return self

            async def __aexit__(self, *exc):
                self.closed = True
                closed.append(self.idx)

            async def send(self, data):
                msg = json.loads(data)
                if msg.get('event') == 'text':
                    await self._q.put(b'\x01\x00' * 100)
                elif msg.get('event') == 'finish_text':
                    await self._q.put(json.dumps({'event': 'finish', 'code': 'success'}))

            def __aiter__(self):
                return self

            async def __anext__(self):
                item = await self._q.get()
                if item is None:
                    raise StopAsyncIteration
                return item

        counter = 0

        def connect_tts(url):
            nonlocal counter
            counter += 1
            return FakeTTSWS(counter)

        ds = DeepSeek('test', tts_connect=connect_tts)
        self.addAsyncCleanup(ds.aclose)
        ds.warm_tts()
        await asyncio.sleep(0.02)
        self.assertEqual(opened, [1])
        got = []

        async def texts():
            yield '你好'

        await ds.tts(texts(), lambda c: asyncio.sleep(0, got.append(c)))
        self.assertEqual(opened, [1])
        self.assertEqual(closed, [1])
        self.assertEqual(len(got), 1)

        ds.warm_tts()
        await asyncio.sleep(0.02)
        await ds.discard_warm_tts()
        self.assertEqual(closed, [1, 2])

    async def test_front_desk_keeps_json_history_and_retries_bad_json(self):
        from avatar_lite.front_desk import FrontDesk

        class FlakyDS:
            def __init__(self):
                self.calls = []

            async def complete_json(self, system, messages, *, max_tokens=700):
                self.calls.append(messages)
                if len(self.calls) == 1:
                    return {'kind': 'chat', 'say': '第一句回复。', 'motion': '点头'}
                if len(self.calls) == 2:
                    raise ValueError('模型没有返回 JSON 对象')
                return {'kind': 'chat', 'say': '重试成功。', 'motion': '微笑'}

        ds = FlakyDS()
        desk = FrontDesk(ds)
        r1 = await desk.handle('你好')
        self.assertEqual(r1['say'], '第一句回复。')
        r2 = await desk.handle('第二句')
        self.assertEqual(r2['say'], '重试成功。')
        # 校验传给模型的历史 assistant 消息是合法 JSON，不再是纯文本
        prev_assistant = ds.calls[1][1]
        self.assertEqual(prev_assistant['role'], 'assistant')
        self.assertEqual(json.loads(prev_assistant['content'])['kind'], 'chat')

    def test_persistent_settings_api_key_and_first_frame_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            default_img = Path(tmp) / 'default.png'
            png_default = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
            png_custom = b'\x89PNG\r\n\x1a\n' + b'\x01' * 40
            default_img.write_bytes(png_default)
            prompt = Path(tmp) / 'prompt.txt'
            prompt.write_text('prompt text', encoding='utf-8')
            env = {
                'H3_WS_URL': 'ws://127.0.0.1:8080/v1/realtime/video',
                'H3_FIRST_FRAME': str(default_img),
                'H3_PROMPT_FILE': str(prompt),
                'DEEPSEEK_API_KEY': '',
            }
            origin = {'origin': 'http://127.0.0.1:61379'}
            with patch.dict(os.environ, env), patch('avatar_lite.app.DEEPSEEK_KEY_FILE', Path(tmp) / 'missing_key'):
                app = create_app(vad_factory=VAD, data_dir=tmp)
                with TestClient(app) as client:
                    view = client.get('/api/dsh/settings', headers=origin).json()
                    self.assertFalse(view['has_api_key'])
                    self.assertFalse(view['ready'])
                    self.assertEqual(client.get('/api/dsh/first-frame').content, png_default)

                    # 保存 API Key 与音色：热生效、持久化、只返回掩码
                    saved = client.post('/api/dsh/settings', headers=origin, json={
                        'api_key': 'sk-1234567890abcdef', 'voice': 'tide', 'persona': '温柔助手',
                    }).json()
                    self.assertTrue(saved['has_api_key'])
                    self.assertEqual(saved['api_key_source'], 'saved')
                    self.assertEqual(saved['api_key_mask'], 'sk-••••cdef')
                    self.assertNotIn('1234567890ab', json.dumps(saved))
                    self.assertEqual(saved['voice'], 'tide')
                    self.assertTrue(saved['ready'])
                    self.assertEqual((Path(tmp) / 'deepseek.key').stat().st_mode & 0o077, 0)

                    # 上传非法图片被拒绝，上传合法 PNG 生效并可恢复默认
                    bad = client.post('/api/dsh/first-frame', headers=origin, content=b'not-an-image')
                    self.assertEqual(bad.status_code, 422)
                    up = client.post('/api/dsh/first-frame', headers=origin, content=png_custom).json()
                    self.assertTrue(up['has_custom_first_frame'])
                    self.assertEqual(client.get('/api/dsh/first-frame').content, png_custom)

                # 模拟重启服务：无需再次配置，上次保存的 Key 与首帧图自动生效
                app2 = create_app(vad_factory=VAD, data_dir=tmp)
                with TestClient(app2) as client:
                    view2 = client.get('/api/dsh/settings', headers=origin).json()
                    self.assertTrue(view2['has_api_key'])
                    self.assertEqual(view2['api_key_mask'], 'sk-••••cdef')
                    self.assertEqual(view2['voice'], 'tide')
                    self.assertTrue(view2['has_custom_first_frame'])
                    self.assertEqual(client.get('/api/dsh/first-frame').content, png_custom)
                    reset = client.delete('/api/dsh/first-frame', headers=origin).json()
                    self.assertFalse(reset['has_custom_first_frame'])
                    self.assertEqual(client.get('/api/dsh/first-frame').content, png_default)


class _InMemoryMem0:
    """Minimal in-memory Mem0 double implementing add/search/get_all/delete."""

    def __init__(self):
        self._items = []
        self._seq = 0

    def add(self, data, *, user_id='u', infer=True):
        if isinstance(data, list):
            text = ' / '.join(m['content'] for m in data if m.get('role') == 'user')
        else:
            text = str(data)
        self._seq += 1
        row = {'id': f'm-{self._seq}', 'memory': text, 'created_at': '2026-12-22T00:00:00Z'}
        self._items.append(row)
        return {'results': [row]}

    def search(self, query, *, filters=None, top_k=5):
        hits = [it for it in self._items if any(tok in it['memory'] for tok in query.split())]
        if not hits:
            hits = list(self._items)
        return {'results': hits[:top_k]}

    def get_all(self, *, filters=None, top_k=100):
        return {'results': list(self._items)[:top_k]}

    def delete(self, memory_id):
        self._items = [it for it in self._items if it['id'] != memory_id]


class H3PromptAndMemoryTests(unittest.IsolatedAsyncioTestCase):
    def test_zh_prompt_start_vs_followup_red_blue_structure(self):
        from avatar_lite import h3_prompt

        start = h3_prompt.build_prompt(
            lang='zh',
            subject='一位戴细框眼镜、短黑发的年轻男士',
            clothing='深蓝色圆领卫衣与灰色休闲外套',
            scene='一间简约书房, 背景有书柜和暖色落地灯.',
            scene_retention='书柜, 书桌, 暖色落地灯和房间整体布局',
            style='自然写实摄影, 柔和侧光, 清晰皮肤和棉质面料质感',
            pose='坐在书桌前, 微微侧身看向镜头',
        )
        # 1) 开流 prompt 包含所有红框首帧项和蓝框固定话术
        self.assertIn('<Subject 1>是<Picture 1>中一位戴细框眼镜、短黑发的年轻男士, 人物服装是深蓝色圆领卫衣与灰色休闲外套.', start)
        self.assertIn('<Subject 2>是<Picture 1>中一间简约书房, 背景有书柜和暖色落地灯.', start)
        self.assertIn('<Picture 1>是[Shot 1]的首帧, 画面中<Subject 1>位于<Subject 2>中.', start)
        self.assertIn('[keyframe completion + reference generation] 在<Subject 2>中, <Subject 1>在一个连续镜头中完成一系列动作.', start)
        self.assertIn('在整个目标视频中保持不变, 人物服装是深蓝色圆领卫衣与灰色休闲外套.', start)
        self.assertIn('书柜, 书桌, 暖色落地灯和房间整体布局在整个目标视频中保持不变.', start)
        self.assertIn('<Picture 1> ([Shot 1] first frame): fully_preserved - [Shot 1]的首帧精确再现了姿态, 构图, 光照和图像质感.', start)
        self.assertIn('目标视频保留自然写实摄影, 柔和侧光, 清晰皮肤和棉质面料质感.', start)
        self.assertIn('[Shot 1] 以<Picture 1>为首帧. 固定镜头. 在<Subject 2>中, <Subject 1>坐在书桌前, 微微侧身看向镜头.', start)

        # 2) 后续带动作更新：严格剔除 4 处红框首帧项，保留蓝框话术，动作按 0.000s-3.500s 写法
        act = h3_prompt.compose(start, '轻轻点头并露出微笑', duration_s=3.5)
        for red_only in (
            '<Picture 1>是[Shot 1]的首帧',
            '[keyframe completion + ',
            '<Picture 1> ([Shot 1] first frame)',
            '以<Picture 1>为首帧.',
        ):
            self.assertNotIn(red_only, act)
        self.assertIn('[reference generation] 在<Subject 2>中, <Subject 1>在一个连续镜头中完成一系列动作.', act)
        self.assertIn('人物服装是深蓝色圆领卫衣与灰色休闲外套.', act)
        self.assertIn('[Shot 1] 固定镜头. 在<Subject 2>中, 从0.000秒到3.500秒, <Subject 1>轻轻点头并露出微笑.\n', act)
        self.assertNotIn(h3_prompt.DEFAULT_TALK_ZH, act)
        self.assertNotIn('恢复初始姿势', act)
        # 带具体收尾的动作原样写入
        act_wave = h3_prompt.compose(start, '挥手打招呼，随后自然放下手', duration_s=3.5)
        self.assertIn('[Shot 1] 固定镜头. 在<Subject 2>中, 从0.000秒到3.500秒, <Subject 1>挥手打招呼，随后自然放下手.\n', act_wave)
        # 多段时间戳动作直接拼入 [Shot 1]，不重复包裹时间段
        multi_timed = '从0.000秒到1.500秒, <Subject 1>举起平板. 从1.500秒到3.500秒, <Subject 1>点击屏幕'
        act_gui = h3_prompt.compose(start, multi_timed, duration_s=3.5)
        self.assertIn(f'[Shot 1] 固定镜头. 在<Subject 2>中, {multi_timed}.\n', act_gui)
        self.assertEqual(act_gui.count('从0.000秒到'), 1)

        # 3) 后续恢复待机/说话更新：同样剔除红框项并恢复基础口型句
        idle = h3_prompt.compose(start, '')
        self.assertNotIn('<Picture 1>是[Shot 1]的首帧', idle)
        self.assertNotIn('[keyframe completion + ', idle)
        self.assertNotIn('<Picture 1> ([Shot 1] first frame)', idle)
        self.assertNotIn('以<Picture 1>为首帧.', idle)
        self.assertIn('[Shot 1] 固定镜头. 在<Subject 2>中, <Subject 1>' + h3_prompt.DEFAULT_TALK_ZH, idle)

    def test_first_frame_upload_auto_adapts_h3_prompt(self):
        class VisionDS(FakeDeepSeek):
            async def describe_first_frame(self, image_bytes, mime_type='image/jpeg'):
                return {
                    'subject': '一位穿白衬衫的短发女生',
                    'clothing': '白色棉质衬衫和银色细项链',
                    'scene': '一间明亮的极简工作室, 背景有绿植和百叶窗.',
                    'scene_retention': '绿植, 百叶窗, 白色墙面和整体光线',
                    'style': '清透写实摄影, 柔和自然日光',
                    'pose': '坐在窗边椅子上, 微笑看向镜头',
                }

        with tempfile.TemporaryDirectory() as tmp:
            default_img = Path(tmp) / 'default.png'
            png_default = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
            png_custom = b'\x89PNG\r\n\x1a\n' + b'\x02' * 40
            default_img.write_bytes(png_default)
            env = {
                'H3_WS_URL': 'ws://127.0.0.1:8080/v1/realtime/video',
                'H3_FIRST_FRAME': str(default_img),
            }
            origin = {'origin': 'http://127.0.0.1:61379'}
            with patch.dict(os.environ, env):
                app = create_app(ds=VisionDS(), vad_factory=VAD, data_dir=tmp)
                with TestClient(app) as client:
                    up = client.post('/api/dsh/first-frame', headers=origin, content=png_custom).json()
                    self.assertTrue(up['has_custom_first_frame'])
                    self.assertTrue(up['has_auto_prompt'])
                    self.assertIn('一位穿白衬衫的短发女生', up['effective_prompt'])
                    self.assertIn('人物服装是白色棉质衬衫和银色细项链.', up['effective_prompt'])
                    self.assertIn('一间明亮的极简工作室', up['effective_prompt'])

                    # 显式重新识别接口同样可用
                    regen = client.post('/api/dsh/first-frame/describe', headers=origin).json()
                    self.assertTrue(regen['has_auto_prompt'])
                    self.assertIn('清透写实摄影', regen['effective_prompt'])

                    # 恢复默认首帧时清除自定义首帧的自动适配 prompt
                    reset = client.delete('/api/dsh/first-frame', headers=origin).json()
                    self.assertFalse(reset['has_custom_first_frame'])
                    self.assertFalse(reset['has_auto_prompt'])

    async def test_mem0_manager_front_desk_recall_and_http_crud(self):
        from avatar_lite.front_desk import FrontDesk
        from avatar_lite.memory import MemoryManager

        with tempfile.TemporaryDirectory() as tmp:
            fake_mem0 = _InMemoryMem0()
            mgr = MemoryManager(tmp, memory_factory=lambda: fake_mem0, enabled=True)
            self.addAsyncCleanup(mgr.close)
            self.assertTrue(await mgr.ensure_ready())
            await mgr.add_manual('用户叫小明，喜欢喝美式咖啡')

            seen_systems = []

            class CaptureDS:
                async def complete_json(self, system, messages, *, max_tokens=700):
                    seen_systems.append(system)
                    return {'kind': 'chat', 'say': '好的小明，给你记着美式咖啡！', 'motion': '开心点头'}

            desk = FrontDesk(CaptureDS(), memory=mgr)
            res = await desk.handle('我喜欢喝什么咖啡？')
            self.assertEqual(res['kind'], 'chat')
            self.assertIn('长期记忆', seen_systems[0])
            self.assertIn('用户叫小明，喜欢喝美式咖啡', seen_systems[0])
            # 等待后台 schedule_turn 完成
            await asyncio.sleep(0.05)
            all_rows = await mgr.list_all()
            self.assertGreaterEqual(len(all_rows), 2)

        # HTTP CRUD 端点验证
        with tempfile.TemporaryDirectory() as tmp:
            fake_mem0 = _InMemoryMem0()
            mgr = MemoryManager(tmp, memory_factory=lambda: fake_mem0, enabled=True)
            origin = {'origin': 'http://127.0.0.1:61379'}
            app = create_app(ds=FakeDeepSeek(), vad_factory=VAD, data_dir=tmp, memory=mgr)
            with TestClient(app) as client:
                added = client.post('/api/dsh/memories', headers=origin, json={'text': '用户常用 Python 和 FastAPI'}).json()
                self.assertEqual(len(added['items']), 1)
                mid = added['items'][0]['id']
                self.assertIn('Python', added['items'][0]['memory'])

                listed = client.get('/api/dsh/memories', headers=origin).json()
                self.assertEqual(listed['info']['backend'], 'mem0')
                self.assertEqual(len(listed['items']), 1)

                after_del = client.delete(f'/api/dsh/memories/{mid}', headers=origin).json()
                self.assertEqual(after_del['items'], [])

    async def test_dsh_bridge_random_idle_micro_motions_and_base_prompt_return(self):
        from avatar_lite.dsh_bridge import IDLE_MOTIONS
        from avatar_lite import h3_prompt

        async def send(kind, **kw):
            pass

        h3 = BridgeH3()
        base = h3_prompt.build_prompt(lang='zh')
        bridge = DshAvatar(
            send, FakeDeepSeek(), h3, base,
            audio_lead_s=10.0,
            idle_motion_interval_s=0.2,
            idle_motion_duration_s=1.0,
        )
        feed = asyncio.create_task(bridge.feed())
        try:
            async def until_two_updates():
                while len(h3.prompt_updates) < 2:
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(until_two_updates(), 3.0)
        finally:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)

        first_pos, first_prompt = h3.prompt_updates[0]
        second_pos, second_prompt = h3.prompt_updates[1]
        self.assertTrue(any(m in first_prompt for m in IDLE_MOTIONS), first_prompt)
        self.assertIn('从0.000秒到1.000秒', first_prompt)
        self.assertGreater(second_pos - first_pos, 20000)
        self.assertNotIn('从0.000秒到', second_prompt)
        self.assertIn(h3_prompt.DEFAULT_TALK_ZH, second_prompt)

    async def test_speech_motion_auto_resets_after_duration_even_while_speaking(self):
        """回归测试：显式语音动作发出后必须严格按 speech_motion_duration_s 切回默认保持句，
        不得等到整段语音播完（或 _wait_played 结束）才切回，否则 H3 会把 0~3.5s 动作循环两遍。"""
        from avatar_lite import h3_prompt

        class LongTTS(FakeDeepSeek):
            async def tts(self, texts, feed):
                async for _ in texts:
                    # 喂入 2.5 秒 PCM（25 个 0.1s 包），超过 speech_motion_duration_s=1.0s
                    for _ in range(25):
                        await feed(b'\x01\x00' * 2400)

        async def send(kind, **fields):
            pass

        h3 = BridgeH3()
        base = h3_prompt.build_prompt(lang='zh')
        bridge = DshAvatar(
            send,
            LongTTS(),
            h3,
            base,
            idle_motion_interval_s=0.0,
            speech_motion_duration_s=1.0,
        )
        feed = asyncio.create_task(bridge.feed())
        worker = asyncio.create_task(bridge.worker())
        try:
            # 模拟播放进度停在 0.0s（类似真实 3.6s 缓冲超前导致 _wait_played 还没返回）
            bridge.flow(0.0, 0.0, False)
            bridge.speak('s-wave', '下午好呀！我是大肥鱼，今天精神不错吧？', '挥手打招呼，随后自然放下手', False)

            async def until_two_updates():
                while len(h3.prompt_updates) < 2:
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(until_two_updates(), 3.0)
        finally:
            feed.cancel()
            worker.cancel()
            await asyncio.gather(feed, worker, return_exceptions=True)

        first_pos, first_prompt = h3.prompt_updates[0]
        second_pos, second_prompt = h3.prompt_updates[1]
        self.assertIn('挥手打招呼，随后自然放下手', first_prompt)
        self.assertIn('从0.000秒到1.000秒', first_prompt)
        # 必须在约 1.0 秒后自动切回默认保持句（允许一个 packet=0.1s 步长对齐）
        gap_s = (second_pos - first_pos) / 24000.0
        self.assertGreaterEqual(gap_s, 0.95)
        self.assertLessEqual(gap_s, 1.35)
        self.assertNotIn('挥手打招呼', second_prompt)
        self.assertIn(h3_prompt.DEFAULT_TALK_ZH, second_prompt)

    async def test_trigger_motion_fires_without_speech_and_resets_after_duration(self):
        """验证无语音播报时（例如触发操作电脑 gui.run）能按三段式顺序下发，且每段对齐服务端 effective_at_s，最终自动复位。"""
        from avatar_lite import h3_prompt
        from avatar_lite.dsh_bridge import GUI_USE_MOTION_STEPS

        async def send(kind, **fields):
            pass

        h3 = BridgeH3()
        h3.applied = []
        orig_append = h3.append_audio

        async def append_with_delayed_apply(pcm, updates=()):
            await orig_append(pcm, updates)
            if updates:
                pos0 = updates[0][0]
                # 模拟首段因在途 chunk 顺延 0.6s 才真正生效，后续段按时生效
                delay = 0.6 if len(h3.applied) == 0 else 0.0
                h3.applied.append({'from_sample': pos0, 'effective_at_s': (pos0 / 24000.0) + delay})

        h3.append_audio = append_with_delayed_apply
        base = h3_prompt.build_prompt(lang='zh')
        bridge = DshAvatar(send, FakeDeepSeek(), h3, base, idle_motion_interval_s=0.0)
        feed = asyncio.create_task(bridge.feed())
        try:
            bridge.flow(60.0, 60.0, False)
            short_steps = [(act, 1.0) for act, _ in GUI_USE_MOTION_STEPS]
            bridge.trigger_motion_sequence(short_steps)

            async def until_five_updates():
                while len(h3.prompt_updates) < 5:
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(until_five_updates(), 10.0)
        finally:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)

        self.assertEqual(len(GUI_USE_MOTION_STEPS), 4)
        p0, s0 = h3.prompt_updates[0]
        p1, s1 = h3.prompt_updates[1]
        p2, s2 = h3.prompt_updates[2]
        p3, s3 = h3.prompt_updates[3]
        p4, s4 = h3.prompt_updates[4]
        self.assertIn('双手完全放下', s0)
        self.assertIn('举到胸前', s1)
        self.assertIn('伸出食指', s2)
        self.assertIn('移出画面', s3)
        self.assertNotIn('平板电脑', s4)
        self.assertIn(h3_prompt.DEFAULT_TALK_ZH, s4)
        # 首段顺延 0.6s 后再跑满 1.0s => 约 1.6s 后切第 2 段
        gap01 = (p1 - p0) / 24000.0
        self.assertGreaterEqual(gap01, 1.55)
        self.assertLessEqual(gap01, 1.95)
        gap12 = (p2 - p1) / 24000.0
        self.assertGreaterEqual(gap12, 0.95)
        self.assertLessEqual(gap12, 1.35)
        gap23 = (p3 - p2) / 24000.0
        self.assertGreaterEqual(gap23, 0.95)
        self.assertLessEqual(gap23, 1.35)
        gap34 = (p4 - p3) / 24000.0
        self.assertGreaterEqual(gap34, 0.95)
        self.assertLessEqual(gap34, 1.35)

    async def test_silence_cap_uses_server_required_until_sample(self):
        async def send(kind, **kw):
            pass

        h3 = BridgeH3()
        h3.required_until_sample = 24000 * 3
        bridge = DshAvatar(send, FakeDeepSeek(), h3, 'base', audio_lead_s=0.8)
        self.assertAlmostEqual(bridge._silence_cap_s(extra_lead_s=2.0), 3.0)
        h3.required_until_sample = 24000 * 5
        self.assertAlmostEqual(bridge._silence_cap_s(extra_lead_s=0.0), 5.0)
        h3.required_until_sample = None
        bridge.played = 1.0
        h3.received_until_s = 1.0
        self.assertGreaterEqual(bridge._silence_cap_s(), 1.8)

    async def test_h3_session_clamps_window_and_tracks_required_until_sample(self):
        class NarrowWindowWS:
            def __init__(self):
                self.q = asyncio.Queue()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

            async def send(self, data):
                if isinstance(data, str):
                    msg = json.loads(data)
                    if msg.get('type') == 'session.start':
                        await self.q.put(json.dumps({
                            'type': 'video.start',
                            'session_id': 's-narrow',
                            'config': {'flow_control': {'version': 1, 'max_window_s': 1.0, 'update_interval_ms': 100}},
                        }))
                        await self.q.put(json.dumps({
                            'type': 'input.ready',
                            'allowed_until_sample': 120000,
                            'required_until_sample': 18000,
                            'audio_lookahead_s': 0.15,
                            'audio_lookahead_tokens': 6,
                            'audio_context_s': 0.325,
                        }))
                        await self.q.put(json.dumps({
                            'type': 'prompt.applied',
                            'session_id': 's-narrow',
                            'event_id': 'ev-1',
                            'chunk_index': 2,
                            'from_sample': 18000,
                            'effective_at_s': 1.417,
                            'prompt': 'test prompt',
                        }))
                    elif msg.get('type') == 'session.stop':
                        await self.q.put(json.dumps({'type': 'session.done', 'reason': 'stop'}))

            def __aiter__(self):
                return self

            async def __anext__(self):
                item = await self.q.get()
                if item is None:
                    raise StopAsyncIteration
                return item

        sess = H3Session(
            'ws://fake/v1/realtime/video', {}, b'img', 'prompt',
            window_s=1.2,
            connect=lambda url: NarrowWindowWS(),
        )
        await sess.connect()
        await sess.wait_input_ready(2)
        self.assertAlmostEqual(sess.window_s, 1.0)
        self.assertEqual(sess.required_until_sample, 18000)
        self.assertEqual(sess.audio_lookahead.get('audio_lookahead_tokens'), 6)
        self.assertEqual(len(sess.applied), 1)
        await sess.shutdown(timeout=2)


class SkydiveIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def test_gui_command_parser_and_frame_helpers(self):
        from PIL import Image
        from avatar_lite.computer_use import (
            ScreenFrame, annotate_crosshair, frame_diff_ratio, parse_gui_command, resolve_app_name,
        )

        self.assertEqual(resolve_app_name('微信'), 'WeChat')
        self.assertEqual(resolve_app_name('浏览器'), 'Google Chrome')

        c1 = parse_gui_command('click 320 480 right')
        self.assertEqual((c1.verb, c1.args), ('click', {'x': 320, 'y': 480, 'button': 'right'}))
        c2 = parse_gui_command('1. open_app “微信”')
        self.assertEqual((c2.verb, c2.args), ('open_app', {'text': '微信'}))
        c3 = parse_gui_command('hotkey cmd+shift+p')
        self.assertEqual((c3.verb, c3.args), ('hotkey', {'keys': ['cmd', 'shift', 'p']}))
        c4 = parse_gui_command('say "正在帮你打开页面"')
        self.assertEqual((c4.verb, c4.args), ('say', {'text': '正在帮你打开页面'}))
        c5 = parse_gui_command('done "打开完成"')
        self.assertEqual((c5.verb, c5.args), ('done', {'text': '打开完成'}))

        buf_a, buf_b = io.BytesIO(), io.BytesIO()
        Image.new('RGB', (160, 90), (20, 20, 20)).save(buf_a, format='JPEG')
        Image.new('RGB', (160, 90), (220, 220, 220)).save(buf_b, format='JPEG')
        self.assertAlmostEqual(frame_diff_ratio(buf_a.getvalue(), buf_a.getvalue()), 0.0)
        self.assertGreater(frame_diff_ratio(buf_a.getvalue(), buf_b.getvalue()), 0.5)

        annotated = annotate_crosshair(ScreenFrame(buf_a.getvalue(), 160, 90, seq=1), 80, 45)
        self.assertEqual((annotated.width, annotated.height), (160, 90))
        self.assertNotEqual(annotated.jpeg_bytes, buf_a.getvalue())

    async def test_local_sensevoice_asr_and_dsh_bridge_preference(self):
        from avatar_lite.local_asr import LocalSenseVoiceASR

        class FakeStream:
            def __init__(self):
                self.result = type('R', (), {'text': '打开浏览器'})()

            def accept_waveform(self, rate, samples):
                self.rate = rate
                self.n = len(samples)

        class FakeRecognizer:
            def create_stream(self):
                return FakeStream()

            def decode_stream(self, stream):
                pass

        asr = LocalSenseVoiceASR(auto_download=False, recognizer_factory=lambda: FakeRecognizer())
        self.addAsyncCleanup(asr.close)
        self.assertTrue(await asr.ensure_ready())
        self.assertTrue(asr.ready)
        loud_pcm = b'\xb0\x04' * 8000  # int16=1200 (~0.036 RMS), 500ms
        self.assertEqual(await asr.transcribe(loud_pcm), '打开浏览器')
        # 纯静音底噪应直接过滤为空字符串，避免 SenseVoice 幻觉
        self.assertEqual(await asr.transcribe(b'\x00\x00' * 8000), '')

        # 短于 1.2s 的日文/韩文杂音幻觉应被过滤
        class HallucinatingRecognizer:
            def create_stream(self):
                return type('S', (), {
                    'result': type('R', (), {'text': 'いやと。', 'lang': '<|ja|>', 'event': '<|Speech|>'})(),
                    'accept_waveform': lambda self, rate, samples: None,
                })()

            def decode_stream(self, stream):
                pass

        asr_h = LocalSenseVoiceASR(auto_download=False, recognizer_factory=lambda: HallucinatingRecognizer())
        self.addAsyncCleanup(asr_h.close)
        self.assertTrue(await asr_h.ensure_ready())
        self.assertEqual(await asr_h.transcribe(loud_pcm), '')

        # DshAvatar uses local ASR when mode='auto', falls back to remote when mode='remote'
        events = []

        async def send(kind, **kw):
            events.append((kind, kw))

        class RemoteSpyDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.remote_calls = 0

            async def asr(self, pcm):
                self.remote_calls += 1
                return '远程识别结果'

        mode = ['auto']
        ds = RemoteSpyDS()
        endpoint = FakeEndpoint()
        bridge = DshAvatar(send, ds, BridgeH3(), 'base', endpoint=endpoint, local_asr=asr, asr_mode_fn=lambda: mode[0])
        await bridge._recognize(loud_pcm)
        self.assertEqual(ds.remote_calls, 0)
        self.assertEqual(events[-1], ('user.text', {'text': '打开浏览器'}))

        # 打断后 550ms 消音保护窗内应忽略残留点击声/尾音回声
        await bridge.interrupt()
        calls_before = endpoint.calls
        await bridge.mic(b'\x01\x00' * 512)
        self.assertEqual(endpoint.calls, calls_before)

        mode[0] = 'remote'
        await bridge._recognize(loud_pcm)
        self.assertEqual(ds.remote_calls, 1)
        self.assertEqual(events[-1], ('user.text', {'text': '远程识别结果'}))

    async def test_skydive_runner_closed_loop_and_3way_brain_routing(self):
        from PIL import Image
        from avatar_lite.computer_use import DryRunExecutor, ScreenFrame, SkydiveRunner

        buf = io.BytesIO()
        Image.new('RGB', (320, 180), (40, 60, 80)).save(buf, format='JPEG')
        sample_jpg = buf.getvalue()

        class VisionGuiDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.vision_step = 0
                self.saw_image_in_brain = False

            async def complete_json(self, system, messages, *, max_tokens=700, image_bytes=None, image_mime='image/jpeg'):
                if image_bytes:
                    self.saw_image_in_brain = True
                user_msg = messages[-1]['content']
                if '打开 Safari' in user_msg:
                    return {'kind': 'gui', 'ack': '好的，这就打开。', 'goal': '打开 Safari 浏览器', 'motion': '轻轻点头'}
                return {'kind': 'chat', 'say': '屏幕上是一个深蓝色窗口。', 'motion': '微笑'}

            async def complete_vision_text(self, system, user_text, image_bytes, mime_type='image/jpeg', *, max_tokens=220):
                self.vision_step += 1
                if self.vision_step == 1:
                    return 'open_app "Safari"'
                return 'say "Safari 已经打开啦。"\ndone "已打开 Safari"'

        executor = DryRunExecutor()
        runner = SkydiveRunner(
            executor=executor,
            capture_fn=lambda seq: ScreenFrame(sample_jpg, 320, 180, seq=seq),
            max_steps=5,
            settle_ms=50,
        )
        ds = VisionGuiDS()
        said, statuses = [], []
        task = runner.start(
            ds,
            '打开 Safari',
            on_say=lambda text, motion: said.append((text, motion)),
            on_status=lambda st: statuses.append((st['state'], st['running'])),
        )
        await asyncio.wait_for(task, 5.0)
        self.assertEqual(runner.state, 'done')
        self.assertEqual([c.verb for c in executor.executed], ['open_app'])
        self.assertEqual(said[-1][0], 'Safari 已经打开啦。')
        self.assertIn(('running', True), statuses)
        self.assertEqual(statuses[-1], ('done', False))

        # Test HTTP /api/dsh/brain 3-way routing & screen capture + /api/dsh/gui/*
        with tempfile.TemporaryDirectory() as tmp:
            origin = {'origin': 'http://127.0.0.1:61379'}
            app = create_app(ds=ds, vad_factory=VAD, data_dir=tmp, skydive=runner)
            with TestClient(app) as client:
                r_screen = client.post('/api/dsh/brain', headers=origin, json={
                    'text': '帮我看下屏幕是什么', 'screen_vision': True, 'gui_control': True,
                }).json()
                self.assertEqual(r_screen['kind'], 'chat')
                self.assertTrue(ds.saw_image_in_brain)

                r_gui = client.post('/api/dsh/brain', headers=origin, json={
                    'text': '帮我打开 Safari', 'screen_vision': False, 'gui_control': True,
                }).json()
                self.assertEqual(r_gui['kind'], 'gui')
                self.assertIn('Safari', r_gui['goal'])

                # gui_control=False gracefully degrades gui -> task
                r_fallback = client.post('/api/dsh/brain', headers=origin, json={
                    'text': '帮我打开 Safari', 'screen_vision': False, 'gui_control': False,
                }).json()
                self.assertEqual(r_fallback['kind'], 'task')

                st = client.get('/api/dsh/gui/status', headers=origin).json()
                self.assertIn('permissions', st)

                # gui_max_steps 可持久化配置并校验边界 (5..100)
                cfg = client.post('/api/dsh/settings', headers=origin, json={'gui_max_steps': 50}).json()
                self.assertEqual(cfg['gui_max_steps'], 50)
                bad_cfg = client.post('/api/dsh/settings', headers=origin, json={'gui_max_steps': 2})
                self.assertEqual(bad_cfg.status_code, 422)

                # 验证正在执行 Skydive 时，用户直接发新指令（语音/文字纠偏）会立刻刹停 Skydive
                class SlowVisionDS(VisionGuiDS):
                    async def complete_vision_text(self, system, user_text, image_bytes, mime_type='image/jpeg', *, max_tokens=220):
                        await asyncio.sleep(1.5)
                        return 'wait 500'

                slow_ds = SlowVisionDS()
                slow_runner = SkydiveRunner(
                    executor=DryRunExecutor(),
                    capture_fn=lambda seq: ScreenFrame(sample_jpg, 320, 180, seq=seq),
                    max_steps=10,
                    settle_ms=50,
                )
                app_barge = create_app(ds=slow_ds, vad_factory=VAD, data_dir=tmp, skydive=slow_runner)
                with TestClient(app_barge) as c2:
                    c2.post('/api/dsh/gui/run', headers=origin, json={'goal': '打开某页面'})
                    self.assertTrue(c2.get('/api/dsh/gui/status', headers=origin).json()['running'])
                    # 用户不等它跑完，直接发纠偏语句 → 立刻打断 Skydive 并由前台接管
                    corr = c2.post('/api/dsh/brain', headers=origin, json={
                        'text': '别点了，停下', 'gui_control': True,
                    }).json()
                    self.assertEqual(corr['kind'], 'chat')
                    self.assertFalse(c2.get('/api/dsh/gui/status', headers=origin).json()['running'])

        # 验证 Skydive 操作中间步骤不提前播报，仅在全部确认 done 时统一播报 1 次（且不带默认 motion）
        class DoneOnlySayDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.step = 0
                self.warm_count = 0

            def warm_tts(self):
                self.warm_count += 1

            async def complete_vision_text(self, system, user_text, image_bytes, mime_type='image/jpeg', *, max_tokens=220):
                self.step += 1
                if self.step == 1:
                    return 'click 500 300\nsay "正在点开。"'
                if self.step == 2:
                    return 'click 510 310'
                return 'say "视频已经打开啦。"\ndone "视频已打开"'

        early_ds = DoneOnlySayDS()
        early_said = []
        early_exec = DryRunExecutor()
        early_runner = SkydiveRunner(
            executor=early_exec,
            capture_fn=lambda seq: ScreenFrame(sample_jpg, 320, 180, seq=seq),
            max_steps=5,
            settle_ms=30,
        )
        await asyncio.wait_for(
            early_runner.start(early_ds, '点开视频', on_say=lambda txt, m: early_said.append((early_ds.step, txt, m))),
            5.0,
        )
        self.assertEqual(early_runner.state, 'done')
        # 仅在最后一步 done 时播报 1 次，且 motion 为空（不触发 prompt_update）
        self.assertEqual(early_said, [(3, '视频已经打开啦。', '')])
        self.assertGreaterEqual(early_ds.warm_count, 3)

        # 验证：不传 motion 时零 prompt_update；前台显式动作不被 motion_cooldown_s 屏蔽；自动微动作仍受冷却期约束
        async def noop_send(kind, **fields):
            pass

        h3_audio_only = BridgeH3()
        bridge_quiet = DshAvatar(noop_send, FakeDeepSeek(), h3_audio_only, 'base',
                                 idle_motion_interval_s=0.0, motion_cooldown_s=12.0)
        f1 = asyncio.create_task(bridge_quiet.feed())
        w1 = asyncio.create_task(bridge_quiet.worker())
        try:
            bridge_quiet.flow(60, 60, False)
            bridge_quiet.speak('a1', '只发音频不切词。', '', False)
            await asyncio.sleep(0.25)
            self.assertEqual(h3_audio_only.prompt_updates, [])
            # 连续两次显式动作（跨过单个 H3 0.7s chunk，仍在 12s 冷却期内）都不应被冷却期挡住
            bridge_quiet.speak('a2', '第一次点头。' * 8, '点头', False)
            await asyncio.sleep(0.85)
            bridge_quiet.speak('a3', '紧接着挥手。' * 8, '挥手', False)
            await asyncio.sleep(0.85)
            self.assertTrue(any('点头' in p for _, p in h3_audio_only.prompt_updates))
            self.assertTrue(any('挥手' in p for _, p in h3_audio_only.prompt_updates))
        finally:
            f1.cancel()
            w1.cancel()
            await asyncio.gather(f1, w1, return_exceptions=True)

        # 验证：(1) 自动微动作不阻塞用户显式动作；(2) SpeechStream 流式晚到的 motion 仍会送入 H3
        h3_late = BridgeH3()
        bridge_late = DshAvatar(noop_send, FakeDeepSeek(), h3_late, 'base',
                                idle_motion_interval_s=0.1, idle_motion_duration_s=1.0,
                                motion_cooldown_s=12.0)
        f2 = asyncio.create_task(bridge_late.feed())
        w2 = asyncio.create_task(bridge_late.worker())
        try:
            bridge_late.flow(60, 60, False)
            # 先等自动微动作触发
            await asyncio.sleep(0.25)
            # 紧接着流式启动时 motion=''，晚到 finish 时才传入 '双手比心'
            stream = bridge_late.start_speech_stream('m1', '可以呀，', motion='')
            stream.finish('可以呀，双手比个心给你～', motion='双手比心')
            await asyncio.sleep(0.35)
            self.assertTrue(any('双手比心' in p for _, p in h3_late.prompt_updates))
        finally:
            f2.cancel()
            w2.cancel()
            await asyncio.gather(f2, w2, return_exceptions=True)

        # 验证 DeepSeek.warm_tts() 不会重复销毁已建好的新鲜热连接
        opens = 0

        class FakeWarmWS:
            closed = False

        class FakeWarmCtx:
            async def __aenter__(self):
                nonlocal opens
                opens += 1
                return FakeWarmWS()

            async def __aexit__(self, *exc):
                return None

        ds_warm = DeepSeek('test', tts_connect=lambda url: FakeWarmCtx())
        try:
            ds_warm.warm_tts()
            await asyncio.sleep(0.05)
            ds_warm.warm_tts()
            ds_warm.warm_tts()
            await asyncio.sleep(0.05)
            self.assertEqual(opens, 1)
        finally:
            await ds_warm.aclose()

    async def test_front_desk_streaming_first_clause_to_dsh_tts(self):
        from avatar_lite.front_desk import FrontDesk, extract_chat_stream, split_stream_clauses

        # 验证增量 JSON 解析兼容 kind/motion/say 与 kind/say/motion 两种顺序，且忽略非 chat
        self.assertEqual(
            extract_chat_stream('{"kind":"chat","motion":"","say":"好的，我看看这个页面，'),
            ('chat', '', '好的，我看看这个页面，', False),
        )
        self.assertEqual(
            extract_chat_stream('{"kind":"chat","say":"没问题","motion":"微笑"}'),
            ('chat', '微笑', '没问题', True),
        )
        self.assertEqual(
            extract_chat_stream('{"kind":"gui","ack":"","goal":"打开设置"}'),
            ('gui', '', '', False),
        )
        clauses, off = split_stream_clauses('好的，我看看这个开票弹窗，里面显示金额是 450 元。', first_chunk=True)
        self.assertEqual(clauses[0], '好的，我看看这个开票弹窗，')
        self.assertGreater(off, 10)

        # 端到端验证：LLM 还在吐第二句时，第一句已送进 DshAvatar 的 TTS 流！
        gate = asyncio.Event()
        tts_received = []
        tts_got_first = asyncio.Event()

        class StreamingDS(FakeDeepSeek):
            async def stream_json(self, system, messages, *, max_tokens=700, image_bytes=None,
                                  image_mime='image/jpeg', image_detail='high'):
                yield '{"kind":"chat","motion":"","say":"'
                yield '好的，我看看这个开票弹窗，'
                # 阻塞等待确认 TTS 在 LLM 结束前就已拿到首句
                await asyncio.wait_for(gate.wait(), 3.0)
                yield '里面显示金额是 450 元。"}'

            async def tts(self, texts, on_pcm):
                async for part in texts:
                    tts_received.append(part)
                    if len(tts_received) == 1:
                        tts_got_first.set()
                        gate.set()
                    await on_pcm(b'\x01\x00' * 2400)

        ds = StreamingDS()
        events = []

        async def send(kind, **fields):
            events.append((kind, fields))

        h3 = BridgeH3()
        bridge = DshAvatar(send, ds, h3, 'base', idle_motion_interval_s=0.0)
        desk = FrontDesk(ds)
        f_task = asyncio.create_task(bridge.feed())
        w_task = asyncio.create_task(bridge.worker())
        stream_ref = None
        try:
            bridge.flow(30, 30, False)

            def on_chunk(chunk, motion):
                nonlocal stream_ref
                if stream_ref is None:
                    stream_ref = bridge.start_speech_stream('chat-stream-1', chunk, motion=motion)
                else:
                    stream_ref.push(chunk)

            res = await desk.handle(
                '帮我看看这个开票弹窗',
                on_chat_chunk=on_chunk,
                on_chat_finish=lambda full, _m: stream_ref.finish(full) if stream_ref else None,
                on_chat_abort=lambda: stream_ref.abort() if stream_ref else None,
            )
            self.assertTrue(tts_got_first.is_set())
            self.assertEqual(res['kind'], 'chat')
            self.assertTrue(res.get('streamed'))
            await asyncio.sleep(0.2)
            self.assertEqual(tts_received, ['好的，我看看这个开票弹窗，', '里面显示金额是 450 元。'])
            kinds = [k for k, _ in events]
            self.assertIn('speech.started', kinds)
            self.assertIn('speech.done', kinds)

            # 验证打断会中止正在进行的 SpeechStream 并递增 interrupt_seq
            seq_before = bridge.interrupt_seq
            s2 = bridge.start_speech_stream('chat-stream-2', '第一句，', motion='')
            await asyncio.sleep(0.05)
            await bridge.interrupt()
            self.assertEqual(bridge.interrupt_seq, seq_before + 1)
            self.assertTrue(s2.aborted)
            self.assertFalse(s2.push('打断后的残余句子'))
        finally:
            f_task.cancel()
            w_task.cancel()
            await asyncio.gather(f_task, w_task, return_exceptions=True)

    async def test_skydive_miniskydive_pixel_coords_crosshair_and_dual_mode_reflect(self):
        from PIL import Image
        from avatar_lite.computer_use import (
            DryRunExecutor, ScreenFrame, SkydiveRunner, annotate_pointer_marker,
            coords_to_logical, parse_gui_command, parse_reflection_json, run_safe_bash,
        )

        # 1) 验证默认 exact pixel 坐标系映射 + 兼容 normalized=True
        px, py = coords_to_logical(640, 360, frame=ScreenFrame(b'', 1280, 720), bounds=(0.0, 0.0, 1440.0, 900.0))
        self.assertAlmostEqual(px, 720.0)
        self.assertAlmostEqual(py, 450.0)
        px_norm, py_norm = coords_to_logical(500, 450, bounds=(1440.0, 0.0, 1440.0, 900.0), normalized=True)
        self.assertAlmostEqual(px_norm, 2160.0)
        self.assertAlmostEqual(py_norm, 405.0)

        # 2) 验证红十字落点标注会真实改动图像像素
        buf = io.BytesIO()
        Image.new('RGB', (320, 180), (40, 50, 60)).save(buf, format='JPEG')
        jpg = buf.getvalue()
        raw_frame = ScreenFrame(jpg, 320, 180, seq=1)
        annotated, pt = annotate_pointer_marker(
            raw_frame,
            [type('R', (), {'command': parse_gui_command('click 160 90'), 'ok': True})()],
            coord_space='pixel',
        )
        self.assertEqual(pt, (160, 90))
        self.assertNotEqual(annotated.jpeg_bytes, raw_frame.jpeg_bytes)

        # 3) 验证严格 1-action-per-step + 红十字反馈 + 重复动作触发 LOW_THINK_REFLECT JSON 校验与继续执行
        class DualModeDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.calls = []

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                last_content = messages[-1]['content']
                last_text = last_content[0]['text'] if isinstance(last_content, list) else str(last_content)
                n_imgs = sum(
                    1 for m in messages if isinstance(m.get('content'), list)
                    for part in m['content'] if isinstance(part, dict) and part.get('type') == 'image_url'
                )
                self.calls.append({'thinking': thinking, 'text': last_text, 'n_imgs': n_imgs})
                if thinking:
                    # 第一次反思（收到重复循环警告）：返回 should_continue=True 与下一步计划
                    if sum(1 for c in self.calls if c['thinking']) == 1:
                        return json.dumps({
                            'task_completed': False,
                            'should_continue': True,
                            'next_action_plan': 'Step 1: click 200 120 to submit form.',
                        })
                    # 第二次反思（fast 输出 done 后严格校验）：确认完成
                    return json.dumps({
                        'task_completed': True,
                        'should_continue': False,
                        'next_action_plan': 'say "表单已经提交啦。"',
                    })
                fast_n = sum(1 for c in self.calls if not c['thinking'])
                if fast_n in (1, 2):
                    # 故意连吐两行，验证 strict 1-action-per-step 只执行第一条；第 2 步重复相同 click 触发 _detect_cycle
                    return 'click 120 80\ntype "should-not-blind-chain"'
                if fast_n == 3:
                    return 'click 200 120'
                return 'done "表单已提交"'

        ds = DualModeDS()
        executor = DryRunExecutor()
        runner = SkydiveRunner(
            executor=executor,
            capture_fn=lambda seq: ScreenFrame(jpg, 320, 180, seq=seq),
            max_steps=6,
            settle_ms=10,
        )
        said = []
        await asyncio.wait_for(
            runner.start(ds, '提交表单', on_say=lambda t, m: said.append((t, m))),
            5.0,
        )
        self.assertEqual(runner.state, 'done')
        # 严格 1-action-per-step：前两步不会盲连执行第二行 type
        self.assertEqual([(c.verb, c.args.get('x')) for c in executor.executed], [('click', 120), ('click', 120), ('click', 200)])
        # 第 2 步 fast 收到红十字精确落点提示
        fast_calls = [c for c in ds.calls if not c['thinking']]
        self.assertIn('red crosshair marks exact landing point 120, 80', fast_calls[1]['text'])
        # 第 1 次 reflect 收到循环警告，第 2 次 reflect 审核 done 后放行并播报
        reflect_calls = [c for c in ds.calls if c['thinking']]
        self.assertEqual(len(reflect_calls), 2)
        self.assertIn('repeating loop', reflect_calls[0]['text'])
        self.assertTrue(all(c['n_imgs'] <= 6 for c in ds.calls))
        # 验证 Append-Only 共享前缀：反思与快执行共用完全相同的历史消息前缀，且仅在超过 6 图时批量裁剪并保留首帧
        mem_turns = [{'user_text': f'turn {i}', 'image_b64': f'img{i}', 'assistant': f'ok{i}'} for i in range(6)]
        built = SkydiveRunner._build_messages(mem_turns, 'turn 6', ScreenFrame(jpg, 320, 180, seq=7))
        kept_b64s = [
            p['image_url']['url']
            for m in built[:-1] if isinstance(m.get('content'), list)
            for p in m['content'] if isinstance(p, dict) and p.get('type') == 'image_url'
        ]
        # 触发批量裁剪：固定保留第 0 帧初始图 + 最近 2 帧历史图，中间帧裁剪
        self.assertEqual(len(kept_b64s), 3)
        self.assertIn('img0', kept_b64s[0])
        self.assertIn('img4', kept_b64s[1])
        self.assertIn('img5', kept_b64s[2])
        self.assertEqual(said, [('表单已经提交啦。', '')])

        # 4) 验证默认关闭 run_bash（操屏纯键鼠），以及显式开启 allow_slow_bash=True 时 escalate + run_bash 安全执行与危险命令拦截
        from avatar_lite.computer_use import GUI_AGENT_SYSTEM
        self.assertFalse(SkydiveRunner(executor=DryRunExecutor()).allow_slow_bash)
        self.assertNotIn('run_bash', GUI_AGENT_SYSTEM)
        self.assertNotIn('escalate', GUI_AGENT_SYSTEM)
        blocked_res = await run_safe_bash('rm -rf /')
        self.assertTrue(blocked_res.blocked)
        self.assertEqual(parse_reflection_json('```json\n{"task_completed": true, "should_continue": false, "next_action_plan": ""}\n```').task_completed, True)

        class EscalateBashDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.reflect_texts = []

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                last_content = messages[-1]['content']
                last_text = last_content[0]['text'] if isinstance(last_content, list) else str(last_content)
                if not thinking:
                    return 'escalate "inspect spreadsheet via python"'
                self.reflect_texts.append(last_text)
                if len(self.reflect_texts) == 1:
                    return json.dumps({
                        'task_completed': False,
                        'should_continue': True,
                        'next_action_plan': 'run_bash echo SKYDIVE_BASH_OK',
                    })
                return json.dumps({
                    'task_completed': True,
                    'should_continue': False,
                    'next_action_plan': 'say "表格已用脚本改好啦。"',
                })

        bash_ds = EscalateBashDS()
        bash_said = []
        bash_runner = SkydiveRunner(
            executor=DryRunExecutor(),
            capture_fn=lambda seq: ScreenFrame(jpg, 320, 180, seq=seq),
            max_steps=4,
            settle_ms=10,
            allow_slow_bash=True,
        )
        await asyncio.wait_for(
            bash_runner.start(bash_ds, '把表格第3行清记删掉', on_say=lambda t, m: bash_said.append((t, m))),
            5.0,
        )
        self.assertEqual(bash_runner.state, 'done')
        self.assertEqual(len(bash_ds.reflect_texts), 2)
        self.assertIn('SKYDIVE_BASH_OK', bash_ds.reflect_texts[1])
        self.assertEqual(bash_said, [('表格已用脚本改好啦。', '')])

    async def test_virtual_cursor_overlay_math_and_runner_hooks(self):
        from PIL import Image
        from avatar_lite.computer_use import DryRunExecutor, ScreenFrame, SkydiveRunner
        from avatar_lite.overlay_cursor import (
            TIP_X, TIP_Y, WIN_H, VirtualCursorOverlay, quartz_to_cocoa_origin,
        )

        # 验证 Quartz top-left 到 AppKit bottom-left 坐标换算（主屏与右侧副屏）
        ox, oy = quartz_to_cocoa_origin(700.0, 400.0, main_height=982.0)
        self.assertAlmostEqual(ox, 700.0 - TIP_X)
        self.assertAlmostEqual(oy, (982.0 - 400.0) - (WIN_H - TIP_Y))
        ox2, oy2 = quartz_to_cocoa_origin(1800.0, 1080.0, main_height=982.0)
        self.assertAlmostEqual(ox2, 1800.0 - TIP_X)
        self.assertAlmostEqual(oy2, (982.0 - 1080.0) - (WIN_H - TIP_Y))

        # 禁用态 VirtualCursorOverlay 不拉起子进程且全部调用安全空操作
        disabled = VirtualCursorOverlay(enabled=False)
        disabled.move(100, 100)
        disabled.click(100, 100)
        disabled.badge('测试', pulse=True)
        disabled.hide()
        disabled.close()
        self.assertIsNone(disabled._proc)

        # 验证 SkydiveRunner 生命周期正确驱动虚拟光标 badge / hide / close
        class RecordingCursor:
            def __init__(self):
                self.events = []

            def badge(self, label, *, x=None, y=None, pulse=False):
                self.events.append(('badge', label, pulse))

            def hide(self):
                self.events.append(('hide',))

            def close(self):
                self.events.append(('close',))

        buf = io.BytesIO()
        Image.new('RGB', (160, 90), (20, 30, 40)).save(buf, format='JPEG')
        jpg = buf.getvalue()

        class OneStepDS(FakeDeepSeek):
            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                return 'say "好了。"\ndone "好了"'

        rec = RecordingCursor()
        runner = SkydiveRunner(
            executor=DryRunExecutor(),
            capture_fn=lambda seq: ScreenFrame(jpg, 160, 90, seq=seq),
            cursor=rec,
            max_steps=3,
            settle_ms=30,
        )
        await asyncio.wait_for(runner.start(OneStepDS(), '测试虚拟光标'), 5.0)
        runner.close()
        self.assertEqual(rec.events[0][0], 'badge')
        self.assertIn(('hide',), rec.events)
        self.assertEqual(rec.events[-1], ('close',))

    async def test_full_duplex_gui_steer_verbal_stop_and_vad_hooks(self):
        from PIL import Image
        from avatar_lite.computer_use import (
            DryRunExecutor, ScreenFrame, SkydiveRunner, is_gui_stop_command,
        )

        # 1) 区分口头停止指令（任何喊停/别操作/我自己来）与带明确新操作目标的纠偏指令
        for stop_txt in (
            '停', '停下', '停停停。', 'Ting.', '别点了别点了', '别点了。', '算了吧', '先停一下',
            '停下来，我自己来操作吧', '停一下，不用打开浏览器了', '停止操作电脑', 'stop',
        ):
            self.assertTrue(is_gui_stop_command(stop_txt), stop_txt)
        for steer_txt in ('别点那个，点右边蓝色的', '停一下，邮箱是 alice@example.com', '点确认按钮', '换用 Safari 打开'):
            self.assertFalse(is_gui_stop_command(steer_txt), steer_txt)

        # 2) 验证 SkydiveRunner.steer() 打断阻塞中的旧 LLM 推理、保留历史帧并立刻按纠偏执行
        buf = io.BytesIO()
        Image.new('RGB', (160, 90), (25, 35, 45)).save(buf, format='JPEG')
        jpg = buf.getvalue()
        in_step2 = asyncio.Event()
        seen_prompts = []

        class SteerableDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.n = 0

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                if thinking:
                    return json.dumps({
                        'task_completed': True,
                        'should_continue': False,
                        'next_action_plan': 'say "已点右边按钮。"',
                    })
                self.n += 1
                last_user = messages[-1]['content'][0]['text']
                seen_prompts.append((self.n, len(messages), last_user))
                if self.n == 1:
                    return 'click 200 300'
                if self.n == 2:
                    in_step2.set()
                    await asyncio.sleep(5.0)  # 模拟旧路径慢推理，应被 steer() 立刻抢占取消
                    return 'click 200 300'
                return 'click 800 500\nsay "已点右边按钮。"\ndone "完成"'

        class RecCursor:
            def __init__(self):
                self.badges = []
                self.hidden = 0

            def badge(self, label, *, x=None, y=None, pulse=False):
                self.badges.append(label)

            def hide(self):
                self.hidden += 1

        ex = DryRunExecutor()
        cur = RecCursor()
        runner = SkydiveRunner(
            executor=ex,
            capture_fn=lambda seq: ScreenFrame(jpg, 160, 90, seq=seq),
            cursor=cur,
            max_steps=6,
            settle_ms=30,
        )
        task = runner.start(SteerableDS(), '点击目标按钮')
        await asyncio.wait_for(in_step2.wait(), 3.0)
        # 杂音/口头禅不会抢占当前推理
        self.assertFalse(runner.steer('Yeah.'))
        self.assertFalse(runner.steer('Okay.'))
        self.assertFalse(runner.steer('嗯。'))
        self.assertFalse(runner.steer('开。'))
        # 真实纠偏立即抢占并生效
        self.assertTrue(runner.steer('改点右边蓝色按钮'))
        await asyncio.wait_for(task, 3.0)
        self.assertEqual(runner.state, 'done')
        self.assertIn('改点右边蓝色按钮', seen_prompts[-1][2])
        self.assertGreaterEqual(seen_prompts[-1][1], 3)
        self.assertEqual([(c.verb, c.args.get('x')) for c in ex.executed], [('click', 200), ('click', 800)])
        self.assertTrue(any('纠偏' in b for b in cur.badges))
        self.assertGreaterEqual(cur.hidden, 1)

        # 3) 验证 DshAvatar 在 on_vad_end 与 on_user_text 拦截（操屏纠偏）后立刻释放麦克风且不发 user.text
        vad_ended = []
        intercepted = []
        sent = []

        async def send(kind, **fields):
            sent.append((kind, fields))

        async def on_user_text(text):
            intercepted.append(text)
            return True

        ep = FakeEndpoint()
        bridge = DshAvatar(
            send, FakeDeepSeek(), BridgeH3(), 'base',
            endpoint=ep, on_vad_end=lambda: vad_ended.append(True), on_user_text=on_user_text,
        )
        await bridge.mic(b'\x01\x00' * 512)
        await bridge.mic(b'\x01\x00' * 512)
        await asyncio.sleep(0.05)
        self.assertEqual(vad_ended, [True])
        self.assertEqual(intercepted, ['你好'])
        self.assertFalse(bridge.mic_suspended)
        self.assertFalse(any(k == 'user.text' for k, _ in sent))

    async def test_skydive_repeat_loop_escalates_to_system2_even_when_frames_differ(self):
        from PIL import Image
        import io
        from avatar_lite.computer_use import DryRunExecutor, ScreenFrame, SkydiveRunner

        frames = []
        for idx in range(5):
            buf = io.BytesIO()
            color = (20 + idx * 50, 40, 220 - idx * 40)
            Image.new('RGB', (160, 90), color).save(buf, format='JPEG')
            frames.append(buf.getvalue())

        thinking_flags = []
        prompts = []

        class LoopDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.fast_n = 0
                self.reflect_n = 0

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                thinking_flags.append(bool(thinking))
                last_c = messages[-1]['content']
                prompts.append(last_c[0]['text'] if isinstance(last_c, list) else str(last_c))
                if thinking:
                    self.reflect_n += 1
                    if self.reflect_n == 1:
                        return json.dumps({
                            'task_completed': False,
                            'should_continue': True,
                            'next_action_plan': 'Abandon loop and click 40 40.',
                        })
                    return json.dumps({
                        'task_completed': True,
                        'should_continue': False,
                        'next_action_plan': 'say "已换策略完成。"',
                    })
                self.fast_n += 1
                if self.fast_n <= 4:
                    # 2-step oscillating loop: click -> hotkey -> click -> hotkey
                    return 'click 810 155' if self.fast_n % 2 == 1 else 'hotkey cmd+f'
                return 'say "已换策略完成。"\ndone "完成"'

        ex = DryRunExecutor()
        runner = SkydiveRunner(
            executor=ex,
            capture_fn=lambda seq: ScreenFrame(frames[(seq - 1) % len(frames)], 160, 90, seq=seq),
            max_steps=8,
            settle_ms=10,
        )
        await runner.start(LoopDS(), '查找并删除清记')
        self.assertEqual(runner.state, 'done')
        # 2-step 往复循环在第 4 步被 _detect_cycle 捕获并触发 LOW_THINK_REFLECT (thinking=True)
        self.assertEqual(thinking_flags[:5], [False, False, False, False, True])
        self.assertIn('2-step repeating loop', prompts[4])

    async def test_skydive_reflector_rejects_premature_done_and_continues(self):
        from PIL import Image
        import io
        from avatar_lite.computer_use import DryRunExecutor, ScreenFrame, SkydiveRunner

        buf = io.BytesIO()
        Image.new('RGB', (160, 90), (30, 80, 120)).save(buf, format='JPEG')
        jpg = buf.getvalue()

        fast_calls = []
        reflect_calls = []

        class PrematureDoneDS(FakeDeepSeek):
            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                last_c = messages[-1]['content']
                txt = last_c[0]['text'] if isinstance(last_c, list) else str(last_c)
                if thinking:
                    reflect_calls.append(txt)
                    if len(reflect_calls) == 1:
                        # 严格校验发现目标未生效，拒绝 task_completed 并下发新计划
                        return json.dumps({
                            'task_completed': False,
                            'should_continue': True,
                            'next_action_plan': 'Workbook is not open yet; double_click 413 357.',
                        })
                    return json.dumps({
                        'task_completed': True,
                        'should_continue': False,
                        'next_action_plan': 'say "表格已打开啦。"',
                    })
                fast_calls.append(txt)
                if len(fast_calls) == 1:
                    return 'click 413 357\ndone "表格已打开"'
                return 'double_click 413 357\ndone "已确认打开"'

        ex = DryRunExecutor()
        runner = SkydiveRunner(
            executor=ex,
            capture_fn=lambda seq: ScreenFrame(jpg, 160, 90, seq=seq),
            max_steps=5,
            settle_ms=10,
        )
        await runner.start(PrematureDoneDS(), '打开 11.17剧本.xlsx')
        self.assertEqual(runner.state, 'done')
        self.assertEqual(len(fast_calls), 2)
        self.assertEqual(len(reflect_calls), 2)
        self.assertIn('double_click 413 357', fast_calls[1])

    async def test_unified_exec_mode_voice_switching_and_long_bash_fallback(self):
        from PIL import Image
        from avatar_lite.computer_use import DryRunExecutor, ScreenFrame, SkydiveRunner

        # 1) 验证统一执行模式（auto / gui / agent）持久化与语音切换（含同轮切换+执行）
        class ModeSwitchDS(FakeDeepSeek):
            async def complete_json(self, system, messages, *, max_tokens=700, image_bytes=None):
                last = messages[-1]['content']
                if '切到操屏模式' in last:
                    return {'kind': 'chat', 'motion': '', 'say': '好的，已切到优先操屏模式。', 'switch_mode': 'gui'}
                if '打开操屏帮我点确定' in last:
                    return {'kind': 'gui', 'ack': '', 'goal': '点击屏幕上的确定按钮', 'motion': '', 'switch_mode': 'gui'}
                if '切到后台模式' in last:
                    return {'kind': 'chat', 'motion': '', 'say': '好的，后续任务交给后台处理。', 'switch_mode': 'agent'}
                return {'kind': 'chat', 'motion': '', 'say': '收到。'}

        origin = {'origin': 'http://127.0.0.1:61379'}
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(ds=ModeSwitchDS(), vad_factory=VAD, data_dir=tmp)
            with TestClient(app) as client:
                # 初始默认 agent 模式
                s0 = client.get('/api/dsh/settings', headers=origin).json()
                self.assertEqual(s0['exec_mode'], 'agent')
                self.assertFalse(s0['gui_control'])

                # 在 agent 模式下说话同时切换操屏并执行 → 本轮直接返回 kind=gui 且持久化 exec_mode='gui'
                r1 = client.post('/api/dsh/brain', headers=origin, json={
                    'text': '打开操屏帮我点确定', 'exec_mode': 'agent',
                }).json()
                self.assertEqual(r1['kind'], 'gui')
                self.assertEqual(r1['exec_mode'], 'gui')
                self.assertTrue(r1['gui_control'])
                self.assertEqual(client.get('/api/dsh/settings', headers=origin).json()['exec_mode'], 'gui')

                # 说话切回后台模式 → 同步落盘 exec_mode='agent' & gui_control=False
                r2 = client.post('/api/dsh/brain', headers=origin, json={
                    'text': '切到后台模式', 'exec_mode': 'gui',
                }).json()
                self.assertEqual(r2['kind'], 'chat')
                self.assertEqual(r2['exec_mode'], 'agent')
                self.assertFalse(r2['gui_control'])
                s2 = client.get('/api/dsh/settings', headers=origin).json()
                self.assertEqual(s2['exec_mode'], 'agent')
                self.assertFalse(s2['gui_control'])

        # 2) 验证慢思考非 JSON 兜底不再把 >300 字符的 run_bash 命令截断
        buf = io.BytesIO()
        Image.new('RGB', (160, 90), (20, 40, 60)).save(buf, format='JPEG')
        jpg = buf.getvalue()
        long_marker = 'LONG_MARKER_' + ('X' * 340) + '_END'

        class LongRawBashDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.reflect_inputs = []

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                last_c = messages[-1]['content']
                txt = last_c[0]['text'] if isinstance(last_c, list) else str(last_c)
                if not thinking:
                    return 'escalate "run long bash"'
                self.reflect_inputs.append(txt)
                if len(self.reflect_inputs) == 1:
                    # 故意不包 JSON，且长度 > 360 字符
                    return f'run_bash echo {long_marker}'
                return json.dumps({'task_completed': True, 'should_continue': False, 'next_action_plan': 'say "好了。"'})

        long_ds = LongRawBashDS()
        runner = SkydiveRunner(
            executor=DryRunExecutor(),
            capture_fn=lambda seq: ScreenFrame(jpg, 160, 90, seq=seq),
            max_steps=4,
            settle_ms=10,
            allow_slow_bash=True,
        )
        await asyncio.wait_for(runner.start(long_ds, '测试长命令不截断'), 5.0)
        self.assertEqual(runner.state, 'done')
        self.assertEqual(len(long_ds.reflect_inputs), 2)
        self.assertIn(long_marker, long_ds.reflect_inputs[1])

        # 3) 验证 AI 自己执行 press ESC 不会触发 is_esc_pressed() 急停自杀，且 annotate_pointer_marker 保留 bounds
        from avatar_lite.computer_use import annotate_pointer_marker, parse_gui_command
        f_with_bounds = ScreenFrame(jpg, 160, 90, seq=1, bounds=(-206.0, -1152.0, 2048.0, 1152.0))
        ann_f, _ = annotate_pointer_marker(
            f_with_bounds,
            [type('R', (), {'command': parse_gui_command('click 80 45'), 'ok': True})()],
            coord_space='pixel',
        )
        self.assertEqual(ann_f.bounds, (-206.0, -1152.0, 2048.0, 1152.0))

        esc_state = {'pressed': False}

        class EscExec(DryRunExecutor):
            async def execute(self, cmd, frame):
                res = await super().execute(cmd, frame)
                if cmd.verb == 'press' and 'esc' in (cmd.args.get('keys') or []):
                    esc_state['pressed'] = True
                return res

        reflect_tokens = []

        class PressEscDS(FakeDeepSeek):
            def __init__(self):
                super().__init__()
                self.fast_n = 0

            async def complete_vision_messages(self, system, messages, *, max_tokens=260, thinking=False):
                if thinking:
                    reflect_tokens.append(max_tokens)
                    return json.dumps({'task_completed': True, 'should_continue': False, 'next_action_plan': 'say "弹窗已关。"'})
                self.fast_n += 1
                if self.fast_n == 1:
                    return 'press esc'
                esc_state['pressed'] = False
                return 'done "弹窗已关"'

        with patch('avatar_lite.computer_use.is_esc_pressed', side_effect=lambda: esc_state['pressed']):
            esc_runner = SkydiveRunner(
                executor=EscExec(),
                capture_fn=lambda seq: ScreenFrame(jpg, 160, 90, seq=seq, bounds=(0.0, 0.0, 1512.0, 982.0)),
                max_steps=4,
                settle_ms=10,
            )
            await asyncio.wait_for(esc_runner.start(PressEscDS(), '按 ESC 关掉弹窗'), 5.0)
            self.assertEqual(esc_runner.state, 'done')
            self.assertEqual(reflect_tokens, [4096])

        # 4) 验证微小坐标抖动（click 340 70 vs click 341 69）可被 _step_cycle_signature + _detect_cycle 立即捕获
        from avatar_lite.computer_use import DesktopExecutor, NullCursorOverlay, _detect_cycle, _step_cycle_signature
        s1 = _step_cycle_signature(parse_gui_command('click 340 70'))
        s2 = _step_cycle_signature(parse_gui_command('click 341 69'))
        self.assertEqual(s1, s2)
        self.assertEqual(_detect_cycle([s1, s2]), 1)

        # 5) 验证纯 ASCII（如 "-1" / "D8"）走直接键盘 Unicode 注入，不触发 pbcopy/Cmd+V 粘贴（避免 Excel 多重选区报错）
        typed_unicode = []
        pasted_calls = []
        ex_real = DesktopExecutor(cursor=NullCursorOverlay())
        with patch.object(DesktopExecutor, '_type_unicode_sync', side_effect=lambda q, t: typed_unicode.append(t)), \
             patch('avatar_lite.computer_use.subprocess.run', side_effect=lambda *a, **kw: pasted_calls.append(a[0])), \
             patch('avatar_lite.computer_use.subprocess.check_output', return_value=b'orig'), \
             patch.object(DesktopExecutor, '_press_keys_sync'):
            ex_real._type_text_sync('-1')
            ex_real._type_text_sync('D8')
            ex_real._type_text_sync('你好中文')
        self.assertEqual(typed_unicode, ['-1', 'D8'])
        self.assertTrue(any('pbcopy' in cmd for cmd in pasted_calls))


class AudioOnlyModeTests(unittest.TestCase):
    def test_audio_only_mode_without_h3_and_mode_override(self):
        """验证无 H3 服务时仅凭 DeepSeek Key 即可通过 AudioOnlySession 直接 TTS 发声，且支持 ?mode=audio 回退。"""
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                'H3_WS_URL': '',
                'H3_FIRST_FRAME': '',
                'H3_PROMPT_FILE': '',
                'DEEPSEEK_API_KEY': '',
                'AVATAR_DATA_DIR': tmp,
                'AVATAR_MODE': 'auto',
                'MEM0_ENABLED': '0',
                'LOCAL_ASR_ENABLED': '0',
            }
            with patch.dict(os.environ, env, clear=False), \
                 patch('avatar_lite.app.DEEPSEEK_KEY_FILE', Path(tmp) / 'missing_key'):
                ds = FakeDeepSeek()
                app = create_app(ds=ds, vad_factory=VAD, data_dir=tmp)
                origin = {'origin': 'http://127.0.0.1:8788'}
                with TestClient(app) as client:
                    # 不配 H3 且无首帧图时，只要有 API Key 就直接以纯语音模式就绪
                    view0 = client.get('/api/dsh/settings', headers=origin).json()
                    self.assertFalse(view0['h3_ready'])
                    self.assertTrue(view0['audio_only'])
                    self.assertTrue(view0['ready'])

                    # 显式切 video 模式但未配 H3 => ready=False
                    v_video = client.post('/api/dsh/settings', json={'avatar_mode': 'video'}, headers=origin).json()
                    self.assertFalse(v_video['ready'])
                    self.assertFalse(v_video['audio_only'])

                    # 切回 auto => ready=True 且 audio_only=True
                    v_auto = client.post('/api/dsh/settings', json={'avatar_mode': 'auto'}, headers=origin).json()
                    self.assertTrue(v_auto['ready'])
                    self.assertTrue(v_auto['audio_only'])

                    # 连 /v1/dsh-avatar：收到 audio.init + 空二进制 + audio.ready，播报输出 audio.chunk + PCM
                    with client.websocket_connect('/v1/dsh-avatar', headers=origin) as ws:
                        init_meta = ws.receive_json()
                        self.assertEqual(init_meta['type'], 'audio.init')
                        self.assertEqual(init_meta['sample_rate'], 24000)
                        init_bin = ws.receive_bytes()
                        self.assertEqual(init_bin, b'')
                        ready_msg = ws.receive_json()
                        self.assertEqual(ready_msg['type'], 'audio.ready')

                        ws.send_json({'type': 'speak', 'id': 'ao-1', 'text': '你好，这是纯语音测试。'})
                        got_chunk = False
                        got_started = False
                        got_done = False
                        for _ in range(40):
                            msg = ws.receive()
                            if msg.get('text'):
                                payload = json.loads(msg['text'])
                                kind = payload.get('type')
                                if kind == 'speech.started':
                                    got_started = True
                                elif kind == 'audio.chunk':
                                    pcm_bytes = ws.receive_bytes()
                                    self.assertGreater(len(pcm_bytes), 0)
                                    got_chunk = True
                                    ws.send_json({'type': 'flow', 'played': payload['end_s'] + 0.5, 'buffered': payload['end_s'] + 0.5, 'paused': False})
                                elif kind == 'speech.done':
                                    got_done = True
                                    break
                        self.assertTrue(got_started)
                        self.assertTrue(got_chunk)
                        self.assertTrue(got_done)
                        ws.send_json({'type': 'stop'})

                    # 即使 avatar_mode=video，带 ?mode=audio 回退参数也能强制走纯语音
                    client.post('/api/dsh/settings', json={'avatar_mode': 'video'}, headers=origin)
                    with client.websocket_connect('/v1/dsh-avatar?mode=audio', headers=origin) as ws2:
                        init_meta2 = ws2.receive_json()
                        self.assertEqual(init_meta2['type'], 'audio.init')
                        ws2.receive_bytes()
                        ws2.send_json({'type': 'stop'})

    def test_audio_only_fractional_sample_end_s_does_not_stall(self):
        """回归测试：非整数毫秒 PCM（如 1001 样本）的 end_s 不被四舍五入截断，_wait_played 立即结束。"""
        async def scenario():
            from avatar_lite.audio_only import AudioOnlySession
            chunks = []

            async def on_media(meta, data):
                chunks.append((meta, data))

            sess = AudioOnlySession(on_media=on_media, audio_rate=24000)
            await sess.connect()
            # 1001 samples = 0.0417083333...s（旧 round(4) 会截成 0.0417 < 0.04170833 导致 12s 卡死）
            await sess.append_audio(b'\x01\x00' * 1001)
            audio_chunks = [m for m, _ in chunks if m.get('type') == 'audio.chunk']
            self.assertEqual(len(audio_chunks), 1)
            self.assertAlmostEqual(audio_chunks[0]['end_s'], 1001 / 24000, places=9)
            self.assertGreaterEqual(audio_chunks[0]['end_s'], 1001 / 24000)
            await sess.close()

        asyncio.run(scenario())

    def test_windows_gui_helpers_and_dispatch(self):
        """验证 Windows Win32 坐标映射、虚拟桌面归一化、快捷键兼容、Unicode 编码及 DesktopExecutor 分发。"""
        from avatar_lite.windows_gui import (
            KEYEVENTF_KEYUP,
            KEYEVENTF_UNICODE,
            build_unicode_inputs,
            map_windows_coords,
            normalize_to_win32_absolute,
            resolve_windows_vk,
            scroll_pixels_to_ticks,
        )
        # 1) 1280x720 截图像素坐标 -> 1920x1080 物理屏幕坐标
        px, py = map_windows_coords(640, 360, frame_width=1280, frame_height=720, bounds=(0.0, 0.0, 1920.0, 1080.0))
        self.assertAlmostEqual(px, 960, delta=2)
        self.assertAlmostEqual(py, 540, delta=2)

        # 2) 多屏虚拟桌面 (-1920, 0, 3840x1080) 归一化到 0..65535
        ax, ay = normalize_to_win32_absolute(0, 540, (-1920, 0, 3840, 1080))
        self.assertAlmostEqual(ax, 32768, delta=30)
        self.assertAlmostEqual(ay, 32768, delta=50)

        # 3) 快捷键映射：组合键 cmd+c -> ctrl (0x11)，单键 cmd/win -> LWIN (0x5B)
        self.assertEqual(resolve_windows_vk('cmd', in_combo=True), 0x11)
        self.assertEqual(resolve_windows_vk('cmd', in_combo=False), 0x5B)
        self.assertEqual(resolve_windows_vk('enter'), 0x0D)
        self.assertEqual(resolve_windows_vk('c'), ord('C'))

        # 4) 滚轮像素转刻度
        self.assertEqual(scroll_pixels_to_ticks(0), 0)
        self.assertEqual(scroll_pixels_to_ticks(3), 3)
        self.assertEqual(scroll_pixels_to_ticks(240), 4)

        # 5) Unicode 输入（中英文 + 回车 + emoji 代理对）
        events = build_unicode_inputs('A中\n😀')
        # A (2) + 中 (2) + \n (2 VK_RETURN) + 😀 surrogate pair (4) = 10 events
        self.assertEqual(len(events), 10)
        self.assertEqual(events[0].u.ki.wScan, ord('A'))
        self.assertEqual(events[0].u.ki.dwFlags, KEYEVENTF_UNICODE)
        self.assertEqual(events[1].u.ki.dwFlags, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        self.assertEqual(events[2].u.ki.wScan, ord('中'))
        self.assertEqual(events[4].u.ki.wVk, 0x0D)

        # 6) DesktopExecutor 在 win32 平台上正确路由到 execute_windows_sync
        from avatar_lite.computer_use import DesktopExecutor, NullCursorOverlay, ScreenFrame, parse_gui_command
        called = []
        with patch('avatar_lite.computer_use.sys.platform', 'win32'), \
             patch('avatar_lite.windows_gui.execute_windows_sync', side_effect=lambda verb, args, **kw: called.append((verb, args, kw))):
            ex = DesktopExecutor(cursor=NullCursorOverlay())
            frame = ScreenFrame(jpeg_bytes=b'x', width=1280, height=720, seq=1, bounds=(0.0, 0.0, 1920.0, 1080.0))
            res = asyncio.run(ex.execute(parse_gui_command('click 640 360'), frame))
        self.assertTrue(res.ok)
        self.assertEqual(len(called), 1)
        self.assertEqual(called[0][0], 'click')
        self.assertEqual(called[0][2]['frame_width'], 1280)

    def test_idle_motions_settings_configurable_and_reset(self):
        """验证默认待机动作列表、待机间隔与动作持续时长可持久化配置、清空禁用与恢复默认。"""
        from avatar_lite.h3_prompt import DEFAULT_IDLE_MOTIONS
        from avatar_lite.settings import SettingsStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SettingsStore(tmp)
            view0 = store.public_view(vad_ready=True, api_ready=True)
            self.assertEqual(view0['idle_motions'], list(DEFAULT_IDLE_MOTIONS))
            self.assertEqual(view0['default_idle_motions'], list(DEFAULT_IDLE_MOTIONS))
            self.assertEqual(view0['idle_motion_interval_s'], 18.0)
            self.assertEqual(view0['speech_motion_duration_s'], 3.5)

            store.update({
                'idle_motions': '轻轻挥手，随后放下手\n\n  微笑点头  ',
                'idle_motion_interval_s': 10,
                'speech_motion_duration_s': 2.5,
            })
            store2 = SettingsStore(tmp)
            self.assertEqual(store2.effective_idle_motions(), ['轻轻挥手，随后放下手', '微笑点头'])
            self.assertEqual(store2.effective_idle_motion_interval_s(), 10.0)
            self.assertEqual(store2.effective_speech_motion_duration_s(), 2.5)

            # 空列表可关闭自动待机动作；None 可恢复内置默认列表
            store2.update({'idle_motions': []})
            self.assertEqual(store2.effective_idle_motions(), [])
            store2.update({'idle_motions': None})
            self.assertEqual(store2.effective_idle_motions(), list(DEFAULT_IDLE_MOTIONS))

            # 无效范围应拒绝
            with self.assertRaises(ValueError):
                store2.update({'idle_motion_interval_s': 999})
            with self.assertRaises(ValueError):
                store2.update({'speech_motion_duration_s': 0.2})
