import asyncio
import json
import logging
import os
from pathlib import Path
import re
import signal
import sqlite3
import time
import uuid


log = logging.getLogger(__name__)
ACTIVE = ('queued', 'running')
RESULT_LIMIT = 16 * 1024 * 1024
PREVIEW = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp',
           '.gif': 'image/gif', '.svg': 'image/svg+xml', '.html': 'text/html', '.txt': 'text/plain'}


class Store:
    def __init__(self, root, runner, concurrency=2):
        self.root, self.runner = Path(root).resolve(), runner
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(self.root / 'avatar.sqlite3')
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS tasks (
          id TEXT PRIMARY KEY, owner TEXT NOT NULL, rev INTEGER NOT NULL, request TEXT NOT NULL,
          delivery TEXT NOT NULL, status TEXT NOT NULL, result TEXT, updated REAL NOT NULL,
          notified INTEGER NOT NULL DEFAULT 0, resume INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS task_owner ON tasks(owner, updated);
        CREATE TABLE IF NOT EXISTS requests (
          owner TEXT NOT NULL, key TEXT NOT NULL, signature TEXT NOT NULL, receipt TEXT NOT NULL,
          PRIMARY KEY(owner,key)
        );
        CREATE TABLE IF NOT EXISTS memories (owner TEXT NOT NULL, content TEXT NOT NULL,
          PRIMARY KEY(owner,content));
        ''')
        self.workers = {}
        self.concurrency = concurrency
        self.closed = False
        with self.db:
            self.db.execute("UPDATE tasks SET status='interrupted', result=? WHERE status='running'",
                            (json.dumps({'summary': ['服务重启，任务执行已中断，请确认后重新提交。']}),))

    def get(self, owner, task_id):
        row = self.db.execute('SELECT * FROM tasks WHERE owner=? AND id=?', (owner, task_id)).fetchone()
        if row is None:
            raise ValueError('没有找到此任务')
        return self.public(row)

    def public(self, row):
        result = {k: row[k] for k in ('id', 'rev', 'request', 'delivery', 'status', 'updated')}
        result['result'] = json.loads(row['result']) if row['result'] else None
        return result

    def list(self, owner, limit=40):
        return [self.public(row) for row in self.db.execute(
            'SELECT * FROM tasks WHERE owner=? ORDER BY updated DESC LIMIT ?', (owner, limit))]

    def action(self, owner, body, key):
        if set(body) - {'op', 'task_id', 'request', 'delivery'}:
            raise ValueError('未知任务字段')
        op, task_id = body.get('op'), body.get('task_id', '')
        request, delivery = body.get('request', ''), body.get('delivery', '')
        if op not in ('create', 'update', 'query', 'cancel') or not isinstance(task_id, str):
            raise ValueError('未知任务操作')
        if not isinstance(request, str) or len(request) > 4000 or delivery not in ('', 'none', 'notify'):
            raise ValueError('任务参数无效')
        if op == 'query':
            return self.get(owner, task_id)
        signature = json.dumps(body, sort_keys=True, ensure_ascii=False)
        with self.db:
            prior = self.db.execute('SELECT * FROM requests WHERE owner=? AND key=?', (owner, key)).fetchone()
            if prior:
                if prior['signature'] != signature:
                    raise ValueError('该请求已经提交')
                return json.loads(prior['receipt'])
            old = self.get(owner, task_id) if op != 'create' else None
            if op in ('create', 'update'):
                if self.runner is None:
                    raise ValueError('此部署没有启用 DSH')
                if not request.strip() or (op == 'create' and task_id):
                    raise ValueError('需要完整的任务请求')
                active = self.db.execute("SELECT count(*) FROM tasks WHERE owner=? AND status IN ('queued','running')", (owner,)).fetchone()[0]
                if active >= 8 and (not old or old['status'] not in ACTIVE):
                    raise ValueError('待处理任务已满')
                if op == 'create':
                    task_id = uuid.uuid4().hex
                    self.db.execute('INSERT INTO tasks VALUES (?,?,?,?,?,?,NULL,?,0,0)',
                                    (task_id, owner, 1, request.strip(), delivery or 'notify', 'queued', time.time()))
                else:
                    self.db.execute("UPDATE tasks SET rev=rev+1,request=?,delivery=?,status='queued',result=NULL,notified=0,updated=? WHERE id=?",
                                    ((old['request'] + '\n补充或修改：' + request.strip())[-12000:], delivery or old['delivery'], time.time(), task_id))
            elif old['status'] in ACTIVE:
                self.db.execute("UPDATE tasks SET status='cancelled',notified=1,updated=? WHERE id=?", (time.time(), task_id))
                if running := self.workers.get(task_id):
                    running.cancel()
            else:
                raise ValueError('任务已经结束')
            receipt = self.get(owner, task_id)
            self.db.execute('INSERT INTO requests VALUES (?,?,?,?)', (owner, key, signature, json.dumps(receipt)))
        self.pump()
        return receipt

    def pump(self):
        if self.closed or not self.runner:
            return
        for row in self.db.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY updated").fetchall():
            if len(self.workers) >= self.concurrency:
                break
            tid = row['id']
            if tid in self.workers:
                continue
            # Change state inside the running coroutine, so a task cancelled
            # before its first scheduling point cannot leave a running row.
            job = asyncio.create_task(self.run(row))
            self.workers[tid] = job
            job.add_done_callback(lambda _, tid=tid: self.retire(tid))

    def retire(self, tid):
        self.workers.pop(tid, None)
        self.pump()

    async def run(self, row):
        tid, rev = row['id'], row['rev']
        with self.db:
            started = self.db.execute("UPDATE tasks SET status='running',updated=? WHERE id=? AND rev=? AND status='queued'",
                                      (time.time(), tid, rev)).rowcount
        if not started:
            return
        work = self.root / 'work' / tid
        home = self.root / 'dsh' / tid
        work.mkdir(parents=True, exist_ok=True, mode=0o700)
        home.mkdir(parents=True, exist_ok=True, mode=0o700)

        def accepted():
            with self.db:
                self.db.execute('UPDATE tasks SET resume=1 WHERE id=?', (tid,))

        try:
            raw = await self.runner(dict(row), work, home, accepted)
            result = normalize_result(raw, work)
            status = result['status']
        except asyncio.CancelledError:
            if self.closed:
                self.finish(tid, rev, 'interrupted', {'summary': ['服务退出，任务未完成。']})
            raise
        except Exception:
            log.exception('DSH task %s revision %s failed', tid, rev)
            status, result = 'failed', {'summary': ['后台任务未能完成。']}
        self.finish(tid, rev, status, result)

    def finish(self, tid, rev, status, result):
        with self.db:
            self.db.execute("UPDATE tasks SET status=?,result=?,updated=? WHERE id=? AND rev=? AND status='running'",
                            (status, json.dumps(result, ensure_ascii=False), time.time(), tid, rev))

    def next_notice(self, owner):
        row = self.db.execute("SELECT * FROM tasks WHERE owner=? AND status NOT IN ('running','queued','cancelled') "
                              "AND notified=0 AND delivery='notify' ORDER BY updated LIMIT 1", (owner,)).fetchone()
        if row is None:
            return None
        task = self.public(row)
        return {**{k: task[k] for k in ('id', 'rev', 'status', 'request')},
                'summary': (task.get('result') or {}).get('summary', [])}

    def acknowledge(self, owner, notice):
        with self.db:
            self.db.execute('UPDATE tasks SET notified=1 WHERE owner=? AND id=? AND rev=?', (owner, notice['id'], notice['rev']))

    def artifact(self, owner, tid, name):
        task = self.get(owner, tid)
        if name not in (task['result'] or {}).get('artifacts', []):
            raise ValueError('产物不存在')
        return artifact_path(self.root / 'work' / tid, name)

    def memory(self, owner, query):
        terms = re.findall(r'[a-z0-9]+|[㐀-鿿]+', query.casefold())
        tokens = {t for t in terms if not re.fullmatch(r'[㐀-鿿]+', t)}
        tokens.update(t[i:i+2] for t in terms if re.fullmatch(r'[㐀-鿿]+', t) for i in range(max(1, len(t)-1)))
        rows = self.db.execute('SELECT content FROM memories WHERE owner=? ORDER BY rowid DESC LIMIT 200', (owner,))
        scored = [(sum(t in row[0].casefold() for t in tokens), row[0]) for row in rows]
        return [text for count, text in sorted(scored, key=lambda item: item[0], reverse=True)[:4] if count]

    def memories(self, owner):
        return [row[0] for row in self.db.execute('SELECT content FROM memories WHERE owner=? ORDER BY rowid DESC LIMIT 200', (owner,))]

    def remember(self, owner, text):
        with self.db:
            if len(self.memories(owner)) >= 200:
                raise ValueError('长期记忆已满')
            self.db.execute('INSERT OR IGNORE INTO memories VALUES (?,?)', (owner, text))

    def forget(self, owner, text):
        with self.db:
            self.db.execute('DELETE FROM memories WHERE owner=? AND content=?', (owner, text))

    async def close(self):
        self.closed = True
        for job in self.workers.values():
            job.cancel()
        await asyncio.gather(*self.workers.values(), return_exceptions=True)
        self.db.close()


def artifact_path(work, name):
    rel = Path(name)
    root = work.resolve()
    path = (root / rel).resolve()
    if (rel.is_absolute() or '..' in rel.parts or not path.is_relative_to(root) or not path.is_file()
            or path.stat().st_size > RESULT_LIMIT):
        raise ValueError('产物超出任务目录或大小限制')
    return path


def normalize_result(raw, work):
    if not isinstance(raw, dict) or raw.get('status') not in ('success', 'needs_input'):
        raise ValueError('无效 DSH 结果')
    content, summary, artifacts = raw.get('content'), raw.get('summary'), raw.get('artifacts')
    if (not isinstance(content, str) or not isinstance(summary, list) or not 1 <= len(summary) <= 3
            or not all(isinstance(s, str) and s.strip() for s in summary) or not isinstance(artifacts, list)
            or len(artifacts) > 12 or not all(isinstance(s, str) and 0 < len(s) <= 240 for s in artifacts)):
        raise ValueError('无效 DSH 结果字段')
    for name in artifacts:
        artifact_path(work, name)
    return {'status': raw['status'], 'content': content[:12000],
            'summary': [s.strip()[:80] for s in summary], 'artifacts': list(dict.fromkeys(artifacts))}


class DSH:
    def __init__(self, key, binary='dsh', model='deepseek-flash', timeout=600):
        self.key, self.binary, self.model, self.timeout = key, binary, model, timeout

    async def __call__(self, task, work, home, accepted):
        patch = str(Path(__file__).with_name('dsh.patch.json'))
        overlay = home / 'avatar-tools.json'
        overlay.write_text(json.dumps([{'insert': [{'id': 'avatar-artifacts',
                            'name': str(Path(__file__).with_name('dsh_artifacts.mjs').resolve())}]}]), encoding='utf-8')
        env = {k: os.environ[k] for k in ('PATH', 'LANG', 'TZ') if k in os.environ}
        if Path(self.binary).is_absolute():
            env['PATH'] = str(Path(self.binary).parent) + os.pathsep + env.get('PATH', '')
        env.update(HOME=str(home), DSH_HOME=str(home), DEEPSEEK_API_KEY=self.key,
                   CUDA_VISIBLE_DEVICES='', DSH_MAX_TOKENS_AS_SUCCESS='false')
        proc = await asyncio.create_subprocess_exec(self.binary, '--profile', 'sdk', '--patch', patch, '--patch', str(overlay),
                 stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                 cwd=work, env=env, start_new_session=True, limit=RESULT_LIMIT)
        sid = 'avatar_' + task['id']
        final = terminal = None
        async def rpc(seq, method, params):
            nonlocal final, terminal
            proc.stdin.write(json.dumps(dict(jsonrpc='2.0', id=seq, method=method, params=params), ensure_ascii=False).encode() + b'\n')
            await proc.stdin.drain()
            while line := await proc.stdout.readline():
                msg = json.loads(line)
                if msg.get('id') == seq:
                    if 'error' in msg:
                        raise RuntimeError('DSH RPC failed: ' + method)
                    return msg.get('result')
                data = msg.get('params') or {}
                if msg.get('method') != 'session.event' or data.get('sessionId') != sid:
                    continue
                event = data.get('event') or {}
                info = event.get('data') or {}
                if event['type'] == 'turn/start':
                    final = terminal = None
                elif event['type'] == 'assistant/message' and not info.get('interrupted'):
                    text = ''.join(p.get('text', '') for p in info.get('message', {}).get('content', []) if p['type'] == 'text')
                    if text.strip():
                        final = text.strip()
                elif event['type'] == 'turn/end':
                    terminal = info.get('reason', {}).get('kind')
            raise RuntimeError('DSH RPC closed: ' + method)

        async def execute():
            init = await asyncio.wait_for(rpc(1, 'initialize', dict(cwd=str(work), provider='deepseek-official',
                                             model=self.model, maxTokens=12000)), 30)
            if init['serverInfo']['name'] != 'deepseek-harness-sdk-runtime':
                raise RuntimeError('意外的 DSH SDK 服务')
            if task['resume']:
                await rpc(2, 'session/resume', {'sessionId': sid})
            payload = json.dumps({'task_id': task['id'], 'revision': task['rev'], 'request': task['request']}, ensure_ascii=False)
            await rpc(3, 'session/prompt', {'sessionId': sid, 'contentBlocks': [{'type':'text','text':payload}]})
            accepted()
            await rpc(4, 'session/wait', {'sessionId': sid})
            if terminal != 'completed' or not final:
                raise RuntimeError('DSH 没有正常提交最终成果')
            text = final.removeprefix('```json').removesuffix('```').strip()
            return json.loads(text)

        try:
            result = await asyncio.wait_for(execute(), self.timeout)
            try:
                await asyncio.wait_for(rpc(5, 'shutdown', {}), 3)
                await asyncio.wait_for(proc.wait(), 2)
            except (RuntimeError, OSError, asyncio.TimeoutError):
                log.warning('DSH did not shut down cleanly for task %s', task['id'])
            return result
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), 3)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
