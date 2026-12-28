'use strict';
(function () {
  const rel = path => './' + String(path || '').replace(/^\/+/, '');
  const BASE = 'api/transfer/';
  const DEFAULT_BLOCK = 512 * 1024;
  const MIN_BLOCK = 64 * 1024;

  function fmtSize(bytes) {
    if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    if (bytes >= 1024) return (bytes / 1024).toFixed(0) + ' KB';
    return bytes + ' B';
  }

  async function postJson(endpoint, body) {
    const res = await fetch(rel(BASE + endpoint), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      cache: 'no-store',
    });
    const text = await res.text();
    let data = {};
    try { data = JSON.parse(text); } catch (e) {}
    if (!res.ok) {
      const msg = data.detail || (data.error && data.error.message) || ('HTTP ' + res.status);
      throw Object.assign(new Error(msg), { status: res.status });
    }
    return data;
  }

  async function postPart(token, blob) {
    const res = await fetch(rel(BASE + 'part'), {
      method: 'POST',
      headers: { 'X-Upload-Token': token },
      body: blob,
      cache: 'no-store',
      signal: AbortSignal.timeout ? AbortSignal.timeout(45000) : undefined,
    });
    const text = await res.text();
    let data = {};
    try { data = JSON.parse(text); } catch (e) {}
    if (!res.ok) {
      const msg = data.detail || (data.error && data.error.message) || ('HTTP ' + res.status);
      throw Object.assign(new Error(msg), { status: res.status });
    }
    return data;
  }

  function openLane(token) {
    const url = new URL(rel(BASE + 'ws'), location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(url.href);
    let pending = null;
    function fail(err) {
      if (pending) {
        clearTimeout(pending.timer);
        pending.reject(err);
        pending = null;
      }
    }
    function sendPending() {
      try { if (pending) socket.send(pending.data); } catch (err) { fail(err); }
    }
    socket.onopen = () => {
      try { socket.send(token); sendPending(); } catch (err) { fail(err); }
    };
    socket.onclose = socket.onerror = () => fail(new Error('WebSocket 连接中断'));
    socket.onmessage = event => {
      if (!pending) return;
      try {
        const ack = JSON.parse(event.data);
        if (ack.status) return fail(Object.assign(new Error(ack.detail || '上传失败'), { status: ack.status }));
        clearTimeout(pending.timer);
        pending.resolve(ack);
        pending = null;
      } catch (err) { fail(err); }
    };
    return {
      close: () => { try { socket.close(); } catch (e) {} },
      send: data => new Promise((resolve, reject) => {
        if (socket.readyState >= WebSocket.CLOSING) return reject(new Error('WebSocket 已关闭'));
        const timer = setTimeout(
          () => fail(new Error('通道响应超时')),
          socket.readyState === WebSocket.OPEN ? 30000 : 10000
        );
        pending = { data, resolve, reject, timer };
        if (socket.readyState === WebSocket.OPEN) sendPending();
      }),
    };
  }

  async function retry(fn) {
    for (let n = 0; ; n++) {
      try { return await fn(); }
      catch (err) {
        if (n >= 2 || (err.status && ![408, 429, 502, 503, 504].includes(err.status))) throw err;
        await new Promise(r => setTimeout(r, 300 * (n + 1)));
      }
    }
  }

  async function parallelUpload(file, onProgress, block, allowSocket) {
    const started = performance.now();
    const session = await retry(() => postJson('start', {
      name: file.name || 'upload.bin',
      mime: file.type || '',
      total: file.size,
      block,
    }));
    const { token, count } = session;
    const lanes = Math.min(8, count);
    let cursor = 0, confirmed = 0, failure = null, wsCount = 0, httpCount = 0;

    function report() {
      if (!onProgress) return;
      const pct = Math.min(100, Math.round((confirmed / Math.max(1, file.size)) * 100));
      const speed = confirmed / Math.max(0.001, (performance.now() - started) / 1000);
      const mode = wsCount && httpCount ? 'WS+HTTP' : (httpCount || !allowSocket) ? 'HTTP' : 'WS';
      onProgress({
        loaded: confirmed,
        total: file.size,
        pct,
        lanes,
        mode,
        text: `${pct}% · ${mode} ${lanes}路并发` + (confirmed ? ` · ${fmtSize(speed)}/s` : ''),
      });
    }

    async function worker() {
      let lane = null;
      try {
        if (allowSocket) {
          try { lane = openLane(token); } catch (e) { lane = null; }
        }
        while (!failure && cursor < count) {
          const index = cursor++;
          const start = index * block;
          const part = file.slice(start, Math.min(start + block, file.size));
          const header = new DataView(new ArrayBuffer(4));
          header.setUint32(0, index);
          const blob = new Blob([header, part], { type: 'application/octet-stream' });
          let ack = null;
          if (lane) {
            try {
              ack = await lane.send(blob);
              wsCount++;
            } catch (err) {
              lane.close();
              lane = null;
              if (err.status) throw err;
            }
          }
          if (!ack) {
            httpCount++;
            report();
            ack = await retry(() => postPart(token, blob));
          }
          if (ack.index !== index || ack.bytes !== part.size) {
            throw new Error('分片校验失败');
          }
          confirmed += part.size;
          report();
        }
      } catch (err) {
        if (!failure) failure = err;
      } finally {
        if (lane) lane.close();
      }
    }

    report();
    await Promise.all(Array.from({ length: lanes }, () => worker()));
    if (failure || confirmed !== file.size) {
      await postJson('abort', { token }).catch(() => {});
      throw failure || new Error('上传未完整，已取消');
    }
    const result = await retry(() => postJson('finish', { token }));
    if (!result.upload_id || result.size !== file.size) {
      throw new Error('文件大小校验失败');
    }
    return result;
  }

  async function fastUploadFile(file, onProgress) {
    if (!file || !file.size) throw new Error('文件为空');
    let block = DEFAULT_BLOCK;
    while (true) {
      try {
        return await parallelUpload(file, onProgress, block, block === DEFAULT_BLOCK);
      } catch (err) {
        if (err.status !== 413 || block <= MIN_BLOCK) throw err;
        block = Math.floor(block / 2);
      }
    }
  }

  window.fastUploadFile = fastUploadFile;
})();
