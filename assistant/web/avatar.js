const $ = id => document.getElementById(id);
const video = $('video');
const apiURL = path => new URL(path, location.href);
let socket, mic, player, ready = false, assistant, ending = false, stopTimer = null, userStopping = false;
const labels = {queued:'排队',running:'执行中',success:'已完成',needs_input:'需要补充',failed:'失败',interrupted:'已中断',cancelled:'已取消'};

function status(text) { $('status').textContent = text; }
function send(value) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(value));
}
function line(label, text) {
  const elem = document.createElement('p');
  elem.textContent = label + text;
  $('transcript').append(elem);
  while ($('transcript').childElementCount > 80) $('transcript').firstElementChild.remove();
  $('transcript').scrollTop = $('transcript').scrollHeight;
  return elem;
}
async function api(path, method = 'GET', data) {
  const response = await fetch(apiURL(path), {method, ...(data ? {headers:{'Content-Type':'application/json'},body:JSON.stringify(data)} : {})});
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : '请求失败');
  return body;
}

function renderTasks(items) {
  $('empty').hidden = !!items.length;
  $('tasks').replaceChildren(...items.map(item => {
    const row = document.createElement('article'), title = document.createElement('p'), meta = document.createElement('small');
    title.textContent = item.request;
    meta.textContent = (labels[item.status] ?? item.status) + ' · v' + item.rev;
    row.append(title, meta);
    if (item.status === 'running' || item.status === 'queued') {
      const cancel = document.createElement('button');
      cancel.textContent = '取消';
      cancel.onclick = async () => {
        try { await api('api/tasks/' + encodeURIComponent(item.id) + '/cancel','POST'); renderTasks(await api('api/tasks')); }
        catch (e) { status(e.message); }
      };
      row.append(' ', cancel);
    }
    if (item.result?.content || item.result?.summary?.length) {
      const p = document.createElement('p');
      p.textContent = item.result.content || item.result.summary.join(' ');
      row.append(p);
    }
    for (const name of item.result?.artifacts ?? []) {
      const href = apiURL('api/tasks/' + encodeURIComponent(item.id) + '/artifacts/' + name.split('/').map(encodeURIComponent).join('/'));
      const link = document.createElement('a');
      link.textContent = name;
      link.href = href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      const wrap = document.createElement('p');
      wrap.append(link);
      if (/\.(html|svg|jpe?g|png|gif|webp)$/i.test(name)) {
        const open = document.createElement('button');
        open.textContent = '预览';
        open.onclick = () => {
          const frame = document.createElement('iframe');
          frame.title = name;
          frame.setAttribute('sandbox','');
          frame.src = href;
          open.replaceWith(frame);
        };
        wrap.append(' ', open);
      }
      row.append(wrap);
    }
    return row;
  }));
}

function renderMemories(items) {
  $('memories').replaceChildren(...items.map(text => {
    const p = document.createElement('p'), remove = document.createElement('button');
    remove.textContent = '忘掉';
    remove.onclick = async () => {
      try { renderMemories(await api('api/memories/forget', 'POST', {text})); }
      catch (e) { status(e.message); }
    };
    p.append(text + ' ', remove);
    return p;
  }));
}

class Player {
  constructor(mime) {
    if (!window.MediaSource?.isTypeSupported(mime)) throw new Error('不支持此 H3 媒体格式');
    this.source = new MediaSource();
    this.url = URL.createObjectURL(this.source);
    this.queue = [];
    this.bytes = 0;
    this.trim = 0;
    this.next = 0;
    this.autoplay = true;
    video.src = this.url;
    this.source.addEventListener('sourceopen', () => {
      if (this.closed) return;
      this.buffer = this.source.addSourceBuffer(mime);
      this.buffer.addEventListener('updateend', () => this.pump());
      this.buffer.addEventListener('error', () => fail('H3 解码失败'));
      this.pump();
    }, {once:true});
  }
  push(data, seq) {
    if (seq != null && seq !== this.next++) throw new Error('H3 分片不连续');
    this.queue.push(data);
    this.bytes += data.byteLength;
    if (this.bytes > 32 * 1024 * 1024 || this.queue.length > 32) throw new Error('媒体缓存溢出');
    this.pump();
  }
  pump() {
    if (this.closed || !this.buffer || this.buffer.updating) return;
    try {
      if (this.autoplay && this.bounds() - video.currentTime >= 0.2) this.play();
      this.catchUp();
      const trimTarget = video.currentTime - 45;
      if (video.currentTime - this.trim > 90 && video.buffered.length > 0 && video.buffered.start(0) < trimTarget - 5) {
        this.trim = trimTarget;
        this.buffer.remove(0, this.trim);
      } else if (this.queue.length) {
        const data = this.queue.shift();
        this.bytes -= data.byteLength;
        this.buffer.appendBuffer(data);
      }
    } catch { fail('追加媒体失败'); }
  }
  catchUp() {
    if (this.closed || video.paused || !video.buffered.length) return;
    const ranges = video.buffered;
    const now = video.currentTime;
    let inRange = false, nextStart = null;
    for (let i = 0; i < ranges.length; i++) {
      const start = ranges.start(i), end = ranges.end(i);
      if (now >= start - 0.05 && now <= end + 0.05) { inRange = true; break; }
      if (start > now && (nextStart === null || start < nextStart)) nextStart = start;
    }
    if (!inRange && nextStart !== null) {
      video.currentTime = nextStart + 0.01;
      video.playbackRate = 1.0;
      return;
    }
    const end = this.bounds();
    const lag = end - video.currentTime;
    if (lag > 1.8) {
      video.currentTime = Math.max(video.currentTime, end - 0.3);
      video.playbackRate = 1.0;
    } else if (lag > 0.85) {
      video.playbackRate = 1.08;
    } else if (lag > 0.5) {
      video.playbackRate = 1.04;
    } else if (video.playbackRate !== 1.0) {
      video.playbackRate = 1.0;
    }
  }
  bounds() {
    for (let i=0; i<video.buffered.length; i++) {
      if (video.buffered.start(i) <= video.currentTime + .1 && video.buffered.end(i) >= video.currentTime) return video.buffered.end(i);
    }
    return video.buffered.length ? Math.max(video.currentTime, video.buffered.end(video.buffered.length - 1)) : video.currentTime;
  }
  play() {
    this.autoplay = false;
    video.play().then(() => {
      if (!this.closed) {
        this.catchUp();
        status('已连接');
      }
    }).catch(() => { if (!this.closed) status('点击「开始播放」开启音画'); });
  }
  close() {
    this.closed = true;
    video.playbackRate = 1.0;
    video.pause();
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(this.url);
  }
}

async function micOn() {
  const session = socket;
  if (!navigator.mediaDevices) throw new Error('麦克风需要 HTTPS 或 localhost');
  const stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,channelCount:1}});
  const ctx = new AudioContext();
  try {
    await ctx.audioWorklet.addModule(new URL('./mic.js', import.meta.url));
    await ctx.resume();
    if (socket !== session || ending) throw new Error('会话已结束');
    const source = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, 'avatar-mic');
    const muted = ctx.createGain();
    muted.gain.value = 0;
    source.connect(node).connect(muted).connect(ctx.destination);
    node.port.onmessage = ({data}) => {
      if (socket !== session || session.readyState !== WebSocket.OPEN) return;
      if (session.bufferedAmount > 96 * 1024) { micOff(); status('网络拥堵，麦克风已停'); }
      else session.send(data);
    };
    mic = {stream, ctx};
    $('mic').textContent = '关闭麦克风';
  } catch (e) {
    stream.getTracks().forEach(track => track.stop());
    await ctx.close();
    throw e;
  }
}
function micOff() {
  if (!mic) return;
  mic.stream.getTracks().forEach(track => track.stop());
  void mic.ctx.close();
  mic = null;
  $('mic').textContent = '开启麦克风';
  send({type:'mic.reset'});
}
function controls(connected) {
  $('start').disabled = connected;
  $('stop').disabled = !connected;
  for (const id of ['mic','listen','interrupt','submit']) $(id).disabled = !(connected && ready);
}
function fail(text) {
  ending = true;
  userStopping = false;
  status(text);
  socket?.close();
}
function stop() {
  if (!socket || ending) return;
  ending = true;
  userStopping = true;
  micOff();
  for (const id of ['start', 'stop', 'mic', 'listen', 'interrupt', 'submit']) $(id).disabled = true;
  status('正在释放 H3...');
  const target = socket;
  if (target.readyState === WebSocket.OPEN) {
    send({type: 'stop'});
    clearTimeout(stopTimer);
    stopTimer = setTimeout(() => { if (socket === target) target.close(); }, 6000);
  } else {
    target.close();
  }
}
function start() {
  ending = ready = userStopping = false;
  clearTimeout(stopTimer);
  stopTimer = null;
  controls(true);
  status('H3 正在准备');
  const url = apiURL('v1/avatar');
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const active = socket = new WebSocket(url);
  active.binaryType = 'arraybuffer';
  let meta;
  const timer = setInterval(() => {
    if (player) {
      player.catchUp();
      send({type:'flow',played:video.currentTime,buffered:player.bounds(),paused:false});
    }
  }, 100);
  active.onmessage = ({data}) => {
    try {
      if (typeof data !== 'string') {
        if (!meta) throw new Error('缺少媒体头');
        if (meta.type === 'video.init') {
          player = new Player(meta.mime_type);
          status('数字人画面准备中…');
          const markReady = () => {
            if (socket === active && !ready && !ending) {
              ready = true;
              if ($('poster')) $('poster').hidden = true;
              controls(true);
            }
          };
          video.addEventListener('loadeddata', markReady, {once: true});
          video.addEventListener('canplay', markReady, {once: true});
        }
        player.push(data, meta.sequence);
        meta = null;
        return;
      }
      if (meta) throw new Error('缺少媒体分片');
      const e = JSON.parse(data);
      switch (e.type) {
        case 'video.init': case 'video.fragment': meta = e; break;
        case 'tasks': renderTasks(e.items); break;
        case 'error': fail(e.message); break;
        case 'user.text': assistant = null; line('你：', e.text); break;
        case 'assistant.text':
          if (!assistant) assistant = line(e.notice ? '任务通知：' : '数字人：', e.text);
          else assistant.append(e.text);
          break;
        case 'turn.interrupted': case 'turn.done': assistant = null; break;
        case 'turn.error': assistant = null; line('', e.message); break;
      }
    } catch (err) { fail(err.message); }
  };
  active.onclose = () => {
    clearInterval(timer);
    clearTimeout(stopTimer);
    stopTimer = null;
    if (socket !== active) return;
    micOff();
    player?.close();
    player = socket = assistant = null;
    ready = false;
    if ($('poster') && $('poster').src) $('poster').hidden = false;
    controls(false);
    if (userStopping) status('已断开');
    else if (!ending) status('连接已断开');
    userStopping = false;
  };
}
$('start').onclick = start;
$('stop').onclick = stop;
window.addEventListener('pagehide', () => {
  if (socket?.readyState === WebSocket.OPEN) {
    send({type: 'stop'});
    socket.close();
  }
});
$('interrupt').onclick = () => send({type:'interrupt'});
$('listen').onclick = () => player?.play();
$('mic').onclick = async () => {
  $('mic').disabled = true;
  try { if (mic) micOff(); else await micOn(); }
  catch (e) { status(e.message); }
  finally { $('mic').disabled = !ready; }
};
$('chat').onsubmit = event => { event.preventDefault(); send({type:'text',text:$('text').value}); $('text').value = ''; };
$('memory').onsubmit = async event => {
  event.preventDefault();
  try { renderMemories(await api('api/memories','PUT',{text:$('fact').value})); $('fact').value = ''; }
  catch (e) { status(e.message); }
};
api('api/tasks').then(renderTasks).catch(e => status(e.message));
api('api/memories').then(renderMemories).catch(e => status(e.message));

function applySettingsView(data) {
  if (!data) return;
  const badge = $('setup-badge');
  if (badge) {
    badge.textContent = data.ready ? '已就绪' : (!data.has_api_key ? '缺 API Key' : '需补全配置');
    badge.className = 'badge ' + (data.ready ? 'ok' : 'warn');
  }
  if ($('setup-panel') && !data.ready) $('setup-panel').open = true;
  if ($('key-state')) {
    $('key-state').textContent = data.has_api_key ? `（已配置 ${data.api_key_mask || ''}）` : '（未配置）';
  }
  if ($('api-key')) {
    $('api-key').disabled = !!data.api_key_locked;
    $('api-key').placeholder = data.has_api_key ? '已配置，留空保持不变' : '输入 sk-...（保存一次长期生效）';
  }
  if ($('voice-select') && data.voice) $('voice-select').value = data.voice;
  if ($('h3-url')) $('h3-url').value = data.h3_ws_url || '';
  if ($('frame-reset')) $('frame-reset').hidden = !data.has_custom_first_frame;
  const ver = data.first_frame_version ? `?v=${data.first_frame_version}` : '';
  const src = data.has_first_frame ? apiURL(`api/dsh/first-frame${ver}`).href : '';
  if ($('frame-thumb')) { $('frame-thumb').src = src; $('frame-thumb').hidden = !src; }
  if ($('poster') && !ready) { $('poster').src = src; $('poster').hidden = !src; }
}

if ($('settings-form')) {
  api('api/dsh/settings').then(applySettingsView).catch(() => {});
  $('frame-upload').onclick = () => $('frame-file').click();
  $('frame-file').onchange = async event => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const response = await fetch(apiURL('api/dsh/first-frame'), {
        method: 'POST',
        headers: {'Content-Type': file.type || 'application/octet-stream'},
        body: await file.arrayBuffer(),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || '上传首帧失败');
      applySettingsView(body);
      status('首帧图已更新');
    } catch (e) { status(e.message); }
  };
  $('frame-reset').onclick = async () => {
    try {
      applySettingsView(await api('api/dsh/first-frame', 'DELETE'));
      status('已恢复默认首帧图');
    } catch (e) { status(e.message); }
  };
  $('settings-form').onsubmit = async event => {
    event.preventDefault();
    const patch = {voice: $('voice-select').value, h3_ws_url: $('h3-url').value};
    if ($('api-key').value.trim()) patch.api_key = $('api-key').value.trim();
    try {
      applySettingsView(await api('api/dsh/settings', 'POST', patch));
      $('api-key').value = '';
      status('配置已保存');
    } catch (e) { status(e.message); }
  };
}
