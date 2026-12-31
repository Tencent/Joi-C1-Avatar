window.__ModuleLoader__.load({
  id: 'joi-avatar-dsh',
  factory(require) {
    const React = require('react');
    let ReactDOM = null;
    try { ReactDOM = require('react-dom'); } catch {}
    if (!ReactDOM && typeof window !== 'undefined' && window.ReactDOM) ReactDOM = window.ReactDOM;
    const h = React.createElement;
    const NS = 'joiAvatar';
    const FALLBACK_BRIDGE = 'http://127.0.0.1:8766';

    const zh = {
      title: 'Joi Avatar',
      open: '打开 Joi Avatar',
      close: '收起',
      end: '结束',
      endHint: '结束本次语音对话并释放数字人；后台任务仍会继续',
      endedNotice: '已结束语音对话，可更换形象或重新开始',
      launcher: '语音对话',
      startSession: '开始语音对话',
      saveAndStart: '保存并开始对话',
      settings: '设置',
      back: '返回',
      save: '保存配置',
      saving: '正在保存…',
      saved: '配置已保存',
      changeFrame: '换首帧图',
      resetFrame: '恢复默认',
      uploadingFrame: '上传并识别中…',
      describeFrame: 'AI 重新识别首帧 Prompt',
      describingFrame: '正在识别画面…',
      autoPromptReady: '已按首帧自动适配 Prompt',
      dropFrameHint: '支持拖拽或点击更换 PNG / JPG / WebP',
      tabGeneral: '基础配置',
      tabMemory: '长期记忆',
      memoryReady: 'Mem0 已就绪',
      memoryLoading: 'Mem0 首次加载模型中…',
      memoryDisabled: '需先配置 Key 启用 Mem0',
      memoryError: 'Mem0 初始化失败',
      memoryEmpty: '暂无长期记忆，对话中会自动提炼记住你的偏好，也可以手动添加。',
      memoryPlaceholder: '手动添加一条长期记忆…',
      memoryAdd: '记住',
      memoryDelete: '删除',
      popoutHint: '独立小窗',
      videoPip: '置顶',
      videoPipOn: '已置顶',
      videoPipHint: '系统级画中画置顶：切换 Chrome / 微信等软件时数字人始终显示在最前',
      apiKeyLabel: 'DeepSeek API Key',
      apiKeyPlaceholder: '输入 sk-...（保存一次即可长期生效）',
      apiKeyKeepPlaceholder: '已配置，留空保持不变',
      apiKeySaved: '已保存',
      apiKeyEnv: '环境变量',
      apiKeyFile: '托管文件（只读）',
      apiKeyMissing: '未配置 DeepSeek Key',
      apiKeyClear: '清除已存 Key',
      voiceLabel: '数字人音色',
      voiceStella: 'Stella · 女声',
      voiceTide: 'Tide · 男声',
      asrModeLabel: '语音识别 (ASR)',
      asrAuto: '自动（优先本地 SenseVoice）',
      asrLocal: '仅本地 SenseVoice (~30ms)',
      asrRemote: '远程 DeepSeek ASR',
      asrReady: 'SenseVoice 已就绪',
      asrLoading: 'SenseVoice 加载中…',
      asrDisabled: '远程模式',
      screenVision: '看屏',
      guiControl: '操屏',
      execModeAuto: '自动',
      execModeGui: '操屏',
      execModeAgent: '后台',
      execModeHint: '执行模式（点击或说话切换：自动 / 操屏 / 后台）',
      guiRunning: '正在操控桌面',
      guiSteer: '语音纠偏',
      guiSteerListening: '收音纠偏中…',
      statusGuiSteer: '请说纠偏指令…',
      guiMaxStepsLabel: '操屏最大步数 (5–100)',
      skydivePermsOk: '录屏/辅助功能已授权',
      skydivePermsMissing: '需在系统设置授予录屏与辅助功能权限',
      personaLabel: '数字人人设（可选）',
      personaPlaceholder: '例如：你叫小舟，声音温柔，回答简洁自然…',
      idleMotionsSummary: '默认待机动作',
      idleMotionsLabel: '待机动作列表（每行一条）',
      idleMotionsHint: '建议写出具体收尾动作（如“随后自然放下手”）。留空则关闭自动待机动作，下次连接生效。',
      idleMotionIntervalLabel: '待机间隔（秒，0 关闭）',
      speechMotionDurationLabel: '动作持续（秒）',
      idleMotionsReset: '恢复默认',
      avatarModeLabel: '呈现模式',
      avatarModeAuto: '自动（有 Joi Avatar 服务用数字人，无服务用纯语音）',
      avatarModeVideo: '仅数字人视频（需 Joi Avatar 服务）',
      avatarModeAudio: '仅纯语音 TTS（免 GPU）',
      audioOnlyBadge: '纯语音',
      audioOnlyReadyTag: '纯语音就绪',
      fallbackAudioBtn: '改用纯语音继续',
      advanced: '高级设置（Joi Avatar 地址 / 超分 / Prompt）',
      h3UrlLabel: 'Joi Avatar 服务地址（可选）',
      h3UrlPlaceholder: '可选：ws://host:port/v1/realtime/video（留空即纯语音）',
      h3UrlMissing: '未配置 Joi Avatar 服务地址',
      frameMissing: '请先上传首帧图',
      h3SrLabel: '超分档位',
      h3SrDefault: '沿用默认',
      h3SrOff: '关闭（更低延迟）',
      promptLabel: '自定义开流 Prompt（可选）',
      promptPlaceholder: '留空则沿用服务端 / 仓库默认 Prompt',
      readyTag: '配置就绪',
      setupHint: '首次使用请先配置，保存后下次自动生效',
      talk: '说话',
      stop: '停止',
      ack: '收到。',
      micPause: '暂停收音',
      micResume: '继续收音',
      interrupt: '打断',
      send: '发送',
      placeholder: '也可以直接输入文字…',
      noSession: '请先打开一个会话',
      noSessionHint: '先进入一个 DSH 会话；闲聊由数字人直接回答，工作任务才会交给当前会话。',
      play: '点击播放',
      videoPreparing: '数字人画面准备中…',
      statusConnecting: '正在连接…',
      statusWaking: '正在唤醒数字人…',
      statusReady: '点击“说话”开始对话',
      statusListening: '正在听，请直接说话',
      statusHearing: '正在听你说…',
      statusPaused: '收音已暂停',
      statusRecognizing: '正在识别…',
      statusThinking: '正在思考…',
      statusSpeaking: '正在回复…',
      statusPreparing: '正在整理回复…',
      statusStopping: '正在停止…',
      taskDone: '主任务完成了。',
      taskResult: '主任务结果',
      backgroundRunning: '主任务执行中…',
      stopTask: '停止任务',
      errorBrain: '前台处理失败，请再试一次。',
      errorBridge: '无法连接 Avatar 服务，请确认插件后端已启动。',
      errorMic: '无法使用麦克风，请检查权限或设备。',
      errorEmptySpeech: '没有识别到语音，请再试一次。',
      errorNoSession: '当前没有可用的会话。',
      errorRecording: '录音失败，请重试。',
      errorVoice: '语音识别失败，请检查后端日志。',
      errorSend: '消息发送失败。',
      errorPlayback: '数字人画面播放失败。',
      errorSettings: '保存配置失败，请检查输入内容。',
    };

    const en = {
      title: 'Joi Avatar',
      open: 'Open Joi Avatar',
      close: 'Close',
      end: 'End',
      endHint: 'End this voice conversation and release the avatar. Background tasks keep running.',
      endedNotice: 'Voice conversation ended. Change the portrait or start again.',
      launcher: 'Talk',
      startSession: 'Start Voice Chat',
      saveAndStart: 'Save & Start',
      settings: 'Settings',
      back: 'Back',
      save: 'Save',
      saving: 'Saving…',
      saved: 'Settings saved',
      changeFrame: 'Change Portrait',
      resetFrame: 'Reset Default',
      uploadingFrame: 'Analyzing…',
      describeFrame: 'Auto-generate Prompt from Portrait',
      describingFrame: 'Analyzing image…',
      autoPromptReady: 'Prompt adapted to portrait',
      dropFrameHint: 'Drop or click to upload PNG / JPG / WebP',
      tabGeneral: 'General',
      tabMemory: 'Memory',
      memoryReady: 'Mem0 Ready',
      memoryLoading: 'Loading Mem0 model…',
      memoryDisabled: 'API key required for Mem0',
      memoryError: 'Mem0 failed to init',
      memoryEmpty: 'No long-term memories yet. Facts are learned automatically during chat, or add one below.',
      memoryPlaceholder: 'Add a long-term memory…',
      memoryAdd: 'Save',
      memoryDelete: 'Delete',
      popoutHint: 'Mini Window',
      videoPip: 'Pin Top',
      videoPipOn: 'Pinned',
      videoPipHint: 'System-level Picture-in-Picture: stays above Chrome and other apps',
      apiKeyLabel: 'DeepSeek API Key',
      apiKeyPlaceholder: 'Enter sk-... (saved once locally)',
      apiKeyKeepPlaceholder: 'Configured — leave blank to keep',
      apiKeySaved: 'Saved',
      apiKeyEnv: 'From env',
      apiKeyFile: 'Managed file',
      apiKeyMissing: 'DeepSeek API Key required',
      apiKeyClear: 'Clear saved key',
      voiceLabel: 'Voice',
      voiceStella: 'Stella',
      voiceTide: 'Tide',
      asrModeLabel: 'Speech Recognition (ASR)',
      asrAuto: 'Auto (Local SenseVoice first)',
      asrLocal: 'Local SenseVoice only',
      asrRemote: 'Remote DeepSeek ASR',
      asrReady: 'SenseVoice ready',
      asrLoading: 'SenseVoice loading…',
      asrDisabled: 'Remote mode',
      screenVision: 'Screen',
      guiControl: 'Control',
      execModeAuto: 'Auto',
      execModeGui: 'GUI',
      execModeAgent: 'Agent',
      execModeHint: 'Execution mode (click or say to switch: Auto / GUI / Agent)',
      guiRunning: 'Operating desktop',
      guiSteer: 'Voice steer',
      guiSteerListening: 'Listening…',
      statusGuiSteer: 'Speak correction…',
      guiMaxStepsLabel: 'GUI Max Steps (5–100)',
      skydivePermsOk: 'Screen & Accessibility ready',
      skydivePermsMissing: 'Grant Screen Recording & Accessibility in System Settings',
      personaLabel: 'Persona (optional)',
      personaPlaceholder: 'Optional avatar identity and speaking style…',
      idleMotionsSummary: 'Default Idle Motions',
      idleMotionsLabel: 'Idle motions (one per line)',
      idleMotionsHint: 'Include a natural follow-through (e.g. "then lowers hand"). Leave empty to disable. Applies on next session.',
      idleMotionIntervalLabel: 'Idle interval (s, 0 off)',
      speechMotionDurationLabel: 'Motion duration (s)',
      idleMotionsReset: 'Reset defaults',
      avatarModeLabel: 'Presentation Mode',
      avatarModeAuto: 'Auto (Video if Joi Avatar configured, else Audio-only)',
      avatarModeVideo: 'Digital Human Video only (requires Joi Avatar)',
      avatarModeAudio: 'Audio-only TTS (no GPU needed)',
      audioOnlyBadge: 'Audio',
      audioOnlyReadyTag: 'Audio Ready',
      fallbackAudioBtn: 'Continue in Audio-only',
      advanced: 'Advanced (Joi Avatar URL / SR / Prompt)',
      h3UrlLabel: 'Joi Avatar WebSocket URL (optional)',
      h3UrlPlaceholder: 'Optional: ws://host:port/v1/realtime/video (blank = audio-only)',
      h3UrlMissing: 'Joi Avatar WebSocket URL required',
      frameMissing: 'Upload first frame',
      h3SrLabel: 'Super Resolution',
      h3SrDefault: 'Default',
      h3SrOff: 'Off (Lower Latency)',
      promptLabel: 'Custom Start Prompt (optional)',
      promptPlaceholder: 'Leave blank to use default prompt file',
      readyTag: 'Ready',
      setupHint: 'Configure once — saved locally for future sessions',
      talk: 'Talk',
      stop: 'Stop',
      ack: 'Got it.',
      micPause: 'Pause mic',
      micResume: 'Resume mic',
      interrupt: 'Interrupt',
      send: 'Send',
      placeholder: 'Or type a message…',
      noSession: 'Open a session first',
      noSessionHint: 'Enter a DSH session first; casual chat is answered by the avatar, while work requests go to the current session.',
      play: 'Click to play',
      videoPreparing: 'Preparing the avatar video…',
      statusConnecting: 'Connecting…',
      statusWaking: 'Waking up the avatar…',
      statusReady: 'Click Talk to start',
      statusListening: 'Listening — just speak',
      statusHearing: 'Hearing you…',
      statusPaused: 'Microphone paused',
      statusRecognizing: 'Recognizing…',
      statusThinking: 'Thinking…',
      statusSpeaking: 'Replying…',
      statusPreparing: 'Preparing a short reply…',
      statusStopping: 'Stopping…',
      taskDone: 'The background task is done.',
      taskResult: 'Main task result',
      backgroundRunning: 'Background task running…',
      stopTask: 'Stop task',
      errorBrain: 'Could not handle that request. Try again.',
      errorBridge: 'Could not connect to the Avatar service. Check that the plugin backend is running.',
      errorMic: 'Could not use the microphone. Check permission or the device.',
      errorEmptySpeech: 'No speech recognized. Try again.',
      errorNoSession: 'No session is available.',
      errorRecording: 'Recording failed. Try again.',
      errorVoice: 'Speech recognition failed. Check the backend log.',
      errorSend: 'Could not send the message.',
      errorPlayback: 'Could not play the avatar video.',
      errorSettings: 'Could not save settings.',
    };

    function useObservable(source) {
      const [value, setValue] = React.useState(() => (source && typeof source.getSnapshot === 'function' ? source.getSnapshot() : undefined));
      React.useEffect(() => {
        if (!source || typeof source.subscribe !== 'function') return undefined;
        const update = () => setValue(source.getSnapshot());
        update();
        return source.subscribe(update);
      }, [source]);
      return value;
    }

    function assistantText(message) {
      const blocks = message && message.content;
      if (!Array.isArray(blocks)) return '';
      return blocks
        .filter(block => block && block.type === 'text' && typeof block.text === 'string')
        .map(block => block.text)
        .join('')
        .trim();
    }

    function speakable(text) {
      let value = String(text || '');
      value = value.replace(/```[\s\S]*?```/g, ' 代码已写入会话 ');
      value = value.replace(/`([^`\n]+)`/g, '$1');
      value = value.replace(/!\[[^\]]*\]\([^)]*\)/g, '');
      value = value.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1');
      value = value.replace(/https?:\/\/\S+/g, '');
      value = value.replace(/^\s{0,3}#{1,6}\s+/gm, '');
      value = value.replace(/[*_~]{1,3}/g, '');
      value = value.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}]/gu, '');
      value = value.replace(/\s+/g, ' ').trim();
      if (value.length > 4000) value = `${value.slice(0, 4000)}…`;
      return value;
    }

    const MIC_WORKLET = `
class AvatarMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.phase = this.sum = this.index = 0;
    this.block = new ArrayBuffer(1024);
    this.view = new DataView(this.block);
  }
  process(inputs) {
    const samples = inputs[0] && inputs[0][0];
    if (!samples) return true;
    const ratio = 16000 / sampleRate;
    for (const sample of samples) {
      let left = ratio;
      while (left > 1e-8) {
        const part = Math.min(left, 1 - this.phase);
        this.phase += part;
        this.sum += sample * part;
        left -= part;
        if (this.phase >= 1 - 1e-8) {
          const x = Math.max(-1, Math.min(1, this.sum));
          this.view.setInt16(this.index++ * 2, x < 0 ? Math.round(x * 32768) : Math.round(x * 32767), true);
          this.phase = this.sum = 0;
          if (this.index === 512) {
            this.port.postMessage(this.block, [this.block]);
            this.block = new ArrayBuffer(1024);
            this.view = new DataView(this.block);
            this.index = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor('avatar-mic', AvatarMic);
`;

    class AvatarPlayer {
      constructor(video, mime, onState, onError, autoplay = true, onLog = null) {
        const view = (video && video.ownerDocument && video.ownerDocument.defaultView) || window;
        const MS = view.MediaSource || window.MediaSource;
        const URLApi = view.URL || window.URL;
        if (!MS || !MS.isTypeSupported(mime)) throw new Error('unsupported media');
        this.video = video;
        this.mime = mime;
        this.urlApi = URLApi;
        this.source = new MS();
        this.url = URLApi.createObjectURL(this.source);
        this.queue = [];
        this.bytes = 0;
        this.trim = 0;
        this.next = 0;
        this.closed = false;
        this.autoplay = autoplay;
        this.onState = onState;
        this.onError = onError;
        this.onLog = onLog;
        this.lastProgressTime = -1;
        this.stuckTicks = 0;
        this.onPlay = () => onState(true);
        this.onPause = () => {
          if (!this.closed) this.log('video.pause', this.snapshot());
          onState(false);
        };
        this.onEnded = () => onState(false);
        this.onVideoError = () => {
          this.log('video.error', { code: video.error && video.error.code, msg: video.error && video.error.message });
          onError();
        };
        video.addEventListener('play', this.onPlay);
        video.addEventListener('pause', this.onPause);
        video.addEventListener('ended', this.onEnded);
        video.addEventListener('error', this.onVideoError);
        video.src = this.url;
        this.source.addEventListener('sourceopen', () => {
          if (this.closed) return;
          try {
            this.buffer = this.source.addSourceBuffer(mime);
            this.buffer.addEventListener('updateend', () => this.pump());
            this.buffer.addEventListener('error', () => {
              this.log('buffer.error', this.snapshot());
              onError();
            });
            this.pump();
          } catch (err) {
            this.log('sourceopen.error', { err: String(err) });
            onError();
          }
        }, { once: true });
      }

      snapshot() {
        const ranges = [];
        for (let i = 0; i < this.video.buffered.length; i += 1) {
          ranges.push([Number(this.video.buffered.start(i).toFixed(2)), Number(this.video.buffered.end(i).toFixed(2))]);
        }
        return {
          t: Number((this.video.currentTime || 0).toFixed(2)),
          paused: this.video.paused,
          rs: this.video.readyState,
          err: this.video.error ? this.video.error.code : null,
          q: this.queue.length,
          trim: Number(this.trim.toFixed(2)),
          buf: ranges,
        };
      }

      log(event, detail) {
        if (this.onLog) this.onLog(event, detail);
      }

      push(data, seq) {
        if (seq != null) {
          if (seq !== this.next) throw new Error('fragment sequence');
          this.next += 1;
        }
        this.queue.push(data);
        this.bytes += data.byteLength;
        if (this.bytes > 32 * 1024 * 1024 || this.queue.length > 32) throw new Error('media queue overflow');
        this.pump();
      }

      pump() {
        if (this.closed || !this.buffer || this.buffer.updating) return;
        try {
          if (this.autoplay && this.bounds() - this.video.currentTime >= 1.0) this.play();
          this.catchUp();
          const trimTarget = this.video.currentTime - 45;
          const canTrim = this.video.currentTime - this.trim > 90
            && this.video.buffered.length > 0
            && this.video.buffered.start(0) < trimTarget - 5;
          if (canTrim) {
            this.trim = trimTarget;
            this.log('player.trim', this.snapshot());
            this.buffer.remove(0, this.trim);
          } else if (this.queue.length) {
            const data = this.queue.shift();
            this.bytes -= data.byteLength;
            this.buffer.appendBuffer(data);
          }
        } catch (err) {
          this.log('pump.error', { err: String(err), ...this.snapshot() });
          this.onError();
        }
      }

      catchUp() {
        if (this.closed || this.video.paused || !this.video.buffered.length) return;
        const ranges = this.video.buffered;
        const now = this.video.currentTime;
        let inRange = false;
        let nextStart = null;
        for (let i = 0; i < ranges.length; i += 1) {
          const start = ranges.start(i);
          const end = ranges.end(i);
          if (now >= start - 0.05 && now <= end + 0.05) {
            inRange = true;
            break;
          }
          if (start > now && (nextStart === null || start < nextStart)) {
            nextStart = start;
          }
        }
        if (!inRange && nextStart !== null) {
          this.log('player.gap_jump', { from: Number(now.toFixed(2)), to: Number(nextStart.toFixed(2)), ...this.snapshot() });
          this.video.currentTime = nextStart + 0.01;
          this.video.playbackRate = 1.0;
          return;
        }
        const end = this.bounds();
        const lag = end - this.video.currentTime;
        if (lag > 0.2) {
          if (Math.abs(now - this.lastProgressTime) < 0.005) {
            this.stuckTicks += 1;
            const threshold = this.video.readyState <= 2 ? 3 : 8;
            if (this.stuckTicks === threshold || (this.stuckTicks > threshold && this.stuckTicks % 10 === 0)) {
              const target = Math.min(end - 0.1, now + 0.08);
              this.log('player.stalled_nudge', { ticks: this.stuckTicks, to: Number(target.toFixed(2)), ...this.snapshot() });
              if (target > now + 0.02) this.video.currentTime = target;
              this.video.play().catch(() => {});
            }
          } else {
            this.lastProgressTime = now;
            this.stuckTicks = 0;
          }
        } else {
          this.lastProgressTime = now;
          this.stuckTicks = 0;
        }
        if (lag > 2.8) {
          this.video.currentTime = Math.max(this.video.currentTime, end - 0.9);
          this.video.playbackRate = 1.0;
        } else if (lag > 2.1) {
          this.video.playbackRate = 1.05;
        } else if (lag > 1.6) {
          this.video.playbackRate = 1.02;
        } else if (this.video.playbackRate !== 1.0) {
          this.video.playbackRate = 1.0;
        }
      }

      bounds() {
        const ranges = this.video.buffered;
        for (let i = 0; i < ranges.length; i += 1) {
          if (ranges.start(i) <= this.video.currentTime + 0.1 && ranges.end(i) >= this.video.currentTime) return ranges.end(i);
        }
        return ranges.length ? Math.max(this.video.currentTime, ranges.end(ranges.length - 1)) : this.video.currentTime;
      }

      play() {
        this.autoplay = false;
        this.video.play().then(() => {
          if (!this.closed) this.catchUp();
        }).catch(() => {
          if (!this.closed) this.onState(false);
        });
      }

      close() {
        this.closed = true;
        this.video.removeEventListener('play', this.onPlay);
        this.video.removeEventListener('pause', this.onPause);
        this.video.removeEventListener('ended', this.onEnded);
        this.video.removeEventListener('error', this.onVideoError);
        try {
          this.video.playbackRate = 1.0;
          this.video.pause();
          this.video.removeAttribute('src');
          this.video.load();
        } catch {}
        (this.urlApi || URL).revokeObjectURL(this.url);
      }
    }

    class PcmPlayer {
      constructor(sampleRate = 24000, onError = null, existingCtx = null) {
        this.sampleRate = sampleRate || 24000;
        this.onError = onError;
        this.ctx = existingCtx && existingCtx.state !== 'closed' ? existingCtx : null;
        this.ownsCtx = !this.ctx;
        this.nextTime = 0;
        this.playedS = 0.05;
        this.maxEndS = 0.05;
        this.segments = [];
        this.closed = false;
      }

      _ensureCtx() {
        if (this.closed) return null;
        if (!this.ctx) {
          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          if (!AudioCtx) throw new Error('AudioContext unavailable');
          try {
            this.ctx = new AudioCtx({ sampleRate: this.sampleRate });
          } catch {
            this.ctx = new AudioCtx();
          }
        }
        if (this.ctx.state === 'suspended') {
          this.ctx.resume().catch(() => {});
        }
        return this.ctx;
      }

      unlock() {
        try { this._ensureCtx(); } catch {}
      }

      push(uint8Bytes, meta = {}) {
        if (this.closed || !uint8Bytes || uint8Bytes.byteLength < 2) return;
        let ctx;
        try {
          ctx = this._ensureCtx();
        } catch (err) {
          if (typeof this.onError === 'function') this.onError(err);
          return;
        }
        if (!ctx) return;
        const rate = Number(meta.sample_rate) || this.sampleRate || 24000;
        const sampleCount = Math.floor(uint8Bytes.byteLength / 2);
        if (sampleCount <= 0) return;
        const view = new DataView(uint8Bytes.buffer, uint8Bytes.byteOffset, sampleCount * 2);
        const buf = ctx.createBuffer(1, sampleCount, rate);
        const ch = buf.getChannelData(0);
        let acc = 0;
        for (let i = 0; i < sampleCount; i += 1) {
          const v = view.getInt16(i * 2, true) / 32768;
          ch[i] = v;
          acc += v * v;
        }
        const rms = typeof meta.rms === 'number'
          ? meta.rms
          : Math.min(1, Math.sqrt(acc / sampleCount) * 2.2);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(ctx.destination);
        const now = ctx.currentTime;
        const playAt = Math.max(now + 0.03, this.nextTime);
        const playEnd = playAt + buf.duration;
        this.nextTime = playEnd;
        const startS = typeof meta.start_s === 'number' ? meta.start_s : this.maxEndS;
        const endS = typeof meta.end_s === 'number' ? meta.end_s : (startS + buf.duration);
        this.maxEndS = Math.max(this.maxEndS, endS);
        const seg = { startS, endS, playAt, playEnd, rms, src };
        this.segments.push(seg);
        src.onended = () => {
          this.playedS = Math.max(this.playedS, seg.endS);
          const idx = this.segments.indexOf(seg);
          if (idx >= 0) this.segments.splice(idx, 1);
        };
        try {
          src.start(playAt);
        } catch (err) {
          const idx = this.segments.indexOf(seg);
          if (idx >= 0) this.segments.splice(idx, 1);
          if (typeof this.onError === 'function') this.onError(err);
        }
      }

      metrics() {
        const now = this.ctx ? this.ctx.currentTime : 0;
        let rms = 0;
        for (let i = this.segments.length - 1; i >= 0; i -= 1) {
          const seg = this.segments[i];
          if (now >= seg.playEnd) {
            this.playedS = Math.max(this.playedS, seg.endS);
            this.segments.splice(i, 1);
          } else if (now >= seg.playAt) {
            const frac = (now - seg.playAt) / Math.max(1e-4, seg.playEnd - seg.playAt);
            this.playedS = Math.max(this.playedS, seg.startS + frac * (seg.endS - seg.startS));
            rms = Math.max(rms, seg.rms);
          }
        }
        return {
          played: this.playedS,
          buffered: Math.max(this.playedS, this.maxEndS),
          rms,
        };
      }

      interrupt() {
        for (const seg of this.segments) {
          try { seg.src.onended = null; } catch {}
          try { seg.src.stop(); } catch {}
          try { seg.src.disconnect(); } catch {}
        }
        this.segments = [];
        this.playedS = Math.max(this.playedS, this.maxEndS);
        this.nextTime = 0;
      }

      close() {
        this.closed = true;
        this.interrupt();
        if (this.ctx && this.ownsCtx) {
          try { this.ctx.close(); } catch {}
        }
        this.ctx = null;
      }
    }

    function syncHostThemeToWindow(targetDoc) {
      try {
        const computed = window.getComputedStyle(document.documentElement);
        const bodyComputed = window.getComputedStyle(document.body);
        const targetStyle = targetDoc.documentElement.style;
        for (let i = 0; i < computed.length; i += 1) {
          const prop = computed[i];
          if (prop.startsWith('--dsw-') || prop.startsWith('--')) {
            const val = computed.getPropertyValue(prop);
            if (val) targetStyle.setProperty(prop, val);
          }
        }
        targetDoc.body.style.margin = '0';
        targetDoc.body.style.padding = '0';
        targetDoc.body.style.overflow = 'hidden';
        targetDoc.body.style.background = computed.getPropertyValue('--dsw-alias-bg-layer-1') || bodyComputed.backgroundColor || '#141926';
        targetDoc.body.style.color = computed.getPropertyValue('--dsw-alias-label-primary') || bodyComputed.color || '#f1f5f9';
        targetDoc.body.style.fontFamily = bodyComputed.fontFamily || 'system-ui, -apple-system, sans-serif';
      } catch {}
    }

    function computeWindowDimsForAspect(aspect, isPopout) {
      const r = (Number.isFinite(aspect) && aspect > 0) ? Math.max(0.5, Math.min(2.1, aspect)) : (9 / 16);
      const chromeH = isPopout ? 196 : 172;
      let stageW;
      let stageH;
      if (r > 1.15) {
        stageW = isPopout ? 540 : 480;
        stageH = Math.max(240, Math.min(420, Math.round(stageW / r)));
      } else if (r >= 0.85) {
        stageW = isPopout ? 410 : 380;
        stageH = Math.max(340, Math.min(440, Math.round(stageW / r)));
      } else {
        stageW = isPopout ? 380 : 340;
        stageH = Math.max(420, Math.min(500, Math.round(stageW / r)));
      }
      const maxW = Math.min(680, Math.max(360, ((window.screen && window.screen.availWidth) || 1280) - 48));
      const maxH = Math.min(760, Math.max(440, ((window.screen && window.screen.availHeight) || 800) - 80));
      return {
        width: Math.min(maxW, stageW),
        height: Math.min(maxH, stageH + chromeH),
      };
    }

    async function openIndependentWindow(title, aspect) {
      if (!ReactDOM || typeof ReactDOM.createPortal !== 'function') return null;
      const dims = computeWindowDimsForAspect(aspect, true);
      // 1) 优先使用 Chromium Document Picture-in-Picture：真正的系统级置顶独立小窗
      if (window.documentPictureInPicture && typeof window.documentPictureInPicture.requestWindow === 'function') {
        try {
          const pip = await window.documentPictureInPicture.requestWindow({ width: dims.width, height: dims.height });
          if (pip && pip.document && pip.document.body) {
            pip.document.title = title;
            syncHostThemeToWindow(pip.document);
            const mount = pip.document.createElement('div');
            mount.style.height = '100vh';
            mount.style.display = 'flex';
            mount.style.flexDirection = 'column';
            pip.document.body.appendChild(mount);
            return { win: pip, container: mount, mode: 'pip' };
          }
        } catch (err) {
          console.info('[joi-avatar] Document PiP unavailable, falling back to popup', err);
        }
      }
      // 2) 回退到独立小窗 popup（同样位于 DSH 主窗口外，且共享会话上下文）
      try {
        const left = Math.max(20, (window.screenX || 0) + (window.outerWidth || 1200) - dims.width);
        const top = Math.max(40, (window.screenY || 0) + 80);
        const pop = window.open(
          '',
          'joi-avatar-mini-window',
          `popup=yes,alwaysOnTop=yes,width=${dims.width},height=${dims.height},left=${left},top=${top},resizable=yes,scrollbars=no`,
        );
        if (pop && !pop.closed && pop.document && pop.document.body) {
          pop.document.title = title;
          pop.document.body.innerHTML = '';
          syncHostThemeToWindow(pop.document);
          const mount = pop.document.createElement('div');
          mount.style.height = '100vh';
          mount.style.display = 'flex';
          mount.style.flexDirection = 'column';
          pop.document.body.appendChild(mount);
          return { win: pop, container: mount, mode: 'popup' };
        }
      } catch (err) {
        console.info('[joi-avatar] Popup window unavailable, using draggable fallback', err);
      }
      return null;
    }

    function AvatarOverlay({ t, ctx }) {
      const adapter = ctx.uiSession && ctx.uiSession.adapter ? ctx.uiSession.adapter.current : undefined;
      const currentBinding = useObservable(adapter);
      const currentId = currentBinding && typeof currentBinding.key === 'string' ? currentBinding.key : undefined;
      const [lastSession, setLastSession] = React.useState(undefined);
      React.useEffect(() => {
        if (currentId) setLastSession(currentId);
      }, [currentId]);
      const sessionId = currentId || lastSession;

      const [open, setOpen] = React.useState(false);
      const [sessionActive, setSessionActive] = React.useState(false);
      const [showSettings, setShowSettings] = React.useState(false);
      const [settingsTab, setSettingsTab] = React.useState('general');
      const [settings, setSettings] = React.useState(null);
      const [savingSettings, setSavingSettings] = React.useState(false);
      const [uploadingFrame, setUploadingFrame] = React.useState(false);
      const [describingFrame, setDescribingFrame] = React.useState(false);
      const [dragActive, setDragActive] = React.useState(false);
      const [settingsMsg, setSettingsMsg] = React.useState(null);
      const [memories, setMemories] = React.useState([]);
      const [memoryInfo, setMemoryInfo] = React.useState({ backend: 'mem0', status: 'idle', error: '' });
      const [memoryDraft, setMemoryDraft] = React.useState('');
      const [memorySaving, setMemorySaving] = React.useState(false);
      const [popout, setPopout] = React.useState(null);
      const [panelPos, setPanelPos] = React.useState(null);
      const dragOffsetRef = React.useRef(null);
      const popoutRef = React.useRef(null);
      const [formApiKey, setFormApiKey] = React.useState('');
      const [formVoice, setFormVoice] = React.useState('stella');
      const [formPersona, setFormPersona] = React.useState('');
      const [formH3Url, setFormH3Url] = React.useState('');
      const [formH3Sr, setFormH3Sr] = React.useState('');
      const [formAvatarMode, setFormAvatarMode] = React.useState('auto');
      const [formAsrMode, setFormAsrMode] = React.useState('auto');
      const [screenVision, setScreenVision] = React.useState(false);
      const [guiControl, setGuiControl] = React.useState(false);
      const [execMode, setExecMode] = React.useState('agent');
      const [formGuiMaxSteps, setFormGuiMaxSteps] = React.useState(30);
      const [formIdleMotions, setFormIdleMotions] = React.useState('');
      const [formIdleInterval, setFormIdleInterval] = React.useState(18);
      const [formMotionDuration, setFormMotionDuration] = React.useState(3.5);
      const [guiStatus, setGuiStatus] = React.useState({ state: 'idle', running: false, last_action: '', goal: '' });
      const [formPrompt, setFormPrompt] = React.useState('');
      const fileInputRef = React.useRef(null);
      const [bridge, setBridge] = React.useState({ url: null, status: 'starting', error: null });
      const [connected, setConnected] = React.useState(false);
      const [bridgeReady, setBridgeReady] = React.useState(false);
      const [videoReady, setVideoReady] = React.useState(false);
      const [videoFrameReady, setVideoFrameReady] = React.useState(false);
      const [videoPaused, setVideoPaused] = React.useState(true);
      const [audioOnlySession, setAudioOnlySession] = React.useState(false);
      const [audioRms, setAudioRms] = React.useState(0);
      const [sessionModeOverride, setSessionModeOverride] = React.useState(null);
      const [h3FallbackAvailable, setH3FallbackAvailable] = React.useState(false);
      const [videoPinned, setVideoPinned] = React.useState(false);
      const [interruptFlash, setInterruptFlash] = React.useState(false);
      const interruptFlashTimerRef = React.useRef(null);
      const [engaged, setEngaged] = React.useState(false);
      const [micEnabled, setMicEnabled] = React.useState(true);
      const [hearing, setHearing] = React.useState(false);
      const [recognizing, setRecognizing] = React.useState(false);
      const [brainPending, setBrainPending] = React.useState(false);
      const [speechPending, setSpeechPending] = React.useState(false);
      const [stoppingSpeech, setStoppingSpeech] = React.useState(false);
      const [interruptedPaused, setInterruptedPaused] = React.useState(false);
      const [submitting, setSubmitting] = React.useState(false);
      const [agentRunning, setAgentRunning] = React.useState(false);
      const [speaking, setSpeaking] = React.useState(false);
      const [guiSteerListening, setGuiSteerListening] = React.useState(false);
      const [error, setError] = React.useState(null);
      const [lastUser, setLastUser] = React.useState('');
      const [lastAssistant, setLastAssistant] = React.useState('');
      const [draft, setDraft] = React.useState('');
      const [frameOk, setFrameOk] = React.useState(true);
      const [mediaAspect, setMediaAspect] = React.useState(null);
      const mediaAspectRef = React.useRef(null);
      const [notice, setNotice] = React.useState(null);
      const [tasks, setTasks] = React.useState([]);

      const wsRef = React.useRef(null);
      const playerRef = React.useRef(null);
      const pcmPlayerRef = React.useRef(null);
      const warmAudioCtxRef = React.useRef(null);
      const audioOnlyRef = React.useRef(false);
      const audioRmsRef = React.useRef(0);
      const pendingMetaRef = React.useRef(null);
      const videoRef = React.useRef(null);
      const pipStateRef = React.useRef(null);
      const pipPortraitRef = React.useRef({ src: null, img: null, loaded: false });
      const pipHudRef = React.useRef({ label: '', dotColor: '#9ca3af', subline: '', interruptible: false, flashUntil: 0 });
      const interruptFnRef = React.useRef(() => {});
      const routeUserTextRef = React.useRef(() => {});
      const screenVisionRef = React.useRef(false);
      screenVisionRef.current = screenVision;
      const execModeRef = React.useRef('agent');
      execModeRef.current = execMode;
      const guiRunningRef = React.useRef(false);
      guiRunningRef.current = Boolean(guiStatus && guiStatus.running);

      function prewarmAudioCtx() {
        try {
          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          if (!AudioCtx) return null;
          if (!warmAudioCtxRef.current || warmAudioCtxRef.current.state === 'closed') {
            try {
              warmAudioCtxRef.current = new AudioCtx({ sampleRate: 24000 });
            } catch {
              warmAudioCtxRef.current = new AudioCtx();
            }
          }
          if (warmAudioCtxRef.current.state === 'suspended') {
            warmAudioCtxRef.current.resume().catch(() => {});
          }
          return warmAudioCtxRef.current;
        } catch {
          return null;
        }
      }
      const captureRef = React.useRef(null);
      const captureTokenRef = React.useRef(0);
      const listeningAllowedRef = React.useRef(false);
      const micGuardUntilRef = React.useRef(0);
      const micEnabledRef = React.useRef(true);
      const stoppingSpeechRef = React.useRef(false);
      const interruptedPausedRef = React.useRef(false);
      const interruptStopRef = React.useRef(null);
      const mutedUntilRef = React.useRef(null);
      const pendingSpeechRef = React.useRef(new Set());
      const speechTaskRef = React.useRef(new Map());
      const interruptEpochRef = React.useRef(0);
      const brainAbortRef = React.useRef(null);
      const brainTokenRef = React.useRef(0);
      const tasksRef = React.useRef([]);
      const watchersRef = React.useRef(new Map());
      const foregroundRef = React.useRef({});
      const flowTimerRef = React.useRef(null);
      const bridgeRef = React.useRef({ url: null, status: 'starting' });
      const bridgeReadyRef = React.useRef(false);
      const engagedRef = React.useRef(false);
      const agentRunningRef = React.useRef(false);
      const sessionIdRef = React.useRef(undefined);
      const openRef = React.useRef(false);
      const sessionActiveRef = React.useRef(false);
      const mountedRef = React.useRef(true);
      const tRef = React.useRef(t);
      tRef.current = t;
      openRef.current = open;
      sessionActiveRef.current = sessionActive;
      micEnabledRef.current = micEnabled;
      stoppingSpeechRef.current = stoppingSpeech;
      interruptedPausedRef.current = interruptedPaused;
      foregroundRef.current = {
        open: Boolean(open && sessionActive), connected, bridgeReady, brainPending, submitting, recognizing, hearing, speaking,
        speechPending, stoppingSpeech,
        busy: Boolean(brainPending || submitting || recognizing || hearing || speaking || speechPending || stoppingSpeech),
      };

      React.useEffect(() => {
        sessionIdRef.current = sessionId;
      }, [sessionId]);

      async function refreshBridge() {
        let info = null;
        try {
          const response = await fetch('/api/joi-avatar', { cache: 'no-store' });
          if (response.ok) info = await response.json();
        } catch {}
        const status = info && info.status ? info.status : 'unknown';
        const hasUrl = Boolean(info && info.url);
        const next = {
          url: hasUrl ? info.url : (status === 'starting' || status === 'failed' || status === 'stopped' ? null : FALLBACK_BRIDGE),
          status,
          error: info && info.error ? info.error : null,
          message: info && info.message ? info.message : null,
        };
        bridgeRef.current = next;
        setBridge(next);
        return next;
      }

      async function bridgeFetch(apiPath, init) {
        let cur = bridgeRef.current;
        if (!cur || !cur.url || cur.status === 'starting' || cur.status === 'failed' || cur.status === 'stopped') {
          cur = await refreshBridge();
        }
        if (cur.status === 'starting' && !cur.url) {
          throw new Error(cur.message || '后端正在首次初始化，请稍候 1~2 分钟…');
        }
        if ((cur.status === 'failed' || cur.status === 'stopped') && !cur.url) {
          throw new Error(cur.error || tRef.current('errorBridge'));
        }
        const base = cur.url || FALLBACK_BRIDGE;
        try {
          return await fetch(`${base}${apiPath}`, init);
        } catch (firstErr) {
          if (firstErr && firstErr.name === 'AbortError') throw firstErr;
          const refreshed = await refreshBridge();
          if (refreshed.status === 'starting' && !refreshed.url) {
            throw new Error(refreshed.message || '后端正在初始化或重启中，请稍候…');
          }
          if (refreshed.status === 'failed' || refreshed.status === 'stopped') {
            throw new Error(refreshed.error || tRef.current('errorBridge'));
          }
          const retryBase = refreshed.url;
          if (retryBase && retryBase !== base) {
            return await fetch(`${retryBase}${apiPath}`, init);
          }
          throw firstErr;
        }
      }

      React.useEffect(() => {
        let cancelled = false;
        let timer;
        async function load() {
          const next = await refreshBridge();
          if (cancelled) return;
          if (next.status === 'failed' && next.error) {
            setError(prev => prev || next.error);
          }
          if (next.status === 'starting') timer = setTimeout(load, 1000);
          else if (next.status === 'unknown') timer = setTimeout(load, 2000);
        }
        load();
        return () => {
          cancelled = true;
          if (timer) clearTimeout(timer);
        };
      }, []);

      function sendBridge(message) {
        const socket = wsRef.current;
        if (socket && socket.readyState === WebSocket.OPEN) {
          try {
            socket.send(JSON.stringify(message));
          } catch {}
        }
      }

      function stopFlowTicker() {
        const cur = flowTimerRef.current;
        flowTimerRef.current = null;
        if (!cur) return;
        try {
          if (typeof cur === 'function') cur();
          else clearInterval(cur);
        } catch {}
      }

      function startFlowTicker(tickFn) {
        stopFlowTicker();
        try {
          if (typeof Worker !== 'undefined') {
            const url = URL.createObjectURL(new Blob(
              ['setInterval(() => postMessage(1), 100);'],
              { type: 'application/javascript' },
            ));
            const worker = new Worker(url);
            URL.revokeObjectURL(url);
            const stop = () => {
              try { worker.terminate(); } catch {}
            };
            worker.onmessage = tickFn;
            worker.onerror = () => {
              if (flowTimerRef.current === stop) {
                stop();
                flowTimerRef.current = setInterval(tickFn, 100);
              }
            };
            flowTimerRef.current = stop;
            return;
          }
        } catch {}
        flowTimerRef.current = setInterval(tickFn, 100);
      }

      function engage() {
        engagedRef.current = true;
        setEngaged(true);
        interruptedPausedRef.current = false;
        setInterruptedPaused(false);
        try {
          playerRef.current?.play();
          pcmPlayerRef.current?.unlock();
        } catch {}
      }

      function finishInterruptStop(pauseVideo) {
        stoppingSpeechRef.current = false;
        interruptStopRef.current = null;
        setStoppingSpeech(false);
        setSpeaking(false);
        if (pauseVideo) {
          interruptedPausedRef.current = true;
          setInterruptedPaused(true);
          try { videoRef.current?.pause(); } catch {}
        }
      }

      function markSpeechPending(id) {
        pendingSpeechRef.current.add(id);
        setSpeechPending(true);
      }

      function clearSpeechPending(id) {
        pendingSpeechRef.current.delete(id);
        if (pendingSpeechRef.current.size === 0) setSpeechPending(false);
      }

      function clearAllSpeechPending() {
        pendingSpeechRef.current.clear();
        setSpeechPending(false);
      }

      function syncMuteForInterrupt(video) {
        if (!video) return;
        const until = mutedUntilRef.current;
        if (until === null) {
          if (video.muted) video.muted = false;
          return;
        }
        if (Number.isFinite(until)) {
          if (video.currentTime >= until - 0.05) {
            mutedUntilRef.current = null;
            video.muted = false;
            return;
          }
          if (!video.muted) video.muted = true;
        } else if (!video.muted) {
          video.muted = true;
        }
      }

      function requestInterrupt() {
        interruptEpochRef.current += 1;
        brainTokenRef.current += 1;
        if (brainAbortRef.current) {
          try { brainAbortRef.current.abort(); } catch {}
          brainAbortRef.current = null;
        }
        setBrainPending(false);
        const video = videoRef.current;
        if (pcmPlayerRef.current) {
          pcmPlayerRef.current.interrupt();
          audioRmsRef.current = 0;
          setAudioRms(0);
        } else if (video && (foregroundRef.current.speaking || foregroundRef.current.speechPending || pendingSpeechRef.current.size > 0)) {
          video.muted = true;
          mutedUntilRef.current = Infinity;
        }
        clearAllSpeechPending();
        speechTaskRef.current.clear();
        stoppingSpeechRef.current = false;
        interruptStopRef.current = null;
        interruptedPausedRef.current = false;
        setStoppingSpeech(false);
        setInterruptedPaused(false);
        setSpeaking(false);
        // 打断后给 550ms 消音保护窗，避开鼠标点击声和扬声器尾音回声被 VAD 误收
        micGuardUntilRef.current = Date.now() + 550;
        sendBridge({ type: 'interrupt' });
      }

      function updateTasks(mutator) {
        const next = mutator(tasksRef.current.map(task => ({ ...task })));
        tasksRef.current = next;
        setTasks(next);
      }

      function activeTask(task) {
        return Boolean(task && ['submitting', 'queued', 'running', 'cancelling'].includes(task.status));
      }

      function taskContext() {
        return {
          agentRunning: Boolean(agentRunningRef.current),
          tasks: tasksRef.current.slice(-3).map(task => ({
            query: task.query || '',
            status: task.status || '',
            result: task.resultText || '',
          })),
        };
      }

      function sendSpeak(text, motion = '', prefix = 'speech-') {
        const socket = wsRef.current;
        if (!socket || socket.readyState !== WebSocket.OPEN || !bridgeReadyRef.current || !text) return false;
        if (!engagedRef.current || interruptedPausedRef.current || videoRef.current?.paused) engage();
        const id = `${prefix}${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        markSpeechPending(id);
        try {
          socket.send(JSON.stringify({ type: 'speak', id, text, motion }));
          return true;
        } catch {
          clearSpeechPending(id);
          return false;
        }
      }

      function sendTaskResult(task) {
        if (!task || !task.resultText) return false;
        const socket = wsRef.current;
        if (!socket || socket.readyState !== WebSocket.OPEN || !bridgeReadyRef.current) return false;
        if (!engagedRef.current || interruptedPausedRef.current || videoRef.current?.paused) engage();
        const id = `task-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        markSpeechPending(id);
        speechTaskRef.current.set(id, task.id);
        updateTasks(list => list.map(item => item.id === task.id
          ? { ...item, announceOnOpen: false, briefPending: false }
          : item));
        try {
          socket.send(JSON.stringify({ type: 'speak', id, text: task.resultText, summarize: true }));
          return true;
        } catch {
          clearSpeechPending(id);
          speechTaskRef.current.delete(id);
          updateTasks(list => list.map(item => item.id === task.id ? { ...item, announceOnOpen: true } : item));
          return false;
        }
      }

      function bindTaskTurn(sessionId, watcher, taskId, turn) {
        watcher.pendingBindTaskId = null;
        updateTasks(list => list.map(task => task.id === taskId
          ? { ...task, sessionId, turn, status: 'running' }
          : task));
      }

      function finishTaskTurn(task, text, reason) {
        const completed = reason === 'completed';
        if (completed && text) {
          updateTasks(list => list.map(item => item.id === task.id
            ? {
              ...item,
              status: 'done',
              resultText: text,
              unread: true,
              announceOnOpen: true,
              briefPending: false,
            }
            : item));
        } else {
          updateTasks(list => list.map(item => item.id === task.id
            ? { ...item, status: 'failed', resultText: '', unread: false, announceOnOpen: false, briefPending: false }
            : item));
          setError(tRef.current('taskFailed'));
        }
        maybeStopWatcher(task.sessionId);
      }

      function watcherEvent(sessionId, watcher, event) {
        if (!event || typeof event.seq !== 'number' || event.seq <= watcher.lastSeq) return;
        watcher.lastSeq = event.seq;
        if (event.type === 'turn/start') {
          const turn = event.data && event.data.turn;
          watcher.currentTurn = typeof turn === 'number' ? turn : null;
          if (sessionId === sessionIdRef.current) {
            agentRunningRef.current = true;
            setAgentRunning(true);
          }
          if (watcher.pendingBindTaskId && watcher.currentTurn !== null) {
            bindTaskTurn(sessionId, watcher, watcher.pendingBindTaskId, watcher.currentTurn);
          }
        } else if (event.type === 'user/message') {
          const text = assistantText(event.data);
          if (!text) return;
          let candidate = null;
          for (const task of tasksRef.current) {
            if (task.sessionId !== sessionId) continue;
            if (!['submitting', 'queued'].includes(task.status)) continue;
            if (typeof task.turn === 'number') continue;
            if ((task.query || '').trim() !== text.trim()) continue;
            candidate = task;
            break;
          }
          if (!candidate) return;
          if (watcher.currentTurn !== null) {
            bindTaskTurn(sessionId, watcher, candidate.id, watcher.currentTurn);
          } else {
            watcher.pendingBindTaskId = candidate.id;
          }
        } else if (event.type === 'assistant/message') {
          const turn = event.data && event.data.turn;
          const text = assistantText(event.data && event.data.message);
          if (typeof turn === 'number' && text) watcher.turnTexts.set(turn, text);
        } else if (event.type === 'turn/end') {
          const turn = event.data && event.data.turn;
          const reason = event.data && event.data.reason && event.data.reason.kind;
          if (sessionId === sessionIdRef.current) {
            agentRunningRef.current = false;
            setAgentRunning(false);
          }
          watcher.currentTurn = null;
          if (typeof turn !== 'number') return;
          let task = tasksRef.current.find(item => item.sessionId === sessionId && item.turn === turn);
          if (!task) {
            task = tasksRef.current.find(
              item => item.sessionId === sessionId && item.turn == null && activeTask(item),
            );
          }
          const text = watcher.turnTexts.get(turn) || '';
          watcher.turnTexts.delete(turn);
          if (task) finishTaskTurn(task, text, reason);
        }
      }

      function ensureWatcher(id) {
        if (!id || watchersRef.current.has(id)) return;
        const watcher = {
          controller: new AbortController(),
          lastSeq: 0,
          currentTurn: null,
          turnTexts: new Map(),
          pendingBindTaskId: null,
        };
        watchersRef.current.set(id, watcher);
        (async () => {
          try {
            const stream = ctx.remote.session.observeEvent({ address: { kind: 'session', sessionId: id } }, watcher.controller.signal);
            for await (const frame of stream) {
              if (watcher.controller.signal.aborted) break;
              if (!frame || frame.type !== 'event') continue;
              watcherEvent(id, watcher, frame.event);
            }
          } catch (caught) {
            if (!watcher.controller.signal.aborted && caught && caught.name !== 'AbortError') {
              console.warn('[joi-avatar] task watcher failed', caught);
            }
          } finally {
            if (watchersRef.current.get(id) === watcher) watchersRef.current.delete(id);
          }
        })();
      }

      function maybeStopWatcher(id) {
        if (!id || id === sessionIdRef.current) return;
        if (tasksRef.current.some(task => task.sessionId === id && activeTask(task))) return;
        const watcher = watchersRef.current.get(id);
        if (watcher) {
          try { watcher.controller.abort(); } catch {}
          watchersRef.current.delete(id);
        }
      }

      function stopCapture() {
        captureTokenRef.current += 1;
        const current = captureRef.current;
        captureRef.current = null;
        if (!current) return;
        if (current.resumeHandler) {
          try { window.removeEventListener('pointerdown', current.resumeHandler); } catch {}
          try { window.removeEventListener('keydown', current.resumeHandler); } catch {}
          const popWin = popoutRef.current && popoutRef.current.win;
          if (popWin && !popWin.closed) {
            try { popWin.removeEventListener('pointerdown', current.resumeHandler); } catch {}
            try { popWin.removeEventListener('keydown', current.resumeHandler); } catch {}
          }
        }
        try { current.node.port.onmessage = null; } catch {}
        for (const part of [current.source, current.node, current.sink]) {
          try { part?.disconnect?.(); } catch {}
        }
        try { current.stream?.getTracks?.().forEach(track => track.stop()); } catch {}
        try { current.context?.close?.(); } catch {}
      }

      async function startCapture() {
        if (captureRef.current) return;
        const token = ++captureTokenRef.current;
        if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
          throw new Error('microphone unavailable');
        }
        let context;
        let stream;
        let source;
        let node;
        let sink;
        let resumeHandler = null;
        try {
          // 先获取麦克风 MediaStream 再创建/resume AudioContext：
          // H3 首帧加载需 ~10s，此时早已脱离点击手势；Chromium 在存在活跃录音流时才允许非手势 resume AudioContext。
          stream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
          });
          if (token !== captureTokenRef.current || !mountedRef.current || !openRef.current || !micEnabledRef.current) {
            stream.getTracks().forEach(track => track.stop());
            return;
          }
          context = new AudioContext();
          if (!context.audioWorklet || typeof AudioWorkletNode === 'undefined') {
            throw new Error('audio worklet unavailable');
          }
          const workletUrl = URL.createObjectURL(new Blob([MIC_WORKLET], { type: 'application/javascript' }));
          try {
            await context.audioWorklet.addModule(workletUrl);
          } finally {
            URL.revokeObjectURL(workletUrl);
          }
          if (token !== captureTokenRef.current || !mountedRef.current || !openRef.current || !micEnabledRef.current) {
            stream.getTracks().forEach(track => track.stop());
            await context.close().catch(() => {});
            return;
          }
          source = context.createMediaStreamSource(stream);
          node = new AudioWorkletNode(context, 'avatar-mic');
          sink = context.createGain();
          sink.gain.value = 0;
          node.port.onmessage = event => {
            const socket = wsRef.current;
            if (!socket || socket.readyState !== WebSocket.OPEN || !listeningAllowedRef.current) return;
            if (Date.now() < micGuardUntilRef.current) return;
            try { socket.send(event.data); } catch {}
          };
          source.connect(node);
          node.connect(sink);
          sink.connect(context.destination);
          await context.resume().catch(() => {});
          if (context.state !== 'running') {
            // 若极少数情况下 AudioContext 仍被挂起，不永久关掉麦克风，挂一次自动唤醒监听
            const targetCtx = context;
            resumeHandler = () => {
              targetCtx.resume().catch(() => {});
            };
            window.addEventListener('pointerdown', resumeHandler, { passive: true });
            window.addEventListener('keydown', resumeHandler, { passive: true });
            const popWin = popoutRef.current && popoutRef.current.win;
            if (popWin && !popWin.closed) {
              try {
                popWin.addEventListener('pointerdown', resumeHandler, { passive: true });
                popWin.addEventListener('keydown', resumeHandler, { passive: true });
              } catch {}
            }
          }
          captureRef.current = { stream, context, source, node, sink, resumeHandler };
          sendBridge({
            type: 'client.log',
            event: 'mic.started',
            detail: { state: context.state, rate: context.sampleRate },
          });
          setError(previous => (previous === tRef.current('errorMic') ? null : previous));
        } catch (error) {
          if (resumeHandler) {
            try { window.removeEventListener('pointerdown', resumeHandler); } catch {}
            try { window.removeEventListener('keydown', resumeHandler); } catch {}
          }
          try { if (node) node.port.onmessage = null; } catch {}
          for (const part of [source, node, sink]) {
            try { part?.disconnect?.(); } catch {}
          }
          try { stream?.getTracks().forEach(track => track.stop()); } catch {}
          try { if (context) await context.close(); } catch {}
          if (token === captureTokenRef.current) {
            sendBridge({
              type: 'client.log',
              event: 'mic.failed',
              detail: { err: String((error && error.message) || error) },
            });
            throw error;
          }
        }
      }

      React.useEffect(() => {
        if (!bridge.url || bridge.status === 'starting' || bridge.status === 'failed' || bridge.status === 'stopped') return undefined;
        let cancelled = false;
        async function fetchSettings() {
          try {
            const response = await bridgeFetch('/api/dsh/settings', { cache: 'no-store' });
            if (!response.ok) return;
            const data = await response.json();
            if (cancelled) return;
            setSettings(data);
            if (data.memory) setMemoryInfo(data.memory);
            setFormVoice(data.voice || 'stella');
            setFormPersona(data.persona || '');
            setFormH3Url(data.h3_ws_url || '');
            setFormH3Sr(data.h3_sr || '');
            setFormAvatarMode(data.avatar_mode || 'auto');
            setFormAsrMode(data.asr_mode || 'auto');
            setScreenVision(Boolean(data.screen_vision));
            const loadedMode = (data.exec_mode === 'auto' || data.exec_mode === 'gui' || data.exec_mode === 'agent')
              ? data.exec_mode
              : (data.gui_control ? 'auto' : 'agent');
            setExecMode(loadedMode);
            setGuiControl(loadedMode !== 'agent');
            if (typeof data.gui_max_steps === 'number') setFormGuiMaxSteps(data.gui_max_steps);
            if (Array.isArray(data.idle_motions)) setFormIdleMotions(data.idle_motions.join('\n'));
            if (typeof data.idle_motion_interval_s === 'number') setFormIdleInterval(data.idle_motion_interval_s);
            if (typeof data.speech_motion_duration_s === 'number') setFormMotionDuration(data.speech_motion_duration_s);
            if (data.skydive) setGuiStatus(data.skydive);
            setFormPrompt(data.prompt || '');
          } catch {}
        }
        fetchSettings();
        return () => { cancelled = true; };
      }, [bridge.url, bridge.status, open]);

      async function loadMemories() {
        try {
          const response = await bridgeFetch('/api/dsh/memories', { cache: 'no-store' });
          if (!response.ok) return;
          const data = await response.json();
          if (data.info) setMemoryInfo(data.info);
          setMemories(Array.isArray(data.items) ? data.items : []);
        } catch {}
      }

      React.useEffect(() => {
        if (open && showSettings && settingsTab === 'memory' && bridge.url) {
          loadMemories();
        }
      }, [open, showSettings, settingsTab, bridge.url]);

      async function addManualMemory(event) {
        event.preventDefault();
        const text = memoryDraft.trim();
        if (!text) return;
        setMemorySaving(true);
        setError(null);
        try {
          const response = await bridgeFetch('/api/dsh/memories', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
          });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          if (data.info) setMemoryInfo(data.info);
          setMemories(Array.isArray(data.items) ? data.items : []);
          setMemoryDraft('');
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
        } finally {
          setMemorySaving(false);
        }
      }

      async function deleteMemoryItem(id) {
        setError(null);
        try {
          const response = await bridgeFetch(`/api/dsh/memories/${encodeURIComponent(id)}`, { method: 'DELETE' });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          if (data.info) setMemoryInfo(data.info);
          setMemories(Array.isArray(data.items) ? data.items : []);
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
        }
      }

      async function describeFirstFrame() {
        setDescribingFrame(true);
        setError(null);
        setSettingsMsg(null);
        try {
          const response = await bridgeFetch('/api/dsh/first-frame/describe', { method: 'POST' });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          setSettings(data);
          setFormPrompt(data.prompt || '');
          setSettingsMsg(tRef.current('autoPromptReady'));
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
        } finally {
          setDescribingFrame(false);
        }
      }

      function stopPipCompositor() {
        const st = pipStateRef.current;
        pipStateRef.current = null;
        if (!st) return;
        if (st.timer) clearInterval(st.timer);
        try {
          const docs = new Set([st.pipVideo && st.pipVideo.ownerDocument, document].filter(Boolean));
          for (const d of docs) {
            if (d.pictureInPictureElement && typeof d.exitPictureInPicture === 'function') {
              d.exitPictureInPicture().catch(() => {});
            }
          }
        } catch {}
        try {
          for (const ms of (st.mediaSessions || [])) {
            for (const act of ['pause', 'play', 'stop', 'nexttrack', 'previoustrack']) {
              try { ms.setActionHandler(act, null); } catch {}
            }
            try { ms.playbackState = 'none'; } catch {}
          }
        } catch {}
        try { st.silentAudioCtx?.close?.(); } catch {}
        try { st.stream?.getTracks?.().forEach(track => track.stop()); } catch {}
        try {
          if (st.pipVideo) {
            st.pipVideo.pause();
            st.pipVideo.srcObject = null;
            st.pipVideo.remove();
          }
        } catch {}
        setVideoPinned(false);
      }

      function drawPipFrame(canvas, ctx2d, srcVideo, frameCache = null) {
        const canDrawLive = Boolean(
          sessionActiveRef.current && !audioOnlyRef.current
          && srcVideo && srcVideo.readyState >= 2 && !srcVideo.seeking
          && srcVideo.videoWidth > 0 && srcVideo.videoHeight > 0,
        );
        const portrait = pipPortraitRef.current;
        const srcW = canDrawLive
          ? srcVideo.videoWidth
          : (portrait && portrait.loaded && portrait.img && portrait.img.naturalWidth > 0 ? portrait.img.naturalWidth : 0);
        const srcH = canDrawLive
          ? srcVideo.videoHeight
          : (portrait && portrait.loaded && portrait.img && portrait.img.naturalHeight > 0 ? portrait.img.naturalHeight : 0);
        if (srcW > 0 && srcH > 0) {
          const curRatio = canvas.width / Math.max(1, canvas.height);
          const nextRatio = srcW / srcH;
          if (Math.abs(curRatio - nextRatio) / Math.max(curRatio, nextRatio) > 0.04) {
            const fitScale = Math.min(1, 720 / Math.max(srcW, srcH));
            const nw = Math.max(240, Math.round(srcW * fitScale));
            const nh = Math.max(240, Math.round(srcH * fitScale));
            if (nw !== canvas.width || nh !== canvas.height) {
              canvas.width = nw;
              canvas.height = nh;
              if (frameCache && frameCache.canvas) {
                frameCache.canvas.width = nw;
                frameCache.canvas.height = nh;
                frameCache.hasFrame = false;
              }
            }
          }
        }
        const w = canvas.width;
        const h = canvas.height;
        if (canDrawLive) {
          const scale = Math.min(w / srcVideo.videoWidth, h / srcVideo.videoHeight);
          const dw = srcVideo.videoWidth * scale;
          const dh = srcVideo.videoHeight * scale;
          const dx = (w - dw) / 2;
          const dy = (h - dh) / 2;
          if (frameCache && frameCache.ctx) {
            frameCache.ctx.fillStyle = '#07090f';
            frameCache.ctx.fillRect(0, 0, w, h);
            frameCache.ctx.drawImage(srcVideo, dx, dy, dw, dh);
            frameCache.hasFrame = true;
          }
          ctx2d.fillStyle = '#07090f';
          ctx2d.fillRect(0, 0, w, h);
          ctx2d.drawImage(srcVideo, dx, dy, dw, dh);
        } else if (sessionActiveRef.current && !audioOnlyRef.current && srcVideo && frameCache && frameCache.hasFrame && frameCache.canvas) {
          ctx2d.drawImage(frameCache.canvas, 0, 0, w, h);
        } else {
          if ((!sessionActiveRef.current || !srcVideo) && frameCache) frameCache.hasFrame = false;
          ctx2d.fillStyle = '#07090f';
          ctx2d.fillRect(0, 0, w, h);
          if (portrait && portrait.loaded && portrait.img && portrait.img.naturalWidth > 0 && portrait.img.naturalHeight > 0) {
            try {
              const scale = Math.min(w / portrait.img.naturalWidth, h / portrait.img.naturalHeight);
              const dw = portrait.img.naturalWidth * scale;
              const dh = portrait.img.naturalHeight * scale;
              const dx = (w - dw) / 2;
              const dy = (h - dh) / 2;
              ctx2d.drawImage(portrait.img, dx, dy, dw, dh);
            } catch {}
          } else {
            // 无首帧图时绘制动态声波光球
            const cx = w / 2;
            const cy = h * 0.44;
            const baseR = Math.min(w, h) * 0.19;
            const energy = audioRmsRef.current || 0;
            const pulse = 1 + energy * 0.28 + Math.sin(Date.now() / 550) * 0.04;
            const glow = ctx2d.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, baseR * 1.9 * pulse);
            glow.addColorStop(0, 'rgba(99, 102, 241, 0.92)');
            glow.addColorStop(0.5, 'rgba(56, 189, 248, 0.42)');
            glow.addColorStop(1, 'rgba(7, 9, 15, 0)');
            ctx2d.fillStyle = glow;
            ctx2d.beginPath();
            ctx2d.arc(cx, cy, baseR * 1.9 * pulse, 0, Math.PI * 2);
            ctx2d.fill();
            const core = ctx2d.createRadialGradient(cx - baseR * 0.25, cy - baseR * 0.25, baseR * 0.1, cx, cy, baseR * pulse);
            core.addColorStop(0, '#a5b4fc');
            core.addColorStop(0.6, '#4f46e5');
            core.addColorStop(1, '#1e1b4b');
            ctx2d.fillStyle = core;
            ctx2d.beginPath();
            ctx2d.arc(cx, cy, baseR * pulse, 0, Math.PI * 2);
            ctx2d.fill();
          }
          // 纯语音模式：叠加实时音频能量波形条
          if (audioOnlyRef.current) {
            const energy = audioRmsRef.current || 0;
            const bars = 9;
            const barW = Math.max(4, Math.round(w * 0.018));
            const gap = Math.max(4, Math.round(barW * 0.85));
            const totalW = bars * barW + (bars - 1) * gap;
            const startX = (w - totalW) / 2;
            const baseY = h * 0.72;
            const tNow = Date.now() / 140;
            ctx2d.save();
            for (let i = 0; i < bars; i += 1) {
              const centerBias = 1 - Math.abs(i - (bars - 1) / 2) / ((bars - 1) / 2 + 0.35);
              const wave = 0.22 + 0.78 * Math.abs(Math.sin(tNow + i * 0.72));
              const bh = Math.max(5, Math.round((6 + energy * 48 * wave) * centerBias));
              ctx2d.fillStyle = energy > 0.04 ? 'rgba(129, 140, 248, 0.92)' : 'rgba(148, 163, 184, 0.5)';
              const bx = startX + i * (barW + gap);
              const by = baseY - bh / 2;
              ctx2d.beginPath();
              ctx2d.roundRect ? ctx2d.roundRect(bx, by, barW, bh, barW / 2) : ctx2d.rect(bx, by, barW, bh);
              ctx2d.fill();
            }
            ctx2d.restore();
          }
        }
        const hud = pipHudRef.current || {};
        const label = hud.label || '';
        const dotColor = hud.dotColor || '#22c55e';
        const subline = hud.subline || '';
        const unit = Math.max(12, Math.round(Math.min(w, h) * 0.042));

        // 顶部留空，完全避开画中画窗口悬停时系统自带的最小化 / 返回 / 关闭按钮区
        let barH = 0;
        if (subline) {
          ctx2d.save();
          const subFont = Math.max(11, Math.round(unit * 0.88));
          ctx2d.font = `500 ${subFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
          barH = subFont + 18;
          ctx2d.fillStyle = 'rgba(8, 10, 18, 0.74)';
          ctx2d.fillRect(0, h - barH, w, barH);
          ctx2d.fillStyle = '#f8fafc';
          ctx2d.textBaseline = 'middle';
          ctx2d.fillText(subline, 14, h - barH / 2 + 1, w - 28);
          ctx2d.restore();
        }

        // 底部状态胶囊（回复中 / 正在听 / 思考中 / 操屏中）+ 右下角打断提示（点击画中画悬停出现的 ⏭ / ⏮ 按钮打断）
        const padX = Math.round(unit * 0.8);
        const padY = Math.round(unit * 0.42);
        const dotR = Math.max(4, Math.round(unit * 0.26));
        const pillH = unit + padY * 2;
        const pillY = h - barH - pillH - 12;

        const flashed = (hud.flashUntil || 0) > Date.now();
        let rightW = 0;
        if (flashed || hud.interruptible) {
          ctx2d.save();
          const tip = flashed ? '✓ 已打断' : '点 ⏭ 打断';
          const tipFont = Math.max(11, Math.round(unit * 0.84));
          ctx2d.font = `600 ${tipFont}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
          const tw = ctx2d.measureText(tip).width;
          const tPadX = Math.round(tipFont * 0.72);
          const tW = Math.min(w * 0.48, tw + tPadX * 2);
          const tx = w - tW - 12;
          rightW = tW + 20;
          ctx2d.fillStyle = flashed ? 'rgba(22, 163, 74, 0.88)' : 'rgba(220, 38, 38, 0.84)';
          ctx2d.beginPath();
          ctx2d.roundRect ? ctx2d.roundRect(tx, pillY, tW, pillH, pillH / 2) : ctx2d.rect(tx, pillY, tW, pillH);
          ctx2d.fill();
          ctx2d.fillStyle = '#ffffff';
          ctx2d.textBaseline = 'middle';
          ctx2d.fillText(tip, tx + tPadX, pillY + pillH / 2 + 1, tW - tPadX * 2);
          ctx2d.restore();
        }

        if (label) {
          ctx2d.save();
          ctx2d.font = `600 ${unit}px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif`;
          const textW = ctx2d.measureText(label).width;
          const maxLeftW = Math.max(84, w - rightW - 24);
          const pillW = Math.min(maxLeftW, padX * 2 + dotR * 2 + unit * 0.5 + textW);
          const x = 12;
          const r = pillH / 2;
          ctx2d.fillStyle = 'rgba(10, 12, 22, 0.78)';
          ctx2d.beginPath();
          ctx2d.roundRect ? ctx2d.roundRect(x, pillY, pillW, pillH, r) : ctx2d.rect(x, pillY, pillW, pillH);
          ctx2d.fill();
          ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.22)';
          ctx2d.lineWidth = 1.5;
          ctx2d.stroke();

          ctx2d.fillStyle = dotColor;
          ctx2d.beginPath();
          ctx2d.arc(x + padX + dotR, pillY + pillH / 2, dotR, 0, Math.PI * 2);
          ctx2d.fill();

          ctx2d.fillStyle = '#ffffff';
          ctx2d.textBaseline = 'middle';
          ctx2d.fillText(label, x + padX + dotR * 2 + Math.round(unit * 0.45), pillY + pillH / 2 + 1, pillW - padX * 2 - dotR * 2);
          ctx2d.restore();
        }
      }

      function getPipDoc() {
        return (videoRef.current && videoRef.current.ownerDocument)
          || (popoutRef.current && popoutRef.current.win && !popoutRef.current.win.closed && popoutRef.current.win.document)
          || document;
      }

      async function enterPipWithStatus() {
        const srcVideo = videoRef.current;
        const doc = getPipDoc();
        if (doc.pictureInPictureElement) return;
        const canvas = doc.createElement('canvas');
        if (typeof canvas.captureStream !== 'function') {
          if (srcVideo && typeof srcVideo.requestPictureInPicture === 'function') {
            await srcVideo.requestPictureInPicture().catch(() => {});
          }
          return;
        }
        stopPipCompositor();
        const portraitImg = pipPortraitRef.current && pipPortraitRef.current.loaded ? pipPortraitRef.current.img : null;
        const vw = (srcVideo && srcVideo.videoWidth) || (portraitImg && portraitImg.naturalWidth) || 540;
        const vh = (srcVideo && srcVideo.videoHeight) || (portraitImg && portraitImg.naturalHeight) || 960;
        const scale = Math.min(1, 720 / Math.max(vw, vh));
        canvas.width = Math.max(240, Math.round(vw * scale));
        canvas.height = Math.max(240, Math.round(vh * scale));
        const ctx2d = canvas.getContext('2d');
        const cacheCanvas = doc.createElement('canvas');
        cacheCanvas.width = canvas.width;
        cacheCanvas.height = canvas.height;
        const frameCache = { canvas: cacheCanvas, ctx: cacheCanvas.getContext('2d'), hasFrame: false };
        drawPipFrame(canvas, ctx2d, srcVideo, frameCache);

        const stream = canvas.captureStream(24);
        const view = doc.defaultView || window;
        let silentAudioCtx = null;
        try {
          const AudioCtx = view.AudioContext || window.AudioContext;
          if (AudioCtx) {
            silentAudioCtx = new AudioCtx();
            const osc = silentAudioCtx.createOscillator();
            const gain = silentAudioCtx.createGain();
            gain.gain.value = 0;
            const dest = silentAudioCtx.createMediaStreamDestination();
            osc.connect(gain);
            gain.connect(dest);
            osc.start();
            for (const track of dest.stream.getAudioTracks()) stream.addTrack(track);
            silentAudioCtx.resume().catch(() => {});
          }
        } catch {
          try { silentAudioCtx?.close?.(); } catch {}
          silentAudioCtx = null;
        }
        const pipVideo = doc.createElement('video');
        pipVideo.muted = !silentAudioCtx;
        pipVideo.playsInline = true;
        pipVideo.autoplay = true;
        pipVideo.srcObject = stream;
        pipVideo.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none;left:-9999px;top:-9999px;';
        doc.body.appendChild(pipVideo);

        const timer = setInterval(() => {
          drawPipFrame(canvas, ctx2d, videoRef.current, frameCache);
        }, 42);

        const mediaSessions = [];
        for (const candidate of [view.navigator && view.navigator.mediaSession, navigator && navigator.mediaSession]) {
          if (candidate && typeof candidate.setActionHandler === 'function' && !mediaSessions.includes(candidate)) {
            mediaSessions.push(candidate);
          }
        }
        const state = { canvas, ctx2d, frameCache, stream, pipVideo, timer, mediaSessions, silentAudioCtx, resuming: false };
        pipStateRef.current = state;

        const triggerPipInterrupt = () => {
          if (pipStateRef.current !== state) return;
          if (pipHudRef.current && pipHudRef.current.interruptible) {
            pipHudRef.current = { ...pipHudRef.current, flashUntil: Date.now() + 1500 };
            try { interruptFnRef.current(); } catch {}
          }
          if (pipVideo.paused && !state.resuming) {
            state.resuming = true;
            pipVideo.play().catch(() => {});
            setTimeout(() => {
              state.resuming = false;
              if (pipStateRef.current === state && pipVideo.paused) pipVideo.play().catch(() => {});
            }, 60);
          }
        };

        pipVideo.addEventListener('pause', () => {
          if (pipStateRef.current !== state || doc.pictureInPictureElement !== pipVideo) return;
          triggerPipInterrupt();
        });
        pipVideo.addEventListener('click', () => {
          if (pipStateRef.current !== state || doc.pictureInPictureElement !== pipVideo) return;
          triggerPipInterrupt();
        });
        pipVideo.addEventListener('dblclick', () => {
          if (pipStateRef.current !== state || doc.pictureInPictureElement !== pipVideo) return;
          triggerPipInterrupt();
        });
        const MetaCtor = view.MediaMetadata || window.MediaMetadata;
        for (const ms of mediaSessions) {
          if (MetaCtor) {
            try { ms.metadata = new MetaCtor({ title: 'Joi Avatar', artist: '实时数字人' }); } catch {}
          }
          try { ms.playbackState = 'playing'; } catch {}
          for (const act of ['nexttrack', 'previoustrack', 'pause', 'play', 'stop']) {
            try { ms.setActionHandler(act, triggerPipInterrupt); } catch {}
          }
        }
        pipVideo.addEventListener('enterpictureinpicture', () => setVideoPinned(true));
        pipVideo.addEventListener('leavepictureinpicture', () => {
          if (pipStateRef.current === state) stopPipCompositor();
        }, { once: true });

        try {
          await pipVideo.play();
          await pipVideo.requestPictureInPicture();
          setVideoPinned(true);
        } catch {
          stopPipCompositor();
          if (srcVideo && typeof srcVideo.requestPictureInPicture === 'function') {
            await srcVideo.requestPictureInPicture().catch(() => {});
          }
        }
      }

      function toggleVideoPip() {
        const doc = getPipDoc();
        try {
          if (doc.pictureInPictureElement || pipStateRef.current) {
            doc.exitPictureInPicture?.().catch(() => {});
            stopPipCompositor();
          } else {
            enterPipWithStatus();
          }
        } catch {}
      }

      function ensureVideoPip() {
        const doc = getPipDoc();
        if (doc.pictureInPictureElement || pipStateRef.current) return;
        enterPipWithStatus();
      }

      function closePopoutWindow() {
        const current = popoutRef.current;
        popoutRef.current = null;
        setPopout(null);
        if (current && current.win && !current.win.closed) {
          try { current.win.close(); } catch {}
        }
      }

      async function openMiniWindow() {
        setNotice(null);
        setError(null);
        if (popoutRef.current && popoutRef.current.win && !popoutRef.current.win.closed) {
          try { popoutRef.current.win.focus(); } catch {}
          setOpen(true);
          return;
        }
        const created = await openIndependentWindow(tRef.current('title'), mediaAspectRef.current);
        if (created) {
          popoutRef.current = created;
          const onClose = () => {
            if (popoutRef.current !== created) return;
            popoutRef.current = null;
            setPopout(null);
            stopPipCompositor();
            if (sessionActiveRef.current) {
              requestInterrupt();
              stopCapture();
              engagedRef.current = false;
              setEngaged(false);
              listeningAllowedRef.current = false;
              setSessionActive(false);
            }
            setShowSettings(false);
            setOpen(false);
          };
          created.win.addEventListener('pagehide', onClose, { once: true });
          created.win.addEventListener('beforeunload', onClose, { once: true });
          setPopout(created);
        }
        setOpen(true);
      }

      function onHeaderPointerDown(event) {
        if (popoutRef.current) return;
        if (event.target && event.target.closest && event.target.closest('button')) return;
        const panel = event.currentTarget.closest('.joi-avatar-panel');
        if (!panel) return;
        const rect = panel.getBoundingClientRect();
        dragOffsetRef.current = { dx: event.clientX - rect.left, dy: event.clientY - rect.top };
        const onMove = moveEvent => {
          if (!dragOffsetRef.current) return;
          const x = Math.max(8, Math.min(window.innerWidth - rect.width - 8, moveEvent.clientX - dragOffsetRef.current.dx));
          const y = Math.max(56, Math.min(window.innerHeight - rect.height - 8, moveEvent.clientY - dragOffsetRef.current.dy));
          setPanelPos({ left: x, top: y });
        };
        const onUp = () => {
          dragOffsetRef.current = null;
          window.removeEventListener('pointermove', onMove);
          window.removeEventListener('pointerup', onUp);
        };
        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onUp);
      }

      async function saveSettingsPatch(patch) {
        setSavingSettings(true);
        setSettingsMsg(null);
        setError(null);
        try {
          const response = await bridgeFetch('/api/dsh/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(patch),
          });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          setSettings(data);
          setFormApiKey('');
          setFormVoice(data.voice || 'stella');
          setFormPersona(data.persona || '');
          setFormH3Url(data.h3_ws_url || '');
          setFormH3Sr(data.h3_sr || '');
          setFormAvatarMode(data.avatar_mode || 'auto');
          setFormAsrMode(data.asr_mode || 'auto');
          setScreenVision(Boolean(data.screen_vision));
          const savedMode = (data.exec_mode === 'auto' || data.exec_mode === 'gui' || data.exec_mode === 'agent')
            ? data.exec_mode
            : (data.gui_control ? 'auto' : 'agent');
          setExecMode(savedMode);
          setGuiControl(savedMode !== 'agent');
          if (typeof data.gui_max_steps === 'number') setFormGuiMaxSteps(data.gui_max_steps);
          if (Array.isArray(data.idle_motions)) setFormIdleMotions(data.idle_motions.join('\n'));
          if (typeof data.idle_motion_interval_s === 'number') setFormIdleInterval(data.idle_motion_interval_s);
          if (typeof data.speech_motion_duration_s === 'number') setFormMotionDuration(data.speech_motion_duration_s);
          if (data.skydive) setGuiStatus(data.skydive);
          setFormPrompt(data.prompt || '');
          setSettingsMsg(tRef.current('saved'));
          return data;
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
          return null;
        } finally {
          setSavingSettings(false);
        }
      }

      async function uploadFirstFrame(file) {
        if (!file) return;
        setUploadingFrame(true);
        setError(null);
        setSettingsMsg(null);
        try {
          const bytes = await file.arrayBuffer();
          const response = await bridgeFetch('/api/dsh/first-frame', {
            method: 'POST',
            headers: { 'Content-Type': file.type || 'application/octet-stream' },
            body: bytes,
          });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          setSettings(data);
          if (data.memory) setMemoryInfo(data.memory);
          setFrameOk(true);
          setSettingsMsg(tRef.current('saved'));
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
        } finally {
          setUploadingFrame(false);
        }
      }

      async function resetFirstFrame() {
        setUploadingFrame(true);
        setError(null);
        setSettingsMsg(null);
        try {
          const response = await bridgeFetch('/api/dsh/first-frame', { method: 'DELETE' });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorSettings'));
          setSettings(data);
          if (data.memory) setMemoryInfo(data.memory);
          setFrameOk(true);
          setSettingsMsg(tRef.current('saved'));
        } catch (caught) {
          setError(String((caught && caught.message) || tRef.current('errorSettings')));
        } finally {
          setUploadingFrame(false);
        }
      }

      async function handleStartSession() {
        prewarmAudioCtx();
        setError(null);
        setH3FallbackAvailable(false);
        setSessionModeOverride(null);
        const needQuickSave = Boolean(
          formApiKey.trim()
          || (settings && !settings.h3_ws_url_configured && formH3Url.trim()),
        );
        if (needQuickSave) {
          const patch = {};
          if (formApiKey.trim()) patch.api_key = formApiKey.trim();
          if (formH3Url.trim()) patch.h3_ws_url = formH3Url.trim();
          const updated = await saveSettingsPatch(patch);
          if (!updated || !updated.ready) return;
        } else if (settings && !settings.ready) {
          setShowSettings(true);
          return;
        }
        setShowSettings(false);
        setSettingsMsg(null);
        setSessionActive(true);
      }

      function switchToAudioOnlyFallback() {
        prewarmAudioCtx();
        setError(null);
        setH3FallbackAvailable(false);
        setSessionModeOverride('audio');
        if (!sessionActive) setSessionActive(true);
      }

      React.useEffect(() => {
        if (!open || !sessionActive) {
          engagedRef.current = false;
          setEngaged(false);
          if (brainAbortRef.current) {
            try { brainAbortRef.current.abort(); } catch {}
            brainAbortRef.current = null;
          }
          brainTokenRef.current += 1;
          setBrainPending(false);
          speechTaskRef.current.clear();
          stopCapture();
          listeningAllowedRef.current = false;
          stoppingSpeechRef.current = false;
          interruptedPausedRef.current = false;
          interruptStopRef.current = null;
          mutedUntilRef.current = null;
          if (videoRef.current) videoRef.current.muted = false;
          const socket = wsRef.current;
          wsRef.current = null;
          if (socket) {
            try {
              if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'stop' }));
            } catch {}
            try { socket.close(); } catch {}
          }
          if (flowTimerRef.current) {
            stopFlowTicker();
          }
          playerRef.current?.close();
          playerRef.current = null;
          pendingMetaRef.current = null;
          setConnected(false);
          setBridgeReady(false);
          bridgeReadyRef.current = false;
          setVideoReady(false);
          setVideoFrameReady(false);
          setSpeaking(false);
          setRecognizing(false);
          setHearing(false);
          clearAllSpeechPending();
          setStoppingSpeech(false);
          setInterruptedPaused(false);
          agentRunningRef.current = false;
          setAgentRunning(false);
          return undefined;
        }

        let cancelled = false;
        let socket;
        (async () => {
          setError(null);
          let deadline = Date.now() + 30000;
          let info = null;
          while (!cancelled) {
            let fetched = null;
            try {
              const response = await fetch('/api/joi-avatar', { cache: 'no-store' });
              if (response.ok) fetched = await response.json();
            } catch {}
            if (fetched) {
              const st = fetched.status || 'unknown';
              info = {
                url: fetched.url || (st === 'starting' || st === 'failed' || st === 'stopped' ? null : FALLBACK_BRIDGE),
                status: st,
                error: fetched.error || null,
                message: fetched.message || null,
              };
              bridgeRef.current = info;
              setBridge(info);
              if (st === 'ready' || (st === 'unknown' && info.url)) break;
              if (st === 'failed' || st === 'stopped') {
                setError(info.error || tRef.current('errorBridge'));
                return;
              }
              if (st === 'starting') {
                // First-time standalone bootstrap can take 1~3 minutes; show live status and wait patiently.
                deadline = Math.max(deadline, Date.now() + 180000);
                if (info.message) setSettingsMsg(info.message);
              }
            } else {
              info = bridgeRef.current.url ? bridgeRef.current : { url: FALLBACK_BRIDGE, status: 'unknown', error: null };
              break;
            }
            if (Date.now() > deadline) break;
            await new Promise(resolve => setTimeout(resolve, 1000));
          }
          if (cancelled || !info) return;
          if (info.status === 'starting' || info.status === 'failed' || info.status === 'stopped') {
            setError(info.error || info.message || tRef.current('errorBridge'));
            return;
          }
          const base = info.url || FALLBACK_BRIDGE;
          const wsQuery = sessionModeOverride ? `?mode=${encodeURIComponent(sessionModeOverride)}` : '';
          socket = new WebSocket(`${base.replace(/^http/, 'ws')}/v1/dsh-avatar${wsQuery}`);
          wsRef.current = socket;
          socket.binaryType = 'arraybuffer';
          socket.onopen = () => {
            if (wsRef.current !== socket) return;
            setConnected(true);
            setH3FallbackAvailable(false);
            startFlowTicker(() => {
              const current = wsRef.current;
              if (!current || current.readyState !== WebSocket.OPEN) return;
              if (pcmPlayerRef.current) {
                const m = pcmPlayerRef.current.metrics();
                audioRmsRef.current = m.rms;
                setAudioRms(prev => (Math.abs(prev - m.rms) > 0.02 || (m.rms === 0 && prev !== 0) ? m.rms : prev));
                try {
                  current.send(JSON.stringify({
                    type: 'flow',
                    played: Number.isFinite(m.played) ? m.played : 0,
                    buffered: Number.isFinite(m.buffered) ? m.buffered : 0,
                    paused: false,
                  }));
                } catch {}
                return;
              }
              const video = videoRef.current;
              if (!video) return;
              syncMuteForInterrupt(video);
              if (interruptStopRef.current !== null && video.currentTime >= interruptStopRef.current) {
                finishInterruptStop(true);
              }
              playerRef.current?.catchUp();
              try {
                current.send(JSON.stringify({
                  type: 'flow',
                  played: Number.isFinite(video.currentTime) ? video.currentTime : 0,
                  buffered: playerRef.current?.bounds() ?? 0,
                  paused: false,
                }));
              } catch {}
            });
          };
          socket.onerror = () => {
            if (wsRef.current === socket) setError(tRef.current('errorBridge'));
          };
          socket.onclose = () => {
            if (wsRef.current !== socket) return;
            if (brainAbortRef.current) {
              try { brainAbortRef.current.abort(); } catch {}
              brainAbortRef.current = null;
            }
            brainTokenRef.current += 1;
            setBrainPending(false);
            speechTaskRef.current.clear();
            stopCapture();
            listeningAllowedRef.current = false;
            stoppingSpeechRef.current = false;
            interruptedPausedRef.current = false;
            interruptStopRef.current = null;
            if (flowTimerRef.current) {
              clearInterval(flowTimerRef.current);
              flowTimerRef.current = null;
            }
            playerRef.current?.close();
            playerRef.current = null;
            pcmPlayerRef.current?.close();
            pcmPlayerRef.current = null;
            audioOnlyRef.current = false;
            audioRmsRef.current = 0;
            setAudioOnlySession(false);
            setAudioRms(0);
            pendingMetaRef.current = null;
            setConnected(false);
            setBridgeReady(false);
            bridgeReadyRef.current = false;
            setVideoReady(false);
            setVideoFrameReady(false);
            setSpeaking(false);
            setRecognizing(false);
            setHearing(false);
            clearAllSpeechPending();
            setStoppingSpeech(false);
            setInterruptedPaused(false);
            setError(previous => previous || tRef.current('errorBridge'));
          };
          socket.onmessage = event => {
            if (wsRef.current !== socket) return;
            try {
              if (typeof event.data === 'string') {
                if (pendingMetaRef.current) throw new Error('missing media binary');
                const message = JSON.parse(event.data);
                switch (message.type) {
                  case 'audio.ready':
                    setBridgeReady(true);
                    bridgeReadyRef.current = true;
                    setError(null);
                    break;
                  case 'video.init':
                  case 'video.fragment':
                  case 'audio.init':
                  case 'audio.chunk':
                    pendingMetaRef.current = message;
                    break;
                  case 'input.speech_started':
                    setHearing(true);
                    setError(null);
                    engage();
                    break;
                  case 'input.processing':
                    setHearing(false);
                    setRecognizing(true);
                    break;
                  case 'user.text': {
                    setRecognizing(false);
                    setHearing(false);
                    const text = typeof message.text === 'string' ? message.text.trim() : '';
                    if (text) routeUserTextRef.current(text, 'voice');
                    break;
                  }
                  case 'input.empty':
                    setRecognizing(false);
                    setHearing(false);
                    if (guiRunningRef.current) setGuiSteerListening(false);
                    // 过滤掉的短杂音/空白不再弹红错条，直接回到倾听状态
                    break;
                  case 'input.error':
                    setRecognizing(false);
                    setHearing(false);
                    if (guiRunningRef.current) setGuiSteerListening(false);
                    setError(message.message || tRef.current('errorVoice'));
                    break;
                  case 'speech.started': {
                    stoppingSpeechRef.current = false;
                    interruptStopRef.current = null;
                    interruptedPausedRef.current = false;
                    setStoppingSpeech(false);
                    setInterruptedPaused(false);
                    if (typeof message.id === 'string' && message.id) markSpeechPending(message.id);
                    if (!engagedRef.current) engage();
                    const video = videoRef.current;
                    if (mutedUntilRef.current === Infinity) {
                      if (typeof message.start_s === 'number' && Number.isFinite(message.start_s)) {
                        mutedUntilRef.current = message.start_s;
                      } else {
                        mutedUntilRef.current = null;
                      }
                    }
                    syncMuteForInterrupt(video);
                    if (video) video.play().catch(() => {});
                    setSpeaking(true);
                    const hidden = typeof message.id === 'string'
                      && (message.id.startsWith('ack-') || message.id.startsWith('notice-'));
                    if (!hidden && typeof message.text === 'string' && message.text) setLastAssistant(message.text);
                    break;
                  }
                  case 'speech.done': {
                    setSpeaking(false);
                    const hiddenDone = typeof message.id === 'string'
                      && (message.id.startsWith('ack-') || message.id.startsWith('notice-'));
                    if (!hiddenDone && typeof message.text === 'string' && message.text) setLastAssistant(message.text);
                    if (speechTaskRef.current.has(message.id)) {
                      const taskId = speechTaskRef.current.get(message.id);
                      speechTaskRef.current.delete(message.id);
                      updateTasks(list => list.map(task => task.id === taskId ? { ...task, unread: false } : task));
                    }
                    clearSpeechPending(message.id);
                    break;
                  }
                  case 'speech.interrupted': {
                    clearAllSpeechPending();
                    speechTaskRef.current.clear();
                    stoppingSpeechRef.current = false;
                    interruptStopRef.current = null;
                    interruptedPausedRef.current = false;
                    setStoppingSpeech(false);
                    setInterruptedPaused(false);
                    setSpeaking(false);
                    if (pcmPlayerRef.current) {
                      pcmPlayerRef.current.interrupt();
                      audioRmsRef.current = 0;
                      setAudioRms(0);
                      break;
                    }
                    const target = typeof message.end_s === 'number' && Number.isFinite(message.end_s) ? message.end_s : null;
                    const video = videoRef.current;
                    if (target !== null && video && video.currentTime < target - 0.05) {
                      mutedUntilRef.current = target;
                      video.muted = true;
                      syncMuteForInterrupt(video);
                    } else {
                      mutedUntilRef.current = null;
                      if (video) video.muted = false;
                    }
                    break;
                  }
                  case 'speech.error':
                    setSpeaking(false);
                    speechTaskRef.current.delete(message.id);
                    clearSpeechPending(message.id);
                    setError(message.message || tRef.current('errorVoice'));
                    break;
                  case 'gui.status':
                    if (!message.running) setGuiSteerListening(false);
                    setGuiStatus({
                      state: message.state || 'idle',
                      running: Boolean(message.running),
                      last_action: message.last_action || '',
                      goal: message.goal || '',
                      last_error: message.last_error || '',
                    });
                    break;
                  case 'gui.voice_control':
                    setRecognizing(false);
                    setHearing(false);
                    setGuiSteerListening(false);
                    if (typeof message.text === 'string' && message.text) setLastUser(message.text);
                    if (message.action === 'stop') flashInterrupted();
                    break;
                  case 'error':
                    setError(message.message || tRef.current('errorBridge'));
                    if (message.code === 'h3_failed') setH3FallbackAvailable(true);
                    setBridgeReady(false);
                    bridgeReadyRef.current = false;
                    clearAllSpeechPending();
                    break;
                  default:
                    break;
                }
                return;
              }
              const meta = pendingMetaRef.current;
              if (!meta || !(event.data instanceof ArrayBuffer)) return;
              pendingMetaRef.current = null;
              const data = new Uint8Array(event.data);
              if (meta.type === 'audio.init') {
                playerRef.current?.close();
                playerRef.current = null;
                pcmPlayerRef.current?.close();
                mutedUntilRef.current = null;
                pcmPlayerRef.current = new PcmPlayer(
                  meta.sample_rate || 24000,
                  () => setError(tRef.current('errorPlayback')),
                  warmAudioCtxRef.current,
                );
                pcmPlayerRef.current.unlock();
                audioOnlyRef.current = true;
                audioRmsRef.current = 0;
                setAudioOnlySession(true);
                setAudioRms(0);
                setH3FallbackAvailable(false);
                setInterruptedPaused(false);
                setVideoReady(true);
                setVideoFrameReady(true);
                setVideoPaused(false);
                return;
              }
              if (meta.type === 'audio.chunk') {
                if (!pcmPlayerRef.current) throw new Error('audio before init');
                pcmPlayerRef.current.push(data, meta);
                return;
              }
              if (meta.type === 'video.init') {
                if (!videoRef.current) throw new Error('missing video element');
                pcmPlayerRef.current?.close();
                pcmPlayerRef.current = null;
                audioOnlyRef.current = false;
                audioRmsRef.current = 0;
                setAudioOnlySession(false);
                setAudioRms(0);
                interruptedPausedRef.current = false;
                mutedUntilRef.current = null;
                videoRef.current.muted = false;
                setInterruptedPaused(false);
                setVideoFrameReady(false);
                playerRef.current?.close();
                playerRef.current = new AvatarPlayer(
                  videoRef.current,
                  meta.mime_type,
                  playing => setVideoPaused(!playing),
                  () => setError(tRef.current('errorPlayback')),
                  true,
                  (ev, detail) => sendBridge({ type: 'client.log', event: ev, detail }),
                );
                setVideoReady(true);
                setVideoPaused(true);
              }
              if (!playerRef.current) throw new Error('media before init');
              playerRef.current.push(data, meta.sequence);
            } catch (caught) {
              console.warn('[joi-avatar] media or protocol error', caught);
              setError(tRef.current('errorPlayback'));
            }
          };
        })();

        return () => {
          cancelled = true;
          if (wsRef.current === socket) wsRef.current = null;
          if (socket) {
            try {
              if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'stop' }));
            } catch {}
            try { socket.close(); } catch {}
          }
          if (flowTimerRef.current) {
            stopFlowTicker();
          }
          playerRef.current?.close();
          playerRef.current = null;
          pcmPlayerRef.current?.close();
          pcmPlayerRef.current = null;
          audioOnlyRef.current = false;
          audioRmsRef.current = 0;
          setAudioOnlySession(false);
          setAudioRms(0);
          pendingMetaRef.current = null;
          setVideoReady(false);
          setVideoFrameReady(false);
          setSpeaking(false);
          setConnected(false);
          setBridgeReady(false);
          bridgeReadyRef.current = false;
          engagedRef.current = false;
          setEngaged(false);
        };
      }, [open, sessionActive, sessionModeOverride]);

      React.useEffect(() => {
        mountedRef.current = true;
        return () => {
          mountedRef.current = false;
          if (interruptFlashTimerRef.current) {
            clearTimeout(interruptFlashTimerRef.current);
            interruptFlashTimerRef.current = null;
          }
          stopPipCompositor();
          closePopoutWindow();
          stopCapture();
          if (warmAudioCtxRef.current) {
            try { warmAudioCtxRef.current.close(); } catch {}
            warmAudioCtxRef.current = null;
          }
          for (const watcher of watchersRef.current.values()) {
            try { watcher.controller.abort(); } catch {}
          }
          watchersRef.current.clear();
          if (brainAbortRef.current) {
            try { brainAbortRef.current.abort(); } catch {}
            brainAbortRef.current = null;
          }
          brainTokenRef.current += 1;
        };
      }, []);

      const avatarReady = Boolean(sessionActive && connected && bridgeReady && videoReady && videoFrameReady);

      React.useEffect(() => {
        if (!open || !sessionActive || !micEnabled || !sessionId || !avatarReady) {
          stopCapture();
          return undefined;
        }
        let cancelled = false;
        if (listeningAllowedRef.current) sendBridge({ type: 'mic.reset' });
        startCapture().catch(() => {
          if (cancelled) return;
          setError(tRef.current('errorMic'));
          setMicEnabled(false);
        });
        return () => {
          cancelled = true;
          stopCapture();
        };
      }, [open, sessionActive, micEnabled, sessionId, avatarReady]);

      React.useEffect(() => {
        // 操屏期间默认闭麦不收音（避免背景音误触纠偏），只有用户主动点击「语音纠偏」时才开启单轮收音
        const guiRunning = Boolean(guiStatus && guiStatus.running);
        const allowed = Boolean(open && sessionActive && micEnabled && avatarReady
          && !brainPending && !speaking && !submitting && !recognizing && !speechPending && !stoppingSpeech
          && (!guiRunning || guiSteerListening));
        const previous = listeningAllowedRef.current;
        listeningAllowedRef.current = allowed;
        // 仅在重新开启收音（false -> true）时发送 mic.reset；绝不能在 recognizing=true（allowed 变 false）时发 mic.reset，否则会取消正在跑的 ASR 任务！
        if (allowed && !previous) sendBridge({ type: 'mic.reset' });
      }, [open, sessionActive, micEnabled, avatarReady, brainPending, speaking, submitting, recognizing, speechPending, stoppingSpeech, guiStatus, guiSteerListening]);

      React.useEffect(() => {
        setFrameOk(true);
      }, [bridge.url]);

      React.useEffect(() => {
        if (!notice) return undefined;
        const timer = setTimeout(() => setNotice(null), 4000);
        return () => clearTimeout(timer);
      }, [notice]);

      React.useEffect(() => {
        if (!open || !sessionId) return undefined;
        let binding;
        try {
          binding = ctx.sessions.binding(sessionId);
        } catch {}
        const session = binding && binding.session;
        if (!session || typeof session.subscribe !== 'function') return undefined;
        const update = () => {
          const running = Boolean(session.getSnapshot && session.getSnapshot().running);
          agentRunningRef.current = running;
          setAgentRunning(running);
        };
        update();
        return session.subscribe(update);
      }, [open, sessionId]);

      React.useEffect(() => {
        if (!sessionId) return undefined;
        ensureWatcher(sessionId);
        for (const id of [...watchersRef.current.keys()]) {
          if (id !== sessionId) maybeStopWatcher(id);
        }
        return undefined;
      }, [sessionId]);

      React.useEffect(() => {
        if (!open || !avatarReady || brainPending || submitting || recognizing
            || hearing || speaking || speechPending || stoppingSpeech) {
          return undefined;
        }
        const unread = tasksRef.current.filter(task => task.unread);
        const announce = [...unread].reverse().find(task => task.announceOnOpen);
        const brief = unread.some(task => task.briefPending);
        if (!announce && !brief) return undefined;
        const timer = setTimeout(() => {
          const current = tasksRef.current.filter(task => task.unread);
          const next = [...current].reverse().find(task => task.announceOnOpen);
          if (next) {
            sendTaskResult(next);
            return;
          }
          if (current.some(task => task.briefPending)) {
            updateTasks(list => list.map(task => task.briefPending ? { ...task, briefPending: false } : task));
            if (!engagedRef.current) engage();
            sendSpeak(tRef.current('taskDone'), '轻轻点头', 'notice-');
          }
        }, 650);
        return () => clearTimeout(timer);
      }, [open, avatarReady, brainPending, submitting, recognizing, hearing, speaking,
        speechPending, stoppingSpeech, tasks]);

      async function routeUserText(text, source = 'typed') {
        const cleanText = String(text || '').trim();
        if (!cleanText) return;
        const targetSession = sessionIdRef.current;
        if (!targetSession) {
          setError(tRef.current('errorNoSession'));
          return;
        }
        const epoch = interruptEpochRef.current;
        const token = ++brainTokenRef.current;
        if (brainAbortRef.current) {
          try { brainAbortRef.current.abort(); } catch {}
        }
        const controller = new AbortController();
        brainAbortRef.current = controller;
        setBrainPending(true);
        setError(null);
        setLastUser(cleanText);
        if (tasksRef.current.some(task => task.briefPending)) {
          updateTasks(list => list.map(task => task.briefPending ? { ...task, briefPending: false } : task));
        }
        if (guiRunningRef.current) {
          const activeWs = wsRef.current;
          if (activeWs && activeWs.readyState === WebSocket.OPEN) {
            setLastUser(cleanText);
            setBrainPending(false);
            sendBridge({ type: 'gui.steer', text: cleanText });
            return;
          }
          sendBridge({ type: 'gui.stop' });
          setGuiStatus(prev => ({ ...prev, running: false, state: 'cancelled', last_action: '已打断' }));
        }
        if (source === 'voice') engage();
        try {
          const activeSocket = wsRef.current;
          const canStreamSpeak = Boolean(
            activeSocket && activeSocket.readyState === WebSocket.OPEN && bridgeReadyRef.current,
          );
          const streamSpeechId = canStreamSpeak
            ? `chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
            : '';
          const response = await bridgeFetch('/api/dsh/brain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              text: cleanText,
              context: taskContext(),
              screen_vision: screenVisionRef.current,
              gui_control: execModeRef.current !== 'agent',
              exec_mode: execModeRef.current,
              stream_speak: canStreamSpeak,
              speech_id: streamSpeechId,
            }),
            signal: controller.signal,
          });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error((data && data.detail) || tRef.current('errorBrain'));
          if (token !== brainTokenRef.current || epoch !== interruptEpochRef.current) return;
          const switchedMode = data.exec_mode || data.switch_mode;
          if (switchedMode === 'auto' || switchedMode === 'gui' || switchedMode === 'agent') {
            execModeRef.current = switchedMode;
            setExecMode(switchedMode);
            setGuiControl(switchedMode !== 'agent');
            if (switchedMode !== 'agent') ensureVideoPip();
          }
          if (data.kind === 'chat') {
            const reply = typeof data.say === 'string' ? data.say.trim() : '';
            if (!reply) throw new Error(tRef.current('errorBrain'));
            setLastAssistant(reply);
            engage();
            if (!data.spoken) {
              if (!sendSpeak(reply, typeof data.motion === 'string' ? data.motion : '', 'chat-')) {
                throw new Error(tRef.current('errorSend'));
              }
            }
          } else if (data.kind === 'gui') {
            const goal = typeof data.goal === 'string' && data.goal.trim() ? data.goal.trim() : cleanText;
            engage();
            ensureVideoPip();
            setGuiStatus(prev => ({ ...prev, running: true, state: 'running', goal, last_action: '' }));
            sendBridge({ type: 'gui.run', goal });
          } else if (data.kind === 'task') {
            const id = `task-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
            const query = typeof data.query === 'string' && data.query.trim() ? data.query.trim() : cleanText;
            const ack = typeof data.ack === 'string' && data.ack.trim() ? data.ack.trim() : '收到。';
            const motion = typeof data.motion === 'string' ? data.motion : '';
            updateTasks(list => [...list, {
              id,
              sessionId: targetSession,
              query,
              text: cleanText,
              status: 'submitting',
              createdAt: Date.now(),
              turn: null,
              resultText: '',
              unread: false,
              announceOnOpen: false,
              briefPending: false,
            }]);
            ensureWatcher(targetSession);
            setSubmitting(true);
            try {
              const result = await ctx.remote.session.prompt({
                requestId: crypto.randomUUID(),
                sessionId: targetSession,
                mode: 'queue',
                content: [{ type: 'text', text: query }],
                clientTimeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
              });
              if (!result || !result.ok) {
                throw new Error((result && result.error && result.error.message) || tRef.current('errorSend'));
              }
              updateTasks(list => list.map(task => task.id === id && task.status === 'submitting'
                ? { ...task, status: 'queued' }
                : task));
              if (token === brainTokenRef.current && epoch === interruptEpochRef.current) {
                engage();
                if (!sendSpeak(ack, motion, 'ack-')) setError(tRef.current('errorSend'));
              }
            } catch (caught) {
              updateTasks(list => list.map(task => task.id === id
                ? { ...task, status: 'failed', unread: false, announceOnOpen: false, briefPending: false }
                : task));
              setError(String((caught && caught.message) || caught));
            } finally {
              setSubmitting(false);
            }
          } else {
            throw new Error(tRef.current('errorBrain'));
          }
        } catch (caught) {
          if (caught && caught.name === 'AbortError') return;
          if (token === brainTokenRef.current) setError(String((caught && caught.message) || tRef.current('errorBrain')));
        } finally {
          if (token === brainTokenRef.current) {
            setBrainPending(false);
            if (brainAbortRef.current === controller) brainAbortRef.current = null;
          }
        }
      }
      routeUserTextRef.current = routeUserText;

      function flashInterrupted() {
        setInterruptFlash(true);
        pipHudRef.current = { ...pipHudRef.current, flashUntil: Date.now() + 1500 };
        if (interruptFlashTimerRef.current) clearTimeout(interruptFlashTimerRef.current);
        interruptFlashTimerRef.current = setTimeout(() => {
          interruptFlashTimerRef.current = null;
          setInterruptFlash(false);
        }, 1200);
      }

      function interrupt() {
        const wasActive = Boolean(
          foregroundRef.current.busy || guiRunningRef.current || pendingSpeechRef.current.size > 0,
        );
        if (guiRunningRef.current) {
          sendBridge({ type: 'gui.stop' });
          setGuiSteerListening(false);
          setGuiStatus(prev => ({ ...prev, running: false, state: 'cancelled', last_action: '已打断' }));
        }
        requestInterrupt();
        setRecognizing(false);
        setHearing(false);
        if (wasActive) flashInterrupted();
      }
      interruptFnRef.current = interrupt;

      function handlePanelClick(event) {
        if (!sessionActive || !interruptible) return;
        const target = event && event.target;
        if (target && typeof target.closest === 'function') {
          if (target.closest('button, a, select, .joi-avatar-head')) return;
        }
        interrupt();
      }

      function stopMainTask() {
        if (guiStatus && guiStatus.running) {
          setGuiSteerListening(false);
          sendBridge({ type: 'gui.stop' });
          setGuiStatus(prev => ({ ...prev, running: false, state: 'cancelled', last_action: '已停止' }));
        }
        const sessions = new Set();
        for (const task of tasksRef.current) {
          if (activeTask(task) && task.sessionId) sessions.add(task.sessionId);
        }
        if (agentRunningRef.current && sessionIdRef.current) sessions.add(sessionIdRef.current);
        setError(null);
        for (const id of sessions) {
          try {
            ctx.remote.session.cancel({ sessionId: id }).catch(() => {});
          } catch {}
        }
        // 无论远端是否仍回传 turn/end，立即清掉本地活跃/排队/卡死状态，避免“主任务执行中”永远无法消除
        agentRunningRef.current = false;
        setAgentRunning(false);
        updateTasks(list => list.map(task => activeTask(task)
          ? { ...task, status: 'cancelled', unread: false, announceOnOpen: false, briefPending: false }
          : task));
      }

      function announceLatestUnread() {
        const task = [...tasksRef.current].reverse().find(item => item.unread);
        if (!task) return;
        if (!engagedRef.current) engage();
        sendTaskResult(task);
      }

      function endConversation({ keepPip = true } = {}) {
        if (!keepPip) stopPipCompositor();
        requestInterrupt();
        stopCapture();
        engagedRef.current = false;
        setEngaged(false);
        listeningAllowedRef.current = false;
        setSessionModeOverride(null);
        setH3FallbackAvailable(false);
        setSessionActive(false);
        sessionActiveRef.current = false;
        audioOnlyRef.current = false;
        audioRmsRef.current = 0;
        setAudioOnlySession(false);
        setAudioRms(0);
        // 清理残留的 cancelling 占位任务，避免下次连接时仍显示幽灵主任务
        updateTasks(list => list.filter(task => task.status !== 'cancelling'));
        pipHudRef.current = {
          label: '未连接',
          dotColor: '#9ca3af',
          subline: '点击「开始」对话',
          interruptible: false,
          flashUntil: 0,
        };
        setNotice(tRef.current('endedNotice'));
      }

      function closeOverlay() {
        stopPipCompositor();
        if (sessionActive) endConversation({ keepPip: false });
        setShowSettings(false);
        setSettingsMsg(null);
        setOpen(false);
        closePopoutWindow();
      }

      function submitTyped(event) {
        event.preventDefault();
        const text = draft.trim();
        if (!text || !sessionId || busy || !avatarReady) return;
        if (foregroundRef.current.busy) requestInterrupt();
        engage();
        setDraft('');
        routeUserText(text, 'typed');
      }

      const frameVer = settings && settings.first_frame_version ? `?v=${settings.first_frame_version}` : '';
      const frameSrc = bridge.url && frameOk && (!settings || settings.has_first_frame)
        ? `${bridge.url}/api/dsh/first-frame${frameVer}`
        : null;
      function updateMediaAspect(w, h) {
        if (!w || !h || w <= 0 || h <= 0) return;
        const ratio = w / h;
        if (!Number.isFinite(ratio) || ratio <= 0) return;
        const prev = mediaAspectRef.current;
        if (prev && Math.abs(prev - ratio) / Math.max(prev, ratio) < 0.03) return;
        mediaAspectRef.current = ratio;
        setMediaAspect(ratio);
      }

      React.useEffect(() => {
        if (!frameSrc) {
          pipPortraitRef.current = { src: null, img: null, loaded: false };
          return;
        }
        if (pipPortraitRef.current.src === frameSrc && pipPortraitRef.current.loaded) {
          const cached = pipPortraitRef.current.img;
          if (cached && cached.naturalWidth > 0 && cached.naturalHeight > 0) {
            updateMediaAspect(cached.naturalWidth, cached.naturalHeight);
          }
          return;
        }
        let cancelled = false;
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => {
          if (!cancelled) {
            pipPortraitRef.current = { src: frameSrc, img, loaded: true };
            updateMediaAspect(img.naturalWidth, img.naturalHeight);
          }
        };
        img.onerror = () => {
          if (!cancelled && pipPortraitRef.current.src === frameSrc) {
            pipPortraitRef.current = { src: frameSrc, img: null, loaded: false };
          }
        };
        pipPortraitRef.current = { src: frameSrc, img, loaded: false };
        img.src = frameSrc;
        return () => { cancelled = true; };
      }, [frameSrc]);

      React.useEffect(() => {
        if (!open || !mediaAspect) return;
        const win = popoutRef.current && popoutRef.current.win;
        if (!win || win.closed || typeof win.resizeTo !== 'function') return;
        const dims = computeWindowDimsForAspect(mediaAspect, true);
        try {
          const dw = Math.max(0, (win.outerWidth || dims.width) - (win.innerWidth || dims.width));
          const dh = Math.max(0, (win.outerHeight || dims.height) - (win.innerHeight || dims.height));
          if (Math.abs((win.innerWidth || 0) - dims.width) > 20 || Math.abs((win.innerHeight || 0) - dims.height) > 20) {
            win.resizeTo(dims.width + dw, dims.height + dh);
          }
        } catch {}
      }, [open, popout, mediaAspect]);
      let statusKey = 'statusConnecting';
      const guiActiveNow = Boolean(guiStatus && guiStatus.running);
      if (connected) {
        if (!avatarReady) statusKey = 'statusWaking';
        else if (stoppingSpeech) statusKey = 'statusStopping';
        else if (guiActiveNow) {
          if (recognizing) statusKey = 'statusRecognizing';
          else if (hearing) statusKey = 'statusHearing';
          else if (guiSteerListening) statusKey = 'statusGuiSteer';
          else statusKey = 'guiRunning';
        } else if (!micEnabled) statusKey = 'statusPaused';
        else if (recognizing) statusKey = 'statusRecognizing';
        else if (speaking) statusKey = 'statusSpeaking';
        else if (brainPending || submitting) statusKey = 'statusThinking';
        else if (speechPending) statusKey = 'statusPreparing';
        else if (hearing) statusKey = 'statusHearing';
        else statusKey = 'statusListening';
      }
      const busy = brainPending || submitting || recognizing;
      const unreadCount = tasks.filter(task => task.unread).length;
      const backgroundActive = Boolean(agentRunning || (guiStatus && guiStatus.running) || tasks.some(task => activeTask(task)));
      const activeTaskCount = tasks.filter(task => activeTask(task)).length;
      const canAnnounceTask = Boolean(unreadCount) && avatarReady && !brainPending && !submitting
        && !recognizing && !speechPending && !speaking && !stoppingSpeech;
      const dotClass = error
        ? 'error'
        : (!sessionActive
          ? (settings && settings.ready ? 'success' : 'warn')
          : (!connected ? '' : (!avatarReady ? 'warn' : (!micEnabled ? '' : ((speaking || speechPending) ? 'speaking' : 'success')))));
      const needsQuickKey = Boolean(settings && !settings.has_api_key && !settings.api_key_locked);
      const requireVideoConfig = Boolean(settings && settings.avatar_mode === 'video');
      const needsQuickH3 = Boolean(requireVideoConfig && settings && !settings.h3_ws_url_configured);
      const needsFrame = Boolean(requireVideoConfig && settings && !settings.has_first_frame);
      const readyLabel = settings && settings.audio_only ? t('audioOnlyReadyTag') : t('readyTag');
      const hudStatusLabel = error
        ? String(error)
        : (!sessionActive
          ? (settings && settings.ready
            ? `未连接 · ${readyLabel}`
            : (needsFrame ? t('frameMissing') : (needsQuickKey ? t('apiKeyMissing') : (needsQuickH3 ? t('h3UrlMissing') : '未连接'))))
          : (guiActiveNow
            ? (guiSteerListening || hearing || recognizing ? t(statusKey) : t('guiRunning'))
            : t(statusKey)));
      const hudDotColor = dotClass === 'error'
        ? '#ef4444'
        : (dotClass === 'warn'
          ? '#f59e0b'
          : (dotClass === 'speaking' ? '#6366f1' : (dotClass === 'success' ? '#22c55e' : '#9ca3af')));
      const hudSubline = !sessionActive
        ? (settings && settings.ready ? '点击「开始」对话' : '')
        : (guiStatus && guiStatus.running
          ? (guiStatus.last_action ? `执行：${guiStatus.last_action}` : (guiStatus.goal || ''))
          : ((speaking || speechPending) && lastAssistant ? lastAssistant : ''));
      const interruptible = Boolean(sessionActive && sessionId) && !stoppingSpeech && (
        brainPending || speaking || submitting || recognizing || speechPending || hearing
        || Boolean(guiStatus && guiStatus.running)
      );
      pipHudRef.current = {
        label: hudStatusLabel,
        dotColor: hudDotColor,
        subline: hudSubline,
        interruptible,
        flashUntil: pipHudRef.current.flashUntil || 0,
      };
      const keySourceLabel = settings
        ? (settings.api_key_source === 'file' ? t('apiKeyFile')
          : (settings.api_key_source === 'saved' ? t('apiKeySaved')
            : (settings.api_key_source === 'env' ? t('apiKeyEnv') : t('apiKeyMissing'))))
        : '';

      const hiddenFileInput = h('input', {
        ref: fileInputRef,
        type: 'file',
        accept: 'image/png,image/jpeg,image/webp',
        style: { display: 'none' },
        onChange: event => {
          const file = event.target.files && event.target.files[0];
          event.target.value = '';
          if (file) uploadFirstFrame(file);
        },
      });

      const panelStyles = `
          .joi-avatar-root { position: fixed; right: 20px; bottom: 20px; z-index: 9999; pointer-events: auto; -webkit-app-region: no-drag; display: flex; flex-direction: column; align-items: flex-end; gap: 10px; color: var(--dsw-alias-label-primary, #1f2328); font: inherit; }
          .joi-avatar-launcher { display: flex; flex-direction: column; align-items: center; gap: 7px; padding: 0; border: none; background: transparent; color: inherit; font: inherit; cursor: pointer; transition: transform .18s ease; }
          .joi-avatar-launcher:hover { transform: translateY(-2px); }
          .joi-avatar-ring { padding: 3px; border-radius: 50%; background: linear-gradient(135deg, #6366f1, #38bdf8, #a855f7); box-shadow: 0 10px 28px rgba(79,70,229,.32); }
          .joi-avatar-thumb { width: 68px; height: 68px; border-radius: 50%; object-fit: cover; object-position: 50% 22%; border: 2px solid var(--dsw-alias-bg-layer-1, #fff); background: var(--dsw-alias-bg-layer-2, #eef1fb); display: block; }
          .joi-avatar-placeholder { width: 68px; height: 68px; border-radius: 50%; display: flex; align-items: center; justify-content: center; background: linear-gradient(135deg, #4f46e5, #0ea5e9); color: #fff; font-size: 20px; font-weight: 700; }
          .joi-avatar-launcher > span:last-child { padding: 3px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; line-height: 1.45; color: #fff; background: linear-gradient(135deg, #4f46e5, #2563eb); box-shadow: 0 4px 12px rgba(37,99,235,.32); }
          .joi-avatar-notice { max-width: 240px; padding: 8px 12px; border-radius: 12px; font-size: 12px; line-height: 1.45; color: var(--dsw-alias-label-primary, #222); background: var(--dsw-alias-bg-layer-1, #fff); border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.1)); box-shadow: 0 8px 24px rgba(0,0,0,.18); }
          .joi-avatar-panel { width: 340px; height: 600px; min-width: 280px; min-height: 440px; max-width: calc(100vw - 24px); max-height: calc(100vh - 84px); resize: both; border-radius: 20px; overflow: hidden; -webkit-app-region: no-drag; display: flex; flex-direction: column; background: var(--dsw-alias-bg-layer-1, #fff); border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.12)); box-shadow: 0 20px 52px rgba(0,0,0,.32), 0 2px 8px rgba(0,0,0,.08); }
          .joi-avatar-panel.popout { width: 100%; max-width: 100%; height: 100vh; max-height: 100vh; min-width: 0; min-height: 0; resize: none; border-radius: 0; border: none; box-shadow: none; }
          .joi-avatar-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 11px 14px; border-bottom: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.08)); background: var(--dsw-alias-bg-layer-1, #fff); user-select: none; -webkit-app-region: no-drag; }
          .joi-avatar-panel.popout .joi-avatar-head { padding-top: 38px; }
          .joi-avatar-panel:not(.popout) .joi-avatar-head { cursor: grab; }
          .joi-avatar-title { display: flex; align-items: center; gap: 8px; min-width: 0; font-size: 13px; font-weight: 600; letter-spacing: .01em; }
          .joi-avatar-title strong { font-weight: 600; white-space: nowrap; }
          .joi-avatar-head-actions { display: flex; align-items: center; gap: 6px; -webkit-app-region: no-drag; }
          .joi-avatar-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--dsw-alias-state-idle-primary, #9ca3af); flex: 0 0 auto; }
          .joi-avatar-dot.success { background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.2); }
          .joi-avatar-dot.warn { background: #f59e0b; box-shadow: 0 0 0 3px rgba(245,158,11,.22); }
          .joi-avatar-dot.error { background: #ef4444; box-shadow: 0 0 0 3px rgba(239,68,68,.22); }
          .joi-avatar-dot.speaking { background: #4f46e5; box-shadow: 0 0 0 3px rgba(79,70,229,.25); animation: joi-pulse 1.4s ease-in-out infinite; }
          @keyframes joi-pulse { 0%,100% { transform: scale(1); opacity: 1; } 50% { transform: scale(1.25); opacity: .7; } }
          .joi-avatar-chip-btn { padding: 4px 10px; border-radius: 999px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.14)); background: var(--dsw-alias-bg-layer-2, transparent); color: var(--dsw-alias-label-primary, #222); font: inherit; font-size: 12px; font-weight: 500; line-height: 1.4; cursor: pointer; appearance: none; -webkit-app-region: no-drag; transition: background .15s, border-color .15s; }
          .joi-avatar-chip-btn.danger { color: #ef4444; border-color: rgba(239,68,68,.35); background: rgba(239,68,68,.08); }
          .joi-avatar-chip-btn.active { color: #fff; border-color: #4f46e5; background: #4f46e5; }
          .joi-avatar-chip-btn:hover:not(:disabled) { filter: brightness(1.06); }
          .joi-avatar-lobby { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 11px; flex: 1; overflow-y: auto; }
          .joi-avatar-hero { position: relative; flex: 1 1 268px; min-height: 220px; border-radius: 14px; overflow: hidden; background: #0c0e14; border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.1)); cursor: pointer; transition: border-color .15s, box-shadow .15s; }
          .joi-avatar-hero.drag { border-color: #4f46e5; box-shadow: 0 0 0 3px rgba(79,70,229,.25); }
          .joi-avatar-hero img { width: 100%; height: 100%; object-fit: contain; object-position: center; display: block; }
          .joi-avatar-hero-empty { width: 100%; height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px; color: #94a3b8; font-size: 12px; padding: 16px; text-align: center; }
          .joi-avatar-hero-actions { position: absolute; top: 10px; right: 10px; display: flex; gap: 6px; }
          .joi-avatar-glass { padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(255,255,255,.22); background: rgba(15,18,28,.62); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); color: #fff; font: inherit; font-size: 11px; font-weight: 600; line-height: 1.45; cursor: pointer; }
          .joi-avatar-glass:hover:not(:disabled) { background: rgba(15,18,28,.82); }
          .joi-avatar-glass.on { background: rgba(79,70,229,.88); border-color: rgba(165,180,252,.7); color: #fff; }
          .joi-avatar-hero-foot { position: absolute; left: 0; right: 0; bottom: 0; padding: 26px 12px 10px; background: linear-gradient(transparent, rgba(8,10,16,.84)); color: #fff; display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; }
          .joi-avatar-hero-foot span { opacity: .9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
          .joi-avatar-pill { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(255,255,255,.16); color: #fff; backdrop-filter: blur(6px); }
          .joi-avatar-pill.ok { background: rgba(34,197,94,.24); color: #bbf7d0; }
          .joi-avatar-pill.warn { background: rgba(245,158,11,.28); color: #fde68a; }
          .joi-avatar-quick { display: flex; flex-direction: column; gap: 8px; padding: 10px; border-radius: 12px; background: var(--dsw-alias-bg-layer-2, rgba(127,127,127,.08)); border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.08)); }
          .joi-avatar-quick-note { font-size: 11px; color: var(--dsw-alias-label-secondary, #666); line-height: 1.4; }
          .joi-avatar-cta { width: 100%; padding: 11px 14px; border-radius: 12px; border: none; background: linear-gradient(135deg, #4f46e5, #2563eb); color: #fff; font: inherit; font-size: 14px; font-weight: 600; letter-spacing: .01em; cursor: pointer; box-shadow: 0 8px 20px rgba(79,70,229,.28); transition: transform .14s, filter .14s; }
          .joi-avatar-cta:hover:not(:disabled) { filter: brightness(1.07); transform: translateY(-1px); }
          .joi-avatar-cta:disabled { opacity: .55; cursor: not-allowed; transform: none; box-shadow: none; }
          .joi-avatar-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; padding: 10px 14px 0; }
          .joi-avatar-tabs button { padding: 6px 8px; border-radius: 10px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.14)); background: var(--dsw-alias-bg-layer-2, transparent); color: var(--dsw-alias-label-secondary, #666); font: inherit; font-size: 12px; font-weight: 600; cursor: pointer; }
          .joi-avatar-tabs button.active { border-color: #4f46e5; background: rgba(79,70,229,.12); color: #4f46e5; }
          .joi-avatar-settings { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 11px; flex: 1; overflow-y: auto; max-height: 500px; }
          .joi-avatar-field { display: flex; flex-direction: column; gap: 5px; }
          .joi-avatar-field-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; font-weight: 600; }
          .joi-avatar-badge { padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 500; background: var(--dsw-alias-bg-layer-2, rgba(127,127,127,.12)); color: var(--dsw-alias-label-secondary, #666); }
          .joi-avatar-badge.ok { background: rgba(34,197,94,.14); color: #16a34a; }
          .joi-avatar-badge.warn { background: rgba(245,158,11,.16); color: #d97706; }
          .joi-avatar-input, .joi-avatar-textarea, .joi-avatar-select { width: 100%; box-sizing: border-box; padding: 8px 10px; border-radius: 10px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.15)); background: var(--dsw-alias-bg-base, #fff); color: var(--dsw-alias-label-primary, #222); font: inherit; font-size: 12px; line-height: 1.45; }
          .joi-avatar-textarea { min-height: 62px; resize: vertical; }
          .joi-avatar-seg { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
          .joi-avatar-seg button { padding: 7px 8px; border-radius: 10px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.14)); background: var(--dsw-alias-bg-layer-2, transparent); color: var(--dsw-alias-label-primary, #222); font: inherit; font-size: 12px; font-weight: 500; cursor: pointer; }
          .joi-avatar-seg button.active { border-color: #4f46e5; background: rgba(79,70,229,.12); color: #4f46e5; font-weight: 600; }
          .joi-avatar-frame-row { display: flex; align-items: center; gap: 8px; }
          .joi-avatar-frame-mini { width: 46px; height: 46px; border-radius: 10px; object-fit: cover; object-position: 50% 20%; background: #111; border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.12)); flex: 0 0 auto; }
          .joi-avatar-details { border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.1)); border-radius: 12px; padding: 8px 10px; background: var(--dsw-alias-bg-layer-2, rgba(127,127,127,.05)); }
          .joi-avatar-details summary { font-size: 12px; font-weight: 600; cursor: pointer; color: var(--dsw-alias-label-secondary, #666); }
          .joi-avatar-details-body { margin-top: 10px; display: flex; flex-direction: column; gap: 9px; }
          .joi-avatar-row { display: flex; gap: 8px; }
          .joi-avatar-link-btn { align-self: flex-start; padding: 0; border: none; background: transparent; color: #ef4444; font: inherit; font-size: 11px; cursor: pointer; }
          .joi-avatar-mini-btn { padding: 2px 8px; border-radius: 999px; border: 1px solid var(--dsw-alias-border-l2, rgba(127,127,127,.28)); background: transparent; color: var(--dsw-alias-label-secondary, #666); font: inherit; font-size: 11px; font-weight: 500; cursor: pointer; }
          .joi-avatar-mini-btn:hover { border-color: #4f46e5; color: #4f46e5; }
          .joi-avatar-mem-list { display: flex; flex-direction: column; gap: 7px; }
          .joi-avatar-mem-item { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; padding: 8px 10px; border-radius: 10px; background: var(--dsw-alias-bg-layer-2, rgba(127,127,127,.08)); border: 1px solid var(--dsw-alias-border-l1, rgba(0,0,0,.08)); font-size: 12px; line-height: 1.45; }
          .joi-avatar-mem-item button { border: none; background: transparent; color: var(--dsw-alias-label-secondary, #888); cursor: pointer; font-size: 13px; padding: 0 3px; flex: 0 0 auto; }
          .joi-avatar-mem-item button:hover { color: #ef4444; }
          .joi-avatar-stage { position: relative; flex: 1 1 auto; min-height: 240px; display: flex; align-items: center; justify-content: center; background: #07090f; overflow: hidden; }
          .joi-avatar-stage.interruptible { cursor: pointer; }
          .joi-avatar-flash { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); padding: 7px 14px; border-radius: 999px; background: rgba(22, 163, 74, .88); color: #fff; font-size: 12px; font-weight: 600; pointer-events: none; z-index: 4; box-shadow: 0 6px 20px rgba(0,0,0,.35); }
          .joi-avatar-stage video { width: 100%; height: 100%; object-fit: contain; object-position: center; background: #07090f; display: block; }
          .joi-avatar-frame { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; object-position: center; background: #07090f; }
          .joi-avatar-orb-wrap { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 18px; background: radial-gradient(circle at 50% 42%, rgba(79,70,229,.22), #07090f 70%); pointer-events: none; z-index: 1; }
          .joi-avatar-orb { width: 112px; height: 112px; border-radius: 50%; background: radial-gradient(circle at 35% 30%, #c7d2fe, #4f46e5 55%, #1e1b4b); box-shadow: 0 0 42px rgba(99,102,241,.55), 0 0 84px rgba(56,189,248,.22); transition: transform .09s ease-out, box-shadow .12s ease-out; }
          .joi-avatar-eq { position: absolute; left: 50%; bottom: 68px; transform: translateX(-50%); display: flex; align-items: center; justify-content: center; gap: 5px; height: 42px; padding: 6px 14px; border-radius: 999px; background: rgba(8,10,18,.58); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); border: 1px solid rgba(255,255,255,.14); pointer-events: none; z-index: 2; }
          .joi-avatar-eq-bar { width: 4px; border-radius: 999px; background: linear-gradient(180deg, #38bdf8, #818cf8); transition: height .08s ease-out, opacity .12s ease-out; }
          .joi-avatar-fallback-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 7px 14px 0; }
          .joi-avatar-fallback-btn { flex: 0 0 auto; padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(79,70,229,.45); background: rgba(79,70,229,.12); color: #4f46e5; font: inherit; font-size: 11px; font-weight: 600; cursor: pointer; }
          .joi-avatar-fallback-btn:hover { background: rgba(79,70,229,.2); }
          .joi-avatar-stage-top { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; align-items: center; justify-content: space-between; gap: 6px; pointer-events: none; z-index: 2; }
          .joi-avatar-stage-toggles { display: flex; align-items: center; gap: 5px; pointer-events: auto; }
          .joi-avatar-toggle-pill { padding: 3px 8px; border-radius: 999px; border: 1px solid rgba(255,255,255,.22); background: rgba(10,12,20,.64); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); color: #e2e8f0; font: inherit; font-size: 11px; font-weight: 600; cursor: pointer; -webkit-app-region: no-drag; }
          .joi-avatar-toggle-pill.on { background: rgba(79,70,229,.88); border-color: rgba(165,180,252,.7); color: #fff; }
          .joi-avatar-stage-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; background: rgba(10,12,20,.64); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); color: #fff; font-size: 11px; font-weight: 500; border: 1px solid rgba(255,255,255,.14); }
          .joi-avatar-preparing { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); padding: 8px 14px; border-radius: 999px; background: rgba(10,12,20,.72); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,.16); color: #fff; font-size: 12px; font-weight: 500; white-space: nowrap; pointer-events: none; z-index: 3; }
          .joi-avatar-play { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); padding: 9px 16px; border-radius: 999px; border: 1px solid rgba(255,255,255,.22); background: rgba(15,18,28,.82); backdrop-filter: blur(8px); color: #fff; font: inherit; font-size: 12px; font-weight: 600; cursor: pointer; box-shadow: 0 8px 24px rgba(0,0,0,.4); z-index: 3; }
          .joi-avatar-captions { position: absolute; left: 0; right: 0; bottom: 0; padding: 28px 12px 10px; background: linear-gradient(transparent, rgba(5,7,12,.86)); color: #f8fafc; display: flex; flex-direction: column; gap: 4px; pointer-events: none; z-index: 2; }
          .joi-avatar-cap-user { font-size: 11px; line-height: 1.4; color: rgba(226,232,240,.84); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
          .joi-avatar-cap-ai { font-size: 12px; line-height: 1.45; color: #fff; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
          .joi-avatar-banner { padding: 7px 14px 0; font-size: 12px; line-height: 1.45; color: var(--dsw-alias-label-secondary, #666); }
          .joi-avatar-banner.error { color: #ef4444; }
          .joi-avatar-banner.ok { color: #16a34a; }
          .joi-avatar-bg { padding: 6px 14px 0; font-size: 11px; line-height: 1.4; color: var(--dsw-alias-label-secondary, #666); }
          .joi-avatar-result { align-self: flex-start; margin: 6px 14px 0; padding: 5px 11px; border-radius: 999px; border: 1px solid rgba(79,70,229,.35); background: rgba(79,70,229,.1); color: #4f46e5; font: inherit; font-size: 12px; font-weight: 600; cursor: pointer; appearance: none; }
          .joi-avatar-controls { display: flex; gap: 7px; padding: 10px 14px 0; }
          .joi-avatar-btn { flex: 1; padding: 8px 8px; border-radius: 10px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.14)); background: var(--dsw-alias-bg-layer-2, transparent); color: var(--dsw-alias-label-primary, #222); font: inherit; font-size: 12px; font-weight: 600; line-height: 1.4; cursor: pointer; appearance: none; transition: filter .14s; }
          .joi-avatar-btn.primary { background: linear-gradient(135deg, #4f46e5, #2563eb); border-color: transparent; color: #fff; }
          .joi-avatar-btn:hover:not(:disabled), .joi-avatar-form button:hover:not(:disabled) { filter: brightness(1.07); }
          .joi-avatar-btn:disabled, .joi-avatar-form button:disabled, .joi-avatar-chip-btn:disabled { opacity: .55; cursor: not-allowed; }
          .joi-avatar-form { display: flex; gap: 7px; padding: 10px 14px 14px; }
          .joi-avatar-form input { flex: 1; min-width: 0; padding: 8px 12px; border-radius: 999px; border: 1px solid var(--dsw-alias-border-l2, rgba(0,0,0,.15)); background: var(--dsw-alias-bg-base, #fff); color: var(--dsw-alias-label-primary, #222); font: inherit; font-size: 12px; line-height: 1.4; }
          .joi-avatar-form input::placeholder { color: var(--dsw-alias-label-secondary, #666); opacity: .8; }
          .joi-avatar-form input:disabled { opacity: .6; }
          .joi-avatar-form button { padding: 8px 14px; border-radius: 999px; border: none; background: linear-gradient(135deg, #4f46e5, #2563eb); color: #fff; font: inherit; font-size: 12px; font-weight: 600; line-height: 1.4; cursor: pointer; appearance: none; }
          .joi-avatar-hint { margin: 0; padding: 0 14px 12px; font-size: 11px; line-height: 1.5; color: var(--dsw-alias-label-secondary, #666); }
          .joi-avatar-launcher:focus-visible, .joi-avatar-chip-btn:focus-visible, .joi-avatar-btn:focus-visible, .joi-avatar-cta:focus-visible, .joi-avatar-form button:focus-visible, .joi-avatar-form input:focus-visible { outline: 2px solid #4f46e5; outline-offset: 2px; }
      `;

      const memStatusText = memoryInfo.status === 'ready'
        ? t('memoryReady')
        : (memoryInfo.status === 'loading'
          ? t('memoryLoading')
          : (memoryInfo.status === 'error' ? t('memoryError') : t('memoryDisabled')));

      const inlineDims = !popout && mediaAspect ? computeWindowDimsForAspect(mediaAspect, false) : null;
      const inlinePanelStyle = !popout
        ? {
          ...(inlineDims ? { width: `${inlineDims.width}px`, height: `${inlineDims.height}px` } : {}),
          ...(panelPos ? { position: 'fixed', left: `${panelPos.left}px`, top: `${panelPos.top}px`, right: 'auto', bottom: 'auto' } : {}),
        }
        : undefined;
      async function flushPendingTextSettings() {
        const patch = {};
        if (formApiKey.trim()) patch.api_key = formApiKey.trim();
        const curPersona = (settings && settings.persona) || '';
        if (formPersona !== curPersona) patch.persona = formPersona;
        const curH3 = (settings && settings.h3_ws_url) || '';
        if (formH3Url.trim() !== curH3) patch.h3_ws_url = formH3Url.trim();
        const curPrompt = (settings && settings.prompt) || '';
        if (formPrompt !== curPrompt) patch.prompt = formPrompt;
        const clampedSteps = Math.max(5, Math.min(100, Number(formGuiMaxSteps) || 30));
        const curSteps = (settings && typeof settings.gui_max_steps === 'number') ? settings.gui_max_steps : 30;
        if (clampedSteps !== curSteps) patch.gui_max_steps = clampedSteps;
        const parsedMotions = formIdleMotions.split('\n').map(s => s.trim()).filter(Boolean);
        const curMotions = (settings && Array.isArray(settings.idle_motions)) ? settings.idle_motions : [];
        if (settings && parsedMotions.join('\n') !== curMotions.join('\n')) {
          patch.idle_motions = parsedMotions;
        }
        const rawInterval = formIdleInterval === '' ? 0 : Number(formIdleInterval);
        const clampedInterval = Math.max(0, Math.min(120, Number.isFinite(rawInterval) ? rawInterval : 18));
        const curInterval = (settings && typeof settings.idle_motion_interval_s === 'number') ? settings.idle_motion_interval_s : 18;
        if (clampedInterval !== curInterval) patch.idle_motion_interval_s = clampedInterval;
        const rawDur = Number(formMotionDuration);
        const clampedDur = Math.max(1, Math.min(6, Number.isFinite(rawDur) ? rawDur : 3.5));
        const curDur = (settings && typeof settings.speech_motion_duration_s === 'number') ? settings.speech_motion_duration_s : 3.5;
        if (clampedDur !== curDur) patch.speech_motion_duration_s = clampedDur;
        if (!Object.keys(patch).length) return true;
        const updated = await saveSettingsPatch(patch);
        if (updated && 'h3_ws_url' in patch) setSessionModeOverride(null);
        return Boolean(updated);
      }

      const panelNode = h('section', {
        className: `joi-avatar-panel${popout ? ' popout' : ''}`,
        'aria-label': t('title'),
        onClick: handlePanelClick,
        style: inlinePanelStyle && Object.keys(inlinePanelStyle).length ? inlinePanelStyle : undefined,
      },
      popout ? h('style', null, panelStyles) : null,
      hiddenFileInput,
      h('header', { className: 'joi-avatar-head', onPointerDown: onHeaderPointerDown },
        h('div', { className: 'joi-avatar-title' },
          h('span', { className: `joi-avatar-dot ${dotClass}`, 'aria-hidden': true }),
          h('strong', null, t('title'))),
        h('div', { className: 'joi-avatar-head-actions' },
          !sessionActive
            ? h('button', {
              type: 'button',
              className: 'joi-avatar-chip-btn',
              onClick: async () => {
                if (showSettings) {
                  await flushPendingTextSettings();
                  setError(null);
                  setSettingsMsg(null);
                  setShowSettings(false);
                } else {
                  setError(null);
                  setSettingsMsg(null);
                  setShowSettings(true);
                }
              },
            }, showSettings ? t('back') : t('settings'))
            : h('button', {
              type: 'button',
              className: 'joi-avatar-chip-btn danger',
              title: t('endHint'),
              onClick: endConversation,
            }, t('end')),
          h('button', {
            type: 'button',
            className: 'joi-avatar-chip-btn',
            title: t('close'),
            onClick: closeOverlay,
          }, '×'))),
      !sessionActive
        ? (showSettings
          ? h(React.Fragment, null,
            h('div', { className: 'joi-avatar-tabs' },
              h('button', {
                type: 'button',
                className: settingsTab === 'general' ? 'active' : '',
                onClick: () => setSettingsTab('general'),
              }, t('tabGeneral')),
              h('button', {
                type: 'button',
                className: settingsTab === 'memory' ? 'active' : '',
                onClick: () => setSettingsTab('memory'),
              }, `${t('tabMemory')}${memories.length ? ` (${memories.length})` : ''}`)),
            settingsTab === 'memory'
              ? h('div', { className: 'joi-avatar-settings' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('span', null, 'Mem0 长期记忆'),
                  h('span', { className: `joi-avatar-badge ${memoryInfo.status === 'ready' ? 'ok' : 'warn'}` }, memStatusText)),
                h('form', { className: 'joi-avatar-row', onSubmit: addManualMemory },
                  h('input', {
                    type: 'text',
                    className: 'joi-avatar-input',
                    value: memoryDraft,
                    maxLength: 500,
                    placeholder: t('memoryPlaceholder'),
                    disabled: memorySaving || memoryInfo.status === 'disabled',
                    onChange: event => setMemoryDraft(event.target.value),
                  }),
                  h('button', {
                    type: 'submit',
                    className: 'joi-avatar-btn primary',
                    style: { flex: '0 0 auto', padding: '8px 12px' },
                    disabled: memorySaving || !memoryDraft.trim() || memoryInfo.status === 'disabled',
                  }, t('memoryAdd'))),
                error ? h('div', { className: 'joi-avatar-banner error', style: { padding: 0 } }, error) : null,
                memories.length
                  ? h('div', { className: 'joi-avatar-mem-list' },
                    memories.map(item => h('div', { key: item.id || item.memory, className: 'joi-avatar-mem-item' },
                      h('span', null, item.memory),
                      item.id
                        ? h('button', {
                          type: 'button',
                          title: t('memoryDelete'),
                          onClick: () => deleteMemoryItem(item.id),
                        }, '×')
                        : null)))
                  : h('div', { className: 'joi-avatar-quick-note' }, t('memoryEmpty')))
              : h('div', { className: 'joi-avatar-settings' },
              error ? h('div', { className: 'joi-avatar-banner error', style: { padding: 0 } }, error) : null,
              settingsMsg && !error ? h('div', { className: 'joi-avatar-banner ok', style: { padding: 0 } }, settingsMsg) : null,
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('span', null, t('changeFrame')),
                  settings && settings.has_custom_first_frame
                    ? h('span', { className: 'joi-avatar-badge ok' }, settings.has_auto_prompt ? '已自动适配 Prompt' : '自定义')
                    : h('span', { className: 'joi-avatar-badge' }, '默认')),
                h('div', { className: 'joi-avatar-frame-row' },
                  frameSrc ? h('img', { className: 'joi-avatar-frame-mini', src: frameSrc, alt: '' }) : null,
                  h('button', {
                    type: 'button',
                    className: 'joi-avatar-btn',
                    disabled: uploadingFrame || describingFrame,
                    onClick: () => fileInputRef.current?.click(),
                  }, uploadingFrame ? t('uploadingFrame') : t('changeFrame')),
                  settings && settings.has_custom_first_frame
                    ? h('button', {
                      type: 'button',
                      className: 'joi-avatar-btn',
                      disabled: uploadingFrame || describingFrame,
                      onClick: resetFirstFrame,
                    }, t('resetFrame'))
                    : null),
                h('button', {
                  type: 'button',
                  className: 'joi-avatar-btn',
                  disabled: describingFrame || uploadingFrame || !(settings && settings.has_api_key),
                  onClick: describeFirstFrame,
                }, describingFrame ? t('describingFrame') : t('describeFrame'))),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('label', { htmlFor: 'joi-api-key' }, t('apiKeyLabel')),
                  h('span', { className: `joi-avatar-badge ${settings && settings.has_api_key ? 'ok' : 'warn'}` },
                    settings && settings.has_api_key
                      ? `${keySourceLabel}${settings.api_key_mask ? ` ${settings.api_key_mask}` : ''}`
                      : t('apiKeyMissing'))),
                h('input', {
                  id: 'joi-api-key',
                  type: 'password',
                  className: 'joi-avatar-input',
                  autoComplete: 'off',
                  value: formApiKey,
                  disabled: Boolean(settings && settings.api_key_locked),
                  placeholder: settings && settings.has_api_key ? t('apiKeyKeepPlaceholder') : t('apiKeyPlaceholder'),
                  onChange: event => setFormApiKey(event.target.value),
                  onBlur: () => {
                    if (formApiKey.trim()) saveSettingsPatch({ api_key: formApiKey.trim() });
                  },
                  onKeyDown: event => {
                    if (event.key === 'Enter' && formApiKey.trim()) {
                      event.preventDefault();
                      saveSettingsPatch({ api_key: formApiKey.trim() });
                    }
                  },
                }),
                settings && settings.api_key_source === 'saved'
                  ? h('button', {
                    type: 'button',
                    className: 'joi-avatar-link-btn',
                    disabled: savingSettings,
                    onClick: () => saveSettingsPatch({ clear_api_key: true }),
                  }, t('apiKeyClear'))
                  : null),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' }, h('span', null, t('voiceLabel'))),
                h('div', { className: 'joi-avatar-seg' },
                  h('button', {
                    type: 'button',
                    className: formVoice === 'stella' ? 'active' : '',
                    onClick: () => {
                      setFormVoice('stella');
                      saveSettingsPatch({ voice: 'stella' });
                    },
                  }, t('voiceStella')),
                  h('button', {
                    type: 'button',
                    className: formVoice === 'tide' ? 'active' : '',
                    onClick: () => {
                      setFormVoice('tide');
                      saveSettingsPatch({ voice: 'tide' });
                    },
                  }, t('voiceTide')))),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('label', { htmlFor: 'joi-avatar-mode' }, t('avatarModeLabel')),
                  h('span', { className: `joi-avatar-badge ${settings && !settings.audio_only ? 'ok' : ''}` },
                    settings && settings.audio_only ? t('audioOnlyBadge') : 'Joi Avatar 视频')),
                h('select', {
                  id: 'joi-avatar-mode',
                  className: 'joi-avatar-select',
                  value: formAvatarMode,
                  onChange: event => {
                    const next = event.target.value;
                    setFormAvatarMode(next);
                    setSessionModeOverride(null);
                    saveSettingsPatch({ avatar_mode: next });
                  },
                },
                h('option', { value: 'auto' }, t('avatarModeAuto')),
                h('option', { value: 'video' }, t('avatarModeVideo')),
                h('option', { value: 'audio' }, t('avatarModeAudio')))),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('label', { htmlFor: 'joi-asr-mode' }, t('asrModeLabel')),
                  h('span', { className: `joi-avatar-badge ${settings && settings.local_asr && settings.local_asr.ready ? 'ok' : 'warn'}` },
                    settings && settings.local_asr && settings.local_asr.ready
                      ? t('asrReady')
                      : (settings && settings.local_asr && settings.local_asr.status === 'loading' ? t('asrLoading') : t('asrDisabled')))),
                h('select', {
                  id: 'joi-asr-mode',
                  className: 'joi-avatar-select',
                  value: formAsrMode,
                  onChange: event => {
                    const next = event.target.value;
                    setFormAsrMode(next);
                    saveSettingsPatch({ asr_mode: next });
                  },
                },
                h('option', { value: 'auto' }, t('asrAuto')),
                h('option', { value: 'local' }, t('asrLocal')),
                h('option', { value: 'remote' }, t('asrRemote')))),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' },
                  h('span', null, 'Skydive 桌面看屏 / 操屏'),
                  h('span', { className: `joi-avatar-badge ${settings && settings.skydive && settings.skydive.permissions && settings.skydive.permissions.screen_recording && settings.skydive.permissions.accessibility ? 'ok' : 'warn'}` },
                    settings && settings.skydive && settings.skydive.permissions && settings.skydive.permissions.screen_recording && settings.skydive.permissions.accessibility
                      ? t('skydivePermsOk') : t('skydivePermsMissing'))),
                h('div', { className: 'joi-avatar-seg' },
                  h('button', {
                    type: 'button',
                    className: screenVision ? 'active' : '',
                    onClick: () => {
                      const next = !screenVision;
                      setScreenVision(next);
                      saveSettingsPatch({ screen_vision: next });
                    },
                  }, `${t('screenVision')}：${screenVision ? '开' : '关'}`)),
                h('div', { className: 'joi-avatar-seg', style: { marginTop: '6px' } },
                  h('button', {
                    type: 'button',
                    className: execMode === 'auto' ? 'active' : '',
                    onClick: () => {
                      setExecMode('auto');
                      setGuiControl(true);
                      saveSettingsPatch({ exec_mode: 'auto', gui_control: true });
                    },
                  }, t('execModeAuto')),
                  h('button', {
                    type: 'button',
                    className: execMode === 'gui' ? 'active' : '',
                    onClick: () => {
                      setExecMode('gui');
                      setGuiControl(true);
                      saveSettingsPatch({ exec_mode: 'gui', gui_control: true });
                    },
                  }, t('execModeGui')),
                  h('button', {
                    type: 'button',
                    className: execMode === 'agent' ? 'active' : '',
                    onClick: () => {
                      setExecMode('agent');
                      setGuiControl(false);
                      saveSettingsPatch({ exec_mode: 'agent', gui_control: false });
                    },
                  }, t('execModeAgent'))),
                h('div', { className: 'joi-avatar-field-head', style: { marginTop: '4px' } },
                  h('label', { htmlFor: 'joi-gui-max-steps' }, t('guiMaxStepsLabel')),
                  h('input', {
                    id: 'joi-gui-max-steps',
                    type: 'number',
                    min: 5,
                    max: 100,
                    className: 'joi-avatar-input',
                    style: { width: '78px', textAlign: 'center', padding: '4px 6px' },
                    value: formGuiMaxSteps,
                    onChange: event => setFormGuiMaxSteps(event.target.value),
                    onBlur: () => {
                      const clamped = Math.max(5, Math.min(100, Number(formGuiMaxSteps) || 30));
                      setFormGuiMaxSteps(clamped);
                      saveSettingsPatch({ gui_max_steps: clamped });
                    },
                    onKeyDown: event => {
                      if (event.key === 'Enter') {
                        event.preventDefault();
                        const clamped = Math.max(5, Math.min(100, Number(formGuiMaxSteps) || 30));
                        setFormGuiMaxSteps(clamped);
                        saveSettingsPatch({ gui_max_steps: clamped });
                      }
                    },
                  }))),
              h('div', { className: 'joi-avatar-field' },
                h('div', { className: 'joi-avatar-field-head' }, h('label', { htmlFor: 'joi-persona' }, t('personaLabel'))),
                h('textarea', {
                  id: 'joi-persona',
                  className: 'joi-avatar-textarea',
                  maxLength: 2000,
                  value: formPersona,
                  placeholder: t('personaPlaceholder'),
                  onChange: event => setFormPersona(event.target.value),
                  onBlur: () => {
                    if (formPersona !== ((settings && settings.persona) || '')) {
                      saveSettingsPatch({ persona: formPersona });
                    }
                  },
                })),
              h('details', { className: 'joi-avatar-details' },
                h('summary', null, t('idleMotionsSummary')),
                h('div', { className: 'joi-avatar-details-body' },
                  h('div', { className: 'joi-avatar-field' },
                    h('div', { className: 'joi-avatar-field-head' },
                      h('label', { htmlFor: 'joi-idle-motions' }, t('idleMotionsLabel')),
                      h('button', {
                        type: 'button',
                        className: 'joi-avatar-mini-btn',
                        onClick: () => {
                          const defaults = (settings && Array.isArray(settings.default_idle_motions))
                            ? settings.default_idle_motions
                            : [];
                          setFormIdleMotions(defaults.join('\n'));
                          setFormIdleInterval(18);
                          setFormMotionDuration(3.5);
                          saveSettingsPatch({
                            idle_motions: null,
                            idle_motion_interval_s: 18,
                            speech_motion_duration_s: 3.5,
                          });
                        },
                      }, t('idleMotionsReset'))),
                    h('textarea', {
                      id: 'joi-idle-motions',
                      className: 'joi-avatar-textarea',
                      rows: 5,
                      value: formIdleMotions,
                      placeholder: (settings && Array.isArray(settings.default_idle_motions))
                        ? settings.default_idle_motions.join('\n')
                        : '',
                      onChange: event => setFormIdleMotions(event.target.value),
                      onBlur: () => {
                        const nextList = formIdleMotions.split('\n').map(s => s.trim()).filter(Boolean);
                        const curList = (settings && Array.isArray(settings.idle_motions)) ? settings.idle_motions : [];
                        if (nextList.join('\n') !== curList.join('\n')) {
                          saveSettingsPatch({ idle_motions: nextList });
                        }
                      },
                    }),
                    h('div', { className: 'joi-avatar-hint', style: { padding: 0 } }, t('idleMotionsHint'))),
                  h('div', { className: 'joi-avatar-field-row', style: { display: 'flex', gap: '8px' } },
                    h('div', { className: 'joi-avatar-field', style: { flex: 1 } },
                      h('label', { htmlFor: 'joi-idle-interval' }, t('idleMotionIntervalLabel')),
                      h('input', {
                        id: 'joi-idle-interval',
                        type: 'number',
                        min: 0,
                        max: 120,
                        step: 1,
                        className: 'joi-avatar-input',
                        value: formIdleInterval,
                        onChange: event => setFormIdleInterval(event.target.value),
                        onBlur: () => {
                          const raw = formIdleInterval === '' ? 0 : Number(formIdleInterval);
                          const clamped = Math.max(0, Math.min(120, Number.isFinite(raw) ? raw : 18));
                          setFormIdleInterval(clamped);
                          saveSettingsPatch({ idle_motion_interval_s: clamped });
                        },
                        onKeyDown: event => {
                          if (event.key === 'Enter') {
                            event.preventDefault();
                            const raw = formIdleInterval === '' ? 0 : Number(formIdleInterval);
                            const clamped = Math.max(0, Math.min(120, Number.isFinite(raw) ? raw : 18));
                            setFormIdleInterval(clamped);
                            saveSettingsPatch({ idle_motion_interval_s: clamped });
                          }
                        },
                      })),
                    h('div', { className: 'joi-avatar-field', style: { flex: 1 } },
                      h('label', { htmlFor: 'joi-motion-duration' }, t('speechMotionDurationLabel')),
                      h('input', {
                        id: 'joi-motion-duration',
                        type: 'number',
                        min: 1,
                        max: 6,
                        step: 0.5,
                        className: 'joi-avatar-input',
                        value: formMotionDuration,
                        onChange: event => setFormMotionDuration(event.target.value),
                        onBlur: () => {
                          const raw = Number(formMotionDuration);
                          const clamped = Math.max(1, Math.min(6, Number.isFinite(raw) ? raw : 3.5));
                          setFormMotionDuration(clamped);
                          saveSettingsPatch({ speech_motion_duration_s: clamped });
                        },
                        onKeyDown: event => {
                          if (event.key === 'Enter') {
                            event.preventDefault();
                            const raw = Number(formMotionDuration);
                            const clamped = Math.max(1, Math.min(6, Number.isFinite(raw) ? raw : 3.5));
                            setFormMotionDuration(clamped);
                            saveSettingsPatch({ speech_motion_duration_s: clamped });
                          }
                        },
                      }))))),
              h('details', { className: 'joi-avatar-details', open: needsQuickH3 },
                h('summary', null, t('advanced')),
                h('div', { className: 'joi-avatar-details-body' },
                  h('div', { className: 'joi-avatar-field' },
                    h('div', { className: 'joi-avatar-field-head' }, h('label', { htmlFor: 'joi-h3-url' }, t('h3UrlLabel'))),
                    h('input', {
                      id: 'joi-h3-url',
                      type: 'text',
                      className: 'joi-avatar-input',
                      value: formH3Url,
                      placeholder: t('h3UrlPlaceholder'),
                      onChange: event => setFormH3Url(event.target.value),
                      onBlur: () => {
                        const trimmed = formH3Url.trim();
                        if (trimmed !== ((settings && settings.h3_ws_url) || '')) {
                          setSessionModeOverride(null);
                          saveSettingsPatch({ h3_ws_url: trimmed });
                        }
                      },
                      onKeyDown: event => {
                        if (event.key === 'Enter') {
                          event.preventDefault();
                          const trimmed = formH3Url.trim();
                          setSessionModeOverride(null);
                          saveSettingsPatch({ h3_ws_url: trimmed });
                        }
                      },
                    })),
                  h('div', { className: 'joi-avatar-field' },
                    h('div', { className: 'joi-avatar-field-head' }, h('label', { htmlFor: 'joi-h3-sr' }, t('h3SrLabel'))),
                    h('select', {
                      id: 'joi-h3-sr',
                      className: 'joi-avatar-select',
                      value: formH3Sr,
                      onChange: event => {
                        const next = event.target.value;
                        setFormH3Sr(next);
                        saveSettingsPatch({ h3_sr: next });
                      },
                    },
                    h('option', { value: '' }, t('h3SrDefault')),
                    h('option', { value: 'off' }, t('h3SrOff')),
                    h('option', { value: '720' }, '720p'),
                    h('option', { value: '1080' }, '1080p'))),
                  h('div', { className: 'joi-avatar-field' },
                    h('div', { className: 'joi-avatar-field-head' }, h('label', { htmlFor: 'joi-prompt' }, t('promptLabel'))),
                    h('textarea', {
                      id: 'joi-prompt',
                      className: 'joi-avatar-textarea',
                      maxLength: 6000,
                      value: formPrompt,
                      placeholder: (settings && settings.effective_prompt) ? settings.effective_prompt.slice(0, 140) + '…' : t('promptPlaceholder'),
                      onChange: event => setFormPrompt(event.target.value),
                      onBlur: () => {
                        if (formPrompt !== ((settings && settings.prompt) || '')) {
                          saveSettingsPatch({ prompt: formPrompt });
                        }
                      },
                    })))))
          )
          : h('div', { className: 'joi-avatar-lobby' },
            h('div', {
              className: `joi-avatar-hero${dragActive ? ' drag' : ''}`,
              onClick: () => fileInputRef.current?.click(),
              onDragOver: event => { event.preventDefault(); setDragActive(true); },
              onDragLeave: () => setDragActive(false),
              onDrop: event => {
                event.preventDefault();
                setDragActive(false);
                const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
                if (file) uploadFirstFrame(file);
              },
            },
            frameSrc
              ? h('img', { src: frameSrc, alt: '', onError: () => setFrameOk(false) })
              : h('div', { className: 'joi-avatar-hero-empty' }, t('dropFrameHint')),
            h('div', { className: 'joi-avatar-hero-actions', onClick: event => event.stopPropagation() },
              h('button', {
                type: 'button',
                className: `joi-avatar-glass${settings && settings.audio_only ? ' on' : ''}`,
                title: t('avatarModeLabel'),
                disabled: savingSettings,
                onClick: () => {
                  const next = (settings && settings.audio_only) ? 'auto' : 'audio';
                  if (next === 'auto' && !(settings && settings.h3_ready)) {
                    setShowSettings(true);
                    return;
                  }
                  setFormAvatarMode(next);
                  setSessionModeOverride(null);
                  saveSettingsPatch({ avatar_mode: next });
                },
              }, settings && settings.audio_only ? t('audioOnlyBadge') : 'Joi Avatar 视频'),
              h('button', {
                type: 'button',
                className: `joi-avatar-glass${videoPinned ? ' on' : ''}`,
                title: t('videoPipHint'),
                onClick: toggleVideoPip,
              }, videoPinned ? t('videoPipOn') : t('videoPip')),
              h('button', {
                type: 'button',
                className: 'joi-avatar-glass',
                disabled: uploadingFrame,
                onClick: () => fileInputRef.current?.click(),
              }, uploadingFrame ? t('uploadingFrame') : t('changeFrame')),
              settings && settings.has_custom_first_frame
                ? h('button', {
                  type: 'button',
                  className: 'joi-avatar-glass',
                  disabled: uploadingFrame,
                  onClick: resetFirstFrame,
                }, t('resetFrame'))
                : null),
            h('div', { className: 'joi-avatar-hero-foot' },
              h('span', {
                className: `joi-avatar-pill ${
                  settings && settings.ready
                    ? 'ok'
                    : (bridge.status === 'failed' || bridge.status === 'stopped' ? 'err' : 'warn')
                }`,
              },
                settings && settings.ready
                  ? `${readyLabel} · ${formVoice === 'tide' ? 'Tide' : 'Stella'}`
                  : (bridge.status === 'failed' || bridge.status === 'stopped'
                    ? '后端未启动'
                    : (bridge.status === 'starting'
                      ? '正在初始化…'
                      : (needsFrame ? t('frameMissing') : (needsQuickKey ? t('apiKeyMissing') : (needsQuickH3 ? t('h3UrlMissing') : t('statusConnecting'))))))),
              h('span', null, settings && settings.has_auto_prompt ? 'Prompt 已适配' : (settings && settings.api_key_mask ? settings.api_key_mask : t('dropFrameHint'))))),
            needsQuickKey || needsQuickH3
              ? h('div', { className: 'joi-avatar-quick' },
                h('div', { className: 'joi-avatar-quick-note' }, t('setupHint')),
                needsQuickKey
                  ? h('input', {
                    type: 'password',
                    className: 'joi-avatar-input',
                    autoComplete: 'off',
                    value: formApiKey,
                    placeholder: t('apiKeyPlaceholder'),
                    onChange: event => setFormApiKey(event.target.value),
                  })
                  : null,
                (needsQuickH3 || (needsQuickKey && settings && !settings.h3_ws_url_configured))
                  ? h('input', {
                    type: 'text',
                    className: 'joi-avatar-input',
                    value: formH3Url,
                    placeholder: t('h3UrlPlaceholder'),
                    onChange: event => setFormH3Url(event.target.value),
                  })
                  : null)
              : null,
            (error || ((bridge.status === 'failed' || bridge.status === 'stopped') && bridge.error))
              ? h('div', { className: 'joi-avatar-banner error' }, error || bridge.error)
              : null,
            (bridge.status === 'starting' && bridge.message && !error)
              ? h('div', { className: 'joi-avatar-banner ok' }, bridge.message)
              : (settingsMsg && !error ? h('div', { className: 'joi-avatar-banner ok' }, settingsMsg) : null),
            h('button', {
              type: 'button',
              className: 'joi-avatar-cta',
              disabled: !sessionId || savingSettings || uploadingFrame || needsFrame || bridge.status === 'starting' || bridge.status === 'failed' || bridge.status === 'stopped'
                || (needsQuickKey && !formApiKey.trim()) || (needsQuickH3 && !formH3Url.trim()),
              onClick: handleStartSession,
            }, bridge.status === 'starting'
              ? '正在初始化 Python 环境…'
              : (bridge.status === 'failed' || bridge.status === 'stopped'
                ? '后端未就绪（请查看上方提示）'
                : (savingSettings
                  ? t('saving')
                  : (needsFrame ? t('frameMissing') : (needsQuickKey || needsQuickH3 ? t('saveAndStart') : t('startSession')))))),
            !sessionId ? h('p', { className: 'joi-avatar-hint', style: { padding: 0 } }, t('noSessionHint')) : null))
        : h(React.Fragment, null,
          h('div', {
            className: `joi-avatar-stage${interruptible ? ' interruptible' : ''}`,
            title: interruptible ? '点击画面任意位置即可打断' : undefined,
          },
            h('video', {
              ref: videoRef,
              playsInline: true,
              className: 'joi-avatar-video',
              onLoadedMetadata: event => {
                const el = event.currentTarget;
                if (el && el.videoWidth > 0 && el.videoHeight > 0) updateMediaAspect(el.videoWidth, el.videoHeight);
              },
              onResize: event => {
                const el = event.currentTarget;
                if (el && el.videoWidth > 0 && el.videoHeight > 0) updateMediaAspect(el.videoWidth, el.videoHeight);
              },
              onLoadedData: () => setVideoFrameReady(true),
              onCanPlay: () => setVideoFrameReady(true),
              onPlaying: () => setVideoFrameReady(true),
              onEnterPictureInPicture: () => setVideoPinned(true),
              onLeavePictureInPicture: () => setVideoPinned(false),
            }),
            videoReady && videoFrameReady && !interruptedPaused && !audioOnlySession
              ? null
              : (frameSrc
                ? h('img', { className: 'joi-avatar-frame', src: frameSrc, alt: '' })
                : h('div', { className: 'joi-avatar-orb-wrap', 'aria-hidden': true },
                  h('div', {
                    className: 'joi-avatar-orb',
                    style: {
                      transform: `scale(${(1 + audioRms * 0.24).toFixed(3)})`,
                      boxShadow: audioRms > 0.04
                        ? `0 0 ${Math.round(44 + audioRms * 46)}px rgba(99,102,241,.75), 0 0 ${Math.round(72 + audioRms * 64)}px rgba(56,189,248,.35)`
                        : undefined,
                    },
                  }))),
            audioOnlySession
              ? h('div', { className: 'joi-avatar-eq', 'aria-hidden': true },
                [0.45, 0.72, 0.95, 1.0, 0.92, 0.68, 0.42].map((wFactor, idx) => h('span', {
                  key: idx,
                  className: 'joi-avatar-eq-bar',
                  style: {
                    height: `${Math.max(6, Math.round(6 + audioRms * 30 * wFactor))}px`,
                    opacity: audioRms > 0.03 ? 0.96 : 0.45,
                  },
                })))
              : null,
            h('div', { className: 'joi-avatar-stage-top' },
              h('span', { className: 'joi-avatar-stage-pill' },
                h('span', { className: `joi-avatar-dot ${dotClass}`, 'aria-hidden': true }),
                error ? String(error) : t(statusKey)),
              h('div', { className: 'joi-avatar-stage-toggles' },
                h('button', {
                  type: 'button',
                  className: `joi-avatar-toggle-pill${videoPinned ? ' on' : ''}`,
                  title: t('videoPipHint'),
                  onClick: toggleVideoPip,
                }, videoPinned ? t('videoPipOn') : t('videoPip')),
                h('button', {
                  type: 'button',
                  className: `joi-avatar-toggle-pill${screenVision ? ' on' : ''}`,
                  onClick: () => {
                    const next = !screenVision;
                    screenVisionRef.current = next;
                    setScreenVision(next);
                    saveSettingsPatch({ screen_vision: next });
                  },
                }, t('screenVision')),
                h('button', {
                  type: 'button',
                  className: `joi-avatar-toggle-pill${execMode !== 'agent' ? ' on' : ''}`,
                  title: t('execModeHint'),
                  onClick: () => {
                    const next = execMode === 'auto' ? 'gui' : (execMode === 'gui' ? 'agent' : 'auto');
                    execModeRef.current = next;
                    setExecMode(next);
                    setGuiControl(next !== 'agent');
                    if (next !== 'agent') ensureVideoPip();
                    saveSettingsPatch({ exec_mode: next, gui_control: next !== 'agent' });
                  },
                }, execMode === 'auto' ? t('execModeAuto') : (execMode === 'gui' ? t('execModeGui') : t('execModeAgent'))))),
            connected && !videoFrameReady
              ? h('div', { className: 'joi-avatar-preparing', role: 'status' }, t('videoPreparing'))
              : null,
            interruptFlash
              ? h('div', { className: 'joi-avatar-flash', role: 'status' }, '✓ 已打断')
              : null,
            videoReady && videoFrameReady && !interruptedPaused && !audioOnlySession && videoPaused && connected
              ? h('button', {
                type: 'button',
                className: 'joi-avatar-play',
                onClick: () => { videoRef.current?.play().catch(() => {}); },
              }, t('play'))
              : null,
            lastUser || lastAssistant
              ? h('div', { className: 'joi-avatar-captions' },
                lastUser ? h('div', { className: 'joi-avatar-cap-user' }, `你：${lastUser}`) : null,
                lastAssistant ? h('div', { className: 'joi-avatar-cap-ai' }, lastAssistant) : null)
              : null),
          error
            ? h('div', { className: h3FallbackAvailable ? 'joi-avatar-fallback-row' : 'joi-avatar-banner error', role: 'status', 'aria-live': 'polite' },
              h('span', { className: h3FallbackAvailable ? 'joi-avatar-banner error' : undefined, style: h3FallbackAvailable ? { padding: 0, flex: 1 } : undefined }, error),
              h3FallbackAvailable
                ? h('button', {
                  type: 'button',
                  className: 'joi-avatar-fallback-btn',
                  onClick: switchToAudioOnlyFallback,
                }, t('fallbackAudioBtn'))
                : null)
            : null,
          guiStatus && guiStatus.running
            ? h('div', { className: 'joi-avatar-bg' },
              `${t('guiRunning')}${guiStatus.last_action ? `：${guiStatus.last_action}` : '…'}`)
            : null,
          backgroundActive && !(guiStatus && guiStatus.running)
            ? h('div', { className: 'joi-avatar-bg' },
              `${t('backgroundRunning')}${activeTaskCount ? ` (${activeTaskCount})` : ''}`)
            : null,
          unreadCount > 0
            ? h('button', {
              type: 'button',
              className: 'joi-avatar-result',
              disabled: !canAnnounceTask,
              onClick: announceLatestUnread,
            }, `${t('taskResult')} (${unreadCount})`)
            : null,
          h('div', { className: 'joi-avatar-controls' },
            guiActiveNow
              ? h('button', {
                type: 'button',
                className: `joi-avatar-btn${guiSteerListening ? ' primary' : ''}`,
                disabled: !sessionId || !avatarReady || recognizing,
                onClick: () => {
                  setGuiSteerListening(prev => {
                    const next = !prev;
                    if (next && !micEnabled) setMicEnabled(true);
                    return next;
                  });
                },
              }, guiSteerListening ? t('guiSteerListening') : t('guiSteer'))
              : h('button', {
                type: 'button',
                className: `joi-avatar-btn${micEnabled ? '' : ' primary'}`,
                disabled: !sessionId || !avatarReady,
                onClick: () => setMicEnabled(value => !value),
              }, micEnabled ? t('micPause') : t('micResume')),
            h('button', {
              type: 'button',
              className: 'joi-avatar-btn',
              disabled: !interruptible,
              onClick: interrupt,
            }, t('interrupt')),
            h('button', {
              type: 'button',
              className: 'joi-avatar-btn',
              disabled: !backgroundActive,
              onClick: stopMainTask,
            }, t('stopTask'))),
          h('form', { className: 'joi-avatar-form', onSubmit: submitTyped },
            h('input', {
              type: 'text',
              value: draft,
              placeholder: sessionId ? t('placeholder') : t('noSession'),
              disabled: !sessionId || busy || !avatarReady,
              'aria-label': t('placeholder'),
              onChange: event => setDraft(event.target.value),
            }),
            h('button', { type: 'submit', disabled: !sessionId || busy || !avatarReady || !draft.trim() }, t('send'))),
          !sessionId ? h('p', { className: 'joi-avatar-hint' }, t('noSessionHint')) : null));

      return h('div', { className: 'joi-avatar-root', 'data-joi-avatar': 'root' },
        h('style', null, panelStyles),
        notice && !open
          ? h('div', { className: 'joi-avatar-notice', role: 'status', 'aria-live': 'polite' }, notice)
          : null,
        (!open || popout)
          ? h('button', {
            type: 'button',
            className: 'joi-avatar-launcher',
            title: t('open'),
            'aria-label': t('open'),
            onClick: openMiniWindow,
          },
          h('span', { className: 'joi-avatar-ring' },
            frameSrc
              ? h('img', { className: 'joi-avatar-thumb', src: frameSrc, alt: '', onError: () => setFrameOk(false) })
              : h('span', { className: 'joi-avatar-placeholder', 'aria-hidden': true }, 'Joi')),
          h('span', null, popout
            ? t('popoutHint')
            : (unreadCount ? `${t('launcher')} (${unreadCount})` : t('launcher'))))
          : null,
        open
          ? (popout && ReactDOM && typeof ReactDOM.createPortal === 'function'
            ? ReactDOM.createPortal(panelNode, popout.container)
            : panelNode)
          : null);
    }

    return {
      inject: ['slots', 'locale', 'sessions', 'uiSession', 'remote', 'remote.session'],
      apply(ctx) {
        ctx.effect(() => ctx.locale.register(NS, { zh, en }), 'joi-avatar: locale');
        ctx.effect(() => ctx.slots.inject('shell.overlay', () => ctx.slots.register({
          name: 'shell.overlay',
          id: 'joi-avatar',
          order: 200,
          locale: NS,
        }, props => h(AvatarOverlay, { ...props, ctx }))), 'joi-avatar: overlay');
      },
    };
  },
});
