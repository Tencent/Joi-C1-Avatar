"""Persistent local settings, private API key storage, and custom first-frame handling."""

import json
import os
from pathlib import Path
import stat
import time

from .h3_prompt import DEFAULT_IDLE_MOTIONS, build_prompt


MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_VOICES = ('stella', 'tide')
ALLOWED_SR = ('', 'off', '720', '1080')
ALLOWED_ASR_MODES = ('auto', 'local', 'remote')
ALLOWED_EXEC_MODES = ('auto', 'gui', 'agent')
ALLOWED_AVATAR_MODES = ('auto', 'video', 'audio')


def detect_image_ext(data: bytes) -> str:
    if len(data) < 12:
        raise ValueError('图片文件无效或过小')
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if data.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return '.webp'
    raise ValueError('仅支持 PNG、JPEG 或 WebP 格式的首帧图片')


def mask_key(key: str) -> str:
    key = (key or '').strip()
    if not key:
        return ''
    if len(key) <= 8:
        return '••••'
    return f'{key[:3]}••••{key[-4:]}'


def _write_private(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class SettingsStore:
    """Stores user-configured avatar settings and private API key under data_dir."""

    def __init__(self, root, *, host_key_loader=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._host_key_loader = host_key_loader
        self.settings_path = self.root / 'settings.json'
        self.key_path = self.root / 'deepseek.key'
        self.data = self._load()

    def _load(self):
        if not self.settings_path.is_file():
            return {}
        try:
            raw = json.loads(self.settings_path.read_text(encoding='utf-8'))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save(self):
        _write_private(self.settings_path, json.dumps(self.data, ensure_ascii=False, indent=2).encode('utf-8'))

    def _read_saved_key(self):
        if not self.key_path.is_file():
            return ''
        try:
            info = self.key_path.stat()
            if not stat.S_ISREG(info.st_mode):
                return ''
            return self.key_path.read_text(encoding='utf-8').strip()
        except OSError:
            return ''

    def effective_key(self):
        if self._host_key_loader is not None:
            host_key, from_file = self._host_key_loader()
            if from_file and host_key:
                return host_key, 'file'
        saved = self._read_saved_key()
        if saved:
            return saved, 'saved'
        env_key = os.getenv('DEEPSEEK_API_KEY', '').strip()
        if env_key:
            return env_key, 'env'
        return '', 'none'

    def effective_voice(self):
        val = (self.data.get('voice') or '').strip()
        if val in ALLOWED_VOICES:
            return val
        env_val = os.getenv('DEEPSEEK_VOICE', 'stella').strip()
        return env_val if env_val in ALLOWED_VOICES else 'stella'

    def effective_persona(self):
        if 'persona' in self.data:
            return str(self.data.get('persona') or '').strip()
        return os.getenv('AVATAR_PERSONA', '').strip()

    def effective_h3_ws_url(self):
        if 'h3_ws_url' in self.data:
            return str(self.data.get('h3_ws_url') or '').strip()
        return os.getenv('H3_WS_URL', '').strip()

    def effective_avatar_mode(self):
        val = str(self.data.get('avatar_mode') or '').strip().lower()
        if val in ALLOWED_AVATAR_MODES:
            return val
        env_val = os.getenv('AVATAR_MODE', 'auto').strip().lower()
        return env_val if env_val in ALLOWED_AVATAR_MODES else 'auto'

    def effective_h3_sr(self):
        if 'h3_sr' in self.data:
            val = str(self.data.get('h3_sr') or '').strip()
            return val if val in ALLOWED_SR else ''
        return os.getenv('H3_SR', '').strip()

    def effective_asr_mode(self):
        val = str(self.data.get('asr_mode') or '').strip().lower()
        if val in ALLOWED_ASR_MODES:
            return val
        env_val = os.getenv('ASR_MODE', 'auto').strip().lower()
        return env_val if env_val in ALLOWED_ASR_MODES else 'auto'

    def effective_screen_vision(self):
        if 'screen_vision' in self.data:
            return bool(self.data.get('screen_vision'))
        return os.getenv('SKYDIVE_SCREEN_VISION', '0').strip().lower() in ('1', 'true', 'yes', 'on')

    def effective_gui_control(self):
        if 'exec_mode' in self.data:
            mode = str(self.data.get('exec_mode') or '').strip().lower()
            if mode in ALLOWED_EXEC_MODES:
                return mode != 'agent'
        if 'gui_control' in self.data:
            return bool(self.data.get('gui_control'))
        return os.getenv('SKYDIVE_GUI_CONTROL', '0').strip().lower() in ('1', 'true', 'yes', 'on')

    def effective_exec_mode(self):
        val = str(self.data.get('exec_mode') or '').strip().lower()
        if val in ALLOWED_EXEC_MODES:
            return val
        env_val = os.getenv('AVATAR_EXEC_MODE', '').strip().lower()
        if env_val in ALLOWED_EXEC_MODES:
            return env_val
        return 'auto' if self.effective_gui_control() else 'agent'

    def effective_gui_max_steps(self):
        raw = self.data.get('gui_max_steps')
        if raw is None:
            raw = os.getenv('SKYDIVE_MAX_STEPS', '30')
        try:
            val = int(raw)
        except (TypeError, ValueError):
            val = 30
        return max(5, min(100, val))

    def effective_idle_motions(self):
        if 'idle_motions' in self.data:
            raw = self.data.get('idle_motions')
            if isinstance(raw, list):
                return [
                    cleaned for item in raw[:30]
                    if isinstance(item, str) and (cleaned := ' '.join(item.split())[:80])
                ]
        return list(DEFAULT_IDLE_MOTIONS)

    def effective_idle_motion_interval_s(self):
        raw = self.data.get('idle_motion_interval_s')
        if raw is None:
            raw = os.getenv('H3_IDLE_MOTION_INTERVAL_S', '18.0')
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 18.0
        return max(0.0, min(120.0, val))

    def effective_speech_motion_duration_s(self):
        raw = self.data.get('speech_motion_duration_s')
        if raw is None:
            raw = os.getenv('H3_SPEECH_MOTION_DURATION_S', '3.5')
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 3.5
        return max(1.0, min(6.0, val))

    def custom_first_frame_path(self):
        ext = (self.data.get('first_frame_ext') or '').strip()
        if ext in ('.png', '.jpg', '.webp'):
            candidate = self.root / f'custom_first_frame{ext}'
            if candidate.is_file():
                return candidate
        return None

    def effective_first_frame(self):
        custom = self.custom_first_frame_path()
        if custom is not None:
            return custom, True
        env_path = os.getenv('H3_FIRST_FRAME', '').strip()
        if env_path and Path(env_path).is_file():
            return Path(env_path), False
        return None, False

    def effective_prompt(self):
        custom = (self.data.get('prompt') or '').strip()
        if custom:
            return custom
        if self.custom_first_frame_path() is not None:
            auto = (self.data.get('auto_prompt') or '').strip()
            if auto:
                return auto
        env_file = os.getenv('H3_PROMPT_FILE', '').strip()
        if env_file and Path(env_file).is_file():
            return Path(env_file).read_text(encoding='utf-8')
        return build_prompt(lang='zh')

    def save_first_frame(self, content: bytes):
        if not content or len(content) > MAX_IMAGE_BYTES:
            raise ValueError('首帧图片不能为空且不能超过 10 MB')
        ext = detect_image_ext(content)
        for old_ext in ('.png', '.jpg', '.webp'):
            old = self.root / f'custom_first_frame{old_ext}'
            if old_ext != ext:
                old.unlink(missing_ok=True)
        target = self.root / f'custom_first_frame{ext}'
        _write_private(target, content)
        self.data['first_frame_ext'] = ext
        self.data['first_frame_version'] = int(time.time() * 1000)
        self.data.pop('auto_prompt', None)
        self.data.pop('auto_prompt_spec', None)
        self._save()
        return target

    def save_auto_prompt(self, prompt_text: str, spec: dict | None = None):
        self.data['auto_prompt'] = (prompt_text or '').strip()
        if spec is not None:
            self.data['auto_prompt_spec'] = spec
        self._save()

    def clear_first_frame(self):
        for ext in ('.png', '.jpg', '.webp'):
            (self.root / f'custom_first_frame{ext}').unlink(missing_ok=True)
        self.data.pop('first_frame_ext', None)
        self.data.pop('auto_prompt', None)
        self.data.pop('auto_prompt_spec', None)
        self.data['first_frame_version'] = int(time.time() * 1000)
        self._save()

    def update(self, patch: dict):
        if not isinstance(patch, dict):
            raise ValueError('配置内容必须是 JSON 对象')
        changed_api = False
        if patch.get('clear_api_key'):
            self.key_path.unlink(missing_ok=True)
            changed_api = True
        elif 'api_key' in patch:
            raw_key = patch.get('api_key')
            if not isinstance(raw_key, str):
                raise ValueError('API Key 格式无效')
            cleaned = raw_key.strip()
            if cleaned:
                if len(cleaned) > 512 or any(ch.isspace() for ch in cleaned):
                    raise ValueError('API Key 不能包含空白或超过 512 字符')
                _write_private(self.key_path, (cleaned + '\n').encode('utf-8'))
                changed_api = True
        if 'voice' in patch:
            voice = str(patch.get('voice') or '').strip()
            if voice not in ALLOWED_VOICES:
                raise ValueError('音色仅支持 stella 或 tide')
            if self.data.get('voice') != voice:
                self.data['voice'] = voice
                changed_api = True
        if 'persona' in patch:
            persona = patch.get('persona')
            if not isinstance(persona, str) or len(persona) > 2000:
                raise ValueError('人设内容不能超过 2000 字')
            cleaned = persona.strip()
            if self.data.get('persona') != cleaned:
                self.data['persona'] = cleaned
                changed_api = True
        if 'h3_ws_url' in patch:
            url = patch.get('h3_ws_url')
            if not isinstance(url, str) or len(url) > 1000:
                raise ValueError('H3 地址格式无效')
            url = url.strip()
            if url and not (url.startswith('ws://') or url.startswith('wss://')):
                raise ValueError('H3 地址必须以 ws:// 或 wss:// 开头')
            self.data['h3_ws_url'] = url
        if 'h3_sr' in patch:
            sr = str(patch.get('h3_sr') or '').strip()
            if sr not in ALLOWED_SR:
                raise ValueError('超分选项仅支持默认、off、720 或 1080')
            self.data['h3_sr'] = sr
        if 'avatar_mode' in patch:
            mode = str(patch.get('avatar_mode') or '').strip().lower()
            if mode not in ALLOWED_AVATAR_MODES:
                raise ValueError('数字人模式仅支持 auto、video 或 audio')
            self.data['avatar_mode'] = mode
        if 'prompt' in patch:
            prompt = patch.get('prompt')
            if not isinstance(prompt, str) or len(prompt) > 6000:
                raise ValueError('开流 Prompt 不能超过 6000 字')
            self.data['prompt'] = prompt.strip()
        if 'asr_mode' in patch:
            mode = str(patch.get('asr_mode') or '').strip().lower()
            if mode not in ALLOWED_ASR_MODES:
                raise ValueError('ASR 模式仅支持 auto、local 或 remote')
            self.data['asr_mode'] = mode
        if 'screen_vision' in patch:
            self.data['screen_vision'] = bool(patch.get('screen_vision'))
        if 'exec_mode' in patch:
            mode = str(patch.get('exec_mode') or '').strip().lower()
            if mode not in ALLOWED_EXEC_MODES:
                raise ValueError('执行模式仅支持 auto、gui 或 agent')
            self.data['exec_mode'] = mode
            self.data['gui_control'] = (mode != 'agent')
        elif 'gui_control' in patch:
            enabled = bool(patch.get('gui_control'))
            self.data['gui_control'] = enabled
            cur_mode = str(self.data.get('exec_mode') or '').strip().lower()
            if enabled:
                if cur_mode not in ('auto', 'gui'):
                    self.data['exec_mode'] = 'auto'
            else:
                self.data['exec_mode'] = 'agent'
        if 'gui_max_steps' in patch:
            try:
                steps = int(patch.get('gui_max_steps'))
            except (TypeError, ValueError) as exc:
                raise ValueError('操控最大步数必须是 5 到 100 之间的整数') from exc
            if not 5 <= steps <= 100:
                raise ValueError('操控最大步数必须在 5 到 100 之间')
            self.data['gui_max_steps'] = steps
        if 'idle_motions' in patch:
            raw_motions = patch.get('idle_motions')
            if raw_motions is None:
                self.data.pop('idle_motions', None)
            elif isinstance(raw_motions, str):
                items = [
                    cleaned for line in raw_motions.splitlines()
                    if (cleaned := ' '.join(line.split())[:80])
                ]
                if len(items) > 30:
                    raise ValueError('默认待机动作最多支持 30 条')
                self.data['idle_motions'] = items
            elif isinstance(raw_motions, list):
                items = []
                for entry in raw_motions:
                    if not isinstance(entry, str):
                        raise ValueError('待机动作条目必须是字符串')
                    cleaned = ' '.join(entry.split())[:80]
                    if cleaned:
                        items.append(cleaned)
                if len(items) > 30:
                    raise ValueError('默认待机动作最多支持 30 条')
                self.data['idle_motions'] = items
            else:
                raise ValueError('默认待机动作格式无效')
        if 'idle_motion_interval_s' in patch:
            try:
                interval = float(patch.get('idle_motion_interval_s'))
            except (TypeError, ValueError) as exc:
                raise ValueError('待机动作间隔必须是 0 到 120 之间的数字') from exc
            if not 0.0 <= interval <= 120.0:
                raise ValueError('待机动作间隔必须在 0 到 120 秒之间')
            self.data['idle_motion_interval_s'] = round(interval, 1)
        if 'speech_motion_duration_s' in patch:
            try:
                dur = float(patch.get('speech_motion_duration_s'))
            except (TypeError, ValueError) as exc:
                raise ValueError('动作持续时长必须是 1 到 6 之间的数字') from exc
            if not 1.0 <= dur <= 6.0:
                raise ValueError('动作持续时长必须在 1 到 6 秒之间')
            self.data['speech_motion_duration_s'] = round(dur, 1)
        self._save()
        return changed_api

    def public_view(self, *, vad_ready=True, api_ready=None):
        key, source = self.effective_key()
        frame_path, is_custom = self.effective_first_frame()
        h3_url = self.effective_h3_ws_url()
        prompt_text = self.effective_prompt()
        has_key = bool(key) if api_ready is None else bool(api_ready)
        avatar_mode = self.effective_avatar_mode()
        h3_ready = bool(h3_url and frame_path and prompt_text)
        audio_only = (avatar_mode == 'audio') or (avatar_mode == 'auto' and not h3_ready)
        is_ready = bool(has_key and vad_ready and (h3_ready if avatar_mode == 'video' else True))
        return {
            'has_api_key': has_key,
            'api_key_source': source,
            'api_key_mask': mask_key(key),
            'api_key_locked': source == 'file',
            'voice': self.effective_voice(),
            'persona': self.effective_persona(),
            'h3_ws_url': h3_url,
            'h3_ws_url_configured': bool(h3_url),
            'h3_sr': self.effective_h3_sr(),
            'avatar_mode': avatar_mode,
            'audio_only': audio_only,
            'asr_mode': self.effective_asr_mode(),
            'screen_vision': self.effective_screen_vision(),
            'gui_control': self.effective_gui_control(),
            'exec_mode': self.effective_exec_mode(),
            'gui_max_steps': self.effective_gui_max_steps(),
            'idle_motions': self.effective_idle_motions(),
            'default_idle_motions': list(DEFAULT_IDLE_MOTIONS),
            'idle_motion_interval_s': self.effective_idle_motion_interval_s(),
            'speech_motion_duration_s': self.effective_speech_motion_duration_s(),
            'prompt': str(self.data.get('prompt') or ''),
            'effective_prompt': prompt_text,
            'has_auto_prompt': bool(self.custom_first_frame_path() is not None and (self.data.get('auto_prompt') or '').strip()),
            'has_custom_first_frame': is_custom,
            'has_first_frame': frame_path is not None,
            'first_frame_version': int(self.data.get('first_frame_version') or 0),
            'h3_ready': h3_ready,
            'vad_ready': bool(vad_ready),
            'ready': is_ready,
        }
