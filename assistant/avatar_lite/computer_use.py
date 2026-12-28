"""Native desktop perception & GUI computer-use engine aligned with official MiniSkydive.

Provides:
- Fast Retina-safe screen capture (`Quartz.CGDisplayCreateImage` with `screencapture` fallback).
- Exact screenshot pixel coordinates (`0..W, 0..H`) + white-outlined red crosshair landing marker
  for closed-loop visual self-calibration (matching MiniSkydive's `coord_space = "pixel"`).
- Line-based GUI command parser (`click`, `double_click`, `right_click`, `move`, `drag`, `scroll`,
  `mouse_down`, `mouse_up`, `type`, `press`, `hotkey`, `open_app`, `open_url`, `wait`, `escalate`,
  `say`, `done`, `noop`).
- Controlled async `run_safe_bash` tool for the Slow Reflector (`[MODE: LOW_THINK_REFLECT]`).
- Native macOS Quartz executor (CJK clipboard-paste safe, multi-monitor aware, virtual AI cursor
  overlay + physical cursor save/restore) + `DryRunExecutor`.
- Interruptible dual-mode `SkydiveRunner`:
  - `[MODE: FAST_ACTION]` (no thinking): strict 1-action-per-step closed loop with post-action
    red crosshair calibration and repeating-cycle detection (`_detect_cycle`).
  - `[MODE: LOW_THINK_REFLECT]` (low-effort thinking): strict JSON visual verification +
    ordered milestone planning + safe `run_bash` tool loop, sharing the immutable system prompt
    and append-only multimodal history.
"""

import asyncio
import base64
from dataclasses import dataclass, field
import io
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageDraw

from .overlay_cursor import NullCursorOverlay, VirtualCursorOverlay


log = logging.getLogger(__name__)
SYNTHETIC_EVENT_TAG = 0x534B5944  # 'SKYD'

APP_ALIASES = {
    '微信': 'WeChat', 'wechat': 'WeChat',
    '浏览器': 'Google Chrome', '谷歌浏览器': 'Google Chrome', 'chrome': 'Google Chrome',
    'google chrome': 'Google Chrome', 'safari': 'Safari', 'safari浏览器': 'Safari',
    '访达': 'Finder', 'finder': 'Finder', '终端': 'Terminal', 'terminal': 'Terminal',
    '备忘录': 'Notes', 'notes': 'Notes', '系统设置': 'System Settings', '设置': 'System Settings',
    'settings': 'System Settings', 'system settings': 'System Settings',
    '计算器': 'Calculator', 'calculator': 'Calculator', '日历': 'Calendar', 'calendar': 'Calendar',
    '邮件': 'Mail', 'mail': 'Mail', '音乐': 'Music', 'music': 'Music',
    '网易云音乐': 'NeteaseMusic', '飞书': 'Lark', 'lark': 'Lark', 'feishu': 'Lark',
    '钉钉': 'DingTalk', '企业微信': 'WeCom', 'wecom': 'WeCom',
    'vscode': 'Visual Studio Code', 'vs code': 'Visual Studio Code', 'code': 'Visual Studio Code',
    '预览': 'Preview', 'preview': 'Preview', '活动监视器': 'Activity Monitor',
    '信息': 'Messages', 'messages': 'Messages', 'wps': 'wpsoffice', 'ppt': 'wpsoffice',
    'excel': 'Microsoft Excel', 'word': 'Microsoft Word', 'powerpoint': 'Microsoft PowerPoint',
    '无边记': 'Freeform', 'freeform': 'Freeform', '画板': 'Freeform',
}

MAC_KEYCODES = {
    'a': 0, 's': 1, 'd': 2, 'f': 3, 'h': 4, 'g': 5, 'z': 6, 'x': 7, 'c': 8, 'v': 9,
    'b': 11, 'q': 12, 'w': 13, 'e': 14, 'r': 15, 'y': 16, 't': 17,
    '1': 18, '2': 19, '3': 20, '4': 21, '6': 22, '5': 23, '=': 24, '9': 25, '7': 26,
    '-': 27, '8': 28, '0': 29, ']': 30, 'o': 31, 'u': 32, '[': 33, 'i': 34, 'p': 35,
    'return': 36, 'enter': 36, 'l': 37, 'j': 38, "'": 39, 'k': 40, ';': 41, '\\': 42,
    ',': 43, '/': 44, 'n': 45, 'm': 46, '.': 47, 'tab': 48, 'space': 49, '`': 50,
    'delete': 51, 'backspace': 51, 'escape': 53, 'esc': 53,
    'f1': 122, 'f2': 120, 'f3': 99, 'f4': 118, 'f5': 96, 'f6': 97,
    'f7': 98, 'f8': 100, 'f9': 101, 'f10': 109, 'f11': 103, 'f12': 111,
    'home': 115, 'pageup': 116, 'page_up': 116, 'forwarddelete': 117, 'del': 117,
    'end': 119, 'pagedown': 121, 'page_down': 121,
    'left': 123, 'right': 124, 'down': 125, 'up': 126,
}

MODIFIER_ALIASES = {
    'cmd': 'cmd', 'command': 'cmd', 'meta': 'cmd', 'super': 'cmd',
    'ctrl': 'ctrl', 'control': 'ctrl',
    'alt': 'alt', 'opt': 'alt', 'option': 'alt',
    'shift': 'shift',
}

_STRING_VERBS = {'say', 'reply', 'answer', 'type', 'open_app', 'open_url', 'done', 'escalate'}
_PREFIX_RE = re.compile(r'^(?:[-*•>]+\s*|\d+[.)]\s+|`+)')
_JSON_OBJ_RE = re.compile(r'\{.*\}', re.S)

DEFAULT_COORD_SPACE = 'pixel'
NORM_COORD_MAX = 1000.0
FAST_BURST_MAX_STEPS = 12
SLOW_MAX_TOOL_ROUNDS = 8
SLOW_BASH_TIMEOUT_S = 30.0
MAX_TASK_IMAGES = 6
KEEP_RECENT_IMAGES = 3


@dataclass(frozen=True)
class ScreenFrame:
    jpeg_bytes: bytes
    width: int
    height: int
    seq: int = 0
    captured_at: float = field(default_factory=time.time)
    bounds: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class GuiCommand:
    verb: str
    args: dict
    raw: str = ''


@dataclass(frozen=True)
class GuiResult:
    command: GuiCommand
    ok: bool
    error: str = ''
    elapsed_ms: float = 0.0
    simulated: bool = False


@dataclass(frozen=True)
class ReflectionDecision:
    task_completed: bool
    should_continue: bool
    next_action_plan: str = ''


@dataclass
class BashExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool = False
    blocked: bool = False
    block_reason: str = ''

    def format_text(self, max_chars: int = 6000) -> str:
        if self.blocked:
            return (
                f'$ {self.command}\n'
                f'[BLOCKED by safety guardrail: {self.block_reason}]\n'
                'Ask the user for explicit confirmation or choose a safe alternative.'
            )
        status = 'TIMEOUT' if self.timed_out else f'exit_code={self.exit_code}'
        header = f'$ {self.command}\n[{status} | {self.elapsed_ms:.0f}ms]'
        out = self.stdout.strip()
        err = self.stderr.strip()
        parts = [header]
        if out:
            parts.append('STDOUT:\n' + out)
        if err:
            parts.append('STDERR:\n' + err)
        if not out and not err:
            parts.append('(no output)')
        joined = '\n'.join(parts)
        if len(joined) > max_chars:
            joined = joined[: max_chars - 40] + '\n... (output truncated)'
        return joined


_DANGEROUS_BASH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\brm\s+-[^\s]*r[^\s]*\s+(?:/\s*$|/\*|\~/?\s*$|~/?\*|\$HOME\b)', re.IGNORECASE),
     'destructive recursive delete on root/home'),
    (re.compile(r'\b(?:mkfs|diskutil\s+erase|dd\s+if=.*of=/dev/)', re.IGNORECASE),
     'disk formatting / raw device overwrite'),
    (re.compile(r'\b(?:shutdown|reboot|halt|poweroff)\b', re.IGNORECASE),
     'system power command'),
    (re.compile(r':\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:'),
     'fork bomb'),
)


def check_bash_safety(command: str) -> str | None:
    for pat, reason in _DANGEROUS_BASH_PATTERNS:
        if pat.search(command or ''):
            return reason
    return None


def parse_bash_directive(plan: str) -> str | None:
    """Parse `run_bash <cmd>` or `bash <cmd>` from the slow reflector's `next_action_plan`."""
    text = (plan or '').strip()
    if not text:
        return None
    m = re.match(r'^(?:run_bash|bash)\s+(.+)$', text, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    cmd = m.group(1).strip()
    if '\n' not in cmd and len(cmd) >= 2 and ((cmd[0] == '"' and cmd[-1] == '"') or (cmd[0] == "'" and cmd[-1] == "'")):
        inner = cmd[1:-1]
        if cmd[0] not in inner:
            cmd = inner
    return cmd.strip() or None


async def run_safe_bash(
    command: str,
    *,
    cwd: str | Path | None = None,
    timeout_s: float = SLOW_BASH_TIMEOUT_S,
    max_output_chars: int = 6000,
) -> BashExecResult:
    """Execute a shell command asynchronously with MiniSkydive's safety guardrail & bounded output."""
    t0 = time.perf_counter()
    reason = check_bash_safety(command)
    if reason is not None:
        return BashExecResult(
            command=command,
            exit_code=-1,
            stdout='',
            stderr=reason,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            blocked=True,
            block_reason=reason,
        )
    run_cwd = str(cwd) if cwd is not None else str(Path.home())
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=run_cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(sys.platform != 'win32'),
    )
    try:
        raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=max(1.0, float(timeout_s)))
        elapsed = (time.perf_counter() - t0) * 1000.0
        out = raw_out.decode('utf-8', errors='replace')[: max_output_chars * 2]
        err = raw_err.decode('utf-8', errors='replace')[: max_output_chars * 2]
        return BashExecResult(
            command=command,
            exit_code=int(proc.returncode or 0),
            stdout=out,
            stderr=err,
            elapsed_ms=elapsed,
        )
    except (TimeoutError, asyncio.TimeoutError):
        try:
            if sys.platform != 'win32' and proc.pid:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except Exception:
            pass
        return BashExecResult(
            command=command,
            exit_code=-1,
            stdout='',
            stderr=f'Command timed out after {timeout_s:.1f}s',
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            timed_out=True,
        )


def parse_reflection_json(raw: str) -> ReflectionDecision:
    """Parse MiniSkydive's strict reflection JSON: {task_completed, should_continue, next_action_plan}."""
    text = (raw or '').strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_OBJ_RE.search(text)
        if not m:
            raise ValueError(f'reflection did not return JSON: {raw[:200]!r}') from None
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError('reflection JSON must be an object')
    if 'need_continue' in obj and 'should_continue' not in obj:
        obj['should_continue'] = obj.pop('need_continue')
    if 'next_step' in obj and 'next_action_plan' not in obj:
        obj['next_action_plan'] = obj.pop('next_step')
    return ReflectionDecision(
        task_completed=bool(obj.get('task_completed', False)),
        should_continue=bool(obj.get('should_continue', False)),
        next_action_plan=str(obj.get('next_action_plan') or '').strip(),
    )


def resolve_app_name(raw_name: str) -> str:
    cleaned = (raw_name or '').strip().strip('"').strip("'")
    if not cleaned:
        return ''
    return APP_ALIASES.get(cleaned.lower(), APP_ALIASES.get(cleaned, cleaned))


def _unquote(text: str) -> str:
    t = (text or '').strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        inner = t[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\'", "'")
            .replace('\\n', '\n')
            .replace('\\t', '\t')
            .replace('\\\\', '\\')
        )
    return t


def _parse_int(tok: str) -> int:
    return int(round(float(tok.strip().strip('(),[]'))))


def parse_gui_command(raw_line: str) -> GuiCommand | None:
    """Parse one plain-text MiniSkydive GUI command line."""
    line = (raw_line or '').strip()
    for a, b in (('“', '"'), ('”', '"'), ('‘', "'"), ('’', "'")):
        line = line.replace(a, b)
    line = _PREFIX_RE.sub('', line).strip()
    while line.endswith('`'):
        line = line[:-1].strip()
    if not line or line.startswith('#') or line.startswith('```'):
        return None
    parts = line.split(None, 1)
    verb = parts[0].lower()
    rest = parts[1].strip() if len(parts) == 2 else ''

    if verb in ('noop', 'clear'):
        return GuiCommand(verb=verb, args={}, raw=line)
    if verb == 'done':
        return GuiCommand(verb='done', args={'text': _unquote(rest) if rest else '完成'}, raw=line)
    if verb == 'escalate':
        return GuiCommand(verb='escalate', args={'reason': _unquote(rest) if rest else 'needs slow planner'}, raw=line)
    if verb in _STRING_VERBS:
        if not rest:
            return None
        norm = 'say' if verb in ('say', 'reply', 'answer') else verb
        return GuiCommand(verb=norm, args={'text': _unquote(rest)}, raw=line)

    tokens = [t.strip('(),[]') for t in re.split(r'[\s,]+', rest) if t.strip('(),[]')]
    try:
        if verb in ('click', 'double_click', 'right_click', 'move', 'mouse_down', 'mouse_up'):
            if len(tokens) < 2:
                return None
            args = {'x': _parse_int(tokens[0]), 'y': _parse_int(tokens[1])}
            if verb == 'click' and len(tokens) >= 3 and tokens[2].lower() in ('left', 'right', 'middle'):
                args['button'] = tokens[2].lower()
            return GuiCommand(verb=verb, args=args, raw=line)
        if verb == 'drag':
            if len(tokens) < 4:
                return None
            return GuiCommand(verb='drag', args={
                'x1': _parse_int(tokens[0]), 'y1': _parse_int(tokens[1]),
                'x2': _parse_int(tokens[2]), 'y2': _parse_int(tokens[3]),
            }, raw=line)
        if verb == 'scroll':
            if len(tokens) < 4:
                return None
            return GuiCommand(verb='scroll', args={
                'x': _parse_int(tokens[0]), 'y': _parse_int(tokens[1]),
                'dx': _parse_int(tokens[2]), 'dy': _parse_int(tokens[3]),
            }, raw=line)
        if verb == 'wait':
            ms = _parse_int(tokens[0]) if tokens else 300
            return GuiCommand(verb='wait', args={'ms': max(50, min(3000, ms))}, raw=line)
        if verb in ('press', 'hotkey'):
            if not rest:
                return None
            keys = [k.strip().lower() for k in re.split(r'[+\s,]+', _unquote(rest)) if k.strip()]
            return GuiCommand(verb=verb, args={'keys': keys}, raw=line) if keys else None
    except ValueError:
        return None
    return None


def _active_macos_display_id() -> int:
    import Quartz
    try:
        ev = Quartz.CGEventCreate(None)
        if ev is not None:
            pt = Quartz.CGEventGetLocation(ev)
            err, displays, count = Quartz.CGGetDisplaysWithPoint(pt, 4, None, None)
            if err == 0 and count and displays:
                return int(displays[0])
    except Exception:
        pass
    return int(Quartz.CGMainDisplayID())


def get_macos_logical_bounds() -> tuple[float, float, float, float]:
    if sys.platform != 'darwin':
        return (0.0, 0.0, 1280.0, 720.0)
    try:
        import Quartz
        b = Quartz.CGDisplayBounds(_active_macos_display_id())
        return (float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))
    except Exception:
        return (0.0, 0.0, 1440.0, 900.0)


def coords_to_logical(
    x: float,
    y: float,
    frame: ScreenFrame | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    *,
    coord_space: str = DEFAULT_COORD_SPACE,
    normalized: bool | None = None,
) -> tuple[float, float]:
    """Map model coordinates to macOS logical display coordinates.

    Matches official MiniSkydive (`coord_space = "pixel"` by default):
    - `pixel`: `(x, y)` in `0..frame.width, 0..frame.height` scaled onto `(ox, oy, lw, lh)`.
    - `norm1000` (or `normalized=True`): `(x, y)` in `0..1000` scaled onto `(ox, oy, lw, lh)`.
    """
    ox, oy, lw, lh = bounds if bounds is not None else get_macos_logical_bounds()
    use_norm = normalized if normalized is not None else (coord_space != 'pixel')
    if use_norm:
        fx = max(0.0, min(NORM_COORD_MAX, float(x))) / NORM_COORD_MAX
        fy = max(0.0, min(NORM_COORD_MAX, float(y))) / NORM_COORD_MAX
        return (ox + fx * lw, oy + fy * lh)
    if frame is not None and frame.width > 0 and frame.height > 0:
        fx = max(0.0, min(float(frame.width), float(x))) / float(frame.width)
        fy = max(0.0, min(float(frame.height), float(y))) / float(frame.height)
        return (ox + fx * lw, oy + fy * lh)
    return (ox + max(0.0, min(lw, float(x))), oy + max(0.0, min(lh, float(y))))


def is_esc_pressed() -> bool:
    """Check whether physical Escape key is currently pressed for instant emergency stop (macOS & Windows)."""
    if sys.platform == 'win32':
        from .windows_gui import is_windows_esc_pressed
        return is_windows_esc_pressed()
    if sys.platform != 'darwin':
        return False
    try:
        import Quartz
        return bool(Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateHIDSystemState, 53))
    except Exception:
        return False


def check_permissions() -> dict:
    if sys.platform == 'win32':
        from .windows_gui import check_windows_permissions
        return check_windows_permissions()
    info = {
        'platform': sys.platform,
        'supported': sys.platform == 'darwin',
        'quartz_available': False,
        'screen_recording': False,
        'accessibility': False,
        'logical_width': None,
        'logical_height': None,
    }
    if sys.platform != 'darwin':
        return info
    try:
        import Quartz
        info['quartz_available'] = True
        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        info['logical_width'] = round(float(b.size.width), 1)
        info['logical_height'] = round(float(b.size.height), 1)
        if hasattr(Quartz, 'CGPreflightScreenCaptureAccess'):
            info['screen_recording'] = bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception as exc:
        info['quartz_error'] = str(exc)
    try:
        import ApplicationServices as AS
        info['accessibility'] = bool(AS.AXIsProcessTrusted())
    except Exception as exc:
        info['accessibility_error'] = str(exc)
    return info


_QUARTZ_CAPTURE_DISABLED = False
if sys.platform == 'darwin':
    try:
        _mac_major = int((platform.mac_ver()[0] or '0').split('.')[0])
        if _mac_major >= 15:
            # macOS 15+ deprecates CGDisplayCreateImage (blocks ~5s then returns None); use `screencapture -R` directly.
            _QUARTZ_CAPTURE_DISABLED = True
    except Exception:
        pass


def _capture_quartz(max_edge: int, jpeg_quality: int, seq: int,
                    bounds: tuple[float, float, float, float] | None = None) -> ScreenFrame | None:
    global _QUARTZ_CAPTURE_DISABLED
    if _QUARTZ_CAPTURE_DISABLED:
        return None
    try:
        import Quartz
        disp_id = _active_macos_display_id()
        b = Quartz.CGDisplayBounds(disp_id)
        cap_bounds = bounds if bounds is not None else (
            float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height),
        )
        cg_img = Quartz.CGDisplayCreateImage(disp_id)
        if cg_img is None:
            _QUARTZ_CAPTURE_DISABLED = True
            return None
        w = int(Quartz.CGImageGetWidth(cg_img))
        h = int(Quartz.CGImageGetHeight(cg_img))
        bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
        raw = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(cg_img))
        if raw is None or w <= 0 or h <= 0:
            return None
        im = Image.frombuffer('RGB', (w, h), bytes(raw), 'raw', 'BGRX', bpr, 1).copy()
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=jpeg_quality)
        return ScreenFrame(jpeg_bytes=buf.getvalue(), width=im.width, height=im.height, seq=seq, bounds=cap_bounds)
    except Exception:
        return None


def capture_screen(*, max_edge: int = 1280, jpeg_quality: int = 65, seq: int = 0,
                   bounds: tuple[float, float, float, float] | None = None) -> ScreenFrame:
    if sys.platform == 'win32':
        from .windows_gui import capture_windows_rgb
        win_bounds = (
            (int(round(bounds[0])), int(round(bounds[1])), int(round(bounds[2])), int(round(bounds[3])))
            if bounds is not None else None
        )
        im, cap_b = capture_windows_rgb(bounds=win_bounds)
        w, h = im.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=jpeg_quality)
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=im.width,
            height=im.height,
            seq=seq,
            bounds=(float(cap_b[0]), float(cap_b[1]), float(cap_b[2]), float(cap_b[3])),
        )
    if sys.platform != 'darwin':
        raise RuntimeError('当前系统暂不支持内置截屏（目前原生支持 macOS 与 Windows）')
    cap_bounds = bounds if bounds is not None else get_macos_logical_bounds()
    frame = _capture_quartz(max_edge, jpeg_quality, seq, bounds=cap_bounds)
    if frame is not None:
        return frame
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        ox, oy, lw, lh = cap_bounds
        rect = f'{int(round(ox))},{int(round(oy))},{int(round(lw))},{int(round(lh))}'
        subprocess.run(['screencapture', '-x', '-R', rect, '-t', 'jpg', str(tmp_path)], check=True, timeout=5)
        with Image.open(tmp_path) as im:
            im = im.convert('RGB')
            w, h = im.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format='JPEG', quality=jpeg_quality)
            return ScreenFrame(jpeg_bytes=buf.getvalue(), width=im.width, height=im.height, seq=seq, bounds=cap_bounds)
    finally:
        tmp_path.unlink(missing_ok=True)


def frame_diff_ratio(prev_jpeg: bytes, curr_jpeg: bytes) -> float:
    """Fast grayscale MAD ratio in [0, 1] between two screenshots."""
    if not prev_jpeg or not curr_jpeg:
        return 1.0
    if prev_jpeg == curr_jpeg:
        return 0.0
    with Image.open(io.BytesIO(prev_jpeg)) as a, Image.open(io.BytesIO(curr_jpeg)) as b:
        ga = a.convert('L').resize((64, 36)).tobytes()
        gb = b.convert('L').resize((64, 36)).tobytes()
    if len(ga) != len(gb) or not ga:
        return 1.0
    diff = sum(abs(x - y) for x, y in zip(ga, gb))
    return diff / (len(ga) * 255.0)


def annotate_pointer_marker(
    frame: ScreenFrame | None,
    step_results: list[GuiResult],
    *,
    coord_space: str = DEFAULT_COORD_SPACE,
) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
    """Draw MiniSkydive's crisp white-outlined red crosshair at the last pointer target."""
    if frame is None:
        return None, None
    pt: tuple[int, int] | None = None
    for r in reversed(step_results):
        v = r.command.verb.lower()
        a = r.command.args
        if v in ('click', 'double_click', 'right_click', 'move', 'scroll', 'mouse_down', 'mouse_up') and 'x' in a and 'y' in a:
            pt = (int(a['x']), int(a['y']))
            break
        if v == 'drag' and 'x2' in a and 'y2' in a:
            pt = (int(a['x2']), int(a['y2']))
            break
    if pt is None:
        return frame, None
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
            im = raw_im.convert('RGB')
            w, h = im.size
            draw = ImageDraw.Draw(im)
            if coord_space == 'pixel':
                cx_i = int(round(max(0.0, min(float(w - 1), float(pt[0])))))
                cy_i = int(round(max(0.0, min(float(h - 1), float(pt[1])))))
            else:
                cx_i = int(round(max(0.0, min(1000.0, float(pt[0]))) / 1000.0 * max(1, w - 1)))
                cy_i = int(round(max(0.0, min(1000.0, float(pt[1]))) / 1000.0 * max(1, h - 1)))
            rad = 14
            draw.ellipse((cx_i - rad - 1, cy_i - rad - 1, cx_i + rad + 1, cy_i + rad + 1), outline=(255, 255, 255), width=2)
            draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(255, 32, 32), width=3)
            draw.line((cx_i - rad - 7, cy_i, cx_i + rad + 7, cy_i), fill=(255, 32, 32), width=2)
            draw.line((cx_i, cy_i - rad - 7, cx_i, cy_i + rad + 7), fill=(255, 32, 32), width=2)
            draw.ellipse((cx_i - 3, cy_i - 3, cx_i + 3, cy_i + 3), fill=(255, 32, 32))
            buf = io.BytesIO()
            im.save(buf, format='JPEG', quality=65)
            return ScreenFrame(
                jpeg_bytes=buf.getvalue(),
                width=w,
                height=h,
                seq=frame.seq,
                captured_at=frame.captured_at,
                bounds=frame.bounds,
            ), pt
    except Exception:
        return frame, pt


def annotate_crosshair(frame: ScreenFrame, x: int, y: int) -> ScreenFrame:
    """Backwards-compatible helper drawing a red crosshair at pixel (x, y)."""
    cmd = GuiCommand(verb='click', args={'x': int(x), 'y': int(y)}, raw=f'click {int(x)} {int(y)}')
    annotated, _ = annotate_pointer_marker(frame, [GuiResult(command=cmd, ok=True)], coord_space='pixel')
    return annotated or frame


class DryRunExecutor:
    def __init__(self):
        self.executed: list[GuiCommand] = []

    async def execute(self, cmd: GuiCommand, frame: ScreenFrame | None) -> GuiResult:
        t0 = time.monotonic()
        self.executed.append(cmd)
        if cmd.verb == 'wait':
            await asyncio.sleep(min(cmd.args.get('ms', 0), 30) / 1000.0)
        return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0, simulated=True)


class DesktopExecutor:
    """Cross-platform desktop GUI executor (macOS Quartz + Windows Win32 SendInput)."""

    def __init__(self, *, app_open_wait_ms: int = 180, cursor=None, coord_space: str = DEFAULT_COORD_SPACE):
        self.app_open_wait_ms = app_open_wait_ms
        self.cursor = cursor if cursor is not None else VirtualCursorOverlay()
        self.coord_space = coord_space

    async def execute(self, cmd: GuiCommand, frame: ScreenFrame | None) -> GuiResult:
        t0 = time.monotonic()
        verb = cmd.verb.lower()
        if verb in ('noop', 'done', 'say', 'clear', 'escalate'):
            return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
        if sys.platform not in ('darwin', 'win32'):
            return GuiResult(command=cmd, ok=False, error='内置桌面操控目前支持 macOS 与 Windows', elapsed_ms=(time.monotonic() - t0) * 1000.0)
        try:
            if verb == 'wait':
                await asyncio.sleep(max(0.05, min(1.5, cmd.args.get('ms', 250) / 1000.0)))
                return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
            if sys.platform == 'win32':
                from .windows_gui import execute_windows_sync, open_windows_app, open_windows_url
                if verb == 'open_app':
                    await open_windows_app(str(cmd.args.get('text', '')), wait_ms=self.app_open_wait_ms)
                    return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
                if verb == 'open_url':
                    await open_windows_url(str(cmd.args.get('text', '')), wait_ms=self.app_open_wait_ms)
                    return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
                fw = frame.width if frame is not None else 0
                fh = frame.height if frame is not None else 0
                fb = frame.bounds if frame is not None else None
                await asyncio.to_thread(
                    execute_windows_sync, verb, cmd.args,
                    frame_width=fw, frame_height=fh, bounds=fb, coord_space=self.coord_space,
                )
                return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
            if verb == 'open_app':
                name = resolve_app_name(str(cmd.args.get('text', ''))) or str(cmd.args.get('text', ''))
                self.cursor.badge(f'打开 {name[:12]}', pulse=True)
                await self._open_app(str(cmd.args.get('text', '')))
                return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
            if verb == 'open_url':
                self.cursor.badge('打开网页', pulse=True)
                await self._open_url(str(cmd.args.get('text', '')))
                return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
            perms = check_permissions()
            if not perms.get('quartz_available'):
                raise RuntimeError('未安装 pyobjc-framework-Quartz，无法操控鼠标键盘')
            if not perms.get('accessibility'):
                raise RuntimeError('尚未授予 macOS 辅助功能权限（系统设置 → 隐私与安全性 → 辅助功能）')
            await asyncio.to_thread(self._exec_quartz_sync, verb, cmd.args, frame)
            return GuiResult(command=cmd, ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)
        except Exception as exc:
            return GuiResult(command=cmd, ok=False, error=str(exc), elapsed_ms=(time.monotonic() - t0) * 1000.0)

    async def _open_app(self, raw_name: str):
        resolved = resolve_app_name(raw_name)
        if not resolved:
            raise ValueError('open_app 缺少应用名')
        candidates = [resolved]
        cleaned = raw_name.strip().strip('"').strip("'")
        if cleaned and cleaned != resolved:
            candidates.append(cleaned)
        opened = None
        last_err = ''
        for name in candidates:
            proc = await asyncio.create_subprocess_exec(
                'open', '-a', name, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()
            if proc.returncode == 0:
                opened = name
                break
            last_err = stderr.decode('utf-8', 'replace').strip()
        if opened is None:
            raise RuntimeError(f'无法打开应用 {raw_name!r}: {last_err or "未找到"}')
        try:
            escaped = opened.replace('"', '\\"')
            await asyncio.create_subprocess_exec(
                'osascript', '-e', f'tell application "{escaped}" to activate',
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
        except Exception:
            pass
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    async def _open_url(self, raw_url: str):
        url = raw_url.strip().strip('"').strip("'")
        if not url:
            raise ValueError('open_url 缺少网址')
        if '://' not in url:
            url = 'https://' + url
        proc = await asyncio.create_subprocess_exec(
            'open', url, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f'无法打开网址 {url!r}: {stderr.decode("utf-8", "replace").strip()}')
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    def _exec_quartz_sync(self, verb: str, args: dict, frame: ScreenFrame | None):
        import Quartz
        bounds = frame.bounds if (frame is not None and frame.bounds is not None) else get_macos_logical_bounds()

        def pt(x, y):
            return coords_to_logical(x, y, frame=frame, bounds=bounds, coord_space=self.coord_space)

        def post_mouse(ev_type, px, py, btn, click_state=1):
            ev = Quartz.CGEventCreateMouseEvent(None, ev_type, (px, py), btn)
            Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
            if click_state > 1:
                Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, click_state)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

        if verb == 'move':
            px, py = pt(args['x'], args['y'])
            self.cursor.move(px, py, label='AI 移动')
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            return
        if verb == 'mouse_down':
            px, py = pt(args['x'], args['y'])
            self.cursor.move(px, py, label='AI 按住')
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            post_mouse(Quartz.kCGEventLeftMouseDown, px, py, Quartz.kCGMouseButtonLeft)
            return
        if verb == 'mouse_up':
            px, py = pt(args['x'], args['y'])
            self.cursor.move(px, py, label='AI 释放')
            post_mouse(Quartz.kCGEventLeftMouseUp, px, py, Quartz.kCGMouseButtonLeft)
            return
        if verb == 'click':
            px, py = pt(args['x'], args['y'])
            button = str(args.get('button', 'left')).lower()
            self.cursor.click(px, py, button=button)
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            if button == 'right':
                post_mouse(Quartz.kCGEventRightMouseDown, px, py, Quartz.kCGMouseButtonRight)
                time.sleep(0.025)
                post_mouse(Quartz.kCGEventRightMouseUp, px, py, Quartz.kCGMouseButtonRight)
            elif button == 'middle':
                post_mouse(Quartz.kCGEventOtherMouseDown, px, py, Quartz.kCGMouseButtonCenter)
                time.sleep(0.025)
                post_mouse(Quartz.kCGEventOtherMouseUp, px, py, Quartz.kCGMouseButtonCenter)
            else:
                post_mouse(Quartz.kCGEventLeftMouseDown, px, py, Quartz.kCGMouseButtonLeft)
                time.sleep(0.025)
                post_mouse(Quartz.kCGEventLeftMouseUp, px, py, Quartz.kCGMouseButtonLeft)
            return
        if verb == 'right_click':
            px, py = pt(args['x'], args['y'])
            self.cursor.click(px, py, button='right')
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            post_mouse(Quartz.kCGEventRightMouseDown, px, py, Quartz.kCGMouseButtonRight)
            time.sleep(0.025)
            post_mouse(Quartz.kCGEventRightMouseUp, px, py, Quartz.kCGMouseButtonRight)
            return
        if verb == 'double_click':
            px, py = pt(args['x'], args['y'])
            self.cursor.click(px, py, double=True)
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            post_mouse(Quartz.kCGEventLeftMouseDown, px, py, Quartz.kCGMouseButtonLeft, 1)
            post_mouse(Quartz.kCGEventLeftMouseUp, px, py, Quartz.kCGMouseButtonLeft, 1)
            time.sleep(0.04)
            post_mouse(Quartz.kCGEventLeftMouseDown, px, py, Quartz.kCGMouseButtonLeft, 2)
            post_mouse(Quartz.kCGEventLeftMouseUp, px, py, Quartz.kCGMouseButtonLeft, 2)
            return
        if verb == 'drag':
            x1, y1 = pt(args['x1'], args['y1'])
            x2, y2 = pt(args['x2'], args['y2'])
            self.cursor.drag(x1, y1, x2, y2, duration=0.18)
            post_mouse(Quartz.kCGEventMouseMoved, x1, y1, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            post_mouse(Quartz.kCGEventLeftMouseDown, x1, y1, Quartz.kCGMouseButtonLeft)
            for i in range(1, 13):
                t = i / 12
                post_mouse(Quartz.kCGEventLeftMouseDragged, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, Quartz.kCGMouseButtonLeft)
                time.sleep(0.012)
            post_mouse(Quartz.kCGEventLeftMouseUp, x2, y2, Quartz.kCGMouseButtonLeft)
            return
        if verb == 'scroll':
            px, py = pt(args['x'], args['y'])
            dx, dy = int(args.get('dx', 0)), int(args.get('dy', 0))
            self.cursor.scroll(px, py, dy=dy)
            post_mouse(Quartz.kCGEventMouseMoved, px, py, Quartz.kCGMouseButtonLeft)
            time.sleep(0.02)
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 2, -dy, -dx)
            Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            return
        if verb == 'type':
            self.cursor.badge('AI 输入中', pulse=True)
            self._type_text_sync(str(args.get('text', '')))
            return
        if verb in ('press', 'hotkey'):
            keys = [str(k).strip().lower() for k in args.get('keys', []) if str(k).strip()]
            if keys:
                self.cursor.badge(f'按键 {"+".join(keys)[:14]}', pulse=False)
            self._press_keys_sync(keys)
            return
        raise ValueError(f'不支持的操作指令: {verb!r}')

    def _type_text_sync(self, text: str):
        import Quartz
        if not text:
            return
        # 纯 ASCII 短文本（如 "-1"、"5"、"D8"、"20:03"、邮箱等）直接走键盘 Unicode 字符注入（对齐原版 MiniSkydive）：
        # 避免在 Excel / WPS 单元格或名称框里把 `type` 变成 Cmd+V 粘贴，触发「不能对多重选择区域执行此操作」弹窗！
        if text.isascii() and '\n' not in text and '\t' not in text and len(text) <= 80:
            self._type_unicode_sync(Quartz, text)
            return
        # 含中文/多行/长文本优先使用剪贴板粘贴（备份并还原原剪贴板）
        old_clip = None
        pasted = False
        try:
            old_clip = subprocess.check_output(['pbpaste'], timeout=1.5)
        except Exception:
            pass
        try:
            subprocess.run(['pbcopy'], input=text.encode('utf-8'), check=True, timeout=2.0)
            time.sleep(0.03)
            self._press_keys_sync(['cmd', 'v'])
            time.sleep(0.09)
            pasted = True
        except Exception:
            pasted = False
        finally:
            if old_clip is not None:
                try:
                    subprocess.run(['pbcopy'], input=old_clip, check=False, timeout=1.5)
                except Exception:
                    pass
        if pasted:
            return
        self._type_unicode_sync(Quartz, text)

    @staticmethod
    def _type_unicode_sync(Quartz, text: str):
        for ch in text:
            down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
            Quartz.CGEventSetFlags(down, 0)
            Quartz.CGEventSetIntegerValueField(down, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
            Quartz.CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            time.sleep(0.006)
            up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
            Quartz.CGEventSetFlags(up, 0)
            Quartz.CGEventSetIntegerValueField(up, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
            Quartz.CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            time.sleep(0.012)

    def _press_keys_sync(self, keys: list[str]):
        import Quartz
        flag_map = {
            'cmd': Quartz.kCGEventFlagMaskCommand,
            'ctrl': Quartz.kCGEventFlagMaskControl,
            'alt': Quartz.kCGEventFlagMaskAlternate,
            'shift': Quartz.kCGEventFlagMaskShift,
        }
        flags = 0
        main_keys = []
        for k in keys:
            mod = MODIFIER_ALIASES.get(k)
            if mod is not None:
                flags |= flag_map[mod]
            else:
                main_keys.append(k)
        if not main_keys:
            return
        key = main_keys[-1]
        keycode = MAC_KEYCODES.get(key)
        if keycode is None:
            raise ValueError(f'不支持的按键名: {key!r}')
        down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
        Quartz.CGEventSetIntegerValueField(down, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
        if flags:
            Quartz.CGEventSetFlags(down, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        time.sleep(0.02)
        up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
        Quartz.CGEventSetIntegerValueField(up, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
        if flags:
            Quartz.CGEventSetFlags(up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)


# Shared immutable System Prompt aligned directly with official MiniSkydive (`prompts.py`)
# for BOTH `[MODE: FAST_ACTION]` (no-CoT) and `[MODE: LOW_THINK_REFLECT]` (low-think verifier/planner).
def build_gui_agent_system(*, allow_slow_bash: bool = False, coord_space: str = DEFAULT_COORD_SPACE) -> str:
    escalate_cmd = '     escalate "brief reason (hand off immediately to slow planner with run_bash tool)"\n' if allow_slow_bash else ''
    escalate_rule = (
        '   - **When a task CANNOT be solved by quick GUI clicks alone** — such as inspecting a local code project/repo/directory, reading files, checking git history, searching logs, or running shell/Python scripts: do **NOT** guess from memory and do **NOT** click around blindly! Emit `escalate "what to inspect via run_bash"` immediately so the Slow Planner takes over right away with `run_bash`!\n'
        if allow_slow_bash else ''
    )
    reflect_triggers = '`done`, `escalate`, repeated/oscillating actions, error, or burst limit' if allow_slow_bash else '`done`, repeated/oscillating actions, error, or burst limit'
    bash_section = (
        '   - **Bash Tool (Slow Model Only)**: You can inspect local files, processes, clipboard, or run shell commands before deciding the next GUI step by setting `task_completed=false`, `should_continue=true`, and putting ONE tool directive in `next_action_plan`:\n'
        '     * `run_bash <shell command>`: executes a safe shell command and immediately returns `exit_code`, `stdout`, and `stderr` to you.\n'
        if allow_slow_bash else ''
    )
    alt_strategy = 'a cleaner strategy (or `run_bash`)' if allow_slow_bash else 'a cleaner GUI strategy'
    if coord_space == 'pixel':
        coord_rule = (
            '- **Coordinate System (BOTH modes)**: ALL `(X, Y)` coordinates are strictly **exact screenshot pixel coordinates** '
            'matching the resolution `W×H` stated with each screenshot (`0 0` = top-left corner, `W H` = bottom-right corner). '
            'After a pointer action, a red crosshair on the updated screenshot marks where the last action actually landed — use it to visually calibrate immediately if a click missed.\n'
        )
        fast_coord_line = '   - Coordinates `(X, Y)` are exact image pixel coordinates matching the latest screenshot\'s `W×H` resolution.\n'
        reflect_coord_hint = 'exact pixel coordinates `X, Y` in `0..W, 0..H`'
    else:
        coord_rule = (
            '- **Coordinate System (BOTH modes)**: ALL `(X, Y)` coordinates are strictly **normalized `[0, 1000]` coordinates** '
            '(`0 0` = top-left corner, `1000 1000` = bottom-right corner, `500 500` = exact screen center). NEVER output raw pixel coordinates above 1000. '
            'After a pointer action, a red crosshair on the updated screenshot marks where the last action actually landed — use it to visually calibrate immediately if a click missed.\n'
        )
        fast_coord_line = '   - Coordinates `(X, Y)` are normalized `[0, 1000]` integers (`0 0` top-left, `1000 1000` bottom-right).\n'
        reflect_coord_hint = 'exact normalized `[0, 1000]` coordinates `X, Y`'
    os_label = 'Windows' if sys.platform == 'win32' else 'macOS'
    os_tips = (
        '   - Windows tips: use `open_app "App Name"` directly (supports Start Menu apps, Excel, Chrome, Edge, Notepad, Settings) and `open_url "https://..."` directly; use `ctrl+c` / `ctrl+v` / `ctrl+s` / `alt+f4` for Windows shortcuts. Keep `wait` short (300–1500 ms).\n'
        if sys.platform == 'win32' else
        '   - macOS tips: use `open_app "App Name"` directly instead of `cmd+space` (which may switch input methods); use `open_url "https://..."` directly to navigate to a URL instead of clicking the address bar and typing. Keep `wait` short (300–1500 ms).\n'
    )
    return (
        f'You are MiniSkydive, a real-time {os_label} desktop AI assistant ("You speak, I act") embedded inside the user\'s voice digital human.\n'
        f'You can BOTH operate the user\'s {os_label} desktop via keyboard & mouse AND speak a brief spoken reply to the user via `say`.\n\n'
        'Shared Memory, Grounding & Coordinate Rules:\n'
        '- The conversation messages above are your rolling multimodal history of screenshots and actions. Rely on them faithfully.\n'
        f'{coord_rule}'
        '- **Act Directly on Current Screen**: Always inspect the latest screenshot first. If the target content, button, table, or element is already visible on screen, interact with it directly instead of re-searching or re-navigating.\n\n'
        'You operate in TWO strictly separated modes indicated by the final user message tag:\n\n'
        '1. `[MODE: FAST_ACTION]` (no thinking / instant execution):\n'
        '   - Output ONLY plain-text executable command lines (one command per line, no prose, no markdown fences, no XML/tool-call tags).\n'
        f'{fast_coord_line}'
        '   - Supported commands:\n'
        '     say "极短中文口语回复（6~15个汉字，确认完成或需提醒用户时使用）"\n'
        '     open_app "App Name"\n'
        '     open_url "https://..."\n'
        '     move X Y\n'
        '     click X Y [left|right|middle]\n'
        '     double_click X Y\n'
        '     right_click X Y\n'
        '     drag X1 Y1 X2 Y2\n'
        '     mouse_down X Y\n'
        '     mouse_up X Y\n'
        '     scroll X Y DX DY   (DY>0 scrolls down, DY<0 scrolls up)\n'
        '     type "text"        (Unicode text typing)\n'
        '     press KEY\n'
        '     hotkey KEY+KEY\n'
        '     wait MS\n'
        f'{escalate_cmd}'
        '     noop\n'
        '     done "brief summary"\n'
        f'{os_tips}'
        '   - Ground actions in what is visible on screen or discovered via search and navigation — do not guess unverified URLs, IDs, or paths from memory.\n'
        '   - For questions, summaries, or replies needing no GUI clicks and answerable directly from the current screenshot: emit `say "..."` (6~15 Chinese chars) and `done "answered"` directly.\n'
        f'{escalate_rule}'
        '   - **For desktop UI navigation/clicking**: operate in a **1-action-per-step** fast closed loop — emit **EXACTLY ONE** executable action line (e.g. one `click`, one `double_click`, one `right_click`, one `type`, one `press`, one `hotkey`, one `scroll`, or one `open_url`), then immediately stop so you receive the updated screenshot (with a red crosshair at your last pointer landing point) before deciding the next action. Do NOT chain blind UI clicks. Once the updated screenshot confirms the goal is achieved, emit `say "..."` (6~15 Chinese chars) and `done "brief summary"`.\n'
        '   - Never execute irreversible dangerous actions (transferring money, deleting critical system files, sending irreversible messages); emit `say "..."` asking the user to confirm and `done`.\n\n'
        '2. `[MODE: LOW_THINK_REFLECT]` (low-effort thinking / strategic planner & strict verifier):\n'
        f'   - Called AFTER the fast action loop stops ({reflect_triggers}). You are the **strategic planner and quality gatekeeper**.\n'
        '   - Inspect the user\'s ENTIRE goal, the recent screenshots & action history, and the latest screenshot (including any red crosshair showing where the last pointer action actually landed).\n'
        '   - Verify strictly from the visual screen whether EVERY part of the user\'s goal (including quality, completeness, and multi-part requirements) is genuinely achieved — NEVER rubber-stamp `task_completed=true` if a requested desktop change (opening a file/page, editing/deleting a row, clicking a button, submitting a form) has NOT visually happened on the latest screenshot, or if the fast model only gave a lazy reply/`noop` without acting.\n'
        '   - Output a SINGLE valid JSON object ONLY (no markdown fences, no extra text) with exact keys:\n'
        '     {\n'
        '       "task_completed": boolean,\n'
        '       "should_continue": boolean,\n'
        '       "next_action_plan": string\n'
        '     }\n'
        '   - If the entire goal is genuinely complete: set `task_completed=true`, `should_continue=false`, and put either `""` or `say "极短中文口语总结"` in `next_action_plan` if the user still needs to hear the result.\n'
        f'{bash_section}'
        f'   - If more GUI steps or a user-facing `say` reply are needed: `task_completed=false`, `should_continue=true`, and write a clear, concrete **ordered milestone plan** in `next_action_plan` (step 1 with {reflect_coord_hint} calibrated against the red crosshair for the immediate next UI element + subsequent milestones so the fast executor stays on track). If the fast executor is looping or stuck, abandon the failing approach and switch to {alt_strategy} toward the main goal.\n'
        '   - If truly blocked or waiting on user input: `task_completed=false`, `should_continue=false`, and note the blocker briefly in `next_action_plan`.\n'
    )


GUI_AGENT_SYSTEM = build_gui_agent_system(allow_slow_bash=False, coord_space=DEFAULT_COORD_SPACE)


_STOP_EXACT = {
    '停', '停下', '停一下', '停止', '停止操作', '别点了', '别点', '别动', '别动了', '别操作', '别操作了',
    '不要操作', '不要操作了', '别弄了', '不要弄了', '算了', '算了吧', '取消', '取消吧', '不用了',
    '先停', '先停下', '先停一下', '暂停', '暂停一下', '等等', '等一下', '住手', '不要了', '我自己来',
    'stop', 'cancel', 'abort', 'halt', 'ting', 'tingting',
}
_STOP_TRIM_RE = re.compile(r'[\s，,。\.！!？?、；;：:…~～]+')
_STOP_KEYWORDS = ('停', '别点', '别动', '别操作', '不要操作', '别再', '不要点', '别弄', '不要弄', '取消', '算了', '住手', '暂停', '我自己来', 'stop', 'cancel')
_STEER_REDIRECT_HINTS = ('改点', '改成', '换点', '换成', '换用', '换一个', '点右', '点左', '点上', '点下', '点那个', '点这个', '点击', '填入', '填写', '输入', '邮箱是', '搜一下', '搜索', '查一下')

_STEER_NOISE_EXACT = {
    '嗯', '哦', '啊', '呃', '额', '唉', '哎', '诶', '哈', '哈哈', '哈哈哈', '好', '好的', '好吧', '行', '行吧',
    '对', '是的', '是', '嗯嗯', '哦哦', '喔', '哇', '哟', '呀', '嘛', '呢', '吧', '开', '看', '这', '那',
    'ok', 'okay', 'yeah', 'yes', 'yep', 'uh', 'um', 'hmm', 'hm', 'oh', 'ah', 'well', 'right', 'sure', 'hello', 'hi',
}


def is_gui_stop_command(text: str) -> bool:
    """Return True whenever the user asks to stop/abort desktop control; only explicit redirects steer."""
    cleaned = _STOP_TRIM_RE.sub('', (text or '').strip().lower())
    if not cleaned:
        return False
    if cleaned in _STOP_EXACT:
        return True
    if set(cleaned) <= {'停', '吧', '啊', '呀', '了', '下'} and '停' in cleaned:
        return True
    if any(kw in cleaned for kw in _STOP_KEYWORDS):
        if not any(hint in cleaned for hint in _STEER_REDIRECT_HINTS):
            return True
    return False


def is_gui_steer_noise(text: str) -> bool:
    """Return True for short ambient filler/chatter that should NOT preempt an active GUI step."""
    cleaned = _STOP_TRIM_RE.sub('', (text or '').strip().lower())
    if not cleaned:
        return True
    if is_gui_stop_command(cleaned):
        return False
    if cleaned in _STEER_NOISE_EXACT:
        return True
    if len(cleaned) <= 2 and not any(ch.isdigit() for ch in cleaned):
        return True
    return False


def _step_cycle_signature(cmd: GuiCommand) -> str:
    """Coarse step signature (24px coord bucket) so 1-5px jitter clicks still trigger _detect_cycle."""
    v = cmd.verb.lower()
    if v in ('click', 'double_click', 'right_click', 'move') and 'x' in cmd.args and 'y' in cmd.args:
        return f'{v}@{int(cmd.args["x"]) // 24},{int(cmd.args["y"]) // 24}'
    return cmd.raw.strip().lower()


def _detect_cycle(sigs: list[str]) -> int:
    """MiniSkydive's repeating/oscillating cycle detector (cycle length 1, 2, or 3)."""
    for k in (1, 2, 3):
        if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
            return k
    return 0


class SkydiveRunner:
    """Interruptible dual-mode desktop GUI runner faithfully aligned with official MiniSkydive.

    - `[MODE: FAST_ACTION]` (thinking=False): strict 1-action-per-step closed loop with exact pixel
      coordinates and red crosshair post-action calibration.
    - `[MODE: LOW_THINK_REFLECT]` (thinking=True): strict JSON verifier/planner with safe `run_bash`.
    - Shared immutable `GUI_AGENT_SYSTEM` + append-only rolling multimodal history.
    """

    def __init__(
        self,
        *,
        executor=None,
        capture_fn=None,
        cursor=None,
        max_steps: int = 30,
        settle_ms: int = 180,
        fast_burst_max_steps: int = FAST_BURST_MAX_STEPS,
        coord_space: str = DEFAULT_COORD_SPACE,
        allow_slow_bash: bool = False,
        slow_max_tool_rounds: int = SLOW_MAX_TOOL_ROUNDS,
        slow_bash_timeout_s: float = SLOW_BASH_TIMEOUT_S,
        bash_cwd: str | Path | None = None,
    ):
        if cursor is not None:
            self.cursor = cursor
        elif executor is not None and hasattr(executor, 'cursor'):
            self.cursor = executor.cursor
        elif isinstance(executor, DryRunExecutor):
            self.cursor = NullCursorOverlay()
        else:
            self.cursor = VirtualCursorOverlay()
        self.coord_space = coord_space
        self.executor = executor or DesktopExecutor(cursor=self.cursor, coord_space=coord_space)
        self._custom_capture_fn = capture_fn
        self.capture_fn = capture_fn or (lambda seq: capture_screen(max_edge=1280, jpeg_quality=60, seq=seq))
        self.max_steps = max(1, int(max_steps))
        self.settle_ms = max(10, int(settle_ms))
        self.fast_burst_max_steps = max(1, int(fast_burst_max_steps))
        self.allow_slow_bash = bool(allow_slow_bash)
        self.system_prompt = build_gui_agent_system(allow_slow_bash=self.allow_slow_bash, coord_space=self.coord_space)
        self._ignore_esc_until = 0.0
        self.slow_max_tool_rounds = max(1, int(slow_max_tool_rounds))
        self.slow_bash_timeout_s = float(slow_bash_timeout_s)
        self.bash_cwd = bash_cwd
        self._task: asyncio.Task | None = None
        self._llm_task: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._steer_event = asyncio.Event()
        self._steering_queue: list[str] = []
        self._on_status = None
        self._seq = 0
        self.state = 'idle'
        self.goal = ''
        self.last_action = ''
        self.last_error = ''
        self.steps: list[dict] = []

    @property
    def running(self) -> bool:
        return self.state == 'running' and self._task is not None and not self._task.done()

    def status(self) -> dict:
        return {
            'state': self.state,
            'running': self.running,
            'goal': self.goal,
            'last_action': self.last_action,
            'last_error': self.last_error,
            'step_count': len(self.steps),
            'steps': self.steps[-8:],
            'permissions': check_permissions(),
        }

    async def stop(self) -> bool:
        was_running = self.running
        self._cancel.set()
        self._steer_event.clear()
        self._steering_queue.clear()
        if self._llm_task is not None and not self._llm_task.done():
            self._llm_task.cancel()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None
        self._llm_task = None
        self.cursor.hide()
        if was_running:
            self.state = 'cancelled'
            self.last_action = '已停止'
            log.info('skydive.cancelled goal=%r steps=%d', self.goal, len(self.steps))
        return was_running

    def steer(self, instruction: str) -> bool:
        """Full-duplex live steering: inject user's spoken correction without losing rolling context."""
        cleaned = re.sub(r'\s+', ' ', (instruction or '')).strip()[:500]
        if not self.running or not cleaned:
            return False
        if is_gui_steer_noise(cleaned):
            log.info('skydive.steer.ignore_noise goal=%r text=%r', self.goal, cleaned)
            return False
        self._steering_queue.append(cleaned)
        self._steer_event.set()
        self.last_action = f'收到纠偏：{cleaned[:24]}'
        self.cursor.badge(f'纠偏：{cleaned[:12]}', pulse=True)
        log.info('skydive.steer goal=%r instruction=%r', self.goal, cleaned)
        llm_task = self._llm_task
        if llm_task is not None and not llm_task.done():
            llm_task.cancel()
        return True

    def close(self):
        self.cursor.close()

    def start(self, ds, goal: str, *, on_say=None, on_status=None, max_steps: int | None = None) -> asyncio.Task:
        if self.running:
            self._cancel.set()
            if self._task is not None:
                self._task.cancel()
        self._cancel = asyncio.Event()
        self._steer_event = asyncio.Event()
        self._steering_queue = []
        self._llm_task = None
        self._on_status = on_status
        if max_steps is not None:
            self.max_steps = max(1, min(100, int(max_steps)))
        self.goal = (goal or '').strip()
        self.last_action = ''
        self.last_error = ''
        self.steps = []
        self.state = 'running'
        self._task = asyncio.create_task(self._run_loop(ds, self.goal, on_say=on_say, on_status=on_status))
        return self._task

    async def _emit_status(self, on_status):
        if on_status is not None:
            try:
                res = on_status(self.status())
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    async def _emit_say(self, on_say, text: str, motion: str = ''):
        if on_say is not None and text.strip():
            try:
                res = on_say(text.strip(), motion)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    def _user_esc_pressed(self) -> bool:
        if time.monotonic() < self._ignore_esc_until:
            return False
        return is_esc_pressed()

    async def _sleep_interruptible(self, seconds: float, *, break_on_steer: bool = True) -> bool:
        """Sleep up to `seconds`, returning False immediately if cancelled/Esc (or breaks early on steer)."""
        remain = max(0.0, float(seconds))
        while remain > 0:
            if self._cancel.is_set() or self._user_esc_pressed():
                return False
            if break_on_steer and self._steer_event.is_set():
                return True
            dt = min(0.04, remain)
            await asyncio.sleep(dt)
            remain -= dt
        return not (self._cancel.is_set() or self._user_esc_pressed())

    def _res_note(self, frame: ScreenFrame | None) -> str:
        if frame is None:
            return ''
        if self.coord_space == 'pixel':
            return f'Screenshot resolution: {frame.width}x{frame.height} pixels (X in 0..{frame.width}, Y in 0..{frame.height}).\n'
        return 'Coordinates: normalized 0..1000.\n'

    @staticmethod
    def _prune_memory_turns(memory_turns: list[dict], *, has_new_frame: bool) -> None:
        """MiniSkydive-style append-only batch prune: keep prefix 100% immutable until images exceed MAX_TASK_IMAGES.

        Only when attached images would exceed `MAX_TASK_IMAGES` (6), prune middle screenshots in one batch
        while keeping the pinned Step-1 initial screenshot (Before) and the most recent `KEEP_RECENT_IMAGES - 1`
        screenshots intact — maximizing KV-cache Prefix Hit across both FAST_ACTION and LOW_THINK_REFLECT.
        """
        img_indices = [i for i, t in enumerate(memory_turns) if t.get('image_b64')]
        if len(img_indices) + (1 if has_new_frame else 0) <= MAX_TASK_IMAGES:
            return
        keep: set[int] = set()
        if img_indices:
            keep.add(img_indices[0])  # Pin initial Step-1 Before screenshot
        recent_n = max(1, KEEP_RECENT_IMAGES - 1)
        keep.update(img_indices[-recent_n:])
        for idx in img_indices:
            if idx not in keep:
                memory_turns[idx]['image_b64'] = ''
                memory_turns[idx]['omitted'] = True

    @staticmethod
    def _build_messages(
        memory_turns: list[dict],
        user_text: str,
        frame: ScreenFrame | None,
    ) -> list[dict]:
        """Serialize strictly append-only shared multimodal memory for BOTH FAST_ACTION and LOW_THINK_REFLECT."""
        SkydiveRunner._prune_memory_turns(memory_turns, has_new_frame=(frame is not None))
        messages: list[dict] = []
        for turn in memory_turns:
            if turn.get('image_b64'):
                messages.append({
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': turn['user_text']},
                        {'type': 'image_url', 'image_url': {'url': f"data:image/jpeg;base64,{turn['image_b64']}", 'detail': 'high'}},
                    ],
                })
            else:
                prefix = '[Earlier screenshot omitted] ' if turn.get('omitted') else ''
                messages.append({'role': 'user', 'content': prefix + turn['user_text']})
            messages.append({'role': 'assistant', 'content': turn['assistant']})
        if frame is not None:
            b64 = base64.b64encode(frame.jpeg_bytes).decode('ascii')
            messages.append({
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': user_text},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'high'}},
                ],
            })
        else:
            messages.append({'role': 'user', 'content': user_text})
        return messages

    async def _call_llm(self, ds, memory_turns: list[dict], user_text: str, frame: ScreenFrame | None,
                        *, thinking: bool, max_tokens: int) -> str:
        t0 = time.monotonic()
        n_imgs = 1 if frame is not None else 0
        if hasattr(ds, 'complete_vision_messages'):
            messages = self._build_messages(memory_turns, user_text, frame)
            n_imgs = sum(
                1 for m in messages if isinstance(m.get('content'), list)
                for part in m['content'] if isinstance(part, dict) and part.get('type') == 'image_url'
            )
            coro = ds.complete_vision_messages(
                self.system_prompt,
                messages,
                max_tokens=max_tokens,
                thinking=thinking,
            )
        else:
            img = frame.jpeg_bytes if frame is not None else b''
            coro = ds.complete_vision_text(
                self.system_prompt,
                user_text,
                img,
                'image/jpeg',
                max_tokens=max_tokens,
            )
        self._llm_task = asyncio.create_task(coro)
        try:
            reply = await self._llm_task
            log.info('skydive.llm mode=%s ms=%d imgs=%d chars=%d',
                     'reflect' if thinking else 'fast', int((time.monotonic() - t0) * 1000), n_imgs, len(reply or ''))
            return reply
        finally:
            self._llm_task = None

    @staticmethod
    def _fallback_reflect_plan(raw_reply: str) -> str:
        text = (raw_reply or '').strip()
        if text.startswith('```'):
            text = re.sub(r'^```[a-zA-Z0-9_-]*\s*|\s*```$', '', text).strip()
        return text[:4000]

    async def _run_reflect_cycle(
        self,
        ds,
        *,
        goal: str,
        step_idx: int,
        memory_turns: list[dict],
        burst_results: list[GuiResult],
        post_frame: ScreenFrame | None,
        loop_note: str,
        on_status,
    ) -> ReflectionDecision:
        """Run MiniSkydive's `[MODE: LOW_THINK_REFLECT]` JSON verifier + safe `run_bash` tool loop."""
        executed_txt = '\n'.join(
            f'- {r.command.raw} -> {"ok" if r.ok else "error: " + (r.error or "unknown")}'
            for r in burst_results
        ) or '- (no commands executed)'
        full_history_lines = [
            f'#{s["step"]} {s["raw"]} ({"ok" if s.get("ok") else "err"})'
            for s in self.steps[-24:]
            if s.get('verb') not in ('say',)
        ]
        full_history_block = (
            'All actions executed so far in this task:\n' + ' | '.join(full_history_lines) + '\n'
            if len(full_history_lines) > len(burst_results)
            else ''
        )
        if post_frame is not None:
            if self.coord_space == 'pixel':
                frame_note = (
                    f'Post-action screenshot seq={post_frame.seq} ({post_frame.width}x{post_frame.height} px; '
                    f'use pixel coordinates X in 0..{post_frame.width}, Y in 0..{post_frame.height}).'
                )
            else:
                frame_note = (
                    f'Post-action screenshot seq={post_frame.seq} '
                    '(use normalized 0..1000 coordinates: 0 0 top-left, 1000 1000 bottom-right).'
                )
        else:
            frame_note = 'No new screenshot attached.'
        loop_block = f'\nWARNING: {loop_note}\n' if loop_note else '\n'
        bash_hint = 'You may invoke `run_bash <cmd>` in next_action_plan if shell/Python/file inspection is faster or more reliable than GUI clicks. ' if self.allow_slow_bash else ''
        coord_plan_hint = 'exact pixel coordinates' if self.coord_space == 'pixel' else 'exact normalized 0..1000 coordinates'
        reflect_prompt = (
            f'[MODE: LOW_THINK_REFLECT]\n'
            f'Goal: {goal}\n'
            f'Completed step: {step_idx}\n'
            f'Recent burst actions:\n{executed_txt}\n'
            f'{full_history_block}'
            f'{frame_note}'
            f'{loop_block}'
            'Compare the initial screenshot (before) with the latest screenshot (after) and the full action history above to verify whether the ENTIRE goal is truly achieved. '
            'If a requested edit or deletion has already taken effect (e.g. target item/row is gone and search finds no match), return task_completed=true instead of re-searching endlessly. '
            f'{bash_hint}'
            f'Otherwise write a clear ordered milestone plan in next_action_plan (with {coord_plan_hint} for the immediate next step). '
            'Keep thinking concise and return strict JSON ONLY with exact keys: task_completed, should_continue, next_action_plan.'
        )
        self.cursor.badge('AI 深度反思…', pulse=True)
        raw_reply = await self._call_llm(ds, memory_turns, reflect_prompt, post_frame, thinking=True, max_tokens=4096)
        post_b64 = base64.b64encode(post_frame.jpeg_bytes).decode('ascii') if post_frame is not None else ''
        if (raw_reply or '').strip():
            memory_turns.append({
                'user_text': reflect_prompt,
                'image_b64': post_b64,
                'assistant': raw_reply or '',
            })
        try:
            decision = parse_reflection_json(raw_reply)
        except Exception as exc:
            log.warning('skydive.reflect.bad_json step=%d err=%s raw=%r', step_idx, exc, (raw_reply or '')[:160])
            decision = ReflectionDecision(task_completed=False, should_continue=True, next_action_plan=self._fallback_reflect_plan(raw_reply))

        log.info('skydive.reflect step=%d completed=%s continue=%s plan=%r',
                 step_idx, decision.task_completed, decision.should_continue, decision.next_action_plan[:120])

        # Slow-model `run_bash` tool loop (strictly append-only)
        tool_rounds = 0
        while decision.should_continue and self.allow_slow_bash and tool_rounds < self.slow_max_tool_rounds:
            if self._cancel.is_set() or self._user_esc_pressed() or self._steer_event.is_set():
                break
            bash_cmd = parse_bash_directive(decision.next_action_plan)
            if not bash_cmd:
                break
            tool_rounds += 1
            self.last_action = f'run_bash {bash_cmd[:40]}'
            self.cursor.badge('AI 执行命令…', pulse=True)
            await self._emit_status(on_status)
            bash_res = await run_safe_bash(
                bash_cmd,
                cwd=self.bash_cwd,
                timeout_s=self.slow_bash_timeout_s,
            )
            log.info('skydive.bash step=%d round=%d exit=%d blocked=%s ms=%d cmd=%r',
                     step_idx, tool_rounds, bash_res.exit_code, bash_res.blocked, int(bash_res.elapsed_ms), bash_cmd[:120])
            self.steps.append({
                'step': step_idx,
                'verb': 'run_bash',
                'raw': f'run_bash {bash_cmd[:120]}',
                'ok': (not bash_res.blocked and not bash_res.timed_out and bash_res.exit_code == 0),
                'error': bash_res.block_reason if bash_res.blocked else (bash_res.stderr[:120] if bash_res.exit_code != 0 else ''),
            })
            bash_prompt = (
                f'[MODE: LOW_THINK_REFLECT]\n'
                f'Goal: {goal}\n'
                f'[BASH TOOL RESULT]\n'
                f'{bash_res.format_text()}\n'
                'Use the command result above to decide whether the goal is now complete, invoke another `run_bash ...`, '
                'or provide the next concrete action plan (or `say "..."` if the user needs the result). '
                'Return strict JSON ONLY with exact keys: task_completed, should_continue, next_action_plan.'
            )
            raw_reply = await self._call_llm(ds, memory_turns, bash_prompt, None, thinking=True, max_tokens=4096)
            if (raw_reply or '').strip():
                memory_turns.append({
                    'user_text': bash_prompt,
                    'image_b64': '',
                    'assistant': raw_reply or '',
                })
            try:
                decision = parse_reflection_json(raw_reply)
            except Exception as exc:
                log.warning('skydive.reflect_bash.bad_json step=%d round=%d err=%s', step_idx, tool_rounds, exc)
                decision = ReflectionDecision(task_completed=False, should_continue=True, next_action_plan=self._fallback_reflect_plan(raw_reply))
            log.info('skydive.reflect_bash step=%d round=%d completed=%s continue=%s plan=%r',
                     step_idx, tool_rounds, decision.task_completed, decision.should_continue, decision.next_action_plan[:120])
        return decision

    async def _run_loop(self, ds, goal: str, *, on_say=None, on_status=None):
        log.info('skydive.start goal=%r coord_space=%s', goal, self.coord_space)
        await self._emit_status(on_status)
        memory_turns: list[dict] = []
        burst_results: list[GuiResult] = []
        recent_signatures: list[str] = []
        any_gui_executed = False
        burst_steps = 0
        consecutive_waits = 0
        active_plan = ''
        pending_fast_frame: ScreenFrame | None = None
        pending_fast_summary = ''
        from_reflect = False
        spoken_summary = ''
        supports_dual_mode = hasattr(ds, 'complete_vision_messages')

        try:
            for step_idx in range(1, self.max_steps + 1):
                if self._cancel.is_set() or self._user_esc_pressed():
                    self.state = 'cancelled'
                    self.last_action = '已打断'
                    await self._emit_status(on_status)
                    if self._user_esc_pressed():
                        await self._emit_say(on_say, '好的，已停止操作。')
                    return
                if hasattr(ds, 'warm_tts'):
                    try:
                        ds.warm_tts()
                    except Exception:
                        pass

                # Pull any pending live voice steering before capturing/prompting
                steered_notes: list[str] = []
                if self._steering_queue:
                    steered_notes = list(self._steering_queue)
                    self._steering_queue.clear()
                    self._steer_event.clear()
                    recent_signatures.clear()
                    for note in steered_notes:
                        self.steps.append({'step': step_idx, 'verb': 'steer', 'raw': f'steer "{note}"', 'ok': True})
                    await self._emit_status(on_status)

                # Reuse post-action annotated frame when continuing seamlessly in the fast loop
                if pending_fast_frame is not None and not steered_notes:
                    frame = pending_fast_frame
                    pending_fast_frame = None
                else:
                    self._seq += 1
                    frame = await asyncio.to_thread(self.capture_fn, self._seq)
                    pending_fast_frame = None

                burst_steps += 1
                if step_idx == 1:
                    ox, oy, lw, lh = frame.bounds if frame.bounds is not None else get_macos_logical_bounds()
                    log.info('skydive.frame step=1 size=%dx%d bounds=(%.0f,%.0f,%.0f,%.0f)',
                             frame.width, frame.height, ox, oy, lw, lh)
                    self.cursor.badge('AI 观察中…', x=ox + lw * 0.5, y=oy + lh * 0.5, pulse=True)
                elif steered_notes:
                    self.cursor.badge(f'纠偏：{steered_notes[-1][:12]}', pulse=True)
                else:
                    self.cursor.badge('AI 思考中…', pulse=True)

                steer_block = ''
                if steered_notes:
                    steer_block = (
                        f'⚠️ USER LIVE VOICE CORRECTION (HIGHEST PRIORITY): {"; ".join(steered_notes)}\n'
                        'Immediately adjust your next action to follow the user correction.\n'
                    )
                esc_hint = 'or `escalate "reason"` if shell/file access is needed, ' if self.allow_slow_bash else ''
                if step_idx == 1:
                    fast_user_text = (
                        f'[MODE: FAST_ACTION]\n'
                        f'User goal: {goal}\n'
                        f'{self._res_note(frame)}'
                        f'{steer_block}'
                        f'Emit EXACTLY ONE executable GUI command ({esc_hint}'
                        'or `say "..."` + `done "..."` if already answerable from screen). No thinking or prose.'
                    )
                elif from_reflect:
                    plan_block = f'Slow Planner next_action_plan:\n{active_plan}\n' if active_plan else ''
                    fast_user_text = (
                        f'[MODE: FAST_ACTION]\n'
                        f'Goal: {goal}\n'
                        f'Step: {step_idx}/{self.max_steps}\n'
                        f'{self._res_note(frame)}'
                        f'{steer_block}'
                        f'{plan_block}'
                        'Execute step 1 of the plan now (EXACTLY ONE executable GUI command, or `say "..."` + `done`). No thinking or prose.'
                    )
                    from_reflect = False
                else:
                    prev_block = f'Previous step result: {pending_fast_summary}\n' if pending_fast_summary else ''
                    plan_block = f'Active plan: {active_plan}\n' if active_plan else ''
                    esc_tail = 'or `escalate "reason"`, ' if self.allow_slow_bash else ''
                    fast_user_text = (
                        f'[MODE: FAST_ACTION]\n'
                        f'Goal: {goal}\n'
                        f'Step: {step_idx}/{self.max_steps}\n'
                        f'{self._res_note(frame)}'
                        f'{prev_block}'
                        f'{plan_block}'
                        f'{steer_block}'
                        'Inspect the updated screenshot (and red crosshair if present) and emit EXACTLY ONE next GUI command '
                        f'({esc_tail}or `say "..."` + `done "..."` once visually verified). No thinking or prose.'
                    )
                pending_fast_summary = ''

                try:
                    reply = await self._call_llm(ds, memory_turns, fast_user_text, frame, thinking=False, max_tokens=220)
                except asyncio.CancelledError:
                    if not self._cancel.is_set() and self._steer_event.is_set():
                        log.info('skydive.steer.preempt_llm step=%d', step_idx)
                        burst_steps = max(0, burst_steps - 1)
                        continue
                    raise
                if self._cancel.is_set():
                    self.state = 'cancelled'
                    return
                if self._steer_event.is_set():
                    burst_steps = max(0, burst_steps - 1)
                    continue

                frame_b64 = base64.b64encode(frame.jpeg_bytes).decode('ascii')
                memory_turns.append({
                    'user_text': fast_user_text,
                    'image_b64': frame_b64,
                    'assistant': (reply or '').strip(),
                })

                cmds = [c for ln in (reply or '').splitlines() if (c := parse_gui_command(ln)) is not None]
                step_say = ''
                done_text: str | None = None
                escalate_reason: str | None = None
                gui_cmd: GuiCommand | None = None
                has_noop = False

                # Strict MiniSkydive 1-action-per-step parsing: take at most 1 executable GUI action
                for cmd in cmds:
                    if cmd.verb == 'say' and not step_say:
                        step_say = (cmd.args.get('text') or '').strip()
                    elif cmd.verb == 'done' and done_text is None:
                        done_text = (cmd.args.get('text') or '').strip() or '操作已完成'
                    elif cmd.verb == 'escalate' and escalate_reason is None:
                        escalate_reason = (cmd.args.get('reason') or '').strip() or 'needs slow planner'
                    elif cmd.verb == 'noop':
                        has_noop = True
                    elif gui_cmd is None:
                        gui_cmd = cmd

                step_results: list[GuiResult] = []
                if gui_cmd is not None:
                    if self._cancel.is_set() or self._user_esc_pressed():
                        self.state = 'cancelled'
                        self.last_action = '已打断'
                        await self._emit_status(on_status)
                        if self._user_esc_pressed():
                            await self._emit_say(on_say, '好的，已停止操作。')
                        return
                    self.last_action = gui_cmd.raw
                    await self._emit_status(on_status)
                    # 若 AI 自己发送了 Esc/Escape 键，短暂屏蔽 _user_esc_pressed，避免把自己的按键当成用户急停！
                    if gui_cmd.verb in ('press', 'hotkey') and any(k in ('esc', 'escape') for k in (gui_cmd.args.get('keys') or [])):
                        self._ignore_esc_until = time.monotonic() + 0.45
                    res = await self.executor.execute(gui_cmd, frame)
                    log.info('skydive.step step=%d mode=fast cmd=%r ok=%s ms=%d err=%s',
                             step_idx, gui_cmd.raw, res.ok, int(res.elapsed_ms), res.error)
                    self.steps.append({
                        'step': step_idx, 'verb': gui_cmd.verb, 'raw': gui_cmd.raw,
                        'ok': res.ok, 'error': res.error,
                    })
                    step_results.append(res)
                    burst_results.append(res)
                    if not res.ok and ('权限' in res.error or '不支持' in res.error):
                        self.last_error = res.error
                        self.state = 'error'
                        await self._emit_status(on_status)
                        await self._emit_say(on_say, f'操作桌面失败，{res.error}')
                        return
                elif escalate_reason is not None:
                    esc_cmd = GuiCommand(verb='escalate', args={'reason': escalate_reason}, raw=f'escalate "{escalate_reason}"')
                    step_results.append(GuiResult(command=esc_cmd, ok=True))
                    burst_results.append(step_results[-1])
                    self.steps.append({'step': step_idx, 'verb': 'escalate', 'raw': esc_cmd.raw, 'ok': True})
                    log.info('skydive.escalate step=%d reason=%r', step_idx, escalate_reason)

                if step_say:
                    spoken_summary = step_say
                    self.steps.append({'step': step_idx, 'verb': 'say', 'raw': f'say "{step_say}"', 'ok': True})

                had_gui_action = gui_cmd is not None
                is_pure_wait = had_gui_action and gui_cmd.verb == 'wait'
                fast_escalated = escalate_reason is not None
                fast_emitted_done = done_text is not None
                if had_gui_action:
                    any_gui_executed = True

                # Capture post-action screenshot + draw MiniSkydive's red crosshair marker
                post_frame: ScreenFrame | None = None
                marker_pt: tuple[int, int] | None = None
                if had_gui_action:
                    if not is_pure_wait and self.settle_ms > 0:
                        if not await self._sleep_interruptible(self.settle_ms / 1000.0):
                            self.state = 'cancelled'
                            self.last_action = '已打断'
                            await self._emit_status(on_status)
                            if self._user_esc_pressed():
                                await self._emit_say(on_say, '好的，已停止操作。')
                            return
                    self._seq += 1
                    post_frame = await asyncio.to_thread(self.capture_fn, self._seq)
                    if not is_pure_wait:
                        post_frame, marker_pt = annotate_pointer_marker(
                            post_frame, step_results, coord_space=self.coord_space,
                        )

                # Cycle detection (`_detect_cycle`, identical to MiniSkydive)
                if is_pure_wait:
                    consecutive_waits += 1
                    cycle_len = 0
                    repeated_same_action = consecutive_waits >= 6
                else:
                    consecutive_waits = 0
                    if had_gui_action:
                        sig = _step_cycle_signature(gui_cmd)
                        if sig:
                            recent_signatures.append(sig)
                            if len(recent_signatures) > 8:
                                recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    repeated_same_action = cycle_len > 0

                empty_stop = (not cmds) or (not had_gui_action and not fast_emitted_done and not fast_escalated and not step_say)
                had_error = any(not r.ok for r in burst_results)
                hit_burst_cap = (burst_steps >= self.fast_burst_max_steps) and not fast_emitted_done

                fast_stopped = (
                    empty_stop
                    or fast_emitted_done
                    or fast_escalated
                    or (not had_gui_action)
                    or had_error
                    or repeated_same_action
                    or hit_burst_cap
                    or (step_idx >= self.max_steps)
                )

                if not fast_stopped:
                    pending_fast_frame = post_frame
                    summary = '; '.join(
                        f'{r.command.raw} -> {"OK" if r.ok else f"ERR({r.error})"}' for r in step_results
                    )
                    if marker_pt is not None:
                        summary += f' (red crosshair marks exact landing point {marker_pt[0]}, {marker_pt[1]})'
                    pending_fast_summary = summary
                    await self._emit_status(on_status)
                    continue

                # Determine whether to invoke `[MODE: LOW_THINK_REFLECT]`
                needs_reflect = supports_dual_mode and (
                    any_gui_executed
                    or fast_escalated
                    or empty_stop
                    or has_noop
                    or had_error
                    or repeated_same_action
                    or hit_burst_cap
                )

                if not needs_reflect:
                    if fast_emitted_done:
                        self.steps.append({'step': step_idx, 'verb': 'done', 'raw': f'done "{done_text}"', 'ok': True})
                    self.state = 'done'
                    self.last_action = f'完成：{done_text or "已完成"}'
                    await self._emit_status(on_status)
                    await self._emit_say(on_say, spoken_summary or f'好了，{done_text or "已完成"}')
                    log.info('skydive.done goal=%r steps=%d summary=%r', goal, step_idx, done_text or '')
                    return

                # Build loop_note matching MiniSkydive's runtime.py
                if cycle_len > 0:
                    loop_note = (
                        f'Fast executor entered a {cycle_len}-step repeating loop '
                        f'({" -> ".join(recent_signatures[-cycle_len:])}). '
                        'Abandon this failing sequence and choose a completely different strategy toward the main goal.'
                    )
                elif consecutive_waits >= 6:
                    loop_note = f'Fast executor waited {consecutive_waits} consecutive steps without acting.'
                elif fast_escalated:
                    loop_note = f'Fast executor escalated to Slow Planner: {escalate_reason}'
                elif empty_stop or has_noop:
                    loop_note = 'Fast executor stopped without completing the request. Inspect the screen and guide the next step.'
                else:
                    loop_note = ''

                try:
                    decision = await self._run_reflect_cycle(
                        ds,
                        goal=goal,
                        step_idx=step_idx,
                        memory_turns=memory_turns,
                        burst_results=burst_results,
                        post_frame=post_frame or frame,
                        loop_note=loop_note,
                        on_status=on_status,
                    )
                except asyncio.CancelledError:
                    if not self._cancel.is_set() and self._steer_event.is_set():
                        log.info('skydive.steer.preempt_reflect step=%d', step_idx)
                        burst_results = []
                        burst_steps = 0
                        recent_signatures.clear()
                        continue
                    raise

                burst_results = []
                burst_steps = 0
                recent_signatures.clear()
                consecutive_waits = 0
                from_reflect = True

                if decision.task_completed:
                    plan_txt = (decision.next_action_plan or '').strip()
                    if plan_txt:
                        first_cmd = parse_gui_command(plan_txt.splitlines()[0])
                        if first_cmd is not None and first_cmd.verb == 'say' and first_cmd.args.get('text'):
                            spoken_summary = str(first_cmd.args['text']).strip()
                    final_summary = done_text or '已完成'
                    self.steps.append({'step': step_idx, 'verb': 'done', 'raw': f'done "{final_summary}"', 'ok': True})
                    self.state = 'done'
                    self.last_action = f'完成：{final_summary}'
                    await self._emit_status(on_status)
                    await self._emit_say(on_say, spoken_summary or f'好了，{final_summary}')
                    log.info('skydive.done goal=%r steps=%d verified=True', goal, step_idx)
                    return

                if not decision.should_continue:
                    blocker = decision.next_action_plan or '需要你确认一下'
                    self.state = 'done'
                    self.last_action = f'已暂停：{blocker[:40]}'
                    await self._emit_status(on_status)
                    await self._emit_say(on_say, spoken_summary or blocker[:40])
                    log.info('skydive.paused goal=%r steps=%d reason=%r', goal, step_idx, blocker[:80])
                    return

                active_plan = decision.next_action_plan
                await self._emit_status(on_status)

            self.state = 'done'
            self.last_action = '已达最大步数'
            await self._emit_status(on_status)
            await self._emit_say(on_say, spoken_summary or '桌面操作已经执行到步数上限，你可以看下当前画面。')
        except asyncio.CancelledError:
            self.state = 'cancelled'
            await self._emit_status(on_status)
            raise
        except Exception as exc:
            self.state = 'error'
            self.last_error = str(exc)
            log.warning('skydive.error goal=%r err=%r', goal, exc)
            await self._emit_status(on_status)
            await self._emit_say(on_say, f'操作桌面时出错了：{str(exc)[:60]}')
        finally:
            self.cursor.hide()
