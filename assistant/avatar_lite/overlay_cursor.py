"""Native macOS click-through virtual AI cursor overlay (inspired by MiniSkydive).

Runs a lightweight borderless transparent AppKit NSWindow in a dedicated accessory
subprocess (no Dock icon, never steals focus, 100% click-through, hidden from
screen capture by default via NSWindowSharingNone so vision grounding stays clean).

Parent process communicates via non-blocking JSON lines on stdin:
  {"cmd": "move", "x": 710, "y": 405, "label": "AI 移动"}
  {"cmd": "click", "x": 710, "y": 405, "button": "left", "double": false, "label": "AI 点击"}
  {"cmd": "drag", "x1": 400, "y1": 300, "x2": 700, "y2": 300, "duration": 0.18, "label": "AI 拖拽"}
  {"cmd": "scroll", "x": 710, "y": 405, "dy": 200, "label": "AI 滚屏"}
  {"cmd": "badge", "label": "AI 输入中", "pulse": true}
  {"cmd": "hide"}
  {"cmd": "quit"}
"""

import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time


log = logging.getLogger(__name__)

# Local window geometry (in macOS points); pointer tip sits at (TIP_X, TIP_Y)
WIN_W = 280.0
WIN_H = 112.0
TIP_X = 44.0
TIP_Y = 44.0


def quartz_to_cocoa_origin(qx: float, qy: float, main_height: float,
                           win_h: float = WIN_H, tip_x: float = TIP_X, tip_y: float = TIP_Y) -> tuple[float, float]:
    """Convert global Quartz top-left point (qx, qy) to AppKit bottom-left window origin
    so the local flipped-view pointer tip (tip_x, tip_y) lands on (qx, qy)."""
    cocoa_x = float(qx) - tip_x
    # In a flipped view of height win_h, local y=tip_y sits at (win_h - tip_y) above window bottom.
    # Global Cocoa y of (qx, qy) is (main_height - qy).
    cocoa_y = (float(main_height) - float(qy)) - (win_h - tip_y)
    return (cocoa_x, cocoa_y)


class NullCursorOverlay:
    """No-op virtual cursor used in dry-run tests and non-macOS platforms."""

    enabled = False

    def move(self, x: float, y: float, label: str = ''): pass
    def click(self, x: float, y: float, *, button: str = 'left', double: bool = False, label: str = ''): pass
    def drag(self, x1: float, y1: float, x2: float, y2: float, *, duration: float = 0.18, label: str = 'AI 拖拽'): pass
    def scroll(self, x: float, y: float, *, dy: int = 0, label: str = ''): pass
    def badge(self, label: str, *, x: float | None = None, y: float | None = None, pulse: bool = False): pass
    def hide(self): pass
    def close(self): pass


class VirtualCursorOverlay:
    """Parent-side non-blocking controller for the macOS AppKit overlay subprocess."""

    def __init__(self, *, enabled: bool | None = None, python_bin: str | None = None):
        env_flag = os.getenv('SKYDIVE_VIRTUAL_CURSOR', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        self.enabled = (sys.platform == 'darwin' and env_flag) if enabled is None else bool(enabled)
        self._python = python_bin or sys.executable
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._failed = False

    def _ensure_started(self) -> bool:
        if not self.enabled or self._failed:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            self._proc = subprocess.Popen(
                [self._python, '-m', 'avatar_lite.overlay_cursor'],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=1,
                text=True,
                close_fds=True,
            )
            proc = self._proc

            def _drain_stderr():
                try:
                    if proc.stderr is None:
                        return
                    for line in proc.stderr:
                        txt = line.strip()
                        if txt:
                            log.warning('overlay_cursor.stderr %s', txt[:300])
                except Exception:
                    pass

            threading.Thread(target=_drain_stderr, daemon=True).start()
            return True
        except Exception as exc:
            log.warning('overlay_cursor.spawn_failed err=%r', exc)
            self._failed = True
            self._proc = None
            return False

    def send(self, payload: dict) -> bool:
        if not self.enabled or self._failed:
            return False
        with self._lock:
            if not self._ensure_started():
                return False
            proc = self._proc
            if proc is None or proc.stdin is None:
                return False
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
                proc.stdin.flush()
                return True
            except Exception as exc:
                log.debug('overlay_cursor.send_failed err=%r', exc)
                try:
                    proc.terminate()
                except Exception:
                    pass
                self._proc = None
                return False

    def move(self, x: float, y: float, label: str = ''):
        self.send({'cmd': 'move', 'x': round(float(x), 1), 'y': round(float(y), 1), 'label': label})

    def click(self, x: float, y: float, *, button: str = 'left', double: bool = False, label: str = ''):
        tag = label or ('AI 双击' if double else ('AI 右键' if button == 'right' else 'AI 点击'))
        self.send({
            'cmd': 'click',
            'x': round(float(x), 1),
            'y': round(float(y), 1),
            'button': button,
            'double': bool(double),
            'label': tag,
        })

    def drag(self, x1: float, y1: float, x2: float, y2: float, *, duration: float = 0.18, label: str = 'AI 拖拽'):
        self.send({
            'cmd': 'drag',
            'x1': round(float(x1), 1),
            'y1': round(float(y1), 1),
            'x2': round(float(x2), 1),
            'y2': round(float(y2), 1),
            'duration': max(0.08, float(duration)),
            'label': label,
        })

    def scroll(self, x: float, y: float, *, dy: int = 0, label: str = ''):
        tag = label or ('AI 向下滚' if dy > 0 else ('AI 向上滚' if dy < 0 else 'AI 滚屏'))
        self.send({'cmd': 'scroll', 'x': round(float(x), 1), 'y': round(float(y), 1), 'dy': int(dy), 'label': tag})

    def badge(self, label: str, *, x: float | None = None, y: float | None = None, pulse: bool = False):
        payload = {'cmd': 'badge', 'label': str(label or '')[:24], 'pulse': bool(pulse)}
        if x is not None and y is not None:
            payload['x'] = round(float(x), 1)
            payload['y'] = round(float(y), 1)
        self.send(payload)

    def hide(self):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
        self.send({'cmd': 'hide'})

    def close(self):
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.2)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _run_macos_overlay_main():
    """Dedicated macOS AppKit main-thread loop rendering the floating AI virtual cursor."""
    import AppKit
    import Foundation
    import Quartz
    import objc

    main_bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    main_h = float(main_bounds.size.height)
    main_w = float(main_bounds.size.width)

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    cmd_queue: queue.Queue = queue.Queue()
    eof_flag = threading.Event()

    def _stdin_reader():
        try:
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        cmd_queue.put(item)
                        if item.get('cmd') == 'quit':
                            break
                except Exception:
                    continue
        finally:
            eof_flag.set()

    threading.Thread(target=_stdin_reader, daemon=True).start()

    state = {
        'visible': False,
        'alpha': 0.0,
        'target_alpha': 0.0,
        'x': main_w * 0.5,
        'y': main_h * 0.5,
        'from_x': main_w * 0.5,
        'from_y': main_h * 0.5,
        'to_x': main_w * 0.5,
        'to_y': main_h * 0.5,
        'move_t0': 0.0,
        'move_dur': 0.0,
        'label': '',
        'pulse': False,
        'accent': (0.22, 0.74, 0.97),  # sky cyan
        'ripples': [],                  # list of (start_t, duration, rgb)
        'last_activity': 0.0,
    }

    class VirtualCursorView(AppKit.NSView):
        def isFlipped(self):
            return True

        def drawRect_(self, rect):
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFill(rect)

            alpha = state['alpha']
            if alpha <= 0.01:
                return
            now = time.monotonic()
            r, g, b = state['accent']

            # 1) Expanding click ripples centered at pointer tip
            alive = []
            for start_t, dur, rgb in state['ripples']:
                p = (now - start_t) / max(0.05, dur)
                if p < 1.0:
                    alive.append((start_t, dur, rgb))
                    if p >= 0.0:
                        eased = 1.0 - (1.0 - p) ** 3
                        radius = 6.0 + 30.0 * eased
                        ring_alpha = (1.0 - p) * 0.85 * alpha
                        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                            rgb[0], rgb[1], rgb[2], ring_alpha * 0.22,
                        ).setFill()
                        fill_rect = Foundation.NSMakeRect(TIP_X - radius, TIP_Y - radius, radius * 2, radius * 2)
                        oval = AppKit.NSBezierPath.bezierPathWithOvalInRect_(fill_rect)
                        oval.fill()
                        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                            rgb[0], rgb[1], rgb[2], ring_alpha,
                        ).setStroke()
                        oval.setLineWidth_(2.4 * (1.0 - 0.35 * p))
                        oval.stroke()
            state['ripples'] = alive

            # 2) Subtle breathing aura around pointer tip (stronger when pulsing/thinking)
            pulse_wave = 0.5 + 0.5 * math.sin(now * 5.2) if state['pulse'] else 0.35
            glow_r = 10.0 + (6.0 * pulse_wave if state['pulse'] else 2.5)
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                r, g, b, (0.28 if state['pulse'] else 0.18) * alpha,
            ).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(TIP_X - glow_r, TIP_Y - glow_r, glow_r * 2, glow_r * 2),
            ).fill()

            # 3) Sleek glowing AI arrow cursor anchored at (TIP_X, TIP_Y)
            arrow = AppKit.NSBezierPath.bezierPath()
            arrow.moveToPoint_((TIP_X, TIP_Y))
            arrow.lineToPoint_((TIP_X, TIP_Y + 23.0))
            arrow.lineToPoint_((TIP_X + 6.4, TIP_Y + 17.6))
            arrow.lineToPoint_((TIP_X + 11.2, TIP_Y + 26.8))
            arrow.lineToPoint_((TIP_X + 14.8, TIP_Y + 25.0))
            arrow.lineToPoint_((TIP_X + 10.0, TIP_Y + 15.8))
            arrow.lineToPoint_((TIP_X + 17.8, TIP_Y + 15.2))
            arrow.closePath()
            arrow.setLineJoinStyle_(AppKit.NSRoundLineJoinStyle)

            # Soft shadow behind cursor
            shadow = AppKit.NSShadow.alloc().init()
            shadow.setShadowOffset_((0.0, -2.0))
            shadow.setShadowBlurRadius_(5.0)
            shadow.setShadowColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.0, 0.45 * alpha))
            AppKit.NSGraphicsContext.saveGraphicsState()
            shadow.set()
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 0.96 * alpha).setFill()
            arrow.fill()
            AppKit.NSGraphicsContext.restoreGraphicsState()

            AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.96 * alpha).setStroke()
            arrow.setLineWidth_(1.8)
            arrow.stroke()

            # 4) Compact translucent dark glass pill label beside cursor
            label = state['label']
            if label:
                font = AppKit.NSFont.systemFontOfSize_weight_(12.0, AppKit.NSFontWeightSemibold)
                attrs = {
                    AppKit.NSFontAttributeName: font,
                    AppKit.NSForegroundColorAttributeName: AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.96 * alpha),
                }
                ns_text = Foundation.NSString.stringWithString_(label)
                text_sz = ns_text.sizeWithAttributes_(attrs)
                pad_x = 10.0
                dot_space = 13.0
                pill_w = min(WIN_W - (TIP_X + 26.0), text_sz.width + pad_x * 2 + dot_space)
                pill_h = 24.0
                px = TIP_X + 20.0
                py = TIP_Y + 10.0
                pill_rect = Foundation.NSMakeRect(px, py, pill_w, pill_h)
                pill = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(pill_rect, pill_h / 2.0, pill_h / 2.0)

                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.05, 0.07, 0.14, 0.84 * alpha).setFill()
                pill.fill()
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 0.65 * alpha).setStroke()
                pill.setLineWidth_(1.1)
                pill.stroke()

                # Glowing status dot inside pill
                dot_r = 3.5
                dot_x = px + pad_x
                dot_y = py + (pill_h - dot_r * 2) / 2.0
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(
                    r, g, b, (0.65 + 0.35 * pulse_wave) * alpha,
                ).setFill()
                AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                    Foundation.NSMakeRect(dot_x, dot_y, dot_r * 2, dot_r * 2),
                ).fill()

                text_pt = Foundation.NSMakePoint(px + pad_x + dot_space, py + (pill_h - text_sz.height) / 2.0 - 0.5)
                ns_text.drawAtPoint_withAttributes_(text_pt, attrs)

    init_ox, init_oy = quartz_to_cocoa_origin(state['x'], state['y'], main_h)
    frame = Foundation.NSMakeRect(init_ox, init_oy, WIN_W, WIN_H)
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        frame,
        AppKit.NSWindowStyleMaskBorderless,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    window.setOpaque_(False)
    window.setBackgroundColor_(AppKit.NSColor.clearColor())
    window.setHasShadow_(False)
    window.setIgnoresMouseEvents_(True)
    window.setHidesOnDeactivate_(False)
    window.setLevel_(AppKit.NSScreenSaverWindowLevel)
    window.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorIgnoresCycle
    )
    capture_visible = os.getenv('SKYDIVE_CURSOR_CAPTURE_VISIBLE', '0').strip().lower() in ('1', 'true', 'yes', 'on')
    if not capture_visible and hasattr(window, 'setSharingType_'):
        try:
            window.setSharingType_(AppKit.NSWindowSharingNone)
        except Exception:
            pass

    view = VirtualCursorView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, WIN_W, WIN_H))
    window.setContentView_(view)

    def _begin_glide(tx: float, ty: float, dur: float, now: float):
        if not state['visible'] or state['alpha'] < 0.05:
            state['x'] = state['from_x'] = state['to_x'] = tx
            state['y'] = state['from_y'] = state['to_y'] = ty
            state['move_dur'] = 0.0
        else:
            state['from_x'] = state['x']
            state['from_y'] = state['y']
            state['to_x'] = tx
            state['to_y'] = ty
            state['move_t0'] = now
            state['move_dur'] = max(0.04, dur)

    class Ticker(Foundation.NSObject):
        def tick_(self, _timer):
            nonlocal main_h
            try:
                now = time.monotonic()
                dirty = False

                while True:
                    try:
                        item = cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    cmd = str(item.get('cmd') or '').lower()
                    if cmd == 'quit':
                        app.terminate_(None)
                        return
                    if cmd == 'hide':
                        state['target_alpha'] = 0.0
                        state['pulse'] = False
                        dirty = True
                        continue

                    state['last_activity'] = now
                    state['target_alpha'] = 1.0
                    if not state['visible']:
                        try:
                            main_h = float(Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size.height)
                        except Exception:
                            pass
                        state['visible'] = True
                        window.orderFrontRegardless()
                    dirty = True

                    if cmd == 'move':
                        tx, ty = float(item.get('x', state['x'])), float(item.get('y', state['y']))
                        _begin_glide(tx, ty, 0.14, now)
                        state['accent'] = (0.22, 0.74, 0.97)
                        state['pulse'] = False
                        if 'label' in item:
                            state['label'] = str(item.get('label') or '')
                    elif cmd == 'click':
                        tx, ty = float(item.get('x', state['x'])), float(item.get('y', state['y']))
                        btn = str(item.get('button') or 'left').lower()
                        dbl = bool(item.get('double'))
                        rgb = (0.98, 0.65, 0.18) if btn == 'right' else (0.22, 0.74, 0.97)
                        state['accent'] = rgb
                        state['pulse'] = False
                        state['label'] = str(item.get('label') or 'AI 点击')
                        _begin_glide(tx, ty, 0.12, now)
                        state['ripples'].append((now, 0.45, rgb))
                        if dbl:
                            state['ripples'].append((now + 0.12, 0.45, rgb))
                    elif cmd == 'drag':
                        x1, y1 = float(item.get('x1', state['x'])), float(item.get('y1', state['y']))
                        x2, y2 = float(item.get('x2', x1)), float(item.get('y2', y1))
                        dur = float(item.get('duration', 0.22))
                        state['accent'] = (0.55, 0.48, 0.99)
                        state['pulse'] = True
                        state['label'] = str(item.get('label') or 'AI 拖拽')
                        state['x'] = state['from_x'] = x1
                        state['y'] = state['from_y'] = y1
                        state['to_x'], state['to_y'] = x2, y2
                        state['move_t0'] = now
                        state['move_dur'] = max(0.1, dur)
                        state['ripples'].append((now, 0.4, state['accent']))
                    elif cmd == 'scroll':
                        tx, ty = float(item.get('x', state['x'])), float(item.get('y', state['y']))
                        state['accent'] = (0.20, 0.83, 0.60)
                        state['pulse'] = False
                        state['label'] = str(item.get('label') or 'AI 滚屏')
                        _begin_glide(tx, ty, 0.12, now)
                        state['ripples'].append((now, 0.35, state['accent']))
                    elif cmd == 'badge':
                        state['label'] = str(item.get('label') or '')
                        state['pulse'] = bool(item.get('pulse'))
                        state['accent'] = (0.68, 0.50, 0.99) if state['pulse'] else (0.22, 0.74, 0.97)
                        if 'x' in item and 'y' in item:
                            _begin_glide(float(item['x']), float(item['y']), 0.14, now)

                if eof_flag.is_set():
                    app.terminate_(None)
                    return

                # Auto-fade safety net: keep visible up to 45s while pulsing (slow thinking / reflection), 15s otherwise
                idle_timeout = 45.0 if state['pulse'] else 15.0
                if state['visible'] and state['target_alpha'] > 0 and (now - state['last_activity']) > idle_timeout:
                    state['target_alpha'] = 0.0
                    state['pulse'] = False

                # Smooth glide interpolation (cubic ease-out)
                if state['move_dur'] > 0:
                    p = min(1.0, (now - state['move_t0']) / state['move_dur'])
                    eased = 1.0 - (1.0 - p) ** 3
                    state['x'] = state['from_x'] + (state['to_x'] - state['from_x']) * eased
                    state['y'] = state['from_y'] + (state['to_y'] - state['from_y']) * eased
                    if p >= 1.0:
                        state['move_dur'] = 0.0
                    dirty = True

                # Smooth fade in / out
                if abs(state['alpha'] - state['target_alpha']) > 0.005:
                    step = 0.16 if state['target_alpha'] > state['alpha'] else 0.09
                    if state['target_alpha'] > state['alpha']:
                        state['alpha'] = min(state['target_alpha'], state['alpha'] + step)
                    else:
                        state['alpha'] = max(state['target_alpha'], state['alpha'] - step)
                    dirty = True
                elif state['target_alpha'] <= 0.0 and state['visible']:
                    state['alpha'] = 0.0
                    state['visible'] = False
                    state['ripples'].clear()
                    window.orderOut_(None)
                    return

                if state['visible'] and (dirty or state['ripples'] or state['pulse']):
                    ox, oy = quartz_to_cocoa_origin(state['x'], state['y'], main_h)
                    window.setFrameOrigin_((ox, oy))
                    view.setNeedsDisplay_(True)
            except Exception as exc:
                try:
                    sys.stderr.write(f'tick error: {exc!r}\n')
                    sys.stderr.flush()
                except Exception:
                    pass

    ticker = Ticker.alloc().init()
    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        1.0 / 60.0, ticker, objc.selector(ticker.tick_, signature=b'v@:@'), None, True,
    )
    app.run()


if __name__ == '__main__':
    _run_macos_overlay_main()
