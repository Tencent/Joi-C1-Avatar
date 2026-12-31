import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import secrets
import stat
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from websockets.asyncio.client import connect

from .audio_only import AudioOnlySession
from .computer_use import (
    SkydiveRunner, capture_screen, check_permissions, is_gui_steer_noise, is_gui_stop_command,
)
from .deepseek import DeepSeek
from .dialog import Dialog
from .dsh_bridge import DshAvatar, GUI_USE_MOTION_STEPS
from .front_desk import FrontDesk
from .h3_prompt import build_prompt, with_super_resolution
from .h3_session import H3Session, MAX_MEDIA_BYTES
from .local_asr import LocalSenseVoiceASR
from .memory import MemoryManager
from .settings import SettingsStore
from .tasks import DSH, PREVIEW, Store
from .voice import Endpoint, Silero


log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent.parent / 'web'
COOKIE = 'avatar_owner'
DEEPSEEK_KEY_FILE = Path(
    os.getenv('DEEPSEEK_API_KEY_FILE') or (Path.home() / '.deepseek_api_key')
).expanduser()

# Local development/configuration can live in a .env beside the repository
# root. Real environment variables always win over the file.
load_dotenv(WEB.parent / '.env', override=False)


def load_deepseek_key_with_source():
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        fd = os.open(DEEPSEEK_KEY_FILE, flags)
    except FileNotFoundError:
        return os.getenv('DEEPSEEK_API_KEY', '').strip(), False
    with os.fdopen(fd, encoding='utf-8') as secret:
        info = os.fstat(secret.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'{DEEPSEEK_KEY_FILE} 必须是普通文件')
        if hasattr(os, 'geteuid') and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise ValueError(f'{DEEPSEEK_KEY_FILE} 必须是服务运行用户持有的私有普通文件（chmod 600）')
        key = secret.read().strip()
        if not key:
            raise ValueError(f'{DEEPSEEK_KEY_FILE} 为空')
        return key, True


def load_deepseek_key():
    key, _ = load_deepseek_key_with_source()
    return key


def identity(request):
    owner = request.cookies.get(COOKIE, '')
    if re.fullmatch(r'[A-Za-z0-9_-]{43}', owner):
        return owner
    return None


def check_origin(request):
    scheme = 'https' if request.url.scheme in ('https', 'wss') else 'http'
    expected = os.getenv('AVATAR_ORIGIN') or f'{scheme}://{request.url.netloc}'
    return request.headers.get('origin') == expected


def bridge_origin_allowed(origin):
    """The DSH overlay connects from its own origin (a loopback Web server or desktop scheme)."""
    if not origin:
        return True
    normalized = origin.rstrip('/')
    if re.fullmatch(r'https?://(localhost|127\.0\.0\.1)(:\d+)?', normalized):
        return True
    if normalized.startswith('dsh-app://') or normalized == 'file://':
        return True
    configured = os.getenv('AVATAR_ORIGIN')
    return bool(configured) and normalized == configured.rstrip('/')


def api_owner(request, *, write=False):
    if (write and not check_origin(request)) or not (owner := identity(request)):
        raise HTTPException(403, '需要由当前 Avatar 页面访问')
    return owner


class MemoryText(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


def setup_logging(data_dir):
    """将 avatar_lite 结构化运行日志落盘到 <data_dir>/avatar.log（可用 AVATAR_LOG_FILE 指定路径或设 off 关闭）。"""
    configured = os.getenv('AVATAR_LOG_FILE')
    if configured is not None and configured.strip().lower() in ('', 'off', 'none', '0'):
        return None
    target = Path(configured).expanduser().resolve() if configured else (Path(data_dir).resolve() / 'avatar.log')
    target.parent.mkdir(parents=True, exist_ok=True)
    pkg = logging.getLogger('avatar_lite')
    pkg.setLevel(logging.INFO)
    for existing in list(pkg.handlers):
        if getattr(existing, '_avatar_log_path', None) == target:
            pkg.removeHandler(existing)
            existing.close()
    handler = RotatingFileHandler(target, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
    handler.setFormatter(logging.Formatter(
        '%(asctime)s.%(msecs)03d %(levelname)s %(name)s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    ))
    handler._avatar_log_path = target
    pkg.addHandler(handler)
    return handler


_SCREEN_VISION_RE = re.compile(
    r'(屏|画面|窗口|桌面|界面|页面|这里|这儿|这个|那个|这边|那边|上面|下面|左边|右边|左上|右上|左下|右下|中间|'
    r'按钮|图标|弹窗|报错|错误|警告|提示|显示|看到|看见|截图|截屏|看看|看一下|帮我看|写的|画的|图里|图中|这张|'
    r'点击|单击|双击|右键|点一下|点开|点掉|拖动|拖拽|滑动|滚动|输入|打字|打开|关闭|关掉|最小化|最大化|全屏|'
    r'切换|移到|移动|拖到|保存|发送|浏览器|微信|钉钉|飞书|终端|编辑器|标签页|菜单|设置|文件夹|'
    r'\b(?:screen|window|desktop|click|open|close|error|button|this|that|look at|what is|tab|app|scroll|'
    r'type|maximize|minimize|move|vscode|chrome|safari|finder|cursor|terminal|screenshot)\b)',
    re.IGNORECASE,
)


def needs_screen_frame(text: str, *, exec_mode: str = 'auto') -> bool:
    """Only attach a desktop screenshot when the turn likely depends on screen content or GUI control."""
    if exec_mode == 'gui':
        return True
    cleaned = (text or '').strip()
    if not cleaned:
        return False
    return bool(_SCREEN_VISION_RE.search(cleaned))


def create_app(*, make_h3=None, ds=None, vad_factory=None, runner=None, data_dir=None, memory=None,
               local_asr=None, skydive=None):
    key = load_deepseek_key()
    model = os.getenv('DEEPSEEK_MODEL', 'deepseek-flash')
    voice = os.getenv('DEEPSEEK_VOICE', 'stella')
    persona = os.getenv('AVATAR_PERSONA', '')
    if voice not in ('stella', 'tide'):
        raise ValueError('DEEPSEEK_VOICE 只接受 stella 或 tide')
    configured_runner = runner
    if runner is None and key and os.getenv('DSH_BIN'):
        configured_runner = DSH(key, os.environ['DSH_BIN'], model)
    busy = asyncio.Lock()

    class SessionSlot:
        """Wait briefly for a just-closed avatar session before reporting busy."""

        def __init__(self, timeout=6):
            self.timeout = timeout
            self.acquired = False

        async def __aenter__(self):
            try:
                await asyncio.wait_for(busy.acquire(), self.timeout)
                self.acquired = True
            except asyncio.TimeoutError:
                self.acquired = False
            return self.acquired

        async def __aexit__(self, exc_type, exc, tb):
            if self.acquired:
                busy.release()

    @asynccontextmanager
    async def lifespan(app):
        resolved_dir = data_dir or os.getenv('AVATAR_DATA_DIR', '.joi-data')
        log_handler = setup_logging(resolved_dir)
        settings = SettingsStore(resolved_dir, host_key_loader=load_deepseek_key_with_source)
        app.state.settings = settings
        eff_key, _ = settings.effective_key()
        eff_voice = settings.effective_voice()
        eff_persona = settings.effective_persona()
        api = ds or (DeepSeek(eff_key, model=model, voice=eff_voice) if eff_key else None)
        vad_path = os.getenv('SILERO_ONNX_PATH', '').strip()
        if not vad_path:
            default_vad = WEB.parent / 'models' / 'silero_vad.onnx'
            if default_vad.is_file():
                vad_path = str(default_vad)
        runtime = Silero.load(vad_path) if vad_factory is None and vad_path else None
        mem = memory if memory is not None else MemoryManager(resolved_dir, api_key=eff_key, model=model, enabled=(ds is None))
        mem.start()
        asr_mode = settings.effective_asr_mode()
        local_asr_enabled = (ds is None) and asr_mode in ('auto', 'local') and os.getenv('LOCAL_ASR_ENABLED', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        asr_engine = local_asr if local_asr is not None else LocalSenseVoiceASR(enabled=local_asr_enabled)
        if asr_engine is not None and asr_mode in ('auto', 'local'):
            asr_engine.start()
        skydive_engine = skydive if skydive is not None else SkydiveRunner()
        app.state.ds = api
        app.state.memory = mem
        app.state.local_asr = asr_engine
        app.state.skydive = skydive_engine
        app.state.active_dsh_bridge = None
        app.state.pre_captured_screen = None
        app.state.pre_capture_task = None
        app.state.front_desk = FrontDesk(api, eff_persona, memory=mem) if api is not None else None
        app.state.vad = vad_factory or ((lambda: Silero(runtime)) if runtime else None)
        active_runner = configured_runner
        if active_runner is None and eff_key and os.getenv('DSH_BIN'):
            active_runner = DSH(eff_key, os.environ['DSH_BIN'], model)
        app.state.store = Store(resolved_dir, active_runner)
        app.state.store.pump()
        log.info('app.start model=%s voice=%s data_dir=%s mem0=%s local_asr=%s',
                 model, eff_voice, resolved_dir, mem.status, asr_engine.status if asr_engine else 'disabled')
        if ds is None and api is not None and hasattr(api, 'prewarm'):
            api.prewarm()
        try:
            yield
        finally:
            await app.state.store.close()
            live_sky = getattr(app.state, 'skydive', None)
            if live_sky is not None:
                with suppress(Exception):
                    await live_sky.stop()
                if hasattr(live_sky, 'close'):
                    with suppress(Exception):
                        live_sky.close()
            live_asr = getattr(app.state, 'local_asr', None)
            if live_asr is not None and live_asr is not local_asr:
                with suppress(Exception):
                    await live_asr.close()
            live_mem = getattr(app.state, 'memory', None)
            if live_mem is not None and live_mem is not memory:
                await live_mem.close()
            live_api = getattr(app.state, 'ds', None)
            if live_api is not None and live_api is not ds:
                if hasattr(live_api, 'aclose'):
                    await live_api.aclose()
                else:
                    await live_api.http.aclose()
            if log_handler is not None:
                logging.getLogger('avatar_lite').removeHandler(log_handler)
                log_handler.close()

    async def reload_ai_clients():
        settings = app.state.settings
        eff_key, _ = settings.effective_key()
        eff_voice = settings.effective_voice()
        eff_persona = settings.effective_persona()
        if ds is not None:
            app.state.front_desk = FrontDesk(ds, eff_persona, memory=getattr(app.state, 'memory', None))
            return
        old = getattr(app.state, 'ds', None)
        new_api = DeepSeek(eff_key, model=model, voice=eff_voice) if eff_key else None
        app.state.ds = new_api
        old_mem = getattr(app.state, 'memory', None)
        if memory is None and (old_mem is None or old_mem.api_key != eff_key):
            new_mem = MemoryManager(settings.root, api_key=eff_key, model=model)
            new_mem.start()
            app.state.memory = new_mem
            if old_mem is not None:
                with suppress(Exception):
                    await old_mem.close()
        app.state.front_desk = FrontDesk(new_api, eff_persona, memory=getattr(app.state, 'memory', None)) if new_api is not None else None
        if old is not None:
            with suppress(Exception):
                await old.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['null'],
        allow_origin_regex=r'^(https?://(localhost|127\.0\.0\.1)(:\d+)?|dsh-app://.*)$',
        allow_methods=['GET', 'POST', 'PUT', 'DELETE'],
        allow_headers=['*'],
    )
    app.mount('/static', StaticFiles(directory=WEB), name='static')

    def build_h3(media, *, allow_audio_only=False, force_mode=None):
        settings = app.state.settings
        mode = force_mode if force_mode in ('audio', 'video') else settings.effective_avatar_mode()
        if allow_audio_only and mode == 'audio':
            return AudioOnlySession(on_media=media), (settings.effective_prompt() or 'audio-only')
        if make_h3:
            return make_h3(media)
        ws_url = settings.effective_h3_ws_url()
        frame_path, _ = settings.effective_first_frame()
        base = settings.effective_prompt()
        if not ws_url or frame_path is None or not base.strip():
            if allow_audio_only and mode == 'auto':
                return AudioOnlySession(on_media=media), (base or 'audio-only')
            raise RuntimeError('缺少 Joi Avatar 服务地址、首帧或 Prompt。')
        config_file = os.getenv('H3_MODEL_CONFIG')
        config = json.loads(Path(config_file).read_text(encoding='utf-8')) if config_file else {}
        config = with_super_resolution(config, settings.effective_h3_sr() or None)
        image = frame_path.read_bytes()
        headers = {'Authorization': 'Bearer ' + os.environ['H3_TOKEN']} if os.getenv('H3_TOKEN') else None
        h3 = H3Session(ws_url, config, image, base, on_media=media,
                      window_s=float(os.getenv('H3_WINDOW_S', '1.0')),
                      connect=lambda url: connect(url, additional_headers=headers, max_size=MAX_MEDIA_BYTES,
                                                  compression=None, proxy=None, ping_timeout=None,
                                                  open_timeout=10, close_timeout=5))
        return h3, base

    @app.get('/')
    async def root():
        return RedirectResponse('avatar')

    @app.get('/avatar')
    async def page(request: Request):
        response = FileResponse(WEB / 'avatar.html', headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
            'Content-Security-Policy': "default-src 'self'; connect-src 'self' ws: wss:; script-src 'self'; style-src 'self'; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"})
        if not identity(request):
            response.set_cookie(COOKIE, secrets.token_urlsafe(32), httponly=True, samesite='strict',
                                secure=request.url.scheme == 'https' or os.getenv('AVATAR_ORIGIN', '').startswith('https:'),
                                max_age=60 * 60 * 24 * 365)
        return response

    @app.get('/api/tasks')
    async def tasks(request: Request):
        return app.state.store.list(api_owner(request))

    @app.post('/api/tasks/{task_id}/cancel')
    async def cancel(request: Request, task_id: str):
        owner = api_owner(request, write=True)
        try:
            return app.state.store.action(owner, {'op': 'cancel', 'task_id': task_id}, 'cancel:' + secrets.token_hex(16))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get('/api/tasks/{task_id}/artifacts/{name:path}')
    async def artifact(request: Request, task_id: str, name: str):
        owner = api_owner(request)
        try:
            path = app.state.store.artifact(owner, task_id, name)
        except (ValueError, OSError) as exc:
            raise HTTPException(404, '产物不存在') from exc
        kind = PREVIEW.get(path.suffix.lower())
        return FileResponse(path, media_type=kind or 'application/octet-stream', filename=path.name,
            content_disposition_type='inline' if kind else 'attachment', headers={
                'Content-Security-Policy': "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'; frame-ancestors 'self'",
                'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'private, no-store', 'Referrer-Policy': 'no-referrer'})

    @app.get('/api/memories')
    async def memories(request: Request):
        return app.state.store.memories(api_owner(request))

    @app.put('/api/memories')
    async def remember(request: Request, item: MemoryText):
        owner = api_owner(request, write=True)
        try:
            if not item.text.strip():
                raise ValueError('记忆不能为空')
            app.state.store.remember(owner, item.text.strip())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return app.state.store.memories(owner)

    @app.post('/api/memories/forget')
    async def forget(request: Request, item: MemoryText):
        owner = api_owner(request, write=True)
        app.state.store.forget(owner, item.text)
        return app.state.store.memories(owner)

    def check_settings_origin(request: Request):
        origin = request.headers.get('origin')
        if not bridge_origin_allowed(origin) and not check_origin(request):
            raise HTTPException(403, '禁止跨源修改配置')

    @app.get('/api/dsh/health')
    async def dsh_health():
        settings = app.state.settings
        view = settings.public_view(
            vad_ready=getattr(app.state, 'vad', None) is not None,
            api_ready=getattr(app.state, 'ds', None) is not None,
        )
        return {
            'app': 'joi-avatar-dsh',
            'ok': True,
            'h3': view['h3_ready'],
            'asr': getattr(app.state, 'ds', None) is not None,
            'vad': getattr(app.state, 'vad', None) is not None,
            'brain': getattr(app.state, 'front_desk', None) is not None,
            'ready': view['ready'],
        }

    async def auto_describe_first_frame(content: bytes, mime_type: str = 'image/jpeg'):
        api = getattr(app.state, 'ds', None)
        if api is None or not hasattr(api, 'describe_first_frame'):
            return None
        try:
            spec = await asyncio.wait_for(api.describe_first_frame(content, mime_type), 25)
            prompt_text = build_prompt(lang='zh', **spec)
            app.state.settings.save_auto_prompt(prompt_text, spec)
            log.info('settings.first_frame.described subject=%s', spec.get('subject', '')[:40])
            return None
        except Exception as exc:
            log.warning('settings.first_frame.describe_failed err=%r', exc)
            return str(exc)

    def settings_payload(extra=None):
        mem = getattr(app.state, 'memory', None)
        asr_engine = getattr(app.state, 'local_asr', None)
        sky = getattr(app.state, 'skydive', None)
        view = app.state.settings.public_view(
            vad_ready=getattr(app.state, 'vad', None) is not None,
            api_ready=getattr(app.state, 'ds', None) is not None,
        )
        view['memory'] = mem.info() if mem is not None else {'backend': 'none', 'status': 'disabled', 'error': ''}
        view['local_asr'] = asr_engine.info() if asr_engine is not None else {'backend': 'none', 'status': 'disabled', 'ready': False, 'error': ''}
        view['skydive'] = sky.status() if sky is not None else {'state': 'idle', 'running': False, 'permissions': check_permissions()}
        if extra:
            view.update(extra)
        return view

    @app.get('/api/dsh/settings')
    async def dsh_get_settings(request: Request):
        check_settings_origin(request)
        return settings_payload()

    @app.post('/api/dsh/settings')
    async def dsh_save_settings(request: Request):
        check_settings_origin(request)
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(422, '配置内容无效') from exc
        try:
            changed_api = app.state.settings.update(body)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if changed_api:
            await reload_ai_clients()
        asr_engine = getattr(app.state, 'local_asr', None)
        if asr_engine is not None and app.state.settings.effective_asr_mode() in ('auto', 'local') and asr_engine.status == 'idle':
            asr_engine.start()
        warn = None
        if changed_api and getattr(app.state, 'ds', None) is not None:
            custom_path = app.state.settings.custom_first_frame_path()
            if (custom_path is not None
                    and not (app.state.settings.data.get('prompt') or '').strip()
                    and not (app.state.settings.data.get('auto_prompt') or '').strip()):
                mime = {'png': 'image/png', 'webp': 'image/webp'}.get(custom_path.suffix.lstrip('.').lower(), 'image/jpeg')
                warn = await auto_describe_first_frame(custom_path.read_bytes(), mime)
        log.info('settings.updated api_reloaded=%s', changed_api)
        return settings_payload({'auto_prompt_warning': warn} if warn else None)

    @app.get('/api/dsh/first-frame')
    async def dsh_first_frame():
        path, _ = app.state.settings.effective_first_frame()
        if path is None or not path.is_file():
            raise HTTPException(404, '首帧图片未配置')
        return FileResponse(path, headers={'Cache-Control': 'no-store'})

    @app.post('/api/dsh/first-frame')
    async def dsh_upload_first_frame(request: Request):
        check_settings_origin(request)
        content = await request.body()
        try:
            saved_path = app.state.settings.save_first_frame(content)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        log.info('settings.first_frame.uploaded bytes=%d', len(content))
        mime = {'png': 'image/png', 'webp': 'image/webp'}.get(saved_path.suffix.lstrip('.').lower(), 'image/jpeg')
        warn = await auto_describe_first_frame(content, mime)
        return settings_payload({'auto_prompt_warning': warn} if warn else None)

    @app.post('/api/dsh/first-frame/describe')
    async def dsh_describe_first_frame(request: Request):
        check_settings_origin(request)
        api = getattr(app.state, 'ds', None)
        if api is None or not hasattr(api, 'describe_first_frame'):
            raise HTTPException(503, '请先配置 DeepSeek API Key 再自动识别首帧图')
        path, _ = app.state.settings.effective_first_frame()
        if path is None or not path.is_file():
            raise HTTPException(404, '首帧图片未配置')
        content = path.read_bytes()
        mime = {'png': 'image/png', 'webp': 'image/webp'}.get(path.suffix.lstrip('.').lower(), 'image/jpeg')
        try:
            spec = await asyncio.wait_for(api.describe_first_frame(content, mime), 25)
            prompt_text = build_prompt(lang='zh', **spec)
            app.state.settings.save_auto_prompt(prompt_text, spec)
            # 若用户之前写过手动 prompt，点击主动识别后同步更新到有效展示
            if app.state.settings.data.get('prompt'):
                app.state.settings.update({'prompt': prompt_text})
        except Exception as exc:
            log.warning('settings.first_frame.describe_failed err=%r', exc)
            raise HTTPException(502, f'首帧图识别失败：{exc}') from exc
        return settings_payload()

    @app.delete('/api/dsh/first-frame')
    async def dsh_reset_first_frame(request: Request):
        check_settings_origin(request)
        app.state.settings.clear_first_frame()
        log.info('settings.first_frame.reset')
        return settings_payload()

    @app.get('/api/dsh/memories')
    async def dsh_list_memories(request: Request):
        check_settings_origin(request)
        mem = getattr(app.state, 'memory', None)
        if mem is None:
            return {'info': {'backend': 'none', 'status': 'disabled', 'error': ''}, 'items': []}
        return {'info': mem.info(), 'items': await mem.list_all()}

    @app.post('/api/dsh/memories')
    async def dsh_add_memory(request: Request):
        check_settings_origin(request)
        mem = getattr(app.state, 'memory', None)
        if mem is None:
            raise HTTPException(503, '长期记忆未启用')
        try:
            body = await request.json()
            text = body.get('text') if isinstance(body, dict) else ''
            await mem.add_manual(text)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, f'保存记忆失败：{exc}') from exc
        return {'info': mem.info(), 'items': await mem.list_all()}

    @app.delete('/api/dsh/memories/{memory_id}')
    async def dsh_delete_memory(request: Request, memory_id: str):
        check_settings_origin(request)
        mem = getattr(app.state, 'memory', None)
        if mem is None:
            raise HTTPException(503, '长期记忆未启用')
        try:
            await mem.delete(memory_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {'info': mem.info(), 'items': await mem.list_all()}

    @app.get('/api/dsh/gui/status')
    async def dsh_gui_status(request: Request):
        check_settings_origin(request)
        sky = getattr(app.state, 'skydive', None)
        return sky.status() if sky is not None else {'state': 'idle', 'running': False, 'permissions': check_permissions()}

    @app.post('/api/dsh/gui/run')
    async def dsh_gui_run(request: Request):
        check_settings_origin(request)
        api = getattr(app.state, 'ds', None)
        if api is None:
            raise HTTPException(503, '缺少 DeepSeek API Key，无法使用桌面操控')
        sky = getattr(app.state, 'skydive', None)
        if sky is None:
            raise HTTPException(503, '桌面操控引擎未初始化')
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(422, '请求内容无效') from exc
        goal = (body.get('goal') if isinstance(body, dict) else '') or ''
        if not isinstance(goal, str) or not goal.strip():
            raise HTTPException(422, '操控目标不能为空')
        max_steps = body.get('max_steps') if isinstance(body, dict) else None
        active_bridge = getattr(app.state, 'active_dsh_bridge', None)
        if active_bridge is not None and not active_bridge.h3.done.is_set():
            active_bridge.trigger_motion_sequence(GUI_USE_MOTION_STEPS)
        sky.start(api, goal.strip(), max_steps=max_steps or app.state.settings.effective_gui_max_steps())
        return sky.status()

    @app.post('/api/dsh/gui/stop')
    async def dsh_gui_stop(request: Request):
        check_settings_origin(request)
        sky = getattr(app.state, 'skydive', None)
        if sky is not None:
            await sky.stop()
        return sky.status() if sky is not None else {'state': 'idle', 'running': False, 'permissions': check_permissions()}

    @app.post('/api/dsh/asr')
    async def dsh_asr(request: Request):
        api = getattr(app.state, 'ds', None)
        asr_engine = getattr(app.state, 'local_asr', None)
        mode = app.state.settings.effective_asr_mode()
        if api is None and not (asr_engine is not None and asr_engine.ready):
            raise HTTPException(503, '缺少 DeepSeek API Key，无法识别语音')
        pcm = await request.body()
        if not pcm or len(pcm) % 2 or len(pcm) > 20_000_000:
            raise HTTPException(422, '语音数据无效')
        try:
            if mode in ('auto', 'local') and asr_engine is not None and asr_engine.ready:
                text = await asr_engine.transcribe(pcm)
            elif api is not None:
                text = await api.asr(pcm)
            else:
                raise RuntimeError('语音识别引擎未就绪')
        except Exception as exc:
            log.warning('DSH 语音识别失败: %s', exc)
            raise HTTPException(502, '语音识别失败，请重试') from exc
        return {'text': text}

    def _front_desk_capture_fn():
        sky = getattr(app.state, 'skydive', None)
        custom_cap = getattr(sky, '_custom_capture_fn', None) if sky is not None else None
        if custom_cap is not None:
            return custom_cap
        chat_edge = max(320, min(1280, int(os.getenv('FRONT_DESK_SCREEN_MAX_EDGE', '800'))))
        return lambda seq: capture_screen(max_edge=chat_edge, jpeg_quality=58, seq=seq)

    def schedule_screen_precapture():
        """Run a lightweight screen capture in parallel with local ASR right at vad.end."""
        if not app.state.settings.effective_screen_vision():
            return
        sky = getattr(app.state, 'skydive', None)
        if sky is not None and sky.running:
            return
        prev = getattr(app.state, 'pre_capture_task', None)
        if prev is not None and not prev.done():
            return
        cap = _front_desk_capture_fn()

        async def _capture():
            try:
                frame = await asyncio.wait_for(asyncio.to_thread(cap, 0), 2.5)
                app.state.pre_captured_screen = (time.monotonic(), frame)
            except Exception as exc:
                log.debug('pre_capture.failed err=%r', exc)

        app.state.pre_capture_task = asyncio.create_task(_capture())

    @app.post('/api/dsh/brain')
    async def dsh_brain(request: Request):
        desk = getattr(app.state, 'front_desk', None)
        if desk is None:
            raise HTTPException(503, '缺少 DeepSeek API Key，无法使用前台对话')
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(422, '请求内容无效') from exc
        if not isinstance(body, dict):
            raise HTTPException(422, '请求内容无效')
        text = body.get('text')
        context = body.get('context')
        if not isinstance(text, str) or not text.strip() or len(text) > 8000:
            raise HTTPException(422, '内容不能为空且不能超过 8000 字')
        if context is not None and not isinstance(context, dict):
            raise HTTPException(422, '上下文无效')
        use_screen = bool(body.get('screen_vision')) if 'screen_vision' in body else app.state.settings.effective_screen_vision()
        raw_exec_mode = str(body.get('exec_mode') or '').strip().lower()
        if raw_exec_mode in ('auto', 'gui', 'agent'):
            exec_mode = raw_exec_mode
        elif 'gui_control' in body:
            saved_mode = app.state.settings.effective_exec_mode()
            exec_mode = (saved_mode if saved_mode in ('auto', 'gui') else 'auto') if body.get('gui_control') else 'agent'
        else:
            exec_mode = app.state.settings.effective_exec_mode()
        use_gui = exec_mode != 'agent'
        sky = getattr(app.state, 'skydive', None)
        merged_context = dict(context) if isinstance(context, dict) else {}
        if sky is not None:
            if sky.running:
                await sky.stop()
                log.info('skydive.interrupted_by_user_input goal=%r', sky.goal)
            # 若用户刚刚手动暂停/取消了操屏，不再把旧 goal 塞给 FrontDesk，防止一声“嗯。”/“Okay.”复活已取消的任务
            if sky.goal and sky.state not in ('cancelled', 'idle'):
                merged_context['gui'] = {
                    'state': sky.state,
                    'goal': sky.goal,
                    'last_action': sky.last_action,
                    'steps': [s.get('raw', '') for s in sky.steps[-5:]],
                }
        has_active_gui = bool(use_gui and sky is not None and sky.goal and sky.state not in ('cancelled', 'idle'))
        screen_frame = None
        want_screen = has_active_gui or (
            use_screen and needs_screen_frame(text, exec_mode=exec_mode)
        )
        if want_screen:
            pre_task = getattr(app.state, 'pre_capture_task', None)
            if pre_task is not None and not pre_task.done():
                with suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(pre_task), 1.5)
            cached = getattr(app.state, 'pre_captured_screen', None)
            if cached is not None and (time.monotonic() - cached[0]) <= 2.5:
                screen_frame = cached[1]
                app.state.pre_captured_screen = None
            else:
                cap = _front_desk_capture_fn()
                try:
                    screen_frame = await asyncio.wait_for(asyncio.to_thread(cap, 0), 3.0)
                except Exception as exc:
                    log.warning('skydive.screen_capture_failed err=%r', exc)
        elif use_screen:
            app.state.pre_captured_screen = None
            log.info('front_desk.screen_skipped reason=casual_chat chars=%d', len(text))
        stream_speak = bool(body.get('stream_speak'))
        speech_id = str(body.get('speech_id') or '').strip()[:64] or f'chat-{int(time.time() * 1000)}'
        active_bridge = getattr(app.state, 'active_dsh_bridge', None) if stream_speak else None
        if active_bridge is not None and active_bridge.h3.done.is_set():
            active_bridge = None
        start_interrupt_seq = active_bridge.interrupt_seq if active_bridge is not None else 0
        speech_stream = None

        def on_chat_chunk(chunk, motion):
            nonlocal speech_stream
            if active_bridge is None or active_bridge.h3.done.is_set():
                return
            if active_bridge.interrupt_seq != start_interrupt_seq:
                return
            if speech_stream is None:
                speech_stream = active_bridge.start_speech_stream(speech_id, chunk, motion=motion)
            else:
                if motion:
                    speech_stream.set_motion(motion)
                speech_stream.push(chunk)

        def on_chat_finish(full_say, motion):
            if speech_stream is not None:
                speech_stream.finish(full_say, motion=motion)

        def on_chat_abort():
            if speech_stream is not None:
                speech_stream.abort()

        try:
            result = await asyncio.wait_for(
                desk.handle(
                    text,
                    merged_context or None,
                    screen_frame=screen_frame,
                    gui_enabled=use_gui,
                    exec_mode=exec_mode,
                    on_chat_chunk=on_chat_chunk if active_bridge is not None else None,
                    on_chat_finish=on_chat_finish if active_bridge is not None else None,
                    on_chat_abort=on_chat_abort if active_bridge is not None else None,
                ),
                30,
            )
            switched = result.get('switch_mode')
            if switched in ('auto', 'gui', 'agent'):
                try:
                    app.state.settings.update({'exec_mode': switched})
                    result['exec_mode'] = switched
                    result['gui_control'] = (switched != 'agent')
                    log.info('front_desk.mode_switched exec_mode=%s', switched)
                except Exception as exc:
                    log.warning('front_desk.mode_switch_failed err=%r', exc)
            if result.get('kind') == 'chat' and speech_stream is not None and not speech_stream.aborted:
                result['spoken'] = True
                result['speech_id'] = speech_id
            return result
        except asyncio.TimeoutError as exc:
            on_chat_abort()
            log.warning('DSH 前台处理超时')
            raise HTTPException(504, '前台思考超时，请再试一次') from exc
        except asyncio.CancelledError:
            on_chat_abort()
            raise
        except Exception as exc:
            on_chat_abort()
            log.warning('DSH 前台处理失败: %s', exc)
            raise HTTPException(502, '前台处理失败，请再试一次') from exc

    async def _release_h3(h3):
        if h3 is None:
            return
        release_task = asyncio.ensure_future(h3.shutdown() if hasattr(h3, 'shutdown') else h3.close())
        cancelled = False
        while not release_task.done():
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                break
        if cancelled:
            raise asyncio.CancelledError

    @app.websocket('/v1/dsh-avatar')
    async def dsh_avatar(ws: WebSocket):
        if not bridge_origin_allowed(ws.headers.get('origin')):
            await ws.close(code=1008)
            return
        await ws.accept()
        async with SessionSlot() as acquired:
            if not acquired:
                log.warning('ws.dsh.reject_busy')
                await ws.send_json({
                    'type': 'error',
                    'code': 'h3_busy',
                    'message': '数字人正在另一个浮层或独立页面中使用。请先关闭那个窗口，或点“结束”稍等再重试。',
                })
                await ws.close(code=1013)
                return
            lock = asyncio.Lock()
            client_gone = asyncio.Event()
            log.info('ws.dsh.connect')

            async def send(kind, **fields):
                if client_gone.is_set():
                    return
                try:
                    async with lock:
                        await asyncio.wait_for(ws.send_json(dict(type=kind, **fields)), 5)
                except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError) as exc:
                    if not client_gone.is_set():
                        log.info('ws.dsh.client_gone via=send kind=%s err=%r', kind, exc)
                    client_gone.set()

            async def media(meta, content):
                # 浮层侧断连绝不能反杀 H3Session._reader()，否则会误置 done 跳过 session.stop
                if client_gone.is_set():
                    return
                try:
                    async with lock:
                        await asyncio.wait_for(ws.send_json(meta), 5)
                        await asyncio.wait_for(ws.send_bytes(content), 5)
                except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError) as exc:
                    if not client_gone.is_set():
                        log.info('ws.dsh.client_gone via=media type=%s err=%r', meta.get('type'), exc)
                    client_gone.set()

            h3 = None
            bridge = None
            try:
                api = getattr(app.state, 'ds', None)
                if api is None:
                    await send('error', message='需要配置 DeepSeek API Key 才能使用语音对话。')
                    return
                if hasattr(api, 'prewarm'):
                    api.prewarm()
                vad_factory = getattr(app.state, 'vad', None)
                if vad_factory is None:
                    await send('error', message='需要配置 SILERO_ONNX_PATH 才能使用自动收音。')
                    return
                endpoint = Endpoint(vad_factory(), silence_ms=int(os.getenv('VAD_SILENCE_MS', '512')))
                req_mode = (ws.query_params.get('mode') or '').strip().lower()
                force_mode = req_mode if req_mode in ('audio', 'video') else None
                try:
                    h3, base = build_h3(media, allow_audio_only=True, force_mode=force_mode)
                except RuntimeError as exc:
                    await send('error', code='h3_failed', message=str(exc))
                    return
                is_audio_only = bool(getattr(h3, 'is_audio_only', False))
                sky = getattr(app.state, 'skydive', None)

                async def on_gui_status(status_obj):
                    await send('gui.status', **status_obj)

                async def on_gui_say(text, motion=''):
                    if not client_gone.is_set() and text:
                        bridge.speak(f'gui-{int(time.time() * 1000)}', text, motion, False)

                async def handle_gui_voice_or_text(text: str) -> bool:
                    if sky is None or not sky.running:
                        return False
                    if is_gui_stop_command(text):
                        await sky.stop()
                        await on_gui_status(sky.status())
                        await send('gui.voice_control', action='stop', text=text)
                        log.info('skydive.voice_stop text=%r', text)
                        return True
                    if is_gui_steer_noise(text):
                        log.info('skydive.steer.ignore_noise text=%r', text)
                        return True
                    if sky.steer(text):
                        await on_gui_status(sky.status())
                        await send('gui.voice_control', action='steer', text=text)
                        return True
                    return False

                bridge = DshAvatar(send, api, h3, base, endpoint=endpoint,
                                   persona=app.state.settings.effective_persona(),
                                   audio_lead_s=float(os.getenv('H3_AUDIO_LEAD_S', '0.6')),
                                   idle_motion_interval_s=0.0 if is_audio_only else app.state.settings.effective_idle_motion_interval_s(),
                                   speech_motion_duration_s=app.state.settings.effective_speech_motion_duration_s(),
                                   idle_motions=app.state.settings.effective_idle_motions(),
                                   motion_cooldown_s=float(os.getenv('H3_MOTION_COOLDOWN_S', '12.0')),
                                   local_asr=getattr(app.state, 'local_asr', None),
                                   asr_mode_fn=app.state.settings.effective_asr_mode,
                                   on_vad_end=schedule_screen_precapture,
                                   on_user_text=handle_gui_voice_or_text)
                app.state.active_dsh_bridge = bridge

                async def receive():
                    gone_wait = asyncio.create_task(client_gone.wait())
                    try:
                        while not client_gone.is_set():
                            recv_task = asyncio.create_task(ws.receive())
                            done, _ = await asyncio.wait((recv_task, gone_wait), return_when=asyncio.FIRST_COMPLETED)
                            if gone_wait in done:
                                recv_task.cancel()
                                await asyncio.gather(recv_task, return_exceptions=True)
                                return
                            message = recv_task.result()
                            if message['type'] == 'websocket.disconnect':
                                log.info('ws.dsh.disconnect code=%s', message.get('code'))
                                client_gone.set()
                                return
                            data = message.get('bytes')
                            if data is not None:
                                if h3.init_segment is not None and h3.received_until_s > 0:
                                    await bridge.mic(data)
                                continue
                            raw = message.get('text')
                            if raw is None:
                                continue
                            if len(raw) > 8192:
                                raise ValueError('输入超限')
                            item = json.loads(raw)
                            if not isinstance(item, dict):
                                continue
                            kind = item.get('type')
                            if kind == 'stop':
                                log.info('ws.dsh.stop_cmd')
                                if sky is not None:
                                    await sky.stop()
                                return
                            elif kind == 'flow':
                                bridge.flow(item.get('played'), item.get('buffered'), bool(item.get('paused')))
                            elif kind == 'speak':
                                text = item.get('text')
                                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 12000:
                                    raise ValueError('发言内容无效')
                                motion = item.get('motion') or ''
                                if not isinstance(motion, str) or len(motion) > 400:
                                    raise ValueError('动作内容无效')
                                bridge.speak(str(item.get('id') or '')[:64], text.strip(), motion.strip()[:80],
                                             bool(item.get('summarize')))
                            elif kind == 'gui.run':
                                goal = str(item.get('goal') or '').strip()
                                if sky is not None and goal:
                                    bridge.trigger_motion_sequence(GUI_USE_MOTION_STEPS)
                                    sky.start(
                                        api, goal,
                                        on_say=on_gui_say,
                                        on_status=on_gui_status,
                                        max_steps=app.state.settings.effective_gui_max_steps(),
                                    )
                            elif kind == 'gui.stop':
                                if sky is not None:
                                    await sky.stop()
                                    await on_gui_status(sky.status())
                            elif kind == 'gui.steer':
                                steer_text = str(item.get('text') or '').strip()
                                if steer_text:
                                    await handle_gui_voice_or_text(steer_text)
                            elif kind == 'interrupt':
                                if sky is not None and sky.running:
                                    await sky.stop()
                                    await on_gui_status(sky.status())
                                await bridge.interrupt()
                            elif kind == 'mic.reset':
                                await bridge.reset_mic()
                            elif kind == 'client.log':
                                log.warning('client.dsh event=%s detail=%s',
                                            str(item.get('event') or '')[:64],
                                            json.dumps(item.get('detail') or {}, ensure_ascii=False)[:600])
                    finally:
                        gone_wait.cancel()
                        await asyncio.gather(gone_wait, return_exceptions=True)

                await asyncio.wait_for(h3.connect(), 15)
                await bridge.run(receive)
            except WebSocketDisconnect:
                client_gone.set()
            except Exception:
                log.exception('DSH Avatar 会话结束')
                err_code = 'audio_failed' if bool(getattr(h3, 'is_audio_only', False)) else 'h3_failed'
                err_msg = (
                    '纯语音会话异常中断，请查看服务日志后重试。'
                    if err_code == 'audio_failed'
                    else '连接数字人 H3 服务失败，请检查服务状态，或先切到纯语音模式继续。'
                )
                with suppress(RuntimeError, WebSocketDisconnect, OSError):
                    await send('error', code=err_code, message=err_msg)
            finally:
                release_t0 = time.monotonic()
                if bridge is not None and getattr(app.state, 'active_dsh_bridge', None) is bridge:
                    app.state.active_dsh_bridge = None
                try:
                    live_sky = getattr(app.state, 'skydive', None)
                    if live_sky is not None and live_sky.running:
                        with suppress(Exception):
                            await live_sky.stop()
                    await _release_h3(h3)
                    with suppress(RuntimeError, WebSocketDisconnect, OSError):
                        await ws.close()
                finally:
                    log.info('ws.dsh.released ms=%d', int((time.monotonic() - release_t0) * 1000))

    @app.websocket('/v1/avatar')
    async def avatar(ws: WebSocket):
        if not (owner := identity(ws)) or not check_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        async with SessionSlot() as acquired:
            if not acquired:
                log.warning('ws.avatar.reject_busy')
                await ws.send_json({
                    'type': 'error',
                    'code': 'h3_busy',
                    'message': '数字人正在另一个浮层或独立页面中使用。请先关闭那个窗口，或点“结束”稍等再重试。',
                })
                await ws.close(code=1013)
                return
            lock = asyncio.Lock()
            client_gone = asyncio.Event()
            log.info('ws.avatar.connect')

            async def send(kind, **fields):
                if client_gone.is_set():
                    return
                try:
                    async with lock:
                        await asyncio.wait_for(ws.send_json(dict(type=kind, **fields)), 5)
                except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError) as exc:
                    if not client_gone.is_set():
                        log.info('ws.avatar.client_gone via=send kind=%s err=%r', kind, exc)
                    client_gone.set()

            async def media(meta, content):
                if client_gone.is_set():
                    return
                try:
                    async with lock:
                        await asyncio.wait_for(ws.send_json(meta), 5)
                        await asyncio.wait_for(ws.send_bytes(content), 5)
                except (WebSocketDisconnect, RuntimeError, OSError, asyncio.TimeoutError) as exc:
                    if not client_gone.is_set():
                        log.info('ws.avatar.client_gone via=media type=%s err=%r', meta.get('type'), exc)
                    client_gone.set()

            h3 = None
            try:
                if not app.state.ds or not app.state.vad:
                    await send('error', message='需要配置 DeepSeek API Key 文件或 DEEPSEEK_API_KEY，以及 SILERO_ONNX_PATH。')
                    return
                try:
                    h3, base = build_h3(media)
                except RuntimeError as exc:
                    await send('error', message=str(exc))
                    return
                endpoint = Endpoint(app.state.vad(), silence_ms=int(os.getenv('VAD_SILENCE_MS', '512')))
                dialog = Dialog(owner, send, app.state.ds, app.state.store, endpoint, h3, base,
                                persona=app.state.settings.effective_persona(),
                                audio_lead_s=float(os.getenv('H3_AUDIO_LEAD_S', '0.6')))

                async def receive():
                    gone_wait = asyncio.create_task(client_gone.wait())
                    try:
                        while not client_gone.is_set():
                            recv_task = asyncio.create_task(ws.receive())
                            done, _ = await asyncio.wait((recv_task, gone_wait), return_when=asyncio.FIRST_COMPLETED)
                            if gone_wait in done:
                                recv_task.cancel()
                                await asyncio.gather(recv_task, return_exceptions=True)
                                return
                            message = recv_task.result()
                            if message['type'] == 'websocket.disconnect':
                                log.info('ws.avatar.disconnect code=%s', message.get('code'))
                                client_gone.set()
                                return
                            data = message.get('bytes')
                            if data is not None:
                                if h3.init_segment is not None and h3.received_until_s > 0:
                                    await dialog.mic(data)
                                continue
                            raw = message.get('text') or ''
                            if len(raw) > 8192:
                                raise ValueError('输入超限')
                            item = json.loads(raw)
                            if not isinstance(item, dict):
                                raise ValueError('无效输入')
                            kind = item.get('type')
                            if kind == 'stop':
                                log.info('ws.avatar.stop_cmd')
                                return
                            elif kind == 'flow':
                                dialog.flow(item.get('played'), item.get('buffered'), bool(item.get('paused')))
                            elif kind == 'interrupt':
                                await dialog.interrupt()
                            elif kind == 'mic.reset':
                                endpoint.reset()
                                dialog.pending_pcm.clear()
                            elif kind == 'client.log':
                                log.warning('client.avatar event=%s detail=%s',
                                            str(item.get('event') or '')[:64],
                                            json.dumps(item.get('detail') or {}, ensure_ascii=False)[:600])
                            elif kind == 'text' and h3.init_segment is not None:
                                text = item.get('text')
                                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 3000:
                                    raise ValueError('输入文字无效')
                                endpoint.reset()
                                dialog.pending_pcm.clear()
                                await dialog.interrupt()
                                dialog.launch(text=text.strip())
                    finally:
                        gone_wait.cancel()
                        await asyncio.gather(gone_wait, return_exceptions=True)

                await asyncio.wait_for(h3.connect(), 15)
                await dialog.run(receive)
            except WebSocketDisconnect:
                client_gone.set()
            except Exception:
                log.exception('Avatar 会话结束')
                with suppress(RuntimeError, WebSocketDisconnect, OSError):
                    await send('error', message='会话失败，请检查 Joi Avatar 连接和服务日志。')
            finally:
                release_t0 = time.monotonic()
                try:
                    live_sky = getattr(app.state, 'skydive', None)
                    if live_sky is not None and live_sky.running:
                        with suppress(Exception):
                            await live_sky.stop()
                    await _release_h3(h3)
                    with suppress(RuntimeError, WebSocketDisconnect, OSError):
                        await ws.close()
                finally:
                    log.info('ws.avatar.released ms=%d', int((time.monotonic() - release_t0) * 1000))

    return app
