#!/usr/bin/env python3
"""One-click installer for the Joi Avatar DSH Assistant plugin & local bridge."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request


ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / '.venv'
MODELS_DIR = ROOT / 'models'
VAD_PATH = MODELS_DIR / 'silero_vad.onnx'
ENV_PATH = ROOT / '.env'
ENV_EXAMPLE = ROOT / '.env.example'
PLUGIN_DIR = ROOT / 'plugin'

HF_MIRROR_ENDPOINT = 'https://hf-mirror.com'

VAD_URLS = (
    'https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx',
    'https://ghfast.top/https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx',
    'https://huggingface.co/onnx-community/silero-vad/resolve/main/onnx/model.onnx',
    f'{HF_MIRROR_ENDPOINT}/onnx-community/silero-vad/resolve/main/onnx/model.onnx',
)


def log(msg: str):
    print(f'[joi-avatar-install] {msg}', flush=True)


def venv_python() -> Path:
    if os.name == 'nt':
        return VENV_DIR / 'Scripts' / 'python.exe'
    return VENV_DIR / 'bin' / 'python'


def run(cmd, *, cwd=ROOT, check=True, env=None):
    log('$ ' + ' '.join(str(c) for c in cmd))
    return subprocess.run(cmd, cwd=str(cwd), check=check, env=env)


def ensure_python():
    if sys.version_info < (3, 10):
        raise SystemExit(
            f'需要 Python 3.10 及以上版本，当前为 {sys.version.split()[0]}。'
        )


def ensure_venv():
    py = venv_python()
    if py.is_file():
        log(f'复用已有虚拟环境: {VENV_DIR}')
        return py
    log(f'创建虚拟环境: {VENV_DIR}')
    run([sys.executable, '-m', 'venv', str(VENV_DIR)])
    return py


def install_requirements(py: Path, pip_index: str | None = None):
    cmd = [str(py), '-m', 'pip', 'install', '--upgrade', 'pip']
    if pip_index:
        cmd += ['-i', pip_index]
    run(cmd, check=False)

    req_file = ROOT / 'requirements' / 'dsh.txt'
    if not req_file.is_file():
        req_file = ROOT.parent / 'requirements' / 'dsh.txt'
    if not req_file.is_file():
        req_file = ROOT / 'requirements.txt'
    req_cmd = [str(py), '-m', 'pip', 'install', '-r', str(req_file)]
    if pip_index:
        req_cmd += ['-i', pip_index]
    run(req_cmd)


def download_vad(force: bool = False):
    if VAD_PATH.is_file() and VAD_PATH.stat().st_size > 500_000 and not force:
        log(f'Silero VAD 模型已就绪: {VAD_PATH}')
        return True
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = VAD_PATH.with_suffix('.onnx.part')
    last_err = None
    for url in VAD_URLS:
        try:
            log(f'下载 Silero VAD 模型: {url}')
            req = urllib.request.Request(url, headers={'User-Agent': 'joi-avatar-installer/1.0'})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, 'wb') as out:
                shutil.copyfileobj(resp, out)
            if tmp.stat().st_size < 500_000:
                raise RuntimeError('下载的文件体积异常偏小')
            tmp.replace(VAD_PATH)
            log(f'Silero VAD 下载完成: {VAD_PATH} ({VAD_PATH.stat().st_size // 1024} KiB)')
            return True
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            log(f'下载失败，尝试下一个源: {exc}')
    log(f'警告：未能自动下载 Silero VAD（{last_err}）。请手动下载 silero_vad.onnx 放到 {VAD_PATH}')
    return False


def _upsert_env_line(content: str, key: str, value: str) -> str:
    lines = content.splitlines()
    prefix = f'{key}='
    replaced = False
    out = []
    for line in lines:
        if line.startswith(prefix) or line.startswith(f'# {prefix}'):
            if not replaced:
                out.append(f'{key}={value}')
                replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f'{key}={value}')
    return '\n'.join(out) + '\n'


def configure_env(h3_url: str | None, api_key: str | None):
    if not ENV_PATH.is_file():
        if ENV_EXAMPLE.is_file():
            content = ENV_EXAMPLE.read_text(encoding='utf-8')
        else:
            content = (
                'H3_WS_URL=\n'
                'SILERO_ONNX_PATH=models/silero_vad.onnx\n'
                'DEEPSEEK_MODEL=deepseek-flash\n'
                'DEEPSEEK_VOICE=stella\n'
            )
        ENV_PATH.write_text(content, encoding='utf-8')
        log(f'已生成配置文件: {ENV_PATH}')
    else:
        log(f'保留已有配置文件: {ENV_PATH}')

    if h3_url:
        text = ENV_PATH.read_text(encoding='utf-8')
        ENV_PATH.write_text(_upsert_env_line(text, 'H3_WS_URL', h3_url.strip()), encoding='utf-8')
        log('已写入 H3_WS_URL 到 .env')

    if api_key:
        data_dir = ROOT / '.joi-data'
        data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        key_file = data_dir / 'deepseek.key'
        if os.name == 'nt':
            key_file.write_text(api_key.strip(), encoding='utf-8')
        else:
            fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                handle.write(api_key.strip())
            os.chmod(key_file, 0o600)
        log(f'已安全保存 DeepSeek API Key 到 {key_file}')


def verify_import(py: Path):
    run([
        str(py), '-c',
        'import avatar_lite.app, avatar_lite.memory, avatar_lite.h3_prompt; '
        'print("avatar_lite import OK")',
    ])


def prewarm_mem0(py: Path):
    log('预下载 Mem0 中文向量模型 (BAAI/bge-small-zh-v1.5, ~95MB)...')
    cmd = [
        str(py), '-c',
        'from fastembed import TextEmbedding; '
        'list(TextEmbedding("BAAI/bge-small-zh-v1.5").embed(["你好"])); '
        'print("Mem0 FastEmbed model ready")',
    ]
    res = run(cmd, check=False)
    if res.returncode != 0 and not os.getenv('HF_ENDPOINT', '').strip():
        mirror = os.getenv('JOI_HF_MIRROR', HF_MIRROR_ENDPOINT).strip().rstrip('/')
        if mirror and mirror.lower() not in ('0', 'false', 'none', 'off'):
            log(f'官方 Hugging Face 拉取失败，尝试备用镜像 {mirror} ...')
            env = dict(os.environ, HF_ENDPOINT=mirror)
            run(cmd, check=False, env=env)


def prewarm_asr(py: Path):
    log('预下载本地 SenseVoice-Small int8 语音识别模型 (~220MB)...')
    run([
        str(py), '-c',
        'import asyncio; from avatar_lite.local_asr import LocalSenseVoiceASR; '
        'a = LocalSenseVoiceASR(); ok = asyncio.run(a.ensure_ready()); '
        'print("SenseVoice ASR ready:", ok, a.info())',
    ], check=False)


def register_dsh_plugin(profile: str | None) -> bool:
    dsh_bin = shutil.which('dsh')
    if not dsh_bin:
        return False
    profiles = [profile] if profile else ['desktop']
    ok = False
    for prof in profiles:
        try:
            run([dsh_bin, 'plugin', '--profile', prof, 'add', f'link:{PLUGIN_DIR}'])
            log(f'已通过 dsh CLI 链接插件到 profile={prof}')
            ok = True
        except subprocess.CalledProcessError as exc:
            log(f'通过 dsh CLI 安装到 profile={prof} 失败（退出码 {exc.returncode}），可改在 DSH Desktop 手动添加。')
    return ok


def copy_to_clipboard(text: str) -> bool:
    try:
        if platform.system() == 'Darwin' and shutil.which('pbcopy'):
            subprocess.run(['pbcopy'], input=text.encode('utf-8'), check=True)
            return True
        if os.name == 'nt' and shutil.which('clip'):
            subprocess.run(['clip'], input=text.encode('utf-8'), check=True)
            return True
    except Exception:
        pass
    return False


def main():
    parser = argparse.ArgumentParser(description='一键安装 Joi Avatar DSH 插件与本地桥接服务')
    parser.add_argument('--h3-url', default='', help='可选：原生 H3 WebSocket 地址（例如 ws://<host>:<port>/v1/realtime/video）')
    parser.add_argument('--api-key', default='', help='可选：DeepSeek 官方 API Key（也可后续在小窗界面里填）')
    parser.add_argument('--profile', default='', help='可选：指定 dsh CLI profile（如 desktop 或 web）')
    parser.add_argument('--pip-index', default=os.getenv('PIP_INDEX_URL', ''), help='可选：自定义 pip 镜像源')
    parser.add_argument('--skip-vad', action='store_true', help='跳过 Silero VAD 模型下载')
    parser.add_argument('--prewarm-mem0', action='store_true', help='安装时顺便预下载 Mem0 本地向量模型 (~95MB)')
    parser.add_argument('--prewarm-asr', action='store_true', help='安装时顺便预下载本地 SenseVoice-Small int8 ASR 模型 (~220MB)')
    parser.add_argument('--skip-dsh', action='store_true', help='跳过自动调用 dsh CLI 注册插件')
    args = parser.parse_args()

    ensure_python()
    py = ensure_venv()
    install_requirements(py, pip_index=args.pip_index or None)
    if not args.skip_vad:
        download_vad()
    configure_env(args.h3_url or None, args.api_key or None)
    verify_import(py)
    if args.prewarm_mem0:
        prewarm_mem0(py)
    if args.prewarm_asr:
        prewarm_asr(py)

    linked = False if args.skip_dsh else register_dsh_plugin(args.profile or None)
    plugin_str = str(PLUGIN_DIR)
    copied = False if linked else copy_to_clipboard(plugin_str)

    print('\n' + '=' * 66)
    print('  Joi Avatar DSH 助手安装完成！')
    print('=' * 66)
    if linked:
        print('  1. 已自动注册插件到 DSH，重启或重载 DSH Desktop 后启用 joi-avatar-dsh 即可。')
    else:
        print('  1. 打开 DSH Desktop → 左侧「插件」→「添加插件」，填入下面路径并启用 joi-avatar-dsh：')
        print(f'\n     {plugin_str}\n')
        if copied:
            print('     （已自动复制到系统剪贴板，直接粘贴即可）')
    print('  2. 点击右下角数字人头像打开独立小窗：')
    print('     - 首次打开可直接在界面填入 DeepSeek API Key 与 H3 服务地址（本地持久化，只需配一次）；')
    print('     - 支持拖拽/上传自定义首帧图，自动调用视觉模型适配 H3 Prompt；')
    print('     - 内置 Mem0 长期记忆，可在「设置 → 长期记忆」中查看与管理。')
    print('=' * 66)


if __name__ == '__main__':
    main()
