#!/usr/bin/env python3
"""Plan, install, or diagnose the JOI Avatar DSH plugin (assistant/)."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request


DEFAULT_ROOT = Path(__file__).resolve().parents[3]
HF_MIRROR_ENDPOINT = 'https://hf-mirror.com'


def is_windowsapps_stub(executable) -> bool:
    parts = [p for p in str(executable).replace('\\', '/').lower().split('/') if p]
    return 'windowsapps' in parts


def python_diagnostics() -> dict:
    exe = Path(sys.executable)
    base = Path(getattr(sys, '_base_executable', sys.executable))
    real = exe.resolve() if exe.exists() else exe
    return {
        'python': sys.version.split()[0],
        'python_ok': sys.version_info >= (3, 10) and not (is_windowsapps_stub(exe) or is_windowsapps_stub(base)),
        'python_implementation': sys.implementation.name,
        'python_arch': platform.architecture()[0],
        'python_executable': str(exe),
        'python_realpath': str(real),
        'python_base_executable': str(base),
        'windowsapps_stub': is_windowsapps_stub(exe) or is_windowsapps_stub(base),
    }


def hf_mirror_fallback() -> str | None:
    raw = os.getenv('JOI_HF_MIRROR')
    if raw is None:
        return HF_MIRROR_ENDPOINT
    cleaned = raw.strip()
    if cleaned.lower() in ('', '0', 'false', 'none', 'off'):
        return None
    return cleaned.rstrip('/')


def resolve_paths(root: Path):
    root = root.resolve()
    assistant = root / 'assistant' if (root / 'assistant' / 'install.py').is_file() else root
    return {
        'root': root,
        'assistant': assistant,
        'plugin': assistant / 'plugin',
        'venv': assistant / '.venv',
        'venv_py': assistant / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'),
        'vad': assistant / 'models' / 'silero_vad.onnx',
        'env': assistant / '.env',
        'data': assistant / '.joi-data',
        'settings': assistant / '.joi-data' / 'settings.json',
        'key_file': assistant / '.joi-data' / 'deepseek.key',
        'log': assistant / '.joi-data' / 'avatar.log',
        'install_py': assistant / 'install.py',
    }


def read_env_key(env_path: Path, name: str) -> str:
    if not env_path.is_file():
        return ''
    for line in env_path.read_text(encoding='utf-8', errors='replace').splitlines():
        raw = line.strip()
        if not raw or raw.startswith('#') or '=' not in raw:
            continue
        k, v = raw.split('=', 1)
        if k.strip() == name:
            return v.strip().strip('"').strip("'")
    return ''


def load_settings(settings_path: Path) -> dict:
    if not settings_path.is_file():
        return {}
    try:
        data = json.loads(settings_path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def ws_to_health_url(ws_url: str) -> str:
    parsed = urllib.parse.urlparse(ws_url)
    if parsed.scheme not in ('ws', 'wss') or not parsed.netloc:
        return ''
    scheme = 'https' if parsed.scheme == 'wss' else 'http'
    path = parsed.path
    marker = '/v1/realtime/video'
    base_path = path.split(marker, 1)[0] if marker in path else path.rstrip('/')
    return f'{scheme}://{parsed.netloc}{base_path}/healthz'


def collect_status(paths: dict) -> dict:
    settings = load_settings(paths['settings'])
    h3_url = (settings.get('h3_ws_url') or '').strip() or read_env_key(paths['env'], 'H3_WS_URL')
    has_saved_key = paths['key_file'].is_file() and paths['key_file'].stat().st_size > 0
    has_env_key = bool(read_env_key(paths['env'], 'DEEPSEEK_API_KEY') or os.getenv('DEEPSEEK_API_KEY', '').strip())
    ext = (settings.get('first_frame_ext') or '').strip()
    custom_frame = bool(ext and (paths['data'] / f'custom_first_frame{ext}').is_file())
    env_frame = read_env_key(paths['env'], 'H3_FIRST_FRAME')
    has_frame = custom_frame or bool(env_frame and Path(env_frame).expanduser().is_file())
    dsh_bin = shutil.which('dsh')
    dsh_desktop = Path('/Applications/DeepSeek Harness.app').exists() if sys.platform == 'darwin' else None

    return {
        **python_diagnostics(),
        'assistant_dir': str(paths['assistant']),
        'plugin_dir': str(paths['plugin']),
        'plugin_manifest_exists': (paths['plugin'] / 'package.json').is_file(),
        'venv_exists': paths['venv_py'].is_file(),
        'vad_exists': paths['vad'].is_file(),
        'env_exists': paths['env'].is_file(),
        'h3_ws_url': h3_url or None,
        'hf_endpoint': os.getenv('HF_ENDPOINT') or 'https://huggingface.co',
        'hf_mirror_fallback': hf_mirror_fallback(),
        'has_api_key': has_saved_key or has_env_key,
        'api_key_source': 'saved' if has_saved_key else ('env' if has_env_key else 'none'),
        'has_first_frame': has_frame,
        'has_auto_prompt': bool((settings.get('auto_prompt') or '').strip()),
        'mem0_store_exists': (paths['data'] / 'mem0_qdrant').is_dir(),
        'dsh_cli': dsh_bin,
        'dsh_desktop_app': dsh_desktop,
        'log_exists': paths['log'].is_file(),
    }


def cmd_plan(paths: dict):
    status = collect_status(paths)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not status['plugin_manifest_exists']:
        raise SystemExit(f"Missing plugin manifest at {paths['plugin'] / 'package.json'}")


def cmd_install(paths: dict, extra_args: list[str]):
    diag = python_diagnostics()
    if diag['windowsapps_stub']:
        raise SystemExit(
            'Detected a Windows Store WindowsApps Python stub. Invoke a real Python >= 3.10 executable path instead.'
        )
    if sys.version_info < (3, 10):
        raise SystemExit(
            f"Python >= 3.10 is required; current interpreter is {diag['python']} ({diag['python_executable']})."
        )
    if not paths['install_py'].is_file():
        raise SystemExit(f"Installer not found: {paths['install_py']}")
    cmd = [sys.executable, str(paths['install_py']), *extra_args]
    raise SystemExit(subprocess.call(cmd, cwd=str(paths['assistant'])))


def cmd_diagnose(paths: dict, probe_url: bool):
    status = collect_status(paths)
    result = {'status': status}
    if probe_url and status['h3_ws_url']:
        health = ws_to_health_url(status['h3_ws_url'])
        if health:
            try:
                with urllib.request.urlopen(health, timeout=5) as resp:
                    result['h3_health'] = {'url': health, 'code': resp.status, 'body': resp.read(500).decode('utf-8', 'replace')}
            except Exception as exc:
                result['h3_health'] = {'url': health, 'error': str(exc)}
    if paths['log'].is_file():
        lines = paths['log'].read_text(encoding='utf-8', errors='replace').splitlines()
        result['recent_errors'] = [ln for ln in lines[-200:] if 'ERROR' in ln or 'WARNING' in ln][-12:]
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description='JOI Avatar DSH plugin setup & diagnostic helper')
    parser.add_argument('action', choices=('plan', 'install', 'diagnose'))
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT, help='Path to joi-avatar checkout or assistant directory')
    parser.add_argument('--probe-url', action='store_true', help='Probe configured H3 /healthz endpoint during diagnose')
    args, rest = parser.parse_known_args()
    paths = resolve_paths(args.root)
    if args.action == 'plan':
        cmd_plan(paths)
    elif args.action == 'install':
        cmd_install(paths, rest)
    elif args.action == 'diagnose':
        cmd_diagnose(paths, args.probe_url)


if __name__ == '__main__':
    main()
