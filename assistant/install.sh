#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_python() {
  for cand in "${PYTHON_BIN:-}" python3.12 python3.11 python3.10 python3; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        echo "$cand"
        return 0
      fi
    fi
  done
  echo "[joi-avatar-install] 错误：未找到 Python 3.10+，请先安装 Python 3.10 及以上版本。" >&2
  exit 1
}

PY="$(find_python)"
exec "$PY" "$SCRIPT_DIR/install.py" "$@"
