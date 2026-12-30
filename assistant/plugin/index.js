// Bundled from @deepseek-ai/schemastery 3.20.0 so this locally linked plugin
// can declare a Config schema without requiring a separate install step.
import Schema from './vendor-schemastery.js';
import { spawn } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const name = 'joi-avatar';
export const inject = ['commands', 'webServer'];

export const Config = Schema.object({
  serviceDir: Schema.string().description('Joi Avatar 后端目录；默认复用仓库上级目录，独立安装时自动使用 ~/.joi-avatar-dsh。'),
  python: Schema.string().description('运行 Avatar 后端的 Python；默认使用 .venv 解释器或系统 python3。'),
});

const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(PLUGIN_DIR, '..');
const BUNDLED_BACKEND_DIR = path.join(PLUGIN_DIR, 'backend');
const STANDALONE_HOME = path.join(os.homedir(), '.joi-avatar-dsh');

function readPluginVersion() {
  try {
    const pkg = JSON.parse(readFileSync(path.join(PLUGIN_DIR, 'package.json'), 'utf8'));
    return String(pkg.version || '0.0.0');
  } catch {
    return '0.0.0';
  }
}

function venvPythonPath(serviceDir) {
  return process.platform === 'win32'
    ? path.join(serviceDir, '.venv', 'Scripts', 'python.exe')
    : path.join(serviceDir, '.venv', 'bin', 'python');
}

function resolveServiceDir(configured) {
  if (configured) return { dir: configured, sourceDir: null, standalone: false };
  const inNodeModules = PLUGIN_DIR.includes(`${path.sep}node_modules${path.sep}`);
  const hasParentBackend = existsSync(path.join(REPO_ROOT, 'avatar_lite'));
  if (hasParentBackend && !inNodeModules) {
    return { dir: REPO_ROOT, sourceDir: null, standalone: false };
  }
  if (hasParentBackend && inNodeModules) {
    return { dir: STANDALONE_HOME, sourceDir: REPO_ROOT, standalone: true };
  }
  if (existsSync(path.join(BUNDLED_BACKEND_DIR, 'avatar_lite'))) {
    return { dir: STANDALONE_HOME, sourceDir: BUNDLED_BACKEND_DIR, standalone: true };
  }
  return { dir: REPO_ROOT, sourceDir: null, standalone: false };
}

function syncBundledBackend(targetDir, sourceDir, version, logLine) {
  mkdirSync(targetDir, { recursive: true });
  const markerPath = path.join(targetDir, '.bundle_version');
  const current = existsSync(markerPath) ? readFileSync(markerPath, 'utf8').trim() : '';
  const needsSync = current !== version || !existsSync(path.join(targetDir, 'avatar_lite'));
  if (!needsSync) return false;
  logLine(`正在同步内置后端 (${version}) 到 ${targetDir} ...`);
  for (const entry of ['avatar_lite', 'web', 'examples', 'requirements', 'install.py', '.env.example']) {
    const src = path.join(sourceDir, entry);
    if (existsSync(src)) {
      cpSync(src, path.join(targetDir, entry), { recursive: true, force: true });
    }
  }
  // When installed from the monorepo root via GitHub, requirements/dsh.txt sits one level above assistant/.
  const targetReq = path.join(targetDir, 'requirements', 'dsh.txt');
  const parentReq = path.resolve(sourceDir, '..', 'requirements', 'dsh.txt');
  if (!existsSync(targetReq) && existsSync(parentReq)) {
    mkdirSync(path.dirname(targetReq), { recursive: true });
    cpSync(parentReq, targetReq, { force: true });
  }
  writeFileSync(markerPath, `${version}\n`, 'utf8');
  return true;
}

function runBootstrapInstall(targetDir, logLine) {
  const sysPython = process.platform === 'win32' ? 'python' : 'python3';
  const installer = path.join(targetDir, 'install.py');
  return new Promise((resolve, reject) => {
    logLine('首次运行独立插件，正在自动创建 Python 环境并下载 Silero VAD（仅需一次）...');
    const child = spawn(sysPython, ['-u', installer, '--skip-dsh'], {
      cwd: targetDir,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let tail = '';
    const onData = chunk => {
      const text = chunk.toString('utf8');
      tail = (tail + text).slice(-2000);
      for (const line of text.split(/\r?\n/)) {
        if (line.trim()) logLine(line);
      }
    };
    child.stdout?.on('data', onData);
    child.stderr?.on('data', onData);
    child.once('error', err => reject(new Error(`无法启动 Python 安装器 (${sysPython}): ${err.message}`)));
    child.once('exit', code => {
      if (code === 0) resolve();
      else reject(new Error(`自动初始化后端失败 (code=${code}): ${tail.trim().slice(-400)}`));
    });
  });
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.unref();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      const port = typeof address === 'object' && address ? address.port : 0;
      server.close(() => (port ? resolve(port) : reject(new Error('无法分配本地端口'))));
    });
  });
}

function resolvePython(serviceDir, configured) {
  if (configured) return configured;
  if (process.env.JOI_AVATAR_PYTHON) return process.env.JOI_AVATAR_PYTHON;
  const local = process.platform === 'win32'
    ? path.join(serviceDir, '.venv', 'Scripts', 'python.exe')
    : path.join(serviceDir, '.venv', 'bin', 'python');
  if (existsSync(local)) return local;
  return process.platform === 'win32' ? 'python' : 'python3';
}

async function probe(url) {
  try {
    const response = await fetch(`${url}/api/dsh/health`, { signal: AbortSignal.timeout(1500) });
    if (!response.ok) return null;
    const data = await response.json();
    return data && data.app === 'joi-avatar-dsh' ? data : null;
  } catch {
    return null;
  }
}

export function apply(ctx, config = {}) {
  const log = ctx.logger ?? console;
  const state = { url: null, status: 'starting', error: null, child: null, ready: false };
  let disposed = false;
  let startPromise = Promise.resolve();

  function logLine(line) {
    if (typeof log.info === 'function') log.info(`[joi-avatar] ${line}`);
    else if (typeof log.log === 'function') log.log(`[joi-avatar] ${line}`);
    else console.log(`[joi-avatar] ${line}`);
  }

  async function status() {
    if (state.ready) {
      const live = await probe(state.url);
      if (live) {
        return { url: state.url, status: 'ready', error: null, asr: Boolean(live.asr), h3: Boolean(live.h3) };
      }
      state.ready = false;
      if (state.status === 'ready') state.status = 'stopped';
    }
    return { url: state.url, status: state.status, error: state.error, asr: false, h3: false };
  }

  async function start() {
    try {
      const resolved = resolveServiceDir(config.serviceDir);
      const serviceDir = resolved.dir;
      if (resolved.standalone && resolved.sourceDir) {
        syncBundledBackend(serviceDir, resolved.sourceDir, readPluginVersion(), logLine);
        if (!config.python && !process.env.JOI_AVATAR_PYTHON && !existsSync(venvPythonPath(serviceDir))) {
          state.status = 'starting';
          await runBootstrapInstall(serviceDir, logLine);
          if (disposed) return;
        }
      }
      const port = await freePort();
      const url = `http://127.0.0.1:${port}`;
      state.url = url;
      const python = resolvePython(serviceDir, config.python);
      const child = spawn(python, [
        '-u', '-m', 'uvicorn', 'avatar_lite.app:create_app', '--factory',
        '--host', '127.0.0.1', '--port', String(port), '--ws-max-size', '65536',
      ], {
        cwd: serviceDir,
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      state.child = child;
      let output = '';
      const collect = chunk => {
        const text = chunk.toString('utf8');
        output = (output + text).slice(-4000);
        for (const line of text.split(/\r?\n/)) {
          if (line.trim()) logLine(line);
        }
      };
      child.stdout?.on('data', collect);
      child.stderr?.on('data', collect);
      child.once('error', error => {
        state.status = 'failed';
        state.error = `无法启动 Avatar 后端 (${python}): ${error.message}`;
        state.ready = false;
      });
      child.once('exit', (code, signal) => {
        if (state.child === child) state.child = null;
        if (!disposed && state.status !== 'failed') {
          state.status = 'stopped';
          state.error = `Avatar 后端已退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})`;
          state.ready = false;
        }
      });
      const deadline = Date.now() + 30000;
      while (!disposed && Date.now() < deadline) {
        if (state.status === 'failed' || state.status === 'stopped') return;
        if (await probe(url)) {
          state.status = 'ready';
          state.ready = true;
          state.error = null;
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 250));
      }
      if (!disposed) {
        state.status = 'failed';
        state.error = `Avatar 后端启动超时。${output.trim().slice(-500)}`;
        state.ready = false;
      }
    } catch (error) {
      state.status = 'failed';
      state.error = String(error?.message ?? error);
    }
  }

  ctx.effect(() => {
    startPromise = start();
    return async () => {
      disposed = true;
      await startPromise.catch(() => {});
      const child = state.child;
      if (!child || child.exitCode !== null) return;
      child.kill('SIGTERM');
      await new Promise(resolve => {
        const timer = setTimeout(() => {
          try { child.kill('SIGKILL'); } catch {}
          resolve();
        }, 2500);
        child.once('exit', () => {
          clearTimeout(timer);
          resolve();
        });
      });
    };
  }, 'joi-avatar: bridge process');

  ctx.effect(() => ctx.webServer.register({
    kind: 'exact',
    path: '/api/joi-avatar',
    auth: 'anonymous',
    handler: async (req, res) => {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405, { allow: 'GET, HEAD' });
        res.end();
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' });
      try {
        res.end(req.method === 'HEAD' ? undefined : JSON.stringify(await status()));
      } catch (error) {
        res.end(JSON.stringify({ url: state.url, status: 'failed', error: String(error?.message ?? error) }));
      }
    },
  }), 'joi-avatar: status route');

  ctx.effect(() => ctx.commands.register({
    name: 'avatar',
    description: 'Joi Avatar 语音浮层',
    handler: () => ({ kind: 'success', text: '点击右下角的数字人头像即可开始语音对话。' }),
  }), 'joi-avatar: command');
}
