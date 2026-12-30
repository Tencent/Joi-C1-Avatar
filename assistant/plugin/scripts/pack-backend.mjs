import { cpSync, existsSync, mkdirSync, rmSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(PLUGIN_DIR, '..');
const ASSISTANT_ROOT = path.resolve(PLUGIN_ROOT, '..');
const REPO_ROOT = path.resolve(ASSISTANT_ROOT, '..');
const BACKEND_DIR = path.join(PLUGIN_ROOT, 'backend');

const SKIP_NAMES = new Set(['__pycache__', '.DS_Store', '.pytest_cache']);

function shouldCopy(src) {
  const base = path.basename(src);
  if (SKIP_NAMES.has(base) || base.endsWith('.pyc') || base.endsWith('.pyo')) return false;
  return true;
}

const mode = process.argv[2] || '--prepare';

if (mode === '--clean') {
  rmSync(BACKEND_DIR, { recursive: true, force: true });
  process.exit(0);
}

rmSync(BACKEND_DIR, { recursive: true, force: true });
mkdirSync(BACKEND_DIR, { recursive: true });

for (const entry of ['avatar_lite', 'web', 'examples', 'install.py', '.env.example']) {
  const src = path.join(ASSISTANT_ROOT, entry);
  if (!existsSync(src)) {
    throw new Error(`Missing required backend entry: ${src}`);
  }
  cpSync(src, path.join(BACKEND_DIR, entry), { recursive: true, filter: shouldCopy });
}

const reqSrc = existsSync(path.join(REPO_ROOT, 'requirements', 'dsh.txt'))
  ? path.join(REPO_ROOT, 'requirements', 'dsh.txt')
  : path.join(ASSISTANT_ROOT, 'requirements.txt');
if (!existsSync(reqSrc)) {
  throw new Error(`Missing requirements file: ${reqSrc}`);
}
mkdirSync(path.join(BACKEND_DIR, 'requirements'), { recursive: true });
cpSync(reqSrc, path.join(BACKEND_DIR, 'requirements', 'dsh.txt'));

console.log(`[joi-avatar-dsh] packed backend into ${BACKEND_DIR}`);
