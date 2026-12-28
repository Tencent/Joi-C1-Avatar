# Security Policy

## Reporting a vulnerability

If you discover a security vulnerability in **JOI C1-Avatar** (including the local HTTP/WebSocket server, asset verifier, or `assistant/` bridge), **please do not disclose it in a public GitHub issue**.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab) or through the Tencent Security Response Center ([https://security.tencent.com/](https://security.tencent.com/)). Please include reproduction steps, affected files/versions, and potential impact.

## Deployment security guidelines

- **Loopback by default**: `python run.py serve` binds to `127.0.0.1` and validates `Host` and `Origin` headers. Do not pass `--host 0.0.0.0` on untrusted networks without placing an authenticated TLS reverse proxy in front of the service.
- **Asset integrity**: Always verify downloaded weights against the pinned SHA-256 digests in `scripts/turbo_assets.json` (`python run.py assets verify`). Never disable checksum checks or load untrusted pickle/checkpoint files.
- **Credential hygiene**: Keep Hugging Face tokens and DeepSeek API keys out of git commits, logs, and chat transcripts. Store local keys with restricted permissions (`chmod 600` on Linux/macOS).
- **Sensitive media**: Uploaded portraits, audio recordings, conditioning caches, and rendered MP4s are stored locally under `outputs/` (and `assistant/.joi-data/` for the DSH assistant). Delete them when no longer needed.
