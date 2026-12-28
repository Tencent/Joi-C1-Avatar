# JOI Avatar DSH 语音数字人助手

[English](README_en.md) · **简体中文**

面向 **DeepSeek Harness (DSH Desktop / CLI Web)** 的语音数字人助手插件与本地 CPU 桥接服务（同时保留独立浏览器 `/avatar` 入口）。

- **独立悬浮小窗（支持开播前即置顶）**：点击右下角数字人头像即可弹出独立置顶小窗（Document Picture-in-Picture / 独立弹窗 / 可拖拽浮窗），不遮挡 DSH 主会话；未开始对话前即可先置顶首帧画面，开播后无缝切换至 H3 实时视频流。
- **流式首句直出 + 显式动作直发**：前台闲聊采用流式 JSON 输出，首句一落地即送入 DeepSeek TTS；前台模型显式输出的动作（如挥手、比心）直接送入 H3，闲置时自动触发泛用微动作。
- **精准流控与低延迟起播**：自动收敛 `window_s` 到服务端 `max_window_s`；服务端返回 `required_until_sample` 时按需补静音，大幅降低开口首字延迟。
- **零 GPU 纯语音模式（无 H3 服务也能直接用）**：未配置 `H3_WS_URL` 或在设置中切到「纯语音 TTS」时，只需一个 DeepSeek API Key 即可通过 Web Audio 直出 24 kHz TTS 语音（支持静态人像 / 动态声波球与实时音频波形，全量保留 VAD、本地 SenseVoice、Mem0、看屏、纯键鼠操屏与置顶画中画）；连接 H3 失败时也支持一键「改用纯语音继续」。
- **自适应比例小窗与画中画**：独立小窗、内嵌浮窗与置顶画中画均自动跟随首帧图与实时视频的真实宽高比（横图、方图、竖图无缝适配）。
- **首帧图自动适配 H3 Prompt**：点击或拖拽上传首帧图，自动调用 DeepSeek 视觉能力生成适配 `<Subject 1>` / `<Subject 2>` / 服装 / 场景 / 画风的结构化中文 Prompt。
- **Mem0 长期记忆**：内置开源 `mem0ai` + 本地 FastEmbed ONNX (`BAAI/bge-small-zh-v1.5`) + 嵌入式 Qdrant（零额外服务、零 OpenAI Key），支持在设置面板中查看、添加与删除。
- **桌面感知与操控引擎（参考 [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)）**：
  - 内置 `sherpa-onnx` **SenseVoice-Small int8** 本地语音识别（~30ms CPU，首次自动后台下载，未就绪时无缝回落远程 DeepSeek ASR）；
  - 顶栏一键开启 **「看屏」**（对话时自动截屏由 `deepseek-flash` 多模态直接解答）与 **三态执行模式（`自动 / 操屏 / 后台`）**——既可点击切换，也可直接语音说「切到操屏 / 切到后台 / 切到自动」无缝切换，统一协调前台闲聊、桌面 GUI 操控与 DSH 后台 Agent；
  - 电脑操控核心架构参考并对齐 **[MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)**，默认专注**纯键鼠视觉操控**（与 DSH 后台脚本执行彻底解耦）：
    - **快慢双模式闭环**：`[MODE: FAST_ACTION]`（无思考，严格 `1-action-per-step` 快执行）+ `[MODE: LOW_THINK_REFLECT]`（低思考 JSON 严格视觉验收与多步规划，支持循环检测 `_detect_cycle`）；
    - **Append-Only 共享前缀缓存记忆**：快动作与慢反思共享只追加的同一份多轮上下文（固定保留初始 Before 截图与最近帧，DeepSeek Prefix Cache 命中率 ~85%+），快执行单步低至 ~1 秒；
    - **精确像素坐标 + 红十字闭环自校准 + 跨平台稳健输入**：支持 **macOS 与 Windows** 原生截屏（macOS 15+ 多屏区域截屏 / Windows Per-Monitor DPI v2 GDI `BitBlt`）与键鼠注入（macOS Quartz `CGEvent` / Windows 64-bit Win32 `SendInput` + `KEYEVENTF_UNICODE`），每次点击后在截图上标注白边红十字落点供下一帧自校准；
    - **防误触语音纠偏 / `Esc` 急停 + 原生虚拟光标**：macOS 下带点击穿透虚拟 AI 光标叠加层；操屏期间自动静音避免背景音误触，点击 **「语音纠偏」** 即可单轮开口急停或下达新要求，随时按物理 **`Esc`** 键（macOS & Windows）也可立即中止。
- **全链路表现日志**：`assistant/.joi-data/avatar.log` 完整记录识别文本、前台回复、动作 `motion`、开流 Prompt、每次 `prompt_updates`、`input.ready` 前瞻参数与 `prompt.applied` 生效回执。

> 本目录是纯 CPU 轻量客户端/桥接层，**不需要**本机安装 PyTorch 或 CUDA；实际视频生成连接已部署好的 H3 / JOI Avatar 实时 WebSocket 服务。

---

## 整体架构

![JOI Avatar DSH 助手整体架构与数据流](docs/images/architecture.png)

---

## 一、一键安装（推荐）

前提：先将本项目克隆到本机并在仓库根目录操作；本机已安装 **Python 3.10+** 与 **DSH Desktop**（或 DSH CLI）。

### macOS / Linux

```bash
bash assistant/install.sh
```

### Windows (PowerShell / CMD)

```bat
assistant\install.bat
```

### 方式 C：使用安装 Skill（推荐给 DSH / Claude Code / Codex 用户）

仓库在 [`skills/setup-joi-avatar-dsh/`](../skills/setup-joi-avatar-dsh/SKILL.md) 提供了自动安装与诊断 Skill，可直接让 Agent 调用：

```bash
# 只读检查环境与当前配置
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan

# 一键安装并链接插件
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install

# 诊断连接与日志
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

### 一键脚本自动完成的事情

1. 在 `assistant/.venv` 创建独立 CPU 虚拟环境并安装 `requirements/dsh.txt`（含 `mem0ai`、`fastembed` 等）。
2. 自动下载本地语音端点检测模型 `assistant/models/silero_vad.onnx`（含镜像回退）。
3. 如尚无 `assistant/.env`，从 [`.env.example`](.env.example) 自动生成默认配置（不覆盖已有 `.env`）。
4. 自动执行后端模块导入自检。
5. 若本机存在 `dsh` CLI，自动执行 `dsh plugin --profile desktop add "link:..."`；若使用 **DSH Desktop**，自动打印并复制 `assistant/plugin` 绝对路径到剪贴板。

### 常用可选参数

```bash
# 安装时顺便写入 H3 地址与 DeepSeek Key（也可以安装后直接在小窗界面填写）
# 若连接本机通过 `python run.py serve` 启动的服务，填 ws://127.0.0.1:8834/v1/realtime/video
bash assistant/install.sh \
  --h3-url "ws://127.0.0.1:8834/v1/realtime/video" \
  --api-key "sk-你的DeepSeekKey"

# 安装到 DSH CLI 的 web profile（而不是 desktop）
bash assistant/install.sh --profile web

# 安装阶段预下载 Mem0 中文向量模型（~95MB，否则首次启动后端时在后台自动下载）
bash assistant/install.sh --prewarm-mem0

# 可选：指定自定义 PyPI 镜像源
bash assistant/install.sh --pip-index <pypi-index-url>
```

---

## 二、图文使用教程（DSH Desktop）

![独立小窗界面使用指南](docs/images/mini-window-guide.png)

### 第 1 步：加载并启用插件

1. 打开 **DSH Desktop** → 左侧 **插件 → 添加插件**。
2. 粘贴一键脚本输出的绝对路径：`<仓库路径>/assistant/plugin`（**注意是 `plugin` 目录，里面直接包含 `package.json`**）。
3. 启用 **`joi-avatar-dsh`** 插件，右下角会出现「语音对话」浮标。

### 第 2 步：首次配置（只需配一次，见上图 ①）

1. 点击右下角浮标弹出独立小窗。
2. **上传首帧图（可选）**：点击或拖拽一张 PNG / JPG / WebP 人像到预览框（仓库已自带示例首帧图 [`examples/default_avatar.webp`](examples/default_avatar.webp) 可直接使用；纯语音模式下不传图也会显示动态声波球）。
3. **填写 DeepSeek API Key**：以 `chmod 600` 保存在 `assistant/.joi-data/deepseek.key`，后续自动生效。
4. **填写 H3 实时 WebSocket 地址**：本机启动 `python run.py serve` 时填 `ws://127.0.0.1:8834/v1/realtime/video`；连接远端部署时填 `ws://<host>:<port>/v1/realtime/video`（或 `wss://<domain>/v1/realtime/video`）。服务端会通过 `required_until_sample` 回报低延迟流控信息。
5. 上传首帧且 Key 就绪后，后端会自动调用视觉模型生成适配该图片的中文结构化 H3 Prompt（也可在 **设置 → 基础配置** 点「AI 重新识别首帧 Prompt」）。
6. 所有设置项均为**自动保存**（切换即时生效，输入框失焦/回车/返回时保存），配置完成后返回主界面点击 **「开始对话」** 即可（也可在设置中展开 **「默认待机动作」** 折叠栏自定义待机动作列表、待机间隔与动作持续时长）。

### 第 3 步：语音对话与任务协作（见上图 ②）

- 刚连上出画面时即会自动播放实时视频，等待状态变为 **「正在听，请直接说话」** 后即可开口或打字。
- **闲聊**：前台模型直接语音回复，不写入当前 DSH 主会话；开启 **「看屏」** 后可针对当前屏幕画面直接问答。
- **三态执行模式（`自动 / 操屏 / 后台`）**：
  - **自动（推荐）**：前台模型按意图智能分流——桌面软件/GUI 操作交给本地操屏引擎，代码/文件/调研等工作任务交给当前 DSH 后台 Agent；
  - **操屏**：强制走桌面纯键鼠视觉操控（支持日历、表格、浏览器等任意桌面应用），执行期间自动静音防误触，完成后由数字人语音播报结果；
  - **后台**：强制交给当前 DSH 会话后台执行，完成后自动播报摘要或显示「主任务结果 (N)」；
  - 可在顶栏一键点击切换，也可直接语音说“切换到操屏模式 / 切回自动模式”。
- **控制按钮**：
  - **暂停收音 / 继续收音**：开关麦克风采集；操屏执行期间自动切换为 **「语音纠偏」**（点击后单轮收音，支持口头急停或追加新指令）；
  - **打断**：仅停止当前前台播报，不取消后台任务；
  - **停止任务 / 物理 `Esc`**：取消当前 DSH 后台任务，或在操屏期间按物理 `Esc` 键立即急停；
  - **结束 / 关闭小窗**：发送 `session.stop` 并等待 `session.done`，立即释放单会话 H3 服务以便下次重连。

### 第 4 步：管理长期记忆（见上图 ③）

- 点击小窗右上角 **「设置」→「长期记忆」** 标签页，可查看 Mem0 引擎状态（就绪/加载中/未配置）。
- 每轮有效对话完成后，Mem0 会在后台调用 `deepseek-flash` 自动提炼、合并或去重有长期价值的事实与偏好（零前台延迟）。
- 你也可以手动输入并点 **「记住」**（直接原样写入），或点击右侧 `×` 删除单条记忆。

---

## 三、环境变量参考

除小窗界面外，也可在 `assistant/.env`（模板见 [`.env.example`](.env.example)）或宿主环境变量中配置。

| 环境变量 | 说明 |
| --- | --- |
| `H3_WS_URL` | 可选；原生 H3 / JOI Avatar 实时 WebSocket 地址（本机 `python run.py serve` 默认 `ws://127.0.0.1:8834/v1/realtime/video`，远端如 `ws://<host>:<port>/v1/realtime/video`；留空则自动以纯语音 TTS 模式运行）。 |
| `AVATAR_MODE` | 呈现模式：`auto`（默认，有 H3 用数字人视频，无 H3 用纯语音）/ `video`（仅数字人视频）/ `audio`（仅纯语音 TTS，免 GPU）。 |
| `DEEPSEEK_API_KEY` | DeepSeek 官方 API Key；推荐直接在小窗界面填写（`chmod 600` 存于 `.joi-data/deepseek.key`）。 |
| `H3_FIRST_FRAME` / `H3_PROMPT_FILE` | 可选；静态首帧图片与结构化开流 Prompt 文件路径。 |
| `H3_MODEL_CONFIG` / `H3_TOKEN` | 可选；H3 服务端需要显式模型 JSON 或 Bearer Token 时设置。 |
| `SILERO_ONNX_PATH` | 可选；未设置时自动检测 `assistant/models/silero_vad.onnx`。 |
| `DEEPSEEK_MODEL` / `DEEPSEEK_VOICE` | 默认 `deepseek-flash` / `stella`（也支持 `tide`）。 |
| `AVATAR_PERSONA` | 可选；前台数字人身份与语气设定。 |
| `H3_WINDOW_S` / `VAD_SILENCE_MS` | 延迟参数，默认 `1.2` 秒 / `512` 毫秒（开流会自动收敛到服务端 `max_window_s`）。 |
| `H3_IDLE_MOTION_INTERVAL_S` / `H3_SPEECH_MOTION_DURATION_S` | 默认待机动作间隔（默认 `18.0` 秒，`0` 关闭）与显式动作持续时长（默认 `3.5` 秒，范围 `1.0–6.0`）；也可在小窗设置 →「默认待机动作」折叠栏中直接修改。 |
| `MEM0_ENABLED` / `MEM0_EMBED_MODEL` | Mem0 开关（默认 `1`）与本地 FastEmbed 模型（默认 `BAAI/bge-small-zh-v1.5`）。 |
| `ASR_MODE` / `LOCAL_ASR_MODEL_DIR` | ASR 模式（`auto` 优先本地 SenseVoice / `local` / `remote`）与本地模型目录（默认 `assistant/models/sensevoice`）。 |
| `AVATAR_EXEC_MODE` | 默认执行模式：`auto`（自动分流，默认）/ `gui`（强制操屏）/ `agent`（强制 DSH 后台），可在小窗顶栏或语音实时切换。 |
| `SKYDIVE_SCREEN_VISION` / `SKYDIVE_MAX_STEPS` | 是否默认开启看屏感知（默认关闭）与单次操屏最大步数（默认 `30`）。 |
| `SKYDIVE_ALLOW_SLOW_BASH` | 是否允许慢反思阶段调用 `run_bash`（默认 `0` 关闭，保持操屏为纯键鼠操作）。 |
| `AVATAR_DATA_DIR` | 本地状态、日志与记忆存储目录，默认 `assistant/.joi-data`。 |

---

## 四、独立网页模式与验证命令

独立浏览器入口（可选）：

```bash
cd assistant
.venv/bin/python -m uvicorn avatar_lite.app:create_app --factory --host 127.0.0.1 --port 8765 --ws-max-size 65536
# 浏览器打开 http://127.0.0.1:8765/avatar
```

开发验证：

```bash
cd assistant
.venv/bin/python -m unittest discover -s tests -v
node --check plugin/client.js && node --check plugin/index.js && node --check web/avatar.js
```

## 常见问题

- **连接新 H3 服务时报窗口超限？** 当前版本已在 `video.start` 阶段自动将 `window_s` 收敛到服务端公布的 `max_window_s`（并记录 `h3.window_clamped`）。
- **本机能直接连根目录的 `python run.py serve` 吗？** 可以。根目录 `python run.py serve`（或 `bootstrap.py serve`）已在同端口（默认 `8834`）提供原生 WebSocket `pcm_stream` 接口 `ws://127.0.0.1:8834/v1/realtime/video`；如跨机连接，在 GPU 端启动时加 `--host 0.0.0.0`，填入启动日志打印的 `DSH Plugin H3_WS_URL` 即可直连。
- **插件移动到了其他目录？** 默认 `plugin/index.js` 自动查找上一级目录作为后端目录；如单独复制了 `plugin/`，请在 DSH profile 的插件配置中填写 `serviceDir`（及可选的 `python` 路径）。
- **macOS 操屏/看屏权限提示？** 首次开启「看屏」或「操屏」时，需在 macOS **系统设置 → 隐私与安全性** 中为宿主终端 / DSH Desktop 授予 **屏幕录制** 与 **辅助功能** 权限。

## 参考与致谢

- **[MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)**（MiG-NJU）：本助手的桌面电脑操控引擎（`avatar_lite/computer_use.py`）参考并对齐了 MiniSkydive 的双模式闭环架构（`FAST_ACTION` 1-action-per-step + `LOW_THINK_REFLECT` JSON 视觉验收）、Append-Only 共享前缀缓存记忆、精确像素坐标与红十字落点自校准以及循环检测机制。
- **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) / SenseVoice**：提供低延迟本地 CPU 语音识别能力。
- **[Mem0](https://github.com/mem0ai/mem0)** & **[Silero VAD](https://github.com/snakers4/silero-vad)**：提供本地长期记忆管理与语音端点检测。
