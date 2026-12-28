<h1 align="center"><a href="https://joi.qq.com/"><img src="docs/gallery/joi-avatar.webp" width="100%" alt="JOI Avatar · 数字人与声波主题插画"></a></h1>
<h3 align="center">实时语音驱动数字人</h3>

<p align="center">
  <a href="https://github.com/Tencent/Joi-C1-Avatar/stargazers"><img src="https://img.shields.io/github/stars/Tencent/Joi-C1-Avatar?style=flat&amp;logo=github&amp;label=Stars&amp;color=1F2328" alt="GitHub stars"></a>
  <a href="https://joi.qq.com/"><img src="https://img.shields.io/badge/Project-joi.qq.com-1478E8?style=flat" alt="JOI 项目主页"></a>
  <a href="https://huggingface.co/tencent/Joi-C1-Avatar"><img src="https://img.shields.io/badge/Hugging%20Face-Turbo-F3B61F?logo=huggingface&amp;logoColor=white" alt="Hugging Face 权重"></a>
  <a href="https://joi.qq.com/#demos"><img src="https://img.shields.io/badge/Watch-Video%20Gallery-7954D1?logo=youtube&amp;logoColor=white" alt="项目样片"></a>
  <a href="LICENSE_Code.txt"><img src="https://img.shields.io/badge/JOI%20Code-Apache%202.0-187C70" alt="JOI 代码 · Apache License 2.0"></a>
  <a href="LICENSE-Model.txt"><img src="https://img.shields.io/badge/Model-MiniMax%20H3-495C82" alt="模型 · MiniMax H3 社区许可协议"></a>
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b>　 · 　<a href="#用-ai-助手安装并启动">AI 助手与 Skill</a> · <a href="#快速开始">快速开始</a> · <a href="docs/prompts.md">提示词指南</a> · <a href="docs/weights.md">权重指南</a> · <a href="docs/service.md">本机 API</a></p>

给 **JOI Avatar** 一张人像和一段语音，即可生成口型同步的 MP4，也可以启动连续会话，在数字人播报过程中随时替换语音或调整动作提示词。当前开源的 Turbo 运行时基于 MiniMax H3 构建。

- **JOI C1-Avatar Turbo** — 面向消费级显卡的实时版，支持 **RTX 4090（24 GB）**与 **RTX 50 系显卡（最低 16 GB 显存）**，兼顾生成速度与画质。
- **JOI C1-Avatar（标准版）** — 面向**双卡 H800** 的高清实时版（1080p）。
- **JOI C1-Avatar Pro** — 云端服务（**即将推出**）。

**代码与模型分开发布。** JOI 团队独立开发的命令行入口、本地工作台、安装部署与校验工具采用 [Apache License 2.0](LICENSE_Code.txt)。推理流程基于 MiniMax H3，H3 相关材料及 [Turbo 权重](https://huggingface.co/tencent/Joi-C1-Avatar)适用 [MiniMax H3 社区许可协议](LICENSE-Model.txt)。

## 实时推理性能

| 版本 | 显卡配置 | 分辨率 | 生成速度 | 获取方式 |
| --- | --- | --- | --- | --- |
| **JOI C1-Avatar Turbo** | 1 × RTX 4090 / 50 系（≥ 16 GB）<br>1 × RTX 5090 | **540p**<br>**360p → 720p** | 实时（**29 fps**）<br>实时（**25 fps**） | 本仓库开源 |
| **JOI C1-Avatar**（标准版） | 2 × H800 | **360p → 1080p**（需搭配 JOI-Refiner） | 实时（**28 fps**） | 即将开源 |
| **JOI C1-Avatar Pro** | 云端服务 | 高清 | 实时 | 即将推出 |

<p align="center"><a href="https://joi.qq.com/#tiers"><b>▶ 点击链接查看更多可视化结果（joi.qq.com/#tiers）↗</b></a></p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_stylized.webp" width="90%" alt="Pro（1080p）· Standard（1080p）· 5090 Turbo（720p）· 4090 Turbo（540p）风格化形象同屏对比"></a>
</p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_realistic.webp" width="90%" alt="Pro（1080p）· Standard（1080p）· 5090 Turbo（720p）· 4090 Turbo（540p）歌唱舞台同屏对比"></a>
</p>

<details>
<summary><b>展开全部 6 条精选多档对比直链</b></summary>

| 样片 | 画幅 | Pro (1080p) | Standard (1080p) | 5090 Turbo (720p) | 4090 Turbo (540p) |
| --- | :---: | :---: | :---: | :---: | :---: |
| 星星眼 · 捧脸惊叹 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_4090.mp4) |
| 小恶魔角 · 蝙蝠翅膀 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_4090.mp4) |
| 眨眼挥爪 · 粉色爱心 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_4090.mp4) |
| 歌唱舞台 · 节拍口型 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_singing_06_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_singing_06_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_singing_06_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_singing_06_4090.mp4) |
| 情绪表达 · 细腻微表情 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_emotion_01_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_emotion_01_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_emotion_01_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_emotion_01_4090.mp4) |
| 电影对白 · 光影质感 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_open_film_06_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_open_film_06_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_open_film_06_5090.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_open_film_06_4090.mp4) |

</details>

## 所需仓库与权重

**本仓库目前提供 JOI C1-Avatar Turbo，支持单张 RTX 4090（24 GB）及 RTX 50 系显卡（最低 16 GB 显存）。**

本地代码仓库包含推理运行时；准备工具会按需从各来源下载所需模型文件，并逐项校验 [SHA-256 摘要](scripts/turbo_assets.json)。Turbo 权重托管在 Hugging Face 的 [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar)，也可直接将已校验的本地 Turbo 权重放置在 `JOI_MODEL_ROOT` 下。

| 来源 | 所需文件 | 模型目录下的存放位置 |
| --- | --- | --- |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | [H3 · W4A8](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/turbo/avatar.pt) 与 [H3 微调版 TAEH3](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/taeh3.safetensors)（基于原版在 H3 latent 上微调，修复原版牙齿偏青蓝与面部噪点问题）；可选 720p 超分权重详见[权重指南](docs/weights.md) | `weights/turbo/` 与 `weights/` |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | [视频 VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/vae)、[音频 VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/audio_vae)、[处理器配置与第 14 个文本分片](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/text_encoder) | `models/MiniMax-H3/` |
| [Unsloth Qwen3-VL-32B](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) | [Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF/blob/b9262a359f54dead8e2609f6146e2fc3398fd0d9/Qwen3-VL-32B-Instruct-Q4_K_M.gguf) | `models/` |
| [Qualcomm AIMET Model Zoo](https://github.com/quic/aimet-model-zoo) | [QuickSRNet_Small 1.5×](https://github.com/quic/aimet-model-zoo/releases/download/phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar)（BSD 3-Clause，默认 540p `sr528` 本地自动转换） | `weights/` |

Turbo 主干权重（`weights/turbo/avatar.pt`）配套提供 JOI 微调版 `taeh3.safetensors` 轻量解码权重（原版上游 TAEH3 在 H3 上存在牙齿偏蓝与局部色偏伪影，已针对 H3 微调修复，`prepare` 会自动升级旧版文件）。首次准备时，脚本会从 H3 第 14 个文本分片提取视觉塔，并由 Unsloth 量化 GGUF 在本地生成分层缓存。无需下载完整 H3 主干、第 1–13 个文本分片或单独的 Qwen 视觉投影文件。可选 720p 超分权重与配置方式见[权重指南](docs/weights.md)。

<details>
<summary><b>手动安装、复用已有模型与离线部署</b></summary>

请按以下目录结构放置于 `JOI_MODEL_ROOT`（默认指向代码仓库旁的 `../joi-avatar-models`）。若需在其他机器下载，请参考[固定版本下载命令与文件清单](docs/weights.md)。

```text
joi-avatar-models/
├── weights/
│   ├── taeh3.safetensors
│   ├── quicksrnet_small_1.5x.safetensors
│   ├── recavsr_720p/          # 可选 720p 超分权重（见 docs/weights.md）
│   └── turbo/
│       └── avatar.pt
└── models/
    ├── MiniMax-H3/
    │   ├── vae/
    │   ├── audio_vae/
    │   └── text_encoder/
    ├── Qwen3-VL-32B-Instruct-Q4_K_M.gguf
    └── qwen_text_encoder/
        └── llm_layers/
```

安装脚本在使用前会校验已有文件。校验通过后可将 GGUF 移至备份盘，但请保留生成的全部 51 个分层文件。如需使用兼容镜像源，请同时设置 `JOI_HF_REPO` 和固定为 40 位提交号的 `JOI_HF_REVISION`。

</details>

## 用 AI 助手安装并启动

先将本项目克隆到本地目录，并在支持执行本地命令的 AI 助手中打开该目录。本仓库内置两个配套 Skill，分别用于部署 GPU 模型推理服务和安装 CPU 端 DSH 语音数字人插件。支持 Skill 的助手可直接按名称调用；不支持时，请让助手读取对应的 `SKILL.md` 并按步骤执行。

| Skill | 文件位置 | 适用范围 |
| --- | --- | --- |
| `$setup-joi-avatar-turbo` | [skills/setup-joi-avatar-turbo/SKILL.md](skills/setup-joi-avatar-turbo/SKILL.md) | 单卡 RTX 4090 / RTX 50 系（≥ 16 GB 显存，SM ≥ 8.9）部署 **JOI C1-Avatar Turbo** 运行时、工作台、直播页与实时 WebSocket（`ws://<host>:<port>/v1/realtime/video`） |
| `$setup-joi-avatar-dsh` | [skills/setup-joi-avatar-dsh/SKILL.md](skills/setup-joi-avatar-dsh/SKILL.md) | 纯 CPU 安装 **DSH Desktop / CLI Web** 语音数字人插件及本地桥接服务（`assistant/`），接入 Turbo 实时 WebSocket |

### 1. 模型推理服务（`$setup-joi-avatar-turbo`）

请将示例中的路径替换为你拥有使用权限的图片和音频文件。

> 请读取 `skills/setup-joi-avatar-turbo/SKILL.md`，在单张 GPU 上安装并启动 JOI C1-Avatar Turbo，使用 `upload` 模式和默认 540p 输出。先检查环境、磁盘空间和已有文件，安装依赖、准备权重并校验 SHA-256 与 CUDA。通过本地服务用 `portrait.png` 和 `speech.wav` 生成一段视频，完整解码并核对音频、帧数和输出分辨率。通过后在后台启动工作台服务，检查健康状态、就绪状态、首页、直播页与 WebSocket 接口。返回工作台和直播页链接、供 DSH 插件接入的实时 WebSocket 地址（`ws://<host>:<port>/v1/realtime/video`）、进程 PID、停止命令、MP4 与报告路径、生成帧率及峰值显存。如遇失败请指出具体步骤；需要权限访问时提醒我在本机登录。

`setup` 会安装环境、准备并验证模型，通过临时服务跑完一次推理验证后自动退出。持续运行请使用 `serve`。全新安装需使用 CPython 3.11；已有兼容环境可加 `--current`。若下载受限，请先在本机执行 `hf auth login`。

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --image portrait.png --audio speech.wav
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload
```

在另一个终端中执行以下命令检查服务状态。对于已安装好的环境，可用 `verify` 重新校验文件与 CUDA，或用 `smoke` 配合相同素材参数单独复测推理。

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload
```

[工作台](http://127.0.0.1:8834/) · [直播页](http://127.0.0.1:8834/live) · 实时 WebSocket `ws://127.0.0.1:8834/v1/realtime/video`（局域网客户端连接请加 `--host 0.0.0.0`）· 在服务终端按 Ctrl+C 停止。如暂未准备测试素材，可按下方手动步骤先完成环境与权重准备，推理验证待提供素材后再运行。

### 2. DSH 语音数字人插件（`$setup-joi-avatar-dsh`）

安装纯 CPU 端 DSH 插件，并将其指向第 1 步输出的 WebSocket 地址（或任意远程 H3 WebSocket 服务）。DeepSeek API Key 请直接在插件悬浮小窗内输入，不要在聊天窗口中粘贴密钥。

> 请读取 `skills/setup-joi-avatar-dsh/SKILL.md`，在本机安装 `assistant/` 下的 DSH 语音数字人插件。先运行 `plan` 检查环境，创建独立的 CPU 虚拟环境并下载 Silero VAD，将 `H3_WS_URL` 配置为 `ws://127.0.0.1:8834/v1/realtime/video`（或我提供的远程 WebSocket 地址），将插件注册到 DSH（或输出 `assistant/plugin` 路径供 DSH Desktop 导入），最后运行 `diagnose --probe-url` 验证 WebSocket 连通性。

```bash
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install --h3-url ws://127.0.0.1:8834/v1/realtime/video
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

## 快速开始

请使用 **CPython 3.11**、Windows x64 或 Linux x86_64，以及兼容 CUDA 12.8 的 NVIDIA 驱动。Linux 预编译 FlashAttention wheel 需要 glibc 2.32 及以上版本。以下步骤假定你已将本仓库代码克隆到本地。

### 1. 获取代码并安装依赖

将本项目克隆到本地后，在仓库根目录打开终端。安装 Skill 会自动配置固定版本的 CUDA 依赖栈；手动依赖清单统一归类在 [`requirements/`](requirements/README.md)。

```bash
# 在本地代码仓库根目录运行。
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload
```

`plan` 仅报告缺失文件与可用磁盘空间，不会下载任何内容。`install` 会创建 `.venv`，并安装 PyTorch 2.8、Triton、Comfy Kitchen、HTTP/WebSocket 组件以及经过校验的 FlashAttention 2 wheel（Windows 上会使用 triton-windows 与社区版 FlashAttention wheel）。运行时会自动按显卡架构选择支持的最高注意力后端（`FA4 → FA3 → FA2 → SDPA`，SM ≥ 8.9）。

### 2. 激活环境并准备权重

按你的操作系统执行对应命令。如需将模型放到其他磁盘，请在同一终端内设置 `JOI_MODEL_ROOT`。

**Windows · PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
# 可选
# $env:JOI_MODEL_ROOT = 'D:\models\joi-avatar'
```

**Linux · Bash**

```bash
source .venv/bin/activate
# 可选
# export JOI_MODEL_ROOT="$HOME/models/joi-avatar"
```

运行下方命令自动下载并校验全部所需权重（仅在访问受限镜像或需要鉴权时先执行 `hf auth login`）：

```bash
python run.py assets prepare --scope upload
```

如果只想先准备上游组件、暂不下载 Turbo 权重，可以先执行 `python run.py assets prepare --scope upload --upstream-only`。

### 3. 生成视频

```bash
python run.py serve --open
```

- **[工作台](http://127.0.0.1:8834/)** — 选择 **上传素材**，添加人像和语音，点击 **生成视频**，完成后即可下载 MP4 与性能报告（工作台与直播页自动适配中英文浏览器语言，并支持右上角 **EN / 中文** 一键切换）。
- **[连续推理](http://127.0.0.1:8834/live)** — 启动循环会话，随时替换语音或更新动作提示词，结束后点击「停止」释放显存。
- **[本机 API 与 WebSocket](docs/service.md)** — 接入单次生成、HTTP 连续会话或实时 WebSocket 接口（`ws://127.0.0.1:8834/v1/realtime/video`，可直接对接 `assistant/` DSH 插件）。默认仅监听本机回环地址（受信任局域网可加 `--host 0.0.0.0`），同一时间只执行一个 GPU 任务。

后续启动时，Windows 可直接运行 `launch.bat`，Linux 可运行 `bash launch.sh --serve`。若不打开浏览器、仅通过命令行生成单条视频，请将下方文件名替换为你自己的素材。

```bash
python run.py infer --image portrait.png --audio speech.wav --prompt "她开心地对着镜头挥手，露出灿烂的大笑，眼睛弯成月牙。"
```

生成的 MP4 与 JSON 报告保存在 `outputs/turbo/`。工作台还会在 `outputs/` 中保存上传素材与条件缓存，使用完毕后请及时清理敏感素材。

### 4. 实测有效 Turbo 提示词示例

整理自 151 组 Turbo 实测（`sr528` 540p + JOI H3 微调版 TAEH3）。建议 5 秒片段控制 **1–2 个动作**，完整中英双语提示词库（含带语音、表情、手势、氛围特效、桌面 Agent 状态机、卡通宠物与结构化锁人模板）见 [docs/prompts.md](docs/prompts.md)：

| 场景分类 | 实测有效中文提示词 |
| --- | --- |
| **带语音 + 挥手打招呼** | `她开心地对着镜头挥手，露出灿烂的大笑，眼睛弯成月牙。` |
| **带语音 + 汇报讲解** | `她一边说话一边认真地点头，双手在胸前比划着解释，说到重点时竖起食指。` |
| **手势（比耶 + 眨眼）** | `她开心地举起手比出剪刀手，歪着头俏皮地眨眨眼，露出甜甜的笑容。` |
| **氛围特效（樱花雨）** | `漫天粉白的樱花花瓣缓缓飘落，她伸出手去接住花瓣，仰起脸惊喜地笑着，周围闪烁着柔和的光点。` |
| **桌面 Agent 呼吸待机** | `她保持着轻微的自然呼吸感，偶尔眨眼，目光温柔地看着镜头。` |
| **桌面 Agent 灵光一闪** | `她突然眼睛一亮，抬起头，竖起食指，开心地露出笑容，像想到了好主意。` |

<details>
<summary><b>校验安装状态或运行预编码样例</b></summary>

```bash
python run.py assets status
python run.py assets verify --scope upload
```

预编码样例为可选项且单独分发。如果你本地已有 `cache/validation/sample-00000004.pt`，可以按以下更轻量的流程运行，无需下载 Qwen 或 H3 编码器。

```bash
python run.py assets prepare --scope demo --case 04
python run.py infer --case 04 --cycles 3
```

</details>

## DSH 桌面语音数字人助手插件

[`assistant/`](assistant/README.md) 提供了可选的纯 CPU 语音驱动数字人助手插件与本地桥接服务，面向 **DeepSeek Harness (DSH Desktop / CLI Web，AI 桌面/网页助手框架)**，同时也内置独立浏览器模式（`/avatar`），无需 DSH 也可单独体验：

<p align="center">
  <video src="docs/gallery/dsh_assistant_demo.mp4" poster="docs/gallery/dsh_assistant_demo_poster.webp" width="90%" controls playsinline>
    <a href="docs/gallery/dsh_assistant_demo.mp4"><img src="docs/gallery/dsh_assistant_demo_poster.webp" width="90%" alt="JOI Avatar DSH 桌面语音数字人助手演示"></a>
  </video>
</p>
<p align="center"><a href="docs/gallery/dsh_assistant_demo.mp4"><b>▶ 观看 / 下载 DSH 语音数字人演示视频（MP4，约 2 MB）</b></a></p>

- **一键安装**：运行 `bash assistant/install.sh`（Windows 运行 `assistant\install.bat`），或调用安装 Skill [`skills/setup-joi-avatar-dsh`](skills/setup-joi-avatar-dsh/SKILL.md)，即可创建独立 CPU `.venv`、安装依赖、下载 Silero VAD ONNX 模型并生成本地配置。
- **独立悬浮小窗**：支持 Document Picture-in-Picture / 独立弹窗（未开播前即可置顶，自动适配横/方/竖图比例），停靠在 DSH 对话窗口一侧，不遮挡主界面。
- **首帧图自动适配 H3 Prompt**：上传任意自定义人像首帧图，自动适配结构化 H3 Prompt（`<Subject 1>`、`<Subject 2>`、服饰、场景及动作更新）。
- **Mem0 长期记忆**：基于 `mem0ai` + 本地 FastEmbed ONNX + 嵌入式 Qdrant，并内置记忆管理标签页。
- **桌面看屏与电脑操控（参考 [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)）**：内置本地 SenseVoice 语音识别、一键看屏、支持语音切换的三态执行模式（`自动 / 操屏 / 后台`），以及对齐 MiniSkydive 的纯键鼠双模式（`FAST_ACTION` + `LOW_THINK_REFLECT`）macOS & Windows 桌面操控引擎，具备 Append-Only 前缀缓存记忆、像素坐标红十字落点自校准、防误触语音纠偏与 `Esc` 急停。

`$setup-joi-avatar-dsh` Skill 的调用方式见上方[用 AI 助手安装并启动](#用-ai-助手安装并启动)，完整安装与使用说明见 [assistant/README.md](assistant/README.md)（[English Guide](assistant/README_en.md)）。

## TODO

- [ ] **JOI C1-Avatar（标准版）** — 发布标准版代码与权重（双卡 H800，`360p → 1080p`，28 fps，需搭配 **JOI-Refiner**）。
- [ ] **JOI-Refiner** — 开源发布 JOI-Refiner 实时视频超分与画质增强代码及权重。
- [ ] **更低显存显卡支持** — 适配更低显存（< 16 GB）的消费级显卡。

## 致谢

感谢以下项目与贡献者，各组件的许可与修改说明见[第三方声明](THIRD_PARTY_NOTICES.md)。

| 项目 | 贡献 |
| --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 基础视频模型、音视频编码器与推理实现 |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [Unsloth](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | 多模态编码、量化权重与 GGUF 读取工具 |
| [TAEHV](https://github.com/madebyollin/taehv) | TAEH3 轻量视频解码架构与基础权重（MIT；由 JOI 针对 H3 微调） |
| [QuickSRNet](https://github.com/quic/aimet-model-zoo) | 轻量 1.5× 视频超分（BSD 3-Clause） |
| [ReCaVSR](https://github.com/kopperx/ReCaVSR) · [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 因果流式视频超分与 FlashDecoder-S 架构（Apache-2.0；由 JOI 微调 720p 超分权重） |
| [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Triton](https://github.com/triton-lang/triton) | 量化矩阵运算、注意力机制与融合算子 |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | `assistant/` 桌面电脑操控引擎参考架构（`FAST_ACTION` / `LOW_THINK_REFLECT` 双模式闭环、Append-Only 前缀缓存与红十字落点自校准） |

## 许可与分发

- **JOI 自研代码**采用 [Apache License 2.0](LICENSE_Code.txt)（另见 [LICENSE](LICENSE)），涵盖独立开发的 [CLI](run.py)、[工作台前端](scripts/studio/)、[部署工具](skills/setup-joi-avatar-turbo/)、[权重打包工具](tools/stage_weights.py)以及 720p 超分运行时集成代码（`avatar/h3/recavsr720.py`）；托管在 Hugging Face 的 JOI 微调 720p 超分权重（`weights/recavsr_720p/`）同样采用 Apache License 2.0。
- **MiniMax H3 材料及衍生内容**仍受 [MiniMax H3 社区许可协议及可接受使用政策](LICENSE-Model.txt)（上游原文见 [licenses/MiniMax-H3.txt](licenses/MiniMax-H3.txt)）约束。Apache 2.0 授权不覆盖受 H3 协议约束的推理代码及其修改、原始 H3 权重或衍生 Turbo 权重。H3 协议的适用地域不包括欧盟、英国、韩国及美国，使用、商用或再分发前请先核对相关条款。
- **第三方组件**（含 `avatar/h3/recavsr/` 下基于 Apache License 2.0 集成的 ReCaVSR / Wan2.2 推理模块）保留各自原有许可与源文件声明，详见 [NOTICE](NOTICE) 与[第三方声明](THIRD_PARTY_NOTICES.md)。

请仅使用获授权的人像与语音素材，并对生成内容进行明确标注。

## 社区交流

欢迎扫描下方二维码加入 **Joi-C1-Avatar** 微信交流群，反馈问题、交流部署经验并获取最新动态。

<p align="center">
  <img src="docs/gallery/wechat_group_qr.jpg" width="260" alt="Joi-C1-Avatar 微信交流群二维码">
</p>

## 引用

如果 **JOI C1-Avatar** 对你的研究或项目有所帮助，欢迎引用我们的论文（[arXiv:2612.35768](https://arxiv.org/abs/2612.35768)）：

```bibtex
@misc{li2026joi1realtimecausal,
  title         = {Joi 1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence},
  author        = {Zhengjia Li and Mingjun Zhao and Xiaopeng Sun and Siqi Chen and Jie Yang and Haolan Chen and Yanyifan Wang and Zhehao Fan and Jia He and Xiangheng He and Junjie Zhang and Wenbin Liu and Jinbo Huang and Peng Cao and Jian Tang and Jiang Bian and Zang Li and Yu Xu},
  year          = {2026},
  eprint        = {2612.35768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35768}
}
```

## Star History

<a href="https://star-history.com/#Tencent/Joi-C1-Avatar&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
 </picture>
</a>
