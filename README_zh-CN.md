<p align="center"><a href="https://joi.qq.com/"><img src="docs/gallery/joi-avatar.webp" width="100%" alt="Joi C1-Avatar · 数字人与声波主题头图"></a></p>
<h1 align="center">Joi C1-Avatar：单张消费级显卡实时流式数字人</h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/Tencent/Joi-C1-Avatar/stargazers"><img src="https://img.shields.io/github/stars/Tencent/Joi-C1-Avatar?style=flat&amp;logo=github&amp;label=Stars&amp;color=1F2328" height="20" alt="GitHub stars"></a>
  <a href="https://joi.qq.com/"><img src="https://img.shields.io/badge/Project-joi.qq.com-1478E8?style=flat" height="20" alt="Joi 项目主页"></a>
  <a href="https://arxiv.org/abs/2612.35768"><img src="https://img.shields.io/badge/Technical%20Report-arXiv-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" height="20" alt="arXiv 论文"></a>
  <a href="https://huggingface.co/tencent/Joi-C1-Avatar"><img src="https://img.shields.io/badge/Model-Hugging%20Face-F3B61F?style=flat&amp;logo=huggingface&amp;logoColor=white" height="20" alt="Hugging Face 权重"></a>
  <a href="https://joi.qq.com/#demos"><img src="https://img.shields.io/badge/Watch-Video%20Gallery-7954D1?style=flat&amp;logo=youtube&amp;logoColor=white" height="20" alt="项目样片"></a>
  <a href="LICENSE_Code.txt"><img src="https://img.shields.io/badge/Joi%20Code-Apache%202.0-187C70?style=flat" height="20" alt="Joi 代码 · Apache License 2.0"></a>
  <a href="LICENSE-Model.txt"><img src="https://img.shields.io/badge/Model-MiniMax%20H3-495C82?style=flat" height="20" alt="模型 · MiniMax H3 社区许可协议"></a>
</p>

<p align="center">
  <a href="#key-features">核心特性</a> · <a href="#demos">效果演示</a> · <a href="#performance">推理性能</a> · <a href="#architecture">架构与组件</a> · <a href="#prompting">提示词指南</a> · <a href="#quick-start">快速开始</a> · <a href="#ai-assistant-setup">AI 助手部署</a>
</p>

<p align="justify"><strong>Joi C1-Avatar</strong> 是基于 <strong>MiniMax H3</strong> 构建的实时因果流式数字人生成模型。只需输入一张人像与连续语音，即可按块流式生成口型精准、动作自然的实时数字人视频——支持播报中随时替换语音与动作提示词，并在<strong>单张消费级显卡</strong>上实现长时间稳定连续推流。</p>

<a id="key-features"></a>
## ✨ 核心特性

- **⚡ 单张消费级显卡实时推流。** **Joi C1-Avatar Turbo** 在**单张消费级显卡**上即可实现实时推流，无需多卡集群即可低延迟起播并实时切换语音与动作指令。参见[实时互动演示](#live-demo)与[性能对比表](#performance)。
- **♾️ 长时间稳定维持，零漂移不断流。** 专为连续无上限的实时直播与长对话设计，而非孤立短片段。通过因果 KV 缓存身份锚定与周期性 Clean-KV 刷新，在分钟级乃至更长连续流与数十次动作指令切换下，依然保持人物五官、视线、服饰与光影稳定一致。参见[长时稳定性展示](#long-horizon-stability)。
- **🎬 高保真画质与全风格表现力。** 兼顾说话与歌唱的高精度口型同步、自然手势与丰富微表情，泛化覆盖写实人像、3D / 二次元角色与卡通宠物。参见[多风格效果展示](#visual-quality)。

## 📣 最新动态

- **[2026-12]** 新增**多档显卡实时配置体系与内置测试样例**（详见 [**`docs/configs.md`**](docs/configs.md)）升级 **CPU 文本编码多架构自动加速与全链路条件缓存**。
- **[2026-12]** 正式开源 **Joi C1-Avatar Turbo** 推理运行时与权重（[`tencent/Joi-C1-Avatar`](https://huggingface.co/tencent/Joi-C1-Avatar)），同步发布本地工作台 / Live WebSocket 服务、纯 CPU **DSH 桌面语音数字人助手插件**（`assistant/`）与一键安装 Skill（`$setup-joi-avatar-turbo`、`$setup-joi-avatar-dsh`）。
- **[2026-12]** 发布技术报告 *Joi C1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence*（[arXiv:2612.35768](https://arxiv.org/abs/2612.35768)）。

<a id="demos"></a>
## 🎬 效果演示

<a id="live-demo"></a>
### 1. 实时交互推流与即时响应

<table>
<tbody>
<tr>
<td align="center" valign="top" width="58%">

https://github.com/user-attachments/assets/8dbb48f3-696b-4a50-9479-30a8c52bd0dd

</td>
<td align="left" valign="middle" width="42%">
<p>一镜展示 <strong>Joi C1-Avatar</strong> 搭配 <a href="assistant/README.md"><code>assistant/</code></a> 语音数字人助手的全链路体验：在单次连续会话中实时完成自然语音对话、口型与手势联动、后台联网查天气及自动操控桌面日程。</p>
<ul>
<li><b>实时吞吐：</b>单卡 RTX 4090 / 50 系（≥ 16 GB）稳态 29 fps</li>
<li><b>实时可控：</b>支持对话中即时插话、动态替换语音与动作提示词、不断流连续生成</li>
<li><b>快速体验：</b><a href="#ai-assistant-setup"><code>$setup-joi-avatar-dsh</code></a> · <a href="assistant/README.md">助手使用指南</a></li>
</ul>
</td>
</tr>
</tbody>
</table>

<a id="long-horizon-stability"></a>
### 2. 长时间稳定维持 · 零漂移连续推流

只需在会话开始时输入一次参考人像，即可持续不断流生成。因果 Sink 身份锚定与周期性 Clean-KV 刷新机制有效抑制长序列累计误差，在**分钟级长镜头与数十次连续动作切换**下依旧不漂移、不崩坏、无色偏。

<!-- 可选：上传多时间点截取拼接的长流视频（如 00:05 · 00:45 · 01:30 · 02:00+）后，直接将 GitHub user-attachments 链接贴在此处即可原地播放 -->

- **长时身份与光影锁定** — 跨越连续多轮动作变化，人物五官结构、眼神焦点、发丝服饰纹理与场景光影保持高度一致。
- **自然状态平滑切换** — 同一连续流内无缝衔接自然呼吸待机、情绪对话、舞台歌唱与大幅度手势动作。
- **完整长流实测样片** — [▶ 前往 joi.qq.com/#demos 观看 130 秒连续多指令零漂移长流演示 ↗](https://joi.qq.com/#demos)

<a id="visual-quality"></a>
### 3. 多风格与多档画质对比

覆盖写实舞台演唱、电影级微表情特写、3D / 二次元风格化角色与卡通萌宠，支持横屏（`16:9`）、竖屏（`9:16`）与方图（`1:1`）多画幅实时输出。

<!-- 可选：3 列内嵌视频墙（将 3 条短片拖入 GitHub 获取 user-attachments 链接后取消注释即可）
<table>
<thead>
<tr>
<th align="center" width="33%">写实舞台歌唱</th>
<th align="center" width="33%">3D / 二次元角色</th>
<th align="center" width="33%">自然对白与手势</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="top" width="33%">URL_1</td>
<td align="center" valign="top" width="33%">URL_2</td>
<td align="center" valign="top" width="33%">URL_3</td>
</tr>
</tbody>
</table>
-->

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_stylized.webp" width="90%" alt="Pro（1080p）· Standard（1080p）· 5090 Turbo（720p）· 4090 Turbo（720p）风格化形象同屏对比"></a>
</p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_realistic.webp" width="90%" alt="Pro（1080p）· Standard（1080p）· 4090 Turbo（540p）歌唱舞台同屏对比"></a>
</p>

<p align="center"><a href="https://joi.qq.com/#tiers"><b>▶ 点击查看更多同屏多档可视化对比（joi.qq.com/#tiers）↗</b></a></p>

<details>
<summary><b>展开全部 6 条精选多档对比直链（1:1 &amp; 16:9）</b></summary>

| 样片 | 画幅 | Pro (1080p) | Standard (1080p) | 4090 Turbo (1:1 720p / 16:9 540p) |
| --- | :---: | :---: | :---: | :---: |
| 星星眼 · 捧脸惊叹 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_4090.mp4) |
| 小恶魔角 · 蝙蝠翅膀 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/catgirl_01_devil_4090.mp4) |
| 眨眼挥爪 · 粉色爱心 | 1:1 | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_pro.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_4090.mp4) |
| 歌唱舞台 · 节拍口型 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_singing_06_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_singing_06_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_singing_06_4090.mp4) |
| 情绪表达 · 细腻微表情 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_emotion_01_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_emotion_01_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_emotion_01_4090.mp4) |
| 电影对白 · 光影质感 | 16:9 | [▶ 观看](https://joi.qq.com/assets/gallery/G_open_film_06_1080p.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_open_film_06_standard.mp4) | [▶ 观看](https://joi.qq.com/assets/tiers/G_open_film_06_4090.mp4) |

</details>

<a id="performance"></a>
## ⚡ 实时推理性能

本仓库开源面向消费级单卡的 **Joi C1-Avatar Turbo**，同时规划了高清 **标准版（Standard）** 与云端 **Pro** 版本：

| 版本 | 显卡配置 | 分辨率 | 生成速度 | 获取方式 |
| --- | --- | --- | --- | --- |
| **Joi C1-Avatar Turbo** | 1 × RTX 4090 / 50 系（≥ 16 GB） | **360p → 720p** | 实时（**24–29 fps**） | 本仓库开源 |
| **Joi C1-Avatar**（标准版） | 1 × H800 / H100 / H200 | **360p → 720p**（需搭配 Joi-Refiner） | 实时（**25 fps**） | 即将开源 |
| **Joi C1-Avatar Pro** | 云端服务 | 高清 | 实时 | 即将推出 |

各消费级显卡档位（**RTX 4090 / 4090 D**、**RTX 50 系 16 GB**、**RTX 5090 D**、**RTX 5090**）的实时默认配置、同卡备选方案、JSON 参数与内置测试样例，详见 [**`docs/configs.md`**](docs/configs.md)（命令行执行 `python run.py presets` 可自动探测本机显卡推荐档位）。

<!-- BEGIN:PRESET_MATRIX -->
<details>
<summary><b>展开各显卡实时配置速查表（RTX 4090 / 50 系 16 GB / 5090 D / 5090）与一键测试命令</b></summary>

下表仅列举可稳定实时（≥ 24 FPS）的配置；完整 JSON 参数、显存说明与全部测试样例见 [**`docs/configs.md`**](docs/configs.md)，或运行 `python run.py presets` 自动探测本机显卡。

| 显卡档位 | 默认实时配置（JSON） | 输出与速度 | 同卡实时备选 | 一键样例测试命令 |
| --- | --- | --- | --- | --- |
| **RTX 4090 / 4090 D (24 GB, SM89)** | [`rtx4090_720p_square`](configs/presets/rtx4090_720p_square.json) | 720×720 · 24–27 FPS | [`rtx4090_540p_rect`](configs/presets/rtx4090_540p_rect.json)（需要输出 16:9 横屏或 9:16 竖屏长图，或追求更高帧率（~29 FPS））；[`native_448p_square`](configs/presets/native_448p_square.json)（需要免超分轻量方图（不下载 10 GiB ReCaVSR 权重，低显存占用）） | `python run.py infer --preset rtx4090_720p_square --example hanfu_star_eyes` |
| **RTX 50 系 16 GB（RTX 5080 / 5070 Ti, SM120）** | [`rtx50_16g_540p`](configs/presets/rtx50_16g_540p.json) | 960×528 / 528×960 / 528×528 · 26–29 FPS | [`native_448p_square`](configs/presets/native_448p_square.json)（偏好方图原生直出 448×448（无超分，更省显存与延迟））；[`native_352p`](configs/presets/native_352p.json)（极限低显存 / 最低延迟调试（原生 352p，无超分）） | `python run.py infer --preset rtx50_16g_540p --example stage_singing_16x9` |
| **RTX 5090 D (32 GB, SM120, 2375 TOPS)** | [`rtx5090d_720p`](configs/presets/rtx5090d_720p.json) | 1280×720 / 720×1280 / 720×720 · 27.1 FPS steady (640.2 ms median chunk) | [`native_448p_square`](configs/presets/native_448p_square.json)（免下载 ReCaVSR-5B 权重，原生 448×448 极速方图（无超分，29+ FPS））；[`native_352p`](configs/presets/native_352p.json)（免下载 ReCaVSR-5B 权重，原生 352p 全画幅最低延迟调试（无超分，29+ FPS）） | `python run.py infer --preset rtx5090d_720p --example hanfu_star_eyes` |
| **RTX 5090 (32 GB, SM120, 3352 TOPS)** | [`rtx5090_720p_full`](configs/presets/rtx5090_720p_full.json) | 1280×720 / 720×1280 / 720×720 · 25–27 FPS steady (Full-44L) | [`rtx5090d_720p`](configs/presets/rtx5090d_720p.json)（追求更高帧率余量与更低延迟（720p 全画幅，5090 D 实时调度 + NVENC，27+ FPS））；[`native_448p_square`](configs/presets/native_448p_square.json)（免下载 ReCaVSR-5B 权重，原生 448×448 极速方图（无超分，29+ FPS））；[`native_352p`](configs/presets/native_352p.json)（免下载 ReCaVSR-5B 权重，原生 352p 全画幅最低延迟调试（无超分，29+ FPS）） | `python run.py infer --preset rtx5090_720p_full --example hanfu_star_eyes` |

</details>
<!-- END:PRESET_MATRIX -->

<a id="architecture"></a>
## 🧩 架构与组件

Joi C1-Avatar 采用统一的**因果分块流式推理架构**：首帧人像与多模态条件编码锁定人物身份与画面风格；因果流式 H3 LipSync 主干以 17 帧为单位按块去噪，配合身份锚定滑动 KV 缓存与周期性 Clean-KV 刷新保证长时稳态；最终经由流式视频解码与超分 / 精修模块实时输出清晰流畅的视频流。

<!-- 可选：在此补充架构原理图 docs/gallery/architecture.png -->

| 组件 | 职责 |
| --- | --- |
| **推理引擎**（[`run.py`](run.py)、[`scripts/`](scripts/)、[`configs/`](docs/configs.md)） | 单卡因果流式推理运行时（W4A8 / RTX 50 系自动 NVFP4、注意力后端自动择优 `FA4 → FA3 → FA2 → SDPA`、`TAEH3` 解码、`ReCaVSR-5B` 720p 超分与轻量 `1.5×` `sr528` 超分）；支持按显卡加载独立 JSON 预设（[`docs/configs.md`](docs/configs.md)）。 |
| **CPU 文本编码加速与条件缓存**（[`avatar/h3/prompt_cpu.py`](avatar/h3/prompt_cpu.py)、[`avatar/h3/prompt_cpu_amd.py`](avatar/h3/prompt_cpu_amd.py)、[`avatar/h3/prompt_cache.py`](avatar/h3/prompt_cache.py)） | Qwen3-VL-32B 纯 CPU 驻留编码自动加速（Intel AMX / AVX-512 oneDNN `u8s8` VNNI、AMD Zen3 AVX2 原生 `W4A16` 核、双路 NUMA `TP=2` 及 `bench-cpu` 实测回退门禁），配合磁盘持久化 `FeatureCache`、Prefix-Trie 滚动前缀缓存与异步 H3 Prefix KV 缓存降低首帧与切词延迟。 |
| **本地工作台与实时 API**（[`scripts/serve_turbo.py`](scripts/serve_turbo.py)、[`docs/service.md`](docs/service.md)） | 浏览器单次生成工作台（`/`）、连续交互直播页（`/live`）及实时 WebSocket 推流接口（`/v1/realtime/video`），支持播报中热更新语音与动作提示词，并提供 `/api/presets` 与内置样例一键体验。 |
| **DSH 桌面语音数字人助手**（[`assistant/`](assistant/README.md)） | 可选纯 CPU 悬浮数字人伴侣插件（支持 DSH 及独立浏览器模式 `/avatar`），集成 Silero VAD、本地 SenseVoice ASR、Mem0 长期记忆、一键看屏与键鼠桌面操控。 |

<a id="prompting"></a>
## ✍️ 提示词指南

**结构清晰、节奏合理的动作提示词，对数字人肢体自然度、微表情表现力与长时连贯性至关重要。** 建议每 5 秒片段控制 **1–2 个清晰动作**，并在切词时保持人物与场景描述连贯。

完整中英双语提示词库见 [**`docs/prompts.md`**](docs/prompts.md)——整理自 **151 组 Turbo 实测**，涵盖带语音讲解、丰富微表情、手势动作、氛围特效、桌面 Agent 状态机、卡通宠物与结构化身份锁定模板。

<details>
<summary><b>展开实测有效 Turbo 中文提示词示例</b></summary>

| 场景分类 | 实测有效中文提示词 |
| --- | --- |
| **带语音 + 挥手打招呼** | `她开心地对着镜头挥手，露出灿烂的大笑，眼睛弯成月牙。` |
| **带语音 + 汇报讲解** | `她一边说话一边认真地点头，双手在胸前比划着解释，说到重点时竖起食指。` |
| **手势（比耶 + 眨眼）** | `她开心地举起手比出剪刀手，歪着头俏皮地眨眨眼，露出甜甜的笑容。` |
| **氛围特效（樱花雨）** | `漫天粉白的樱花花瓣缓缓飘落，她伸出手去接住花瓣，仰起脸惊喜地笑着，周围闪烁着柔和的光点。` |
| **桌面 Agent 呼吸待机** | `她保持着轻微的自然呼吸感，偶尔眨眼，目光温柔地看着镜头。` |
| **桌面 Agent 灵光一闪** | `她突然眼睛一亮，抬起头，竖起食指，开心地露出笑容，像想到了好主意。` |

</details>

<a id="quick-start"></a>
## 🚀 快速开始

<table>
  <thead>
    <tr>
      <th rowspan="2">运行模式</th>
      <th rowspan="2">能力说明</th>
      <th colspan="2">环境要求</th>
      <th rowspan="2">启动入口</th>
    </tr>
    <tr>
      <th>显卡</th>
      <th>系统与依赖</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>工作台 &amp; 实时推流</b></td>
      <td>网页单次出片（<code>/</code>）、连续互动推流（<code>/live</code>）及实时 WebSocket API</td>
      <td rowspan="2">单卡 RTX 4090（24 GB）或 RTX 50 系（≥ 16 GB，SM ≥ 8.9）</td>
      <td rowspan="2">Windows x64 或 Linux x86_64（glibc ≥ 2.32），CPython 3.11，CUDA 12.8 驱动</td>
      <td><code>python run.py serve --open</code></td>
    </tr>
    <tr>
      <td><b>命令行离线生成</b></td>
      <td>输入人像、语音与提示词，直接输出口型同步 MP4 与性能报告</td>
      <td><code>python run.py infer ...</code></td>
    </tr>
    <tr>
      <td><b>DSH 桌面助手</b></td>
      <td>置顶悬浮语音数字人 + 屏幕理解与桌面操控（<a href="assistant/README.md">使用指南</a>）</td>
      <td>纯 CPU（连接本地或远端 Turbo WebSocket）</td>
      <td>macOS / Windows / Linux</td>
      <td><code>bash assistant/install.sh</code></td>
    </tr>
  </tbody>
</table>

### 1. 安装环境并准备权重

```bash
# 创建独立 .venv，自动安装 PyTorch 2.8、Triton、Comfy Kitchen 与 FlashAttention
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload

# 激活虚拟环境（Linux/Bash；Windows PowerShell 请运行：.\.venv\Scripts\Activate.ps1）
source .venv/bin/activate

# 自动下载并按 SHA-256 校验 Turbo 权重与所需上游组件
python run.py assets prepare --scope upload
```

### 2. 查看本机推荐档位、启动工作台或命令行出片

```bash
# 查看当前显卡推荐的实时 JSON 预设与内置样例（完整说明见 docs/configs.md）
python run.py presets

# （可选）实测本机 CPU 文本编码加速后端（Intel VNNI / AMD Zen3 W4A16 / NUMA TP=2 / BF16 自动回退）
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py bench-cpu --scope upload

# 启动工作台（http://127.0.0.1:8834/）、直播页（/live）与实时 WebSocket（ws://127.0.0.1:8834/v1/realtime/video）
python run.py serve --open

# 使用内置测试样例快速验证指定预设（也可通过 --config 传入自定义 JSON）
python run.py infer --preset rtx4090_720p_square --example hanfu_star_eyes

# 或使用自定义人像、语音与提示词直接生成单条口型同步视频
python run.py infer --image portrait.png --audio speech.wav \
  --prompt "她开心地对着镜头挥手，露出灿烂的大笑，眼睛弯成月牙。"
```

不同显卡档位的默认方案、备选预设与内置样例清单请查阅 [**`docs/configs.md`**](docs/configs.md)。后续启动时，Windows 可直接运行 `launch.bat`，Linux 运行 `bash launch.sh --serve`。如需局域网访问请仅在受信任网络加 `--host 0.0.0.0`。

<details>
<summary><b>模型权重来源、自定义存储路径（<code>JOI_MODEL_ROOT</code>）、校验与离线部署</b></summary>

`prepare` 会自动下载并校验所需文件至 `JOI_MODEL_ROOT`（默认指向仓库旁的 `../joi-avatar-models`）：

| 来源 | 所需文件 | 模型目录路径 |
| --- | --- | --- |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | [Turbo H3 · W4A8](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/turbo/avatar.pt) 与 [H3 微调版 TAEH3](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/taeh3.safetensors)（可选 720p 超分权重详见[权重指南](docs/weights.md)） | `weights/turbo/` 与 `weights/` |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | 视频 VAE、音频 VAE、处理器配置与第 14 个文本分片 | `models/MiniMax-H3/` |
| [Unsloth Qwen3-VL-32B](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) | `Qwen3-VL-32B-Instruct-Q4_K_M.gguf`（本地自动生成 51 个分层缓存文件） | `models/` |
| [Qualcomm AIMET Model Zoo](https://github.com/quic/aimet-model-zoo) | `QuickSRNet_Small 1.5×`（BSD 3-Clause，本地自动转换用于 540p） | `weights/` |

- 如需存放到其他磁盘，请先执行 `export JOI_MODEL_ROOT="$HOME/models/joi-avatar"`（Linux）或 `$env:JOI_MODEL_ROOT = 'D:\models\joi-avatar'`（PowerShell）。
- 仅准备上游组件可加 `--upstream-only`；重新校验可执行 `python run.py assets verify --scope upload`。
- 完整手动下载命令、目录结构、镜像覆盖（`JOI_HF_REPO` / `JOI_HF_REVISION`）与离线部署见 [**`docs/weights.md`**](docs/weights.md) 与 [**`requirements/`**](requirements/README.md)。

</details>

<a id="ai-assistant-setup"></a>
## 🤖 用 AI 助手一键部署

在支持执行本地命令的 AI 编码助手中打开本仓库，直接调用内置 Skill 即可全自动完成环境检测、依赖安装、权重校验与服务启动：

| Skill | 文件位置 | 适用范围 |
| --- | --- | --- |
| `$setup-joi-avatar-turbo` | [skills/setup-joi-avatar-turbo/SKILL.md](skills/setup-joi-avatar-turbo/SKILL.md) | 单卡 **Joi C1-Avatar Turbo** 运行时、工作台、直播页与实时 WebSocket |
| `$setup-joi-avatar-dsh` | [skills/setup-joi-avatar-dsh/SKILL.md](skills/setup-joi-avatar-dsh/SKILL.md) | 纯 CPU **DSH Desktop / CLI Web** 语音数字人插件及本地桥接服务（`assistant/`） |

<details>
<summary><b>展开可直接复制给 AI 助手的提示词与脚本命令</b></summary>

**1. 模型推理服务（`$setup-joi-avatar-turbo`）**

> 请读取 `skills/setup-joi-avatar-turbo/SKILL.md`，在单张 GPU 上安装并启动 Joi C1-Avatar Turbo，使用 `upload` 模式与对应显卡的默认档位（RTX 4090 默认方图 720×720 `recavsr720`；如需要横/竖长图 16:9 / 9:16 请显式使用 `--profile sr528`）。先检查环境、磁盘空间和已有文件，安装依赖、准备权重并校验 SHA-256 与 CUDA。通过本地服务用 `portrait.png` 和 `speech.wav` 生成一段视频，完整解码并核对音频、帧数和输出分辨率。通过后在后台启动工作台服务，检查健康状态、就绪状态、首页、直播页与 WebSocket 接口。返回工作台和直播页链接、供 DSH 插件接入的实时 WebSocket 地址（`ws://<host>:<port>/v1/realtime/video`）、进程 PID、停止命令、MP4 与报告路径、生成帧率及峰值显存。如遇失败请指出具体步骤；需要权限访问时提醒我在本机登录。

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --image portrait.png --audio speech.wav
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload
```

**2. DSH 语音数字人插件（`$setup-joi-avatar-dsh`）**

> 请读取 `skills/setup-joi-avatar-dsh/SKILL.md`，在本机安装 `assistant/` 下的 DSH 语音数字人插件。先运行 `plan` 检查环境，创建独立的 CPU 虚拟环境并下载 Silero VAD，将 `H3_WS_URL` 配置为 `ws://127.0.0.1:8834/v1/realtime/video`（或我提供的远程 WebSocket 地址），将插件注册到 DSH（或输出 `assistant/plugin` 路径供 DSH Desktop 导入），最后运行 `diagnose --probe-url` 验证 WebSocket 连通性。

```bash
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install --h3-url ws://127.0.0.1:8834/v1/realtime/video
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

</details>

## 🗺️ TODO

- [ ] **Joi C1-Avatar（标准版）** — 发布标准版代码与权重（单卡 H800 / H100 / H200，`360p → 720p`，25 fps，需搭配 **Joi-Refiner**）。
- [ ] **Joi-Refiner** — 开源发布 Joi-Refiner 实时视频超分与画质增强代码及权重。
- [ ] **更低显存显卡支持** — 适配更低显存（< 16 GB）的消费级显卡。

## 🤝 致谢

感谢以下项目与贡献者，各组件的许可与修改说明见[第三方声明](THIRD_PARTY_NOTICES.md)。

| 项目 | 贡献 |
| --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 基础视频模型、音视频编码器与推理实现 |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [Unsloth](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | 多模态编码、量化权重与 GGUF 读取工具 |
| [TAEHV](https://github.com/madebyollin/taehv) | TAEH3 轻量视频解码架构与基础权重（MIT；由 Joi 针对 H3 微调） |
| [QuickSRNet](https://github.com/quic/aimet-model-zoo) | 轻量 1.5× 视频超分（BSD 3-Clause） |
| [ReCaVSR](https://github.com/kopperx/ReCaVSR) · [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 因果流式视频超分与 FlashDecoder-S 架构（Apache-2.0；由 Joi 微调 720p 超分权重） |
| [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Triton](https://github.com/triton-lang/triton) | 量化矩阵运算、注意力机制与融合算子 |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | `assistant/` 桌面电脑操控引擎参考架构 |

<!-- 社区二维码暂时关闭
## 💬 社区交流

欢迎扫描下方二维码加入 **Joi-C1-Avatar** 微信交流群，反馈问题、交流部署经验并获取最新动态。

<p align="center">
  <img src="docs/gallery/wechat_group_qr.jpg" width="240" alt="Joi-C1-Avatar 微信交流群二维码">
</p>
-->

## 📚 引用

如果 **Joi C1-Avatar** 对你的研究或项目有所帮助，欢迎引用我们的论文（[arXiv:2612.35768](https://arxiv.org/abs/2612.35768)）：

```bibtex
@misc{li2026joic1realtimecausal,
  title         = {Joi C1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence},
  author        = {Zhengjia Li and Mingjun Zhao and Xiaopeng Sun and Siqi Chen and Jie Yang and Haolan Chen and Yanyifan Wang and Zhehao Fan and Jia He and Xiangheng He and Junjie Zhang and Wenbin Liu and Jinbo Huang and Wenqi Wang and Peng Cao and Jian Tang and Jiang Bian and Zang Li and Yu Xu},
  year          = {2026},
  eprint        = {2612.35768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35768}
}
```

## ⚖️ 许可与分发

**代码与模型分开发布。**

- **Joi 自研代码**采用 [Apache License 2.0](LICENSE_Code.txt)（另见 [LICENSE](LICENSE)），涵盖独立开发的 [CLI](run.py)、[工作台前端](scripts/studio/)、[部署工具](skills/setup-joi-avatar-turbo/)、[权重打包工具](tools/stage_weights.py)以及 720p 超分运行时集成代码（`avatar/h3/recavsr720.py`）；托管在 Hugging Face 的 Joi 微调 720p 超分权重（`weights/recavsr_720p/`）同样采用 Apache License 2.0。
- **MiniMax H3 材料及衍生内容**仍受 [MiniMax H3 社区许可协议及可接受使用政策](LICENSE-Model.txt)（上游原文见 [licenses/MiniMax-H3.txt](licenses/MiniMax-H3.txt)）约束。Apache 2.0 授权不覆盖受 H3 协议约束的推理代码及其修改、原始 H3 权重或衍生 Turbo 权重。H3 协议的适用地域不包括欧盟、英国、韩国及美国，使用、商用或再分发前请先核对相关条款。
- **第三方组件**（含 `avatar/h3/recavsr/` 下基于 Apache License 2.0 集成的 ReCaVSR / Wan2.2 推理模块）保留各自原有许可与源文件声明，详见 [NOTICE](NOTICE) 与[第三方声明](THIRD_PARTY_NOTICES.md)。

请仅使用获授权的人像与语音素材，并对生成内容进行明确标注。

## Star History

<a href="https://star-history.com/#Tencent/Joi-C1-Avatar&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
 </picture>
</a>
