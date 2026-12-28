# Joi C1-Avatar Turbo Prompt Guide · 实测有效提示词指南

[English](../README.md) · [简体中文](../README_zh-CN.md) · [Weight guide](weights.md) · [Local API](service.md)

The prompts below are distilled from **151 real test runs** on **Joi C1-Avatar Turbo** (`sr528` 540p + Joi H3-fine-tuned TAEH3, covering silent 5 s clips and 7 s speech-driven clips across photorealistic portraits, 3D/stylized characters, and cartoon pets). Every example listed here was verified to produce reliable motion, stable identity, and clean lip-sync.

以下提示词整理自 **Joi C1-Avatar Turbo**（默认 `sr528` 540p + Joi H3 微调版 TAEH3）的 **151 组实测**（涵盖无声 5 秒与带语音 7 秒片段，覆盖写实人像、3D/卡通角色与宠物），仅保留实测表现稳定、动作可读、人像与口型自然的提示词，可直接复制到 `run.py infer --prompt`、Studio、Live 或实时 WebSocket `prompt.update` 中使用。

---

## Prompting tips · 编写技巧

| Guideline | English | 简体中文 |
| --- | --- | --- |
| **Short vs. structured** | Use **1–2 natural sentences** for quick gestures, expressions, effects, and live `prompt.update`. Use the **structured `<Subject 1>` / `<Subject 2>` template** when you want strict identity, outfit, and background lock across a session. | 日常动作、表情、特效与实时 `prompt.update` 用 **1–2 句自然描述**即可生效；需要强锁定人物五官、服装与背景时，使用下方 **结构化 `<Subject 1>` / `<Subject 2>` 模板**。 |
| **Pacing (1–2 beats / 5 s)** | Keep **1–2 sequential actions** inside a 5 s window. Packing 3+ multi-stage transitions into 5 s often cuts off the final beat. | 单次 5 秒片段建议放 **1–2 个连续动作**；塞入 3 段以上情绪/动作切换容易来不及完成最后一段。 |
| **Color contrast for VFX** | High-contrast particles (pink petals, red/pink hearts, autumn leaves, comic stickers) render reliably. White snow on a white studio backdrop is barely visible. | 高对比度氛围粒子（樱花、玫瑰花瓣、金黄落叶、粉色爱心、漫画贴纸）效果很稳；纯白背景上的白雪几乎不可见。 |
| **Background lock** | Turbo strongly preserves the opening frame's background. Full background swaps (e.g. turning a white studio into a night sky with fireworks) rarely trigger cleanly; prefer foreground particles and lighting cues. | Turbo 会强保持首帧背景，将棚拍白底整体换成夜空烟花通常不成立；建议优先用前景飘落物、贴纸或表情光影烘托氛围。 |
| **Hands & props** | If the reference portrait's hands already hold objects (tablet, stylus, mic), complex hand signs (e.g. thumbs up) may be suppressed. Use unobstructed upper-body portraits for gesture-heavy prompts. | 若首帧图双手已拿着道具（平板、触控笔等），精细手势可能受限；需要丰富手势时优先选双手无遮挡的上半身人像。 |
| **Stylized vs. real pets** | 3D/cartoon/watercolor pets respond vividly to big motions (bowing, high-five, winking, licking paw), whereas photorealistic pet photos mostly perform subtle head tilts and blinks. | 卡通/3D/水彩宠物对大动作（作揖、击掌、眨眼、舔爪）响应极佳；写实照片宠物通常以轻微歪头、眨眼为主。 |

---

## 1. Speech + Motion · 带语音播报

Verified together with speech audio: lip-sync stays clear and teeth remain natural alongside active gestures and expressions.

实测与语音驱动叠加稳定，口型同步自然、露齿无发蓝：

| Scene / 场景 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Happy greeting & wave** / 开心挥手大笑 | `She waves happily at the camera with a bright smile, her eyes crinkling into crescents.` | `她开心地对着镜头挥手，露出灿烂的大笑，眼睛弯成月牙。` |
| **Explaining & presenting** / 汇报讲解 | `She nods earnestly while speaking, gesturing with both hands in front of her chest to explain, raising her index finger when emphasizing a key point.` | `她一边说话一边认真地点头，双手在胸前比划着解释，说到重点时竖起食指。` |
| **Double heart + speech** / 边说边比心 | `She raises both hands to form a heart in front of her chest, tilts her head with a sweet smile, and small pink hearts float around her.` | `她抬起双手在胸前比出爱心，歪着头甜甜地笑起来，身边飘起粉色小爱心。` |
| **Surprised delight** / 惊喜捂嘴 | `Her eyes widen in delight as she gently covers her mouth with both hands, breaking into a happy smile.` | `她惊喜地睁大眼睛，双手轻轻捂住嘴巴，露出开心的笑容。` |
| **Shy blush** / 害羞捧脸 | `Her cheeks blush shyly as she cups her face with both hands and lowers her head with a bashful smile.` | `她害羞地红了脸，双手捧住脸颊，低头羞涩地笑起来。` |

---

## 2. Expressions · 表情

| Scene / 场景 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Giggle behind hand** / 捂嘴偷笑 | `She lowers her head, her eyes curving into crescents as she gently covers her mouth to giggle, her shoulders shaking softly.` | `她低下头，眼睛弯成月牙，用手轻轻捂住嘴巴偷偷笑起来，肩膀也跟着轻轻抖动。` |
| **Shocked gasp** / 惊恐后仰 | `She gasps in fright, abruptly pulling her shoulders back and leaning away with both hands pressed to her chest, eyes wide open.` | `她吓得倒吸一口气，猛地缩起肩膀向后仰，双手捂在胸口，眼睛瞪得圆圆的。` |
| **Sleepy yawn** / 困倦打哈欠 | `She lets out a big sleepy yawn, squints her eyes, rubs them gently, and nods drowsily.` | `她困得打了个大哈欠，眼睛眯成一条缝，揉了揉眼睛，迷糊糊地点头。` |
| **Cute pleading** / 撒娇拜托 | `She presses her palms together in front of her chest, widens her eyes with a cute pout, and blinks pleadingly at the camera.` | `她双手合十放在胸前，睁大眼睛嘟起嘴，可怜巴巴地看着镜头眨了眨眼。` |
| **Tsundere pout** / 傲娇吃醋 | `She pouts, crosses her arms and turns her head away stubbornly, then cannot help sneaking a sidelong glance back at the camera.` | `她撅起嘴，抱着手臂别扭地扭过头，又忍不住斜眼偷偷瞄向镜头。` |
| **Sneeze** / 打喷嚏 | `She wrinkles her nose, lets out a sudden sneeze while quickly covering her mouth and nose, then gives a sheepish smile.` | `她鼻子一皱，忍不住打了个喷嚏，赶紧用手捂住口鼻，随后不好意思地笑了笑。` |
| **Awkward head-scratch** / 尴尬挠头 | `She lets out an awkward little laugh, glances away nervously, and raises a hand to scratch her head with a faint blush.` | `她尴尬地干笑两声，眼神躲闪，抬手挠了挠头，脸颊微微泛红。` |

---

## 3. Gestures · 手势

| Scene / 场景 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Peace sign + wink** / 比耶 + 眨眼 | `She happily raises a hand in a peace sign, tilts her head with a playful wink, and flashes a sweet smile.` | `她开心地举起手比出剪刀手，歪着头俏皮地眨眨眼，露出甜甜的笑容。` |
| **Double thumbs up** / 双手点赞 | `She grins brightly, raises both hands with thumbs up at the same time, and nods enthusiastically toward the camera.` | `她咧开嘴笑得灿烂，两只手同时竖起大拇指，对着镜头用力点了点。` |
| **Shush finger** / 食指“嘘” | `She holds an index finger upright against her lips in a gentle shush, winking playfully at the camera.` | `她把食指竖在嘴唇前轻轻嘘了一声，调皮地眨了眨眼睛。` |
| **Playful salute** / 俏皮敬礼 | `She raises her hand to her forehead in a playful salute, starting serious before breaking into a laugh.` | `她俏皮地抬起手敬了个礼，表情先严肃随后绷不住笑出来。` |
| **Fist pump** / 握拳加油 | `She clenches her fist and raises it high beside her face, cheering encouragement with a determined, warm gaze.` | `她握紧拳头高高举起，坚定地喊了一声加油，眼里全是认真和鼓励。` |
| **Crossed-arms “no”** / 双手交叉拒绝 | `She crosses both forearms into a big X in front of her chest, frowning and shaking her head.` | `她双手在胸前交叉比出一个大大的叉，皱着眉连连摇头。` |
| **Peek through fingers** / 捂眼偷看 | `She shyly covers her face with both hands and peeks out between her fingers, her eyes curving into a smile.` | `她害羞地用双手捂住脸，从指缝里偷偷往外看，露出弯弯的眼睛。` |
| **Apologetic palms together** / 双手合十道歉 | `She brings both palms together in front of her face, bows her head apologetically, and glances upward shyly.` | `她双手合十举到面前，低下头可怜巴巴地道歉，眼睛偷偷向上看。` |
| **Beckon closer** / 勾手“过来呀” | `Smiling with crinkled eyes, she curls her index finger toward herself to beckon the viewer closer.` | `她弯起眼睛笑着，朝镜头勾了勾食指，示意对方靠近一点。` |
| **Chin rest + tilt** / 单手托腮歪头 | `She rests her cheek gently on one hand, tilts her head toward the camera, blinks slowly, and smiles thoughtfully.` | `她单手托着脸颊，歪着头望向镜头，慢悠悠地眨了眨眼，若有所思地微笑。` |
| **Relieved pat on chest** / 拍胸口松口气 | `She lightly pats her chest as if startled, lets out a long sigh of relief, and breaks into a grateful smile.` | `她受惊般拍了拍胸口，长舒一口气，露出劫后余生的庆幸笑容。` |

---

## 4. Visual Effects & Stickers · 氛围特效与贴纸

| Scene / 场景 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Cherry blossom rain** / 樱花雨接花瓣 | `Pink-and-white cherry blossom petals drift slowly down across the frame as she reaches out to catch them, looking up in delight with soft sparkles glowing around her.` | `漫天粉白的樱花花瓣缓缓飘落，她伸出手去接住花瓣，仰起脸惊喜地笑着，周围闪烁着柔和的光点。` |
| **Blown kiss + heart + floating hearts** / 飞吻比心 + 粉色爱心 | `She winks playfully, blows a kiss toward the camera, then forms a heart with both hands as tiny pink hearts and glowing sparkles float up around her.` | `她俏皮地眨眨眼，对着镜头送出一个飞吻，然后双手比心，周围飘起许多粉红色的小爱心和闪闪发光的光点，脸上露出甜甜的笑容。` |
| **Rose petals** / 玫瑰花瓣 | `Red and pink rose petals flutter down from above; she lifts both hands delightedly, twirling her wrists with a romantic smile.` | `红色和粉色的玫瑰花瓣从空中纷纷落下，她惊喜地抬起双手转动手腕，浪漫地笑起来。` |
| **Autumn maple leaves** / 秋天落叶 | `Golden autumn leaves and soft light motes drift down gently; she reaches out to catch a falling leaf with a warm smile.` | `金黄色的落叶和光点从空中缓缓飘落，她伸手接住一片叶子，温柔地笑起来。` |
| **Cat ears & cheek stickers** / 猫耳贴纸 | `A pair of cute cat ears pops up on top of her head with pink heart stickers appearing on her cheeks; she gives a playful meow, tilts her head, and winks.` | `她头顶弹出一对可爱的猫耳朵，脸颊出现粉色爱心贴纸，对着镜头喵了一下，歪头眨眼。` |
| **Little devil horns & wings** / 小恶魔角 + 翅膀 | `She flashes a mischievous little grin as tiny red devil horns sprout on her head and a pair of small bat wings spreads behind her, finishing with a wink.` | `她调皮地露出小恶魔一样的坏笑，头顶冒出红色小恶魔角，身后展开一对小蝙蝠翅膀，眨了眨眼。` |
| **Starry eyes** *(best on 3D / cartoon)* / 星星眼（3D 卡通极佳） | `Seeing something she loves, her eyes turn into bright sparkling stars as she cups both cheeks and exclaims in excitement.` | `她看到喜欢的东西，眼睛变成闪亮的星星，双手捧在脸颊两边，兴奋地惊叹。` |
| **Comic sweat drop** *(best on 3D / cartoon)* / 卡通汗滴（3D 卡通极佳） | `She laughs awkwardly as cartoon blue sweat drops appear beside her forehead, fanning herself lightly with one hand while her eyes dart aside.` | `她尴尬地笑着，额头冒出几滴卡通汗珠，抬手扇了扇风，眼神飘忽。` |

---

## 5. Desktop AI Agent Companion States · 桌面 Agent 陪伴状态

Designed for real-time voice assistants (such as the bundled `assistant/` plugin and `/v1/realtime/video` `prompt.update`), organized from calm idle baselines to active reactions:

专为实时桌面语音数字人（如 `assistant/` 插件或 `/v1/realtime/video` 动态 `prompt.update`）设计，覆盖从静默待机到任务交互的完整状态机：

| State / 状态 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Still baseline** / 几乎静止基线 | `She remains nearly still, blinking softly now and then while quietly keeping company.` | `她几乎不动，只是轻轻眨了眨眼，安静地陪在旁边。` |
| **Breathing idle** / 自然呼吸待机 | `She keeps a subtle natural breathing rhythm, blinking occasionally and looking gently toward the camera.` | `她保持着轻微的自然呼吸感，偶尔眨眼，目光温柔地看着镜头。` |
| **Subtle acknowledgment** / 轻微确认 | `She gives a gentle nod with a soft hint of a smile on her lips.` | `她轻轻地点了点头，嘴角浮起浅浅的笑意。` |
| **Woken up** / 被唤醒抬头挥手 | `Looking down quietly at first, she suddenly raises her head to face the camera, her eyes lighting up with a bright smile and a gentle wave.` | `她原本安静地低着头，忽然抬起头看向镜头，眼睛一亮，开心地微笑起来并轻轻挥手。` |
| **Reading screen** / 认真读屏 | `She looks down toward the screen, scanning steadily from left to right with a slight furrow of concentration and occasional small nods.` | `她低着头看向屏幕方向，目光从左到右认真扫读，眉头微皱，时不时轻轻点头。` |
| **Eureka moment** / 灵光一闪 | `Her eyes suddenly light up as she lifts her head, raises an index finger, and breaks into a bright smile as if struck by a great idea.` | `她突然眼睛一亮，抬起头，竖起食指，开心地露出笑容，像想到了好主意。` |
| **Waiting for approval** / 等待授权确认 | `She presses both palms together beneath her chin, looking expectantly at the camera and nodding eagerly.` | `她双手合十抵在下巴前，眼巴巴地望着镜头，期待地轻轻点头。` |
| **Pointing to side panel** / 指向屏幕侧边 | `She shifts her gaze from the screen, lifts a hand to point toward the side of the frame, and nods seriously to the camera.` | `她目光从屏幕移开，抬手指了指画面侧边，认真地看着镜头点头示意。` |
| **Task succeeded** / 任务成功点赞 | `She smiles with satisfaction, nods, and gives a clear thumbs up to the camera.` | `她满意地微笑着点了点头，对着镜头竖起大拇指。` |
| **Empathetic listening** / 共情倾听 | `Her brows furrow gently with warm concern as she places both hands softly over her chest and nods attentively.` | `她温柔地皱起眉头，眼神关切地看着镜头，双手轻轻交叠放在胸口，认真地点了点头。` |
| **Amused / laughing** / 被逗笑 | `Unable to hold it in, she covers her mouth and bursts into laughter, her shoulders shaking with happy tears crinkling her eyes.` | `她没忍住捂嘴哈哈大笑，肩膀一抖一抖，眼睛笑出了泪花。` |
| **Head-pat delight** / 被摸头享受 | `She squints happily, lowering her head slightly as if leaning into a gentle pat like a contented kitten.` | `她舒服地眯起眼睛，微微低头蹭了蹭，像只小猫一样露出安心的笑容。` |
| **Frozen / stalled** / 宕机卡住 | `She blinks blankly, her head slowly tilting to one side as the hand propping her cheek slips away in a dazed, frozen expression.` | `她眼神呆滞地眨了眨眼，脑袋慢慢一歪，托着脸的手滑了下来，一脸死机了的表情。` |

---

## 6. Short Beats & Stylized Pets · 短剧情节与卡通宠物

| Scene / 场景 | English Prompt | 中文提示词 |
| --- | --- | --- |
| **Goodnight** / 晚安三拍 | `She lets out a gentle yawn, waves warmly at the camera, then blows a goodnight kiss with a tilted-head smile.` | `她轻轻打了个哈欠，对着镜头温柔地挥手，然后送出晚安飞吻，歪头微笑。` |
| **Complimented** / 被夸奖害羞 | `She waves a hand modestly, lowers her head to hide a giggle behind her hands, shoulders shaking lightly as her cheeks blush.` | `她不好意思地摆摆手，低头捂脸偷笑，肩膀轻轻晃动，害羞地红了脸。` |
| **Whispering a secret** / 凑近说悄悄话 | `She leans curiously closer to the camera, widens her eyes, and cups a hand beside her mouth to whisper a secret with a playful look.` | `她好奇地凑近镜头，睁大眼睛，用手挡在嘴边小声说起悄悄话，露出吃瓜的表情。` |
| **Watery-eyed pout** / 委屈巴巴 | `Her big eyes well up slightly as she pouts, glances upward at the camera, and gives a tiny sniffle as if about to cry.` | `她大眼含泪，瘪着嘴微微抬眼看向镜头，轻轻抽了抽鼻子，一副快哭出来的样子。` |
| **Cartoon puppy bow** / 卡通小狗作揖 | `The cartoon puppy presses its two front paws together and bobs them up and down in a bow, tilting its head with its tongue out and tail wagging nonstop.` | `卡通小狗把两只前爪合在一起上下拜了拜，歪着头吐着舌头，尾巴摇个不停。` |
| **Cartoon puppy high-five** / 小狗击掌 | `The puppy raises a front paw and slaps enthusiastically toward the camera like a high-five, grinning widely and wagging its tail.` | `小狗抬起前爪对着镜头用力拍了一下，像击掌一样，开心地张大嘴摇着尾巴。` |
| **Cartoon kitten wave & hearts** / 卡通小猫挥爪爱心 | `The cute kitten grins happily, winks one eye, and raises a paw to wave at the camera while small pink hearts and sparkles float around it.` | `可爱的小猫开心地笑起来，俏皮地眨眨眼，抬起一只前爪对着镜头挥手，周围飘起粉色小爱心和闪光。` |
| **Kitten washing face** / 小猫舔爪洗脸 | `The kitten lifts a front paw to lick it carefully, then wipes its face with the paw, squinting in pure contentment.` | `小猫抬起前爪仔细地舔了舔，然后用爪子抹了抹脸，眯着眼睛一脸享受。` |

---

## 7. Structured Identity-Locking Template · 结构化锁人模板

When running long sessions or changing prompts mid-stream while strictly preserving facial identity, clothing, and background, wrap your portrait and action inside this structured H3 format (replace the bracketed descriptions with your own portrait and background):

在长会话或播放中频繁切词时，如希望更严格地锁定人物五官、服装和背景，可套用如下 H3 结构化模板（按你的实际首帧图替换 `[...]` 内容）：

### English template

```text
subject_definitions:
<Subject 1> is [a young woman with long brown wavy hair, wearing a light knitted sweater], in <Picture 1>.
<Subject 2> is [a clean soft-lit studio background] in <Picture 1>.
<Picture 1> is the first frame of [Shot 1], showing <Subject 1> in <Subject 2>.

summary:
[keyframe completion + reference generation] In <Subject 2>, <Subject 1> performs a sequence of actions in a single continuous shot.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - facial features, hair, clothing colors, cut and fabric details are preserved throughout.
<Subject 2> (appears in [Shot 1]): fully_preserved - the background, lighting and overall arrangement stay unchanged throughout the target video.
<Picture 1> ([Shot 1] first frame): fully_preserved - pose, framing, lighting, and image texture are reproduced exactly in the opening frame of [Shot 1].

detailed_description:
The target video retains [natural lighting and consistent visual style].
[Shot 1] The shot begins from <Picture 1>. Static shot. In <Subject 2>, <Subject 1> faces the camera naturally. <Subject 1> [raises a hand, waves happily at the camera with a bright smile, and winks].

overall_soundscape:
N/A

non_diegetic_music:
N/A
```

### 中文模板

```text
subject_definitions:
<Subject 1>是<Picture 1>中[人物外貌、发型、服饰与配饰描述].
<Subject 2>是<Picture 1>中[背景与光线描述].
<Picture 1>是[Shot 1]的首帧, 画面中<Subject 1>位于<Subject 2>中.

summary:
[keyframe completion + reference generation] 在<Subject 2>中, <Subject 1>在一个连续镜头中完成一系列动作.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - 人物的五官、发型、服装和配饰在整个目标视频中保持不变.
<Subject 2> (appears in [Shot 1]): fully_preserved - 背景、光线和构图在整个目标视频中保持不变.
<Picture 1> ([Shot 1] first frame): fully_preserved - [Shot 1]的首帧精确再现了姿态、构图和光照.

detailed_description:
目标视频保留[画风与光线质感描述].
[Shot 1] 以<Picture 1>为首帧. 固定镜头. 在<Subject 2>中, <Subject 1>正面端坐，双眼直视镜头，双肩自然放松. <Subject 1>[抬起右手在胸前比出爱心手势，同时俏皮地眨眼并露出灿烂的笑容].

overall_soundscape:
N/A

non_diegetic_music:
N/A
```
