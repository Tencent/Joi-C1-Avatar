"""H3 的 prompt 构造（首个请求的结构化模板，格式取自官方示例）。

结构：subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music。
Subject 1（人物）与 Subject 2（场景）的描述可替换；切换动作时保持人物与场景描述不变。
英文旧模型的后续请求和中文的恢复请求均通过 `followup()` 省略仅开流使用的首帧描述；中文动作更新支持可变 `duration_s` 与多段时间戳。
"""
import re

DEFAULT_SUBJECT = ('a young fair-skinned woman with dark brown eyes, softly defined facial features and long dark wavy hair, '
                   'wearing a beige ribbed camisole under an oatmeal knit cardigan with a beige knit blanket over her lap, '
                   'a thin silver necklace and large silver hoop earrings, in <Picture 1>.')
DEFAULT_SCENE = 'a cozy living room with a beige sofa, warm shelf and lamp lighting in the background in <Picture 1>.'
DEFAULT_POSE = ('seated on the sofa with a slight forward lean, her right hand lightly supporting the side of her face, '
                'looking toward the camera')
DEFAULT_TALK = ('keeps her pose and direct gaze toward the camera, with occasional natural blinks.')

# 最后一句动作的起点标记：detailed_description 里 “… <Subject 1> is <pose>. <Subject 1> <动作>”
LIP_SYNC = 'keeping her pose and direct gaze toward the camera.'
ACTION_LEAD = '. <Subject 1> '
ACTION_END = '\n\noverall_soundscape:'

TEMPLATE = """subject_definitions:
<Subject 1> is {subject}
<Subject 2> is {scene}
<Picture 1> is the first frame of [Shot 1], showing <Subject 1> in <Subject 2>.

summary:
[keyframe completion + reference generation] In <Subject 2>, <Subject 1> performs a sequence of actions in a single continuous shot.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the reference woman's facial features, hair, clothing colors, cut and fabric details are preserved throughout.
<Subject 2> (appears in [Shot 1]): fully_preserved - the furniture, background objects, lighting and overall room arrangement stay unchanged throughout the target video.
<Picture 1> ([Shot 1] first frame): fully_preserved - pose, framing, lighting, and image texture are reproduced exactly in the opening frame of [Shot 1].

detailed_description:
The target video retains realistic photography, soft natural lighting, natural skin and fabric textures, and warm beige tones.
[Shot 1] The shot begins from <Picture 1>. Static shot. In <Subject 2>, <Subject 1> is {pose}. <Subject 1> {action}

overall_soundscape:
N/A

non_diegetic_music:
N/A"""


# ---- 中文版（新模型）。内容应与用户上传的首帧图一致；上传首帧图时会自动调用视觉模型生成 ----
DEFAULT_SUBJECT_ZH = '一位神态自然、五官清晰的人物, 面向镜头'
DEFAULT_CLOTHING_ZH = '简洁日常上装'
DEFAULT_SCENE_ZH = '一处光线柔和、背景整洁的室内空间.'
DEFAULT_SCENE_RETENTION_ZH = '背景陈设, 光线和整体环境布置'
DEFAULT_STYLE_ZH = '写实摄影, 柔和自然光, 自然皮肤与面料质感'
DEFAULT_POSE_ZH = '保持自然放松的姿态, 面向镜头'
DEFAULT_TALK_ZH = '保持当前姿势和直视镜头的目光, 偶尔自然眨眼.'
ACTION_LEAD_ZH = '. <Subject 1>'
SHOT_LEAD_ZH = '[Shot 1] 以<Picture 1>为首帧. 固定镜头.'

# 通用默认待机微动作池：不依赖坐姿/桌面/靠手等特定首帧姿态，可在设置面板中自定义或清空禁用
DEFAULT_IDLE_MOTIONS = (
    '轻轻整理耳边头发，随后自然放下手',
    '微微歪头露出温柔的微笑，随后轻轻回正头部',
    '轻轻眨眼，嘴角微微上扬',
    '目光轻移了一下，随后自然看回镜头微笑',
    '轻轻点头，神态放松自然',
)

TEMPLATE_ZH = """subject_definitions:
<Subject 1>是<Picture 1>中{subject}, 人物服装是{clothing}.
<Subject 2>是<Picture 1>中{scene}
<Picture 1>是[Shot 1]的首帧, 画面中<Subject 1>位于<Subject 2>中.

summary:
[keyframe completion + reference generation] 在<Subject 2>中, <Subject 1>在一个连续镜头中完成一系列动作.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - {subject}在整个目标视频中保持不变, 人物服装是{clothing}. 其颜色, 剪裁, 袖子及面料细节在整个目标视频中保持不变.
<Subject 2> (appears in [Shot 1]): fully_preserved - {scene_retention}在整个目标视频中保持不变.
<Picture 1> ([Shot 1] first frame): fully_preserved - [Shot 1]的首帧精确再现了姿态, 构图, 光照和图像质感.

detailed_description:
目标视频保留{style}.
{shot_lead} 在<Subject 2>中, <Subject 1>{pose}. <Subject 1>{action}

overall_soundscape:
N/A

non_diegetic_music:
N/A"""


def _strip_edge(value, fallback=''):
    text = (value or '').strip().rstrip('。.！!；;，, ')
    return text or fallback


def _normalize_scene_zh(scene):
    text = (scene or '').strip()
    if text.startswith('<Picture 1>中'):
        text = text[len('<Picture 1>中'):].strip()
    text = text.rstrip('。.！! ')
    return (text or DEFAULT_SCENE_ZH.rstrip('.')) + '.'


def action_sentence(action='', talk=DEFAULT_TALK, lang='en'):
    """动作句（不含第一个 <Subject 1> 前缀）：没有动作就是基础说话状态；有动作就是 “动作, while speaking …”。"""
    action = (action or '').strip().rstrip('。.！!；;，, ')
    if lang == 'zh':
        return action + '.' if action else (talk if talk != DEFAULT_TALK else DEFAULT_TALK_ZH)
    if not action:
        return talk
    return action + ', ' + LIP_SYNC


def build_prompt(action='', *, subject=None, clothing=None, scene=None, scene_retention=None,
                 style=None, pose=None, talk=None, lang='en'):
    """开流 prompt：缺省描述用对应语言的默认值；中文版严格遵循 H3 结构化模板。"""
    if lang == 'zh':
        return TEMPLATE_ZH.format(
            subject=_strip_edge(subject, DEFAULT_SUBJECT_ZH),
            clothing=_strip_edge(clothing, DEFAULT_CLOTHING_ZH),
            scene=_normalize_scene_zh(scene),
            scene_retention=_strip_edge(scene_retention, DEFAULT_SCENE_RETENTION_ZH),
            style=_strip_edge(style, DEFAULT_STYLE_ZH),
            pose=_strip_edge(pose, DEFAULT_POSE_ZH),
            shot_lead=SHOT_LEAD_ZH,
            action=action_sentence(action, talk or DEFAULT_TALK_ZH, 'zh'),
        )
    return TEMPLATE.format(subject=subject or DEFAULT_SUBJECT, scene=scene or DEFAULT_SCENE, pose=pose or DEFAULT_POSE,
                           action=action_sentence(action, talk or DEFAULT_TALK))


def is_structured(text):
    return isinstance(text, str) and text.lstrip().startswith('subject_definitions:')


SR_CHOICES = ('off', '720', '1080')


def with_super_resolution(model_config, choice):
    """按前端选项改写 H3 开流配置的超分部分，返回**新的**配置（不改传入的全局配置，其他房间/场次不受影响）。
    choice：'off' 关闭超分（vsr.extra_inputs.enabled=false，输出就是 H3 原始生成尺寸）；'720' / '1080' 开启并把超分目标宽设为 720 / 1080。
    配置里没有 models.vsr（旧的平铺配置，没有超分这一段）时选项无意义，原样返回。choice 为空/None 也原样返回（沿用配置文件里的设置）。
    不认识的取值抛 ValueError，由调用方当作开播参数错误。"""
    if choice in (None, ''):
        return model_config
    if choice not in SR_CHOICES:
        raise ValueError('超分选项只能是 off / 720 / 1080')
    import copy
    vsr = ((model_config or {}).get('models') or {}).get('vsr')
    if not isinstance(vsr, dict):
        return model_config
    config = copy.deepcopy(model_config)
    vsr = config['models']['vsr']
    extra = dict(vsr.get('extra_inputs') or {})
    if choice == 'off':
        extra['enabled'] = False
    else:
        extra.pop('enabled', None)                        # 开启就用服务端默认（开）；不写 true，和原配置保持一致
        runtime = dict(vsr.get('runtime_config') or {})
        runtime['size'] = [int(choice), None]
        vsr['runtime_config'] = runtime
    vsr['extra_inputs'] = extra
    return config


def lang_for(model_config):
    """按 H3 开流配置选 prompt 语言：新模型（pipeline 含 VSR，MiniMaxH3_AR_Ref2VA_VSR）用中文，旧模型用英文。"""
    pipeline = str((model_config or {}).get('pipeline') or '')
    return 'zh' if 'VSR' in pipeline.upper() else 'en'


def is_zh(text):
    """首请求/后续请求是不是中文版（看固定的中文模板句）。"""
    return isinstance(text, str) and ('是[Shot 1]的首帧' in text or '以<Picture 1>为首帧' in text or '固定镜头' in text)


def followup(prompt):
    """把首请求格式改成后续请求（prompt 更新）格式，严格去除仅开流使用的首帧行（红框部分）：
    1) 去掉 <Picture 1>是[Shot 1]的首帧...；
    2) summary 中 [keyframe completion + reference generation] 改为 [reference generation]；
    3) retention_analysis 去掉 <Picture 1> ([Shot 1] first frame) 一行；
    4) detailed_description 去掉 以<Picture 1>为首帧. 与初始姿态句。"""
    lines = [l for l in prompt.split('\n')
             if not l.startswith('<Picture 1> is the first frame of [Shot 1]') and not l.startswith('<Picture 1>是[Shot 1]的首帧')
             and not l.startswith('<Picture 1> ([Shot 1] first frame)')]
    text = '\n'.join(lines).replace('[keyframe completion + reference generation]', '[reference generation]')
    text = re.sub(r'\[Shot 1\] The shot begins from <Picture 1>\. Static shot\. In <Subject 2>, <Subject 1> is [^\n]*?\. (<Subject 1> )',
                  r'[Shot 1] Static shot. \1', text)
    return re.sub(r'\[Shot 1\] 以<Picture 1>为首帧\. 固定镜头\. 在<Subject 2>中, <Subject 1>[^\n]*?\. (<Subject 1>)',
                  r'[Shot 1] 固定镜头. 在<Subject 2>中, \1', text)


_TIMED_ZH_RE = re.compile(r'^从\d+(?:\.\d+)?秒到\d+(?:\.\d+)?秒')


def compose(base, action='', *, duration_s=3.5):
    """用开流 prompt 生成后续更新：
    - 去除所有仅开流使用的首帧红框行；
    - 中文有动作时使用“在<Subject 2>中, 从0.000秒到x.000秒, <Subject 1><动作>.”；
      若 action 本身已含多段时间戳（如“从0.000秒到4.000秒, <Subject 1>... 从4.000秒到5.000秒, <Subject 1>...”），则直接拼入 [Shot 1]；
    - 恢复待机/说话或英文更新沿用精简后续格式。"""
    if is_structured(base):
        zh = is_zh(base)
        lead = ACTION_LEAD_ZH if zh else ACTION_LEAD
        end = base.find(ACTION_END)
        start = base.rfind(lead, 0, end) if end > 0 else -1
        if start >= 0:
            if zh and action and action.strip():
                act = action.strip().rstrip('。.！!；;，, ')
                dur = max(1.0, min(float(duration_s), 10.0))
                shot_start = base.rfind('\n', 0, start) + 1
                if _TIMED_ZH_RE.match(act):
                    shot_line = f'[Shot 1] 固定镜头. 在<Subject 2>中, {act}.'
                else:
                    shot_line = f'[Shot 1] 固定镜头. 在<Subject 2>中, 从0.000秒到{dur:.3f}秒, <Subject 1>{act}.'
                updated = base[:shot_start] + shot_line + base[end:]
                return followup(updated)
            sentence = action_sentence(action, DEFAULT_TALK_ZH if zh else DEFAULT_TALK, 'zh' if zh else 'en')
            return followup(base[:start + len(lead)] + sentence + base[end:])
        return followup(base)
    return f'{base} {action}'.strip() if action else base
