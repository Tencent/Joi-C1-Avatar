'use strict';
const $ = id => document.getElementById(id);
const rel = path => './' + String(path || '').replace(/^\/+/, '');
const cases = [['04','Landscape','15.1','landscape'],['01','Portrait','9.4','portrait'],['09','Square','15.1','square'],['12','Stage Animation','15.1','landscape']];

const I18N = {
  zh: {
    langBtn: 'EN',
    nav_clip: '单次生成', nav_live: '连续推理 ↗', nav_live_title: '需手动开始，持续占用显卡',
    hero_title: '制作数字人视频', hero_sub: '本机处理 · 24 FPS 播放 · 生成完成后释放显存',
    tab_demo: '缓存样例', tab_upload: '上传素材', choose_case: '选择样例',
    demo_note: '样例缓存单独提供，无需安装 Qwen。使用 Turbo 权重时，请选择“上传素材”。',
    lbl_image: '人物参考图', choose_img: '选择 JPG、PNG 或 WebP', browse: '浏览',
    lbl_examples: '快速填充测试样例', ex_loading: '正在加载样例素材...',
    lbl_audio: '语音', optional: '可选', choose_audio: '无语音时生成静音视频',
    lbl_duration: '静音时长', dur_3: '3 秒', dur_5: '5 秒', dur_10: '10 秒', remove: '移除',
    lbl_prompt: '动作与表情', prompt_ph: '例如：面向镜头自然微笑，轻轻挥手并点头。',
    upload_note: '只使用你有权使用的素材。原文件、条件缓存和结果保存在本机 outputs 目录。',
    lbl_profile: '推理模式',
    opt_sr528: '540p 轻量超分 · 支持横/竖长图 (352p → QuickSRNet 1.5×)',
    opt_448: '原生方图 · H3 448×448（无超分 · 4090 / 50系 16 GB）',
    opt_352: '原生直出 · H3 352p（无超分）',
    opt_recavsr720: '720p 高清实时 · ReCaVSR-5B (4090 默认方图 / 5090 全画幅)',
    btn_generate: '生成视频', result_preview: '参考图预览', result_done: '生成结果',
    marker_ref: '参考图', dl_mp4: '下载 MP4 ↓', view_report: '性能报告 ↗', view_log: '日志 ↗',
    m_fps: '生成速度', m_vram: '推理显存峰值', m_util: 'GPU 利用率', m_warm: '预热耗时',
    env_weights: '环境与权重', btn_verify: '校验文件', btn_install: '准备缺失权重', btn_refresh: '重新检查',
    lic_h3: 'H3 模型许可', lic_code: 'Joi 代码许可', local_only: '仅本机访问',
    sec: ' 秒',
    sr528_spec: '支持横/竖/方图 · 540p 轻量超分 (1.5×)',
    sr528_hint: '540p 轻量超分档（RTX 4090 需要输出 16:9 / 9:16 长图时选择此档）：352p 原生生成 + Qualcomm BSD-3 QuickSRNet_Small 1.5× 超分（960×528 / 528×960 / 528×528，4090 稳态约 29 FPS）。',
    h352_spec: '随参考图方向 · 原生 352p',
    h352_hint: '原生 352p 档：关闭超分，H3 原生直出 352p（640×352 / 352×640 / 352×352）。',
    h448_spec: '居中裁剪方图 · 原生 448×448（无超分）',
    h448_hint: '原生 448×448 方图档（面向 RTX 4090 与 RTX 50 系 16 GB，不做超分）：非方图自动短边缩放至 448 后居中裁剪为 448×448，H3 原生直出，免去超分显存与耗时开销。',
    recavsr720_spec: '720p 超分 (4090 默认短边 352 居中裁剪方图 → 720×720 · 5090 全画幅)',
    recavsr720_hint: '720p 实时档（RTX 4090 默认，自动启用 5090D 调度 + 低显存优化，仅处理方图：非方图自动短边缩放至 352 后居中裁剪为 352×352 → 720×720；RTX 5090 / 5090 D 支持 1280×720 / 720×1280 / 720×720）。若 4090 需要横/竖长图请切换 sr528。',
    req_fail: '请求失败，请检查服务日志',
    ph_demo: (id, name, len) => `样例 ${id} · ${name} · ${len} 秒`,
    ph_upload: '上传一张人物参考图',
    grp_core: '44L、TAEH3 与 QuickSRNet', grp_recavsr720: 'ReCaVSR-5B 720p 超分权重', grp_samples: '可选预编码样例',
    grp_vae: '图像与音频编码器', grp_qwen: 'Qwen 视觉塔与分词器',
    grp_layers: 'Qwen 语言层缓存', grp_gguf: 'Unsloth Qwen3-VL GGUF',
    deps_missing: d => '缺少 ' + d, deps_ok: '依赖已找到',
    files_missing: (n, f) => `缺少或大小异常 ${n} 项 · ${f}`, files_ok: '已找到',
    est_add: '预计新增文件', est_gib: g => `约 ${g} GiB`,
    conv_deps: '转换依赖', dl_deps: '下载依赖',
    badge_ok: '文件齐全 · 可校验', badge_todo: '待处理',
    advice_free: g => `本机可用空间 ${g} GiB。`,
    advice_ready: '启动时只检查文件大小和依赖。点击校验可逐个检查 SHA-256。',
    advice_deps: '请按 README 安装对应的 CUDA 环境及 requirements/turbo.txt。',
    advice_dl: 'Joi 提供 Turbo 主干权重，其他文件按需从各上游下载，详见 README。',
    advice_conv: '首次转换会额外写入约 46.9 GiB。',
    st_ready: '准备就绪', st_check: '请检查下方环境与权重',
    dt_demo: '先完整预热一轮，再生成一条视频。', dt_upload: '首次编码会加载 Qwen，请预留约两分钟。',
    dt_check: '检查依赖和模型文件后再生成。',
    st_env_err: '无法检查环境', read_err: '无法读取素材',
    conn_busy: '任务进行中', conn_ok: '本机在线', conn_off: '服务离线',
    ev_chunk: n => `正在生成 · 已输出 ${n} 帧`, ev_warm: n => `正在预热 · 完成 ${n} 块`, ev_load: '正在加载模型',
    dt_single: '本次仅生成一条视频，完成后进程退出。',
    st_failed: '未完成',
    err_size: '请选择人物图片，素材总大小不超过 96 MiB。',
    err_gateway: s => `代理网关超时 (${s})，后台可能仍在编码中，请稍后重试`,
    err_nonjson: (s, t) => `服务返回非 JSON (${s}): ${t}`,
    st_up_img: '正在上传参考图', st_up_aud: '正在上传音频', dt_up: '多路并发分片上传中...',
    st_prep: '正在编码素材', dt_prep: '正在处理图像、音频和提示词，首次会读取 50 个语言层。',
    st_load: '正在加载 H3', dt_load: '正在校验模型、加载权重并准备计算图。',
    st_done: '视频已生成', dt_done: '生成速度不含预热和素材编码。右侧为本次总用时。',
    st_vid_err: '预览加载失败', dt_vid_err: '请下载 MP4 查看，或在日志中检查编码结果。',
    confirm_dl: g => `将为当前模式下载或生成缺少的文件，预计新增约 ${g} GiB，另需预留临时空间。请确认已有相应模型的访问权限并已阅读许可。继续吗？`,
    st_verifying: '正在校验文件', st_preparing: '正在准备权重',
    dt_preparing: '首次准备可能需要较长时间，请保留启动窗口。',
    st_verified: '校验完成', dt_verified: '所选模式的模型文件已通过校验。',
  },
  en: {
    langBtn: '中文',
    nav_clip: 'Clip Studio', nav_live: 'Live Session ↗', nav_live_title: 'Manual start; keeps GPU occupied until stopped',
    hero_title: 'Generate Avatar Video', hero_sub: 'Local inference · 24 FPS playback · Releases VRAM after each clip',
    tab_demo: 'Cached Demo', tab_upload: 'Upload Media', choose_case: 'Select sample',
    demo_note: 'Cached demos are distributed separately without Qwen. For Turbo weights with your own portrait, choose "Upload Media".',
    lbl_image: 'Portrait image', choose_img: 'Choose JPG, PNG or WebP', browse: 'Browse',
    lbl_examples: 'Quick test examples', ex_loading: 'Loading example media...',
    lbl_audio: 'Speech audio', optional: 'Optional', choose_audio: 'Silent video when omitted',
    lbl_duration: 'Silent duration', dur_3: '3 s', dur_5: '5 s', dur_10: '10 s', remove: 'Remove',
    lbl_prompt: 'Motion & expression', prompt_ph: 'e.g. She waves happily at the camera with a bright smile.',
    upload_note: 'Use media you have permission to use. Uploads, caches and outputs are stored locally under outputs/.',
    lbl_profile: 'Inference profile',
    opt_sr528: '540p lightweight SR · Landscape / Portrait (352p → QuickSRNet 1.5×)',
    opt_448: 'Native Square · H3 448×448 (no SR · 4090 / 50-series 16 GB)',
    opt_352: 'Native · H3 352p (no super-resolution)',
    opt_recavsr720: '720p Real-Time · ReCaVSR-5B (4090 default square / 5090 all aspects)',
    btn_generate: 'Generate Video', result_preview: 'Portrait preview', result_done: 'Generated video',
    marker_ref: 'Portrait', dl_mp4: 'Download MP4 ↓', view_report: 'Timing report ↗', view_log: 'Log ↗',
    m_fps: 'Generation FPS', m_vram: 'Peak VRAM', m_util: 'GPU utilization', m_warm: 'Warmup time',
    env_weights: 'Environment & Weights', btn_verify: 'Verify files', btn_install: 'Prepare missing', btn_refresh: 'Recheck',
    lic_h3: 'H3 Model License', lic_code: 'Joi Code License', local_only: 'Local loopback only',
    sec: ' s',
    sr528_spec: 'Matches portrait aspect · 540p SR (1.5×)',
    sr528_hint: '540p lightweight SR profile (recommended on RTX 4090 when 16:9 / 9:16 rectangular output is needed): 352p + Qualcomm BSD-3 QuickSRNet_Small 1.5× (960×528 / 528×960 / 528×528, ~29 FPS on RTX 4090).',
    h352_spec: 'Matches portrait aspect · Native 352p',
    h352_hint: 'Native 352p profile: disables super-resolution and outputs H3 352p directly (640×352 / 352×640 / 352×352).',
    h448_spec: 'Center-crop square · Native 448×448 (no SR)',
    h448_hint: 'Native 448×448 square profile (for RTX 4090 and RTX 50-series 16 GB, no super-resolution): short-edge resizes input to 448 and center-crops to 448×448 directly with zero SR overhead.',
    recavsr720_spec: '720p SR (RTX 4090 default: center-crop square 352→720×720 · RTX 5090: all aspects)',
    recavsr720_hint: '720p real-time profile (default on RTX 4090 with 5090D schedule + low-VRAM optimizations, square-only: short-edge resize to 352 + center-crop 352×352 → 720×720; RTX 5090 / 5090 D supports 1280×720 / 720×1280 / 720×720). Switch to sr528 on RTX 4090 if rectangular 16:9 / 9:16 output is required.',
    req_fail: 'Request failed; check server logs',
    ph_demo: (id, name, len) => `Sample ${id} · ${name} · ${len} s`,
    ph_upload: 'Upload a portrait image to preview',
    grp_core: '44L, TAEH3 & QuickSRNet', grp_recavsr720: 'ReCaVSR-5B 720p SR weights', grp_samples: 'Optional cached demo',
    grp_vae: 'Video & Audio VAEs', grp_qwen: 'Qwen vision tower & tokenizer',
    grp_layers: 'Qwen LLM layer cache', grp_gguf: 'Unsloth Qwen3-VL GGUF',
    deps_missing: d => 'Missing ' + d, deps_ok: 'OK',
    files_missing: (n, f) => `Missing/mismatch (${n}) · ${f}`, files_ok: 'OK',
    est_add: 'Estimated download', est_gib: g => `~${g} GiB`,
    conv_deps: 'Conversion deps', dl_deps: 'Download deps',
    badge_ok: 'Files present · Ready to verify', badge_todo: 'Action needed',
    advice_free: g => `Free disk space: ${g} GiB. `,
    advice_ready: 'Startup checks sizes and imports only. Click Verify to check full SHA-256 digests.',
    advice_deps: 'Install the pinned CUDA stack and requirements/turbo.txt per README.',
    advice_dl: 'Joi provides the Turbo backbone and fine-tuned TAEH3; other files download from upstream sources.',
    advice_conv: ' First-time Qwen layer conversion writes an additional ~46.9 GiB.',
    st_ready: 'Ready', st_check: 'Check environment & weights below',
    dt_demo: 'Runs one warmup cycle, then generates a single clip.', dt_upload: 'First upload encodes with Qwen on CPU; allow ~1–2 minutes.',
    dt_check: 'Resolve missing dependencies or model files before generating.',
    st_env_err: 'Environment check failed', read_err: 'Could not read media file',
    conn_busy: 'Busy', conn_ok: 'Online', conn_off: 'Offline',
    ev_chunk: n => `Generating · ${n} frames`, ev_warm: n => `Warming up · ${n} chunks`, ev_load: 'Loading model',
    dt_single: 'Generates one clip and exits the worker to release VRAM.',
    st_failed: 'Failed',
    err_size: 'Select a portrait image; combined image + audio must be under 96 MiB.',
    err_gateway: s => `Proxy gateway timeout (${s}); encoding may still be running in background, please retry shortly`,
    err_nonjson: (s, t) => `Server returned non-JSON (${s}): ${t}`,
    st_up_img: 'Uploading portrait', st_up_aud: 'Uploading audio', dt_up: 'Parallel chunked upload...',
    st_prep: 'Preparing conditioning', dt_prep: 'Encoding portrait, audio and prompt (reads 50 Qwen layers on first run).',
    st_load: 'Loading H3', dt_load: 'Verifying weights and capturing inference graphs.',
    st_done: 'Video ready', dt_done: 'Generation FPS excludes warmup and input encoding. Total elapsed time on right.',
    st_vid_err: 'Preview playback failed', dt_vid_err: 'Download the MP4 directly or inspect the log.',
    confirm_dl: g => `Download or prepare missing files (~${g} GiB plus temporary space). Ensure you have model access and have reviewed the licenses. Continue?`,
    st_verifying: 'Verifying files', st_preparing: 'Preparing weights',
    dt_preparing: 'First-time preparation may take a while; keep the server terminal open.',
    st_verified: 'Verification passed', dt_verified: 'All required model files for the selected mode passed SHA-256 checks.',
  },
};

function detectLang() {
  try { const saved = localStorage.getItem('joi_lang'); if (saved === 'en' || saved === 'zh') return saved; } catch (e) {}
  return /^zh/i.test(navigator.language || '') ? 'zh' : 'en';
}
let lang = detectLang();
const tr = (key, ...args) => {
  const v = (I18N[lang] || I18N.en)[key];
  return typeof v === 'function' ? v(...args) : v;
};

function applyLang() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  if ($('lang')) $('lang').textContent = tr('langBtn');
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const val = tr(el.dataset.i18n);
    if (val != null) el.textContent = val;
  });
  document.querySelectorAll('[data-i18n-title]').forEach(el => {
    const val = tr(el.dataset.i18nTitle);
    if (val != null) el.title = val;
  });
  $('prompt').placeholder = tr('prompt_ph');
  if (!$('image').files.length) text('filename', tr('choose_img'));
  if (!$('audio').files.length) text('audioname', tr('choose_audio'));
  document.querySelectorAll('#cases button').forEach(b => {
    const card = cases.find(c => c[0] === b.dataset.id);
    if (card) b.querySelector('small').textContent = card[2] + tr('sec');
  });
  text('resultTitle', completed ? tr('result_done') : tr('result_preview'));
  text('connection', !online ? tr('conn_off') : (busy ? tr('conn_busy') : tr('conn_ok')));
  const meta = getProfileMeta($('profile').value);
  const card = cases.find(c => c[0] === selected);
  if (!completed) {
    text('spec', mode === 'demo' ? meta.dims[card[3]] : meta.uploadSpec);
    text('placeholderText', mode === 'demo' ? tr('ph_demo', selected, card[1], card[2]) : tr('ph_upload'));
  }
  text('profileHint', meta.hint);
  renderExamples();
  audit();
}

function getProfileMeta(id) {
  if (id === 'recavsr720') {
    return {
      dims: {landscape:'1280 × 720', portrait:'720 × 1280', square:'720 × 720'},
      uploadSpec: tr('recavsr720_spec'),
      hint: tr('recavsr720_hint'),
    };
  }
  if (id === 'h3only448') {
    return {
      dims: {landscape:'448 × 448', portrait:'448 × 448', square:'448 × 448'},
      uploadSpec: tr('h448_spec'),
      hint: tr('h448_hint'),
    };
  }
  if (id === 'h3only352') {
    return {
      dims: {landscape:'640 × 352', portrait:'352 × 640', square:'352 × 352'},
      uploadSpec: tr('h352_spec'),
      hint: tr('h352_hint'),
    };
  }
  return {
    dims: {landscape:'960 × 528', portrait:'528 × 960', square:'528 × 528'},
    uploadSpec: tr('sr528_spec'),
    hint: tr('sr528_hint'),
  };
}

let mode='demo', selected='04', assets=null, presetCatalog=null, running=false, busy=false, online=false, start=0, picURL, soundURL;
let ready=false, canInstall=false, completed=false, requiredGiB=0;
const text=(id,value)=>{$(id).textContent=value};
function info(stage,detail='',error=false){
  text('stage',stage);text('detail',detail);$('stage').classList.toggle('bad',error);
}
async function request(path,body){
  const response=await fetch(rel(path),body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'});
  const raw=await response.text();
  let data={};
  try{data=JSON.parse(raw)}catch(e){
    if(response.status===504||response.status===502||response.status===503)
      throw Error(tr('err_gateway',response.status));
    throw Error(tr('err_nonjson',response.status,raw.slice(0,120)));
  }
  if(!response.ok) throw Error(data.tail || data.error?.message || tr('req_fail'));
  return data;
}
function controls(){
  const locked=running||busy;
  document.querySelectorAll('.form input,.form button,.form select,.form textarea,.actions button').forEach(b=>b.disabled=locked);
  $('generate').disabled=locked||!online||!ready||(mode==='upload'&&!$('image').files.length);
  $('install').disabled=locked||!online||!canInstall;
  $('verify').disabled=locked||!online||!ready;
}
function clearResult(){
  $('movie').pause();$('movie').removeAttribute('src');$('movie').load();$('movie').hidden=true;
  $('files').hidden=true;completed=false;
  for(const field of ['fps','vram','warm','util'])text(field,'—');
  text('timer','');text('resultTitle',tr('result_preview'));
}
function preview(){
  clearResult();
  const card=cases.find(c=>c[0]===selected);
  const meta=getProfileMeta($('profile').value);
  text('spec',mode==='demo'?meta.dims[card[3]]:meta.uploadSpec);
  text('profileHint',meta.hint);
  $('picture').hidden=true;$('placeholder').hidden=false;$('marker').hidden=true;
  text('placeholderText',mode==='demo'?tr('ph_demo',selected,card[1],card[2]):tr('ph_upload'));
  $('picture').onload=()=>{$('picture').hidden=false;$('placeholder').hidden=true;$('marker').hidden=false};
  if(mode==='demo'||picURL) $('picture').src=mode==='demo'?rel('reference/'+selected):picURL;
  else $('picture').removeAttribute('src');
  document.querySelectorAll('#cases button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.id===selected)));
  for(const id of ['demo','upload']) $(id).setAttribute('aria-pressed',String(id===mode));
  $('preset').hidden=mode!=='demo';$('custom').hidden=mode!=='upload';
  renderExamples();
  audit();
}
function renderExamples(){
  const bar=$('exampleBar'), wrap=$('exampleChips');
  if(!bar||!wrap||!presetCatalog||!presetCatalog.examples){if(bar)bar.hidden=true;return}
  const prof=$('profile').value;
  const ids=(presetCatalog.profile_examples&&presetCatalog.profile_examples[prof])||Object.keys(presetCatalog.examples);
  const items=ids.map(id=>presetCatalog.examples[id]).filter(Boolean);
  if(!items.length){bar.hidden=true;return}
  bar.hidden=false;
  wrap.replaceChildren();
  for(const ex of items){
    const btn=document.createElement('button');
    btn.type='button';
    btn.textContent=((ex.title&&(ex.title[lang]||ex.title.zh||ex.title.en))||ex.id)+' ('+ex.aspect+')';
    btn.onclick=()=>applyExample(ex);
    wrap.append(btn);
  }
}
async function applyExample(ex){
  if(running||busy)return;
  try{
    info(tr('ex_loading'),'');
    const imgResp=await fetch(rel(ex.image_url));
    if(!imgResp.ok)throw Error('HTTP '+imgResp.status);
    const imgBlob=await imgResp.blob();
    const imgFile=new File([imgBlob],ex.image_name||'example.jpg',{type:imgBlob.type||'image/jpeg'});
    const dtImg=new DataTransfer();dtImg.items.add(imgFile);
    $('image').files=dtImg.files;
    if(picURL)URL.revokeObjectURL(picURL);
    picURL=URL.createObjectURL(imgFile);
    text('filename',imgFile.name);
    if(ex.audio_url){
      const audResp=await fetch(rel(ex.audio_url));
      if(audResp.ok){
        const audBlob=await audResp.blob();
        const audFile=new File([audBlob],ex.audio_name||'example.wav',{type:audBlob.type||'audio/wav'});
        const dtAud=new DataTransfer();dtAud.items.add(audFile);
        $('audio').files=dtAud.files;
        if(soundURL)URL.revokeObjectURL(soundURL);
        soundURL=URL.createObjectURL(audFile);
        text('audioname',audFile.name);
        $('sound').src=soundURL;
        $('durationrow').hidden=true;$('audioBox').hidden=false;
      }
    }
    const p=(ex.prompt&&(ex.prompt[lang]||ex.prompt.zh||ex.prompt.en))||'';
    $('prompt').value=p;
    preview();
  }catch(e){info(tr('read_err'),String(e),true)}
}
function audit(){
  if(!assets)return;
  const items=assets.missing, modules=assets.modules;
  const activeProfile=$('profile').value;
  const groups=['core',...(activeProfile==='recavsr720'&&items.recavsr720?['recavsr720']:[]),...(mode==='demo'?['samples']:['vae','qwen','layers'])];
  const labels={core:tr('grp_core'),recavsr720:tr('grp_recavsr720'),samples:tr('grp_samples'),vae:tr('grp_vae'),qwen:tr('grp_qwen'),layers:tr('grp_layers'),gguf:tr('grp_gguf')};
  const needConversion=groups.includes('layers')&&items.layers.length;
  if(needConversion)groups.push('gguf');
  const list=$('list');list.replaceChildren();
  function row(k,v,bad){
    const line=document.createElement('div'),label=document.createElement('span');
    line.textContent=k;label.textContent=v;if(bad)label.className='bad';line.append(label);list.append(line);
  }
  const deps=[...modules.core,...(activeProfile==='recavsr720'?(modules.recavsr720||[]):[])];
  row('Python '+assets.python,deps.length?tr('deps_missing',deps.join(', ')):tr('deps_ok'),deps.length);
  let missing=false,bytes=0;
  for(const group of groups){
    let files=items[group];
    if(group==='core'&&$('profile').value!=='sr528')files=files.filter(n=>!n.endsWith('/quicksrnet_small_1.5x.safetensors'));
    if(group==='samples')files=files.filter(n=>n.endsWith(selected+'.pt'));
    if(files.length)missing=true;
    for(const file of files)bytes+=assets.sizes[group][file]||0;
    row(labels[group],files.length?tr('files_missing',files.length,files[0].split('/').pop()):tr('files_ok'),files.length);
  }
  if(groups.includes('qwen')&&!assets.has_local_shard&&items.qwen.some(n=>n.endsWith('/model.visual.safetensors')))bytes+=3270697008;
  requiredGiB=Math.ceil(bytes/2**30*10)/10;
  if(missing)row(tr('est_add'),tr('est_gib',requiredGiB.toFixed(1)),requiredGiB>assets.free_gib);
  if(needConversion&&modules.convert.length)row(tr('conv_deps'),tr('deps_missing',modules.convert.join(', ')),true);
  if(missing&&modules.download.length)row(tr('dl_deps'),tr('deps_missing',modules.download.join(', ')),true);
  ready=!missing&&!deps.length;
  canInstall=missing&&!deps.length&&!modules.download.length&&(!needConversion||!modules.convert.length);
  text('badge',ready?tr('badge_ok'):tr('badge_todo'));$('badge').classList.toggle('bad',!ready);
  text('advice',tr('advice_free',assets.free_gib)+(ready?tr('advice_ready'):!canInstall?tr('advice_deps'):tr('advice_dl')+(needConversion?tr('advice_conv'):'')));
  if(!ready)$('checks').open=true;
  if(!running&&!completed)info(ready?tr('st_ready'):tr('st_check'),ready?(mode==='demo'?tr('dt_demo'):tr('dt_upload')):tr('dt_check'),!ready);
  controls();
}
async function refresh(){
  try{assets=await request('/api/assets');online=true;audit()}
  catch(e){info(tr('st_env_err'),String(e),true)}
}
function encode(file){
  return new Promise((resolve,reject)=>{
    const fr=new FileReader();fr.onload=()=>resolve(fr.result.split(',')[1]);fr.onerror=()=>reject(Error(tr('read_err')));fr.readAsDataURL(file);
  });
}
async function poll(){
  try{
    const s=await request('/api/status');online=true;busy=!!s.in_flight;
    text('connection',busy?tr('conn_busy'):tr('conn_ok'));$('status').classList.remove('bad');
    if(running&&s.current){
      const e=s.current;
      if(e.kind==='generate'){
        const step=e.event==='chunk'?tr('ev_chunk',e.generated_frames):e.event==='warmup'?tr('ev_warm',e.warmup_done):tr('ev_load');
        info(step,tr('dt_single'));
      }
      if(e.kind==='prepare-assets'&&e.stage)text('detail',e.stage);
    }
  }catch(e){online=false;text('connection',tr('conn_off'));$('status').classList.add('bad')}
  controls();
}
async function task(fn){
  if(running||busy)return;
  running=true;start=Date.now();controls();
  const tick=()=>text('timer',Math.round((Date.now()-start)/1000)+tr('sec'));
  tick();const clock=setInterval(tick,500);
  try{await fn()}catch(e){info(tr('st_failed'),e.message,true)}
  finally{clearInterval(clock);tick();running=false;await poll()}
}
async function generate(){
  clearResult();
  const opts={case:selected,profile:$('profile').value,cycles:1};
  if(mode==='upload'){
    const file=$('image').files[0],sound=$('audio').files[0];
    if(!file||file.size+(sound?.size||0)>96*1024*1024)throw Error(tr('err_size'));
    let prepBody;
    if(typeof window.fastUploadFile==='function'){
      info(tr('st_up_img'),tr('dt_up'));
      const imgUp=await window.fastUploadFile(file,p=>info(tr('st_up_img'),p.text));
      let audUp=null;
      if(sound){
        info(tr('st_up_aud'),tr('dt_up'));
        audUp=await window.fastUploadFile(sound,p=>info(tr('st_up_aud'),p.text));
      }
      prepBody={
        image_upload_id:imgUp.upload_id, image_name:file.name,
        audio_upload_id:audUp?audUp.upload_id:null, audio_name:sound?sound.name:null,
        duration:sound?null:+$('duration').value, prompt:$('prompt').value.trim(),
        profile:$('profile').value,
      };
    }else{
      prepBody={image:await encode(file),audio:sound?await encode(sound):null,
        duration:sound?null:+$('duration').value,prompt:$('prompt').value.trim(),
        profile:$('profile').value};
    }
    info(tr('st_prep'),tr('dt_prep'));
    const result=await request('/v1/prepare',prepBody);
    opts.sample=result.sample;opts.cache_dir=result.cache_dir;
  }
  info(tr('st_load'),tr('dt_load'));
  const data=await request('/v1/generate',opts);
  const movieUrl=rel(data.path), reportUrl=rel(data.report), logUrl=rel(data.log);
  $('movie').src=movieUrl;$('movie').hidden=false;$('marker').hidden=true;$('picture').hidden=true;$('placeholder').hidden=true;
  $('download').href=movieUrl;$('report').href=reportUrl;$('log').href=logUrl;$('files').hidden=false;
  text('resultTitle',tr('result_done'));text('fps',data.fps.toFixed(2)+' FPS');
  text('vram',(data.peak_mib/1024).toFixed(2)+' GiB');text('warm',data.warmup_seconds.toFixed(1)+tr('sec'));
  text('util',data.gpu_mean_util==null?'—':data.gpu_mean_util.toFixed(1)+'%');
  completed=true;info(tr('st_done'),tr('dt_done'));
  if(window.innerWidth<721)$('screen').scrollIntoView({behavior:'smooth'});
}
$('movie').onloadedmetadata=()=>text('spec',$('movie').videoWidth+' × '+$('movie').videoHeight+' · '+$('movie').duration.toFixed(2)+tr('sec'));
$('movie').onerror=()=>{if($('movie').getAttribute('src'))info(tr('st_vid_err'),tr('dt_vid_err'),true)};
for(const [id,name,len] of cases){
  const b=document.createElement('button');b.dataset.id=id;
  const label=document.createElement('b'),description=document.createElement('small');
  label.textContent=id+' · '+name;description.textContent=len+tr('sec');b.append(label,description);
  b.onclick=()=>{selected=id;preview()};$('cases').append(b);
}
for(let i=0;i<33;i++){
  const b=document.createElement('span');b.style.height=(9+Math.sin(i/32*Math.PI)*(27+Math.cos(i*1.7)*20+Math.sin(i*1.1)*11))+'px';
  document.querySelector('.wave').append(b);
}
for(const id of ['demo','upload'])$(id).onclick=()=>{mode=id;preview()};
$('profile').onchange=preview;
if($('lang'))$('lang').onclick=()=>{lang=lang==='zh'?'en':'zh';try{localStorage.setItem('joi_lang',lang)}catch(e){}applyLang()};
$('image').onchange=()=>{
  const f=$('image').files[0];if(picURL)URL.revokeObjectURL(picURL);
  picURL=f?URL.createObjectURL(f):null;text('filename',f?.name||tr('choose_img'));preview();
};
$('audio').onchange=()=>{
  const f=$('audio').files[0];if(soundURL)URL.revokeObjectURL(soundURL);
  soundURL=f?URL.createObjectURL(f):null;text('audioname',f?.name||tr('choose_audio'));
  if(f)$('sound').src=soundURL;else $('sound').removeAttribute('src');
  $('durationrow').hidden=!!f;$('audioBox').hidden=!f;preview();
};
$('clear').onclick=()=>{$('audio').value='';$('audio').onchange()};
$('generate').onclick=()=>task(generate);
$('status').onclick=()=>{$('checks').open=true;$('checks').scrollIntoView({behavior:'smooth'});refresh()};
$('refresh').onclick=refresh;
for(const action of ['verify','prepare']){
  $(action==='verify'?'verify':'install').onclick=()=>{
    if(action==='prepare'&&!confirm(tr('confirm_dl',requiredGiB.toFixed(1))))return;
    task(async()=>{
      info(action==='verify'?tr('st_verifying'):tr('st_preparing'),tr('dt_preparing'));
      assets=await request('/v1/assets',{action,scope:mode,case:selected,profile:$('profile').value});
      audit();info(tr('st_verified'),tr('dt_verified'));
    });
  };
}
async function init(){
  applyLang();
  preview();
  try{const s=await request('/api/status');selected=s.defaults.case;$('profile').value=s.defaults.profile;preview()}catch(e){}
  try{presetCatalog=await request('/api/presets');renderExamples()}catch(e){}
  await Promise.all([refresh(),poll()]);
  if(assets && !running && mode==='demo'){
    const available=cases.filter(([id])=>!assets.missing.samples.some(n=>n.endsWith(id+'.pt')));
    if(!available.length)mode='upload';
    else if(!available.some(([id])=>id===selected))selected=available[0][0];
    preview();
  }
  setInterval(poll,1800);
}
init();
