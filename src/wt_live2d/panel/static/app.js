const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const controls = $('controls').elements;
const config = $('config').elements;
const jobs = new Map();
const selected = new Set();
let current = '', state = {}, files = new Map(), active = null, uploading = false;
let generation = 0, dirty = false, focusedJob = null, probing = false, configured = false;
const path = suffix => '/api/projects/' + current + '/' + suffix;

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (tag === 'button') item.type = 'button';
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function notice(text, error = false) {
  $('message').textContent = text;
  $('message').title = text;
  $('message').classList.toggle('error', error);
}

function handle(error) {
  const dialog = document.querySelector('dialog[open]');
  if (dialog) {
    const warning = dialog.querySelector('.warning') || node('p', '', 'warning');
    warning.setAttribute('role', 'alert');
    warning.textContent = error.message;
    dialog.append(warning);
  } else notice(error.message, true);
}

async function api(url, method = 'GET', data) {
  const headers = {};
  let body;
  if (method !== 'GET') {
    headers['X-WT-Panel'] = '1';
    if (data instanceof File) {
      body = data;
      if (!data.type) headers['Content-Type'] = /\.png$/i.test(data.name) ? 'image/png' : 'application/octet-stream';
    } else {
      headers['Content-Type'] = 'application/json';
      body = JSON.stringify(data ?? {});
    }
  }
  const response = await fetch(url, {method, headers, body});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || response.statusText);
  return result;
}

function table(id, headers, rows, empty = '暂无记录') {
  const host = $(id);
  host.className = 'table';
  if (!rows.length) return host.replaceChildren(node('p', empty));
  const t = node('table'), head = t.createTHead().insertRow(), body = t.createTBody();
  for (const title of headers) head.append(node('th', title));
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) tr.insertCell().append(value instanceof Node ? value : String(value ?? '—'));
  }
  host.replaceChildren(t);
}

function link(file, label, download = true) {
  const a = node('a', label);
  a.href = file.url + (download ? '&download=1' : '');
  if (download) a.download = '';
  else { a.target = '_blank'; a.rel = 'noopener'; }
  return a;
}

function signal(id, label, ok) {
  $(id).textContent = label;
  $(id).dataset.ok = String(ok);
}

const tabs = all('[role=tab]');
function activate(index, focus = false) {
  tabs.forEach((tab, i) => {
    const pane = $(tab.getAttribute('aria-controls'));
    tab.setAttribute('aria-selected', String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
    if (i === index) pane.removeAttribute('hidden');
    else pane.setAttribute('hidden', 'until-found');
  });
  if (focus) tabs[index].focus();
}
tabs.forEach((tab, i) => {
  const pane = $(tab.getAttribute('aria-controls'));
  tab.id = 'tab-' + i;
  pane.setAttribute('aria-labelledby', tab.id);
  pane.addEventListener('beforematch', () => activate(i));
  tab.addEventListener('click', () => activate(i));
  tab.addEventListener('keydown', e => {
    const next = {ArrowRight:i+1, ArrowLeft:i-1, Home:0, End:tabs.length-1}[e.key];
    if (next != null) {
      e.preventDefault();
      activate((next + tabs.length) % tabs.length, true);
    }
  });
});
activate(0);

for (const dialog of all('dialog')) {
  if (!('closedBy' in dialog)) dialog.addEventListener('click', e => {
    const box = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < box.left || e.clientX > box.right ||
        e.clientY < box.top || e.clientY > box.bottom)) dialog.close();
  });
  dialog.addEventListener('close', () => dialog.querySelector('.warning')?.remove());
}
for (const button of all('[data-close]')) button.addEventListener('click', () => button.closest('dialog').close());
for (const button of all('.secret button')) button.addEventListener('click', () => {
  const input = button.previousElementSibling;
  const show = input.type === 'password';
  input.type = show ? 'text' : 'password';
  button.setAttribute('aria-pressed', String(show));
  button.textContent = show ? '隐藏' : '显示';
});
$('preferences').addEventListener('close', () => {
  for (const button of all('.secret button')) {
    button.previousElementSibling.value = '';
    if (button.getAttribute('aria-pressed') === 'true') button.click();
  }
});
$('theme').value = localStorage.getItem('studio-theme') || 'auto';
document.documentElement.dataset.theme = $('theme').value;
$('theme').addEventListener('change', () => {
  document.documentElement.dataset.theme = $('theme').value;
  localStorage.setItem('studio-theme', $('theme').value);
});

let savedConfig;
function gatewayFields(kind, fields, button) {
  const backend = config[kind + '_backend'];
  const url = config[kind + '_base_url'];
  const key = config[kind + '_api_key'];
  const clear = config['clear_' + kind + '_key'];
  const models = $(kind + 'Models');
  const status = $(kind + 'ProbeStatus');
  let probeVersion = 0;
  function reset() {
    fields.hidden = fields.disabled = backend.value === 'gemini';
    probeVersion++;
    status.textContent = '';
    models.replaceChildren();
    button.disabled = false;
  }
  backend.addEventListener('change', reset);
  for (const field of [url, key, clear]) field.addEventListener('input', reset);
  $('preferences').addEventListener('close', reset);
  button.addEventListener('click', async () => {
    const version = ++probeVersion;
    button.disabled = true;
    status.textContent = '探测中…';
    models.replaceChildren();
    try {
      const result = await api('/api/probe/' + kind, 'POST', {
        [backend.name]: backend.value, [url.name]: url.value,
        [key.name]: key.value, [clear.name]: clear.checked
      });
      if (version !== probeVersion) return;
      if (!result.ok) throw Error(result.error);
      models.replaceChildren(...result.models.map(model => new Option(model, model)));
      status.textContent = '可用模型 ' + result.count + (result.count > 300 ? ' · 显示前 300 个' : '');
    } catch (error) {
      if (version === probeVersion) status.textContent = error.message;
    } finally {
      if (version === probeVersion) button.disabled = false;
    }
  });
  return reset;
}
const plannerFields = gatewayFields('planner', $('compatPlanner'), $('probePlanner'));
const imageFields = gatewayFields('image', $('compatImage'), $('probeImage'));
const imageDefaults = {openai_images: 'nano3', gemini_rest: 'gemini-3.1-flash-image'};
config.image_backend.addEventListener('change', () => {
  const model = config.image_model;
  const next = imageDefaults[config.image_backend.value];
  if (next && Object.values(imageDefaults).includes(model.value)) model.value = next;
});

function settings(c, updateMcp = true, mcpOnly = false) {
  savedConfig = c;
  configured = c.psd2live_token_set;
  if (mcpOnly) {
    config.psd2live_endpoint.value = c.psd2live_endpoint;
    config.clear_psd2live_token.checked = false;
    $('token').value = '';
    $('token').placeholder = c.psd2live_token_prefix || '已配置';
    return;
  }
  const compat = c.planner_backend === 'openai_compat';
  const gateway = c.planner_base_url === 'http://127.0.0.1:3425/v1' ? 'Magpie' : '兼容网关';
  const google = c.gemini_vertexai ? 'Gemini (Vertex)' : 'Gemini';
  const planner = compat ? gateway : google + (c.gemini_api_key_set ? '' : ' 未配');
  const image = c.image_backend === 'gemini' ? 'NB3' :
    c.image_backend === 'openai_images' ? 'OpenAI 图像网关' : 'Gemini REST 图像网关';
  const ready = c.image_backend !== 'gemini' || c.gemini_api_key_set;
  signal('gemini', '规划 ' + planner + ' · ' + image + (ready ? ' 已配置' : ' 未配'), ready);
  for (const k of ['planner_backend', 'planner_base_url', 'planner_model',
    'image_backend', 'image_base_url', 'image_model', 'image_cooldown_seconds',
    'gemini_planner_model', 'gemini_image_model', 'seethrough_python', 'seethrough_repo', 'psd2live_endpoint']) {
    config[k].value = c[k];
  }
  config.gemini_vertexai.checked = c.gemini_vertexai;
  config.clear_planner_key.checked = false;
  config.clear_image_key.checked = false;
  plannerFields();
  imageFields();
  for (const k of ['gemini_api_key', 'planner_api_key', 'image_api_key', 'psd2live_token']) {
    config[k].placeholder = c[k + '_prefix'] || (c[k + '_set'] ? '已配置' : '未设置');
  }
  config.clear_gemini_key.checked = config.clear_psd2live_token.checked = false;
  if (updateMcp) signal('mcp', c.psd2live_token_set ? 'PSD2Live 待检测' : 'PSD2Live 未配置', null);
}

function showMcp(r) {
  signal('mcp', r.ok ? 'PSD2Live 在线 · ' + r.mode : 'PSD2Live 未连接', r.ok);
  $('mcp').title = r.error || [r.project_id, r.state].filter(Boolean).join(' / ');
}

let discoveryVersion = 0;
$('discoverMcp').addEventListener('click', async () => {
  $('discoverMcp').disabled = true;
  $('preferences').querySelector('.warning')?.remove();
  const status = $('discoverStatus');
  status.textContent = '正在读取并检测连接…';
  try {
    const r = await api('/api/discover/psd2live', 'POST');
    if (!r.found) throw Error(r.error);
    discoveryVersion++;
    settings(r.config, false, true);
    showMcp(r.probe);
    if (!r.probe.ok) throw Error(r.probe.error || '已读取本机令牌，连接 PSD2Live 失败');
    status.textContent = '已读取本机令牌并连接 PSD2Live · ' + r.probe.mode;
    if (!$('preferences').open) notice(status.textContent);
  } catch (error) {
    status.textContent = '';
    handle(error);
  } finally { $('discoverMcp').disabled = false; }
});
$('preferences').addEventListener('close', () => { $('discoverStatus').textContent = ''; });

async function probe(manual = false) {
  if (probing || $('discoverMcp').disabled) return;
  const version = discoveryVersion;
  probing = $('probe').disabled = true;
  try {
    const r = await api('/api/probe/psd2live', 'POST');
    if (version !== discoveryVersion) return;
    showMcp(r);
    if (manual) notice(r.error || '已连接 ' + $('mcp').title, !r.ok);
  } catch (error) {
    if (version !== discoveryVersion) return;
    signal('mcp', 'PSD2Live 检测失败', false);
    handle(error);
  } finally { probing = $('probe').disabled = false; }
}
$('probe').addEventListener('click', () => probe(true));
const probeTimer = setInterval(() => {
  if (configured && !document.hidden && !active) probe();
}, 30000);
$('settings').addEventListener('click', () => {
  if (savedConfig) settings(savedConfig, false);
  $('preferences').showModal();
});
let stream;
$('shutdown').addEventListener('click', async () => {
  if (!confirm('确定停止本地控制面板服务吗？正在运行的任务不会被强行中断。')) return;
  $('shutdown').disabled = true;
  try {
    await api('/api/shutdown', 'POST');
    clearInterval(probeTimer);
    stream?.close();
    signal('connection', '已停止', false);
    $('preferences').close();
    notice('后台服务已停止，可直接关闭此页面');
  } catch (error) {
    $('shutdown').disabled = false;
    handle(error);
  }
});
$('config').addEventListener('submit', e => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(e.target));
  for (const name of ['gemini_vertexai', 'clear_gemini_key', 'clear_psd2live_token']) data[name] = config[name].checked;
  if (!$('compatImage').disabled) {
    data.image_cooldown_seconds = config.image_cooldown_seconds.valueAsNumber;
    data.clear_image_key = config.clear_image_key.checked;
  }
  if (!$('compatPlanner').disabled) data.clear_planner_key = config.clear_planner_key.checked;
  api('/api/config', 'POST', data).then(c => {
    settings(c);
    $('preferences').close();
    notice('设置已保存');
    if (c.psd2live_token_set) probe();
  }).catch(handle);
});

function checks(id, values) {
  for (const [value, title] of Object.entries(values)) {
    const label = node('label'), check = node('input');
    check.type = 'checkbox';
    check.value = value;
    check.checked = ['moc3','cmo3'].includes(value);
    label.append(check, title);
    $(id).append(label);
  }
}
checks('presets', {front_hair:'前发', back_hair:'后发', clothing:'服装', auto_weights:'自动权重',
  classic_front_hair:'经典前发', classic_back_hair:'经典后发'});
checks('targets', {cmo3:'CMO3', moc3:'MOC3', p2lrt:'P2LRT', psd:'PSD'});

function options() {
  const action = $('action').value;
  const rig = action === 'rig' || (action === 'run' && controls.rig.checked);
  const qa = action === 'qa' || (rig && controls.qa.checked);
  for (const el of all('[data-for]')) el.hidden = !el.dataset.for.split(' ').includes(action);
  for (const el of all('#controls input, #controls select, #controls textarea')) {
    el.disabled = !!el.closest('[data-for][hidden]');
  }
  $('rigOptions').hidden = !rig;
  controls.head_strength.disabled = controls.body_strength.disabled = !rig;
  $('review').hidden = !qa;
  $('headPass').hidden = action !== 'split' || controls.backend.value !== 'seethrough';
  $('gridBackendPreset').hidden = action !== 'split' || controls.backend.value !== 'nb3-grid';
  if (action === 'split') controls.native_alpha.disabled = controls.backend.value !== 'nb3';
  const values = id => all('#' + id + ' input:checked').map(item => item.value);
  if ((action === 'run' || action === 'refine') && controls.rebuild_source.checked) {
    for (const f of [controls.enable_edge_refine, controls.enable_face_clean, controls.max_shift]) f.disabled = true;
  }
  const data = {};
  for (const field of Array.from($('controls').elements)) {
    if (!field.name || field.closest('[hidden]') || field.disabled) continue;
    if (field.type === 'checkbox') data[field.name] = field.checked;
    else if (field.name === 'bypass_gates') data[field.name] = field.value.split(/[,，]/).map(s => s.trim()).filter(Boolean);
    else if (field.name === 'bypass_reason') data[field.name] = field.value.trim() || null;
    else if (field.name === 'canvas_margin') data[field.name] = field.value ? field.valueAsNumber / 100 : 0;
    else if (field.type === 'number') data[field.name] = field.value ? field.valueAsNumber : null;
    else data[field.name] = field.value;
  }
  if (rig) {
    if (data.vts_package) data.vts_mode = $('vtsMode').value;
    data.simulation_presets = values('presets');
    data[action === 'run' ? 'rig_targets' : 'export_targets'] = values('targets');
  }
  return data;
}
$('controls').addEventListener('change', options);
options();

function availability() {
  const locked = !current || !!active || uploading;
  for (const id of ['run','drop','choosePsd']) $(id).disabled = locked;
  $('packVts').disabled = locked || !state.moc3_info;
  $('create').disabled = uploading;
  $('unpackSeethrough').disabled = locked || !state.source;
  $('gridPreset').disabled = locked || !state.plan;
  for (const button of all('#exportGrid, #importGridMany, #gridSheets button, #flowBar button, #nineFlow .row button, .import-one')) {
    button.disabled = locked || !state.plan || !state.source;
  }
  $('save').disabled = locked || !state.plan;
  $('exportPack').textContent = '导出提示词包' + (selected.size ? ' (' + selected.size + ')' : '');
  $('redraw').disabled = locked || !selected.size || !state.plan;
  $('redraw').textContent = '重绘所选图层' + (selected.size ? ' (' + selected.size + ')' : '');
  $('projects').disabled = uploading || !$('projects').value;
}

async function launch(action, data) {
  if (active || uploading || !current) return;
  if (dirty) throw Error('请先保存裁切框');
  if (action === 'run' && data.rig && !data.build_psd) throw Error('建模需要勾选写出分层 PSD');
  if (data.qa && !data.render_poses) throw Error('质检需要勾选渲染多姿态');
  active = 'submitting';
  focusedJob = null;
  availability();
  try {
    const job = await api(path('jobs'), 'POST', {action, options:data});
    if (!jobs.has(job.job_id)) record(job);
    notice('任务已提交');
  } finally {
    if (active === 'submitting') active = null;
    availability();
  }
}
$('controls').addEventListener('submit', e => {
  e.preventDefault();
  launch($('action').value, options()).catch(handle);
});
$('redraw').addEventListener('click', () => launch('split', {
  backend:'nb3', layer_ids:[...selected], native_alpha:controls.native_alpha.checked
}).catch(handle));

async function upload(file) {
  if (!file || !current || uploading || active) return;
  const psd = file.name.toLowerCase().endsWith('.psd');
  if (file.size > (psd ? 256 : 32) * 1024 ** 2) throw Error('所选文件超过大小限制');
  if ((psd ? state.psd?.input : state.source) &&
      !confirm('将覆盖项目内的同名素材。已有其他产物会保留，需重新运行相关阶段。继续吗？')) return;
  uploading = true;
  availability();
  try {
    await api(path(psd ? 'psd' : 'source'), 'POST', file);
    if (psd) {
      $('action').value = 'rig';
      controls.psd_source.value = 'input';
      options();
    }
    await refresh();
    notice(psd ? '已选择上传的 PSD 作为建模来源' : '原画已保存');
  } finally { uploading = false; availability(); }
}
for (const id of ['source','psd']) $(id).addEventListener('change', e => {
  upload(e.target.files[0]).catch(handle);
  e.target.value = '';
});
$('drop').addEventListener('click', () => $('source').click());
$('choosePsd').addEventListener('click', () => $('psd').click());
$('drop').addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over'); });
$('drop').addEventListener('dragleave', () => $('drop').classList.remove('over'));
$('drop').addEventListener('drop', e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  upload(e.dataTransfer.files[0]).catch(handle);
});
$('start').addEventListener('click', () => current ? $('source').click() : $('create').click());
$('create').addEventListener('click', () => $('newProject').showModal());
$('newForm').addEventListener('submit', e => {
  e.preventDefault();
  api('/api/projects', 'POST', {project_id:e.target.elements.project_id.value.trim()}).then(r => {
    $('newProject').close();
    e.target.reset();
    return projects(r.project_id);
  }).catch(handle);
});
$('projects').addEventListener('change', e => {
  if (dirty && !confirm('切换项目会放弃未保存的裁切修改，继续吗？')) {
    e.target.value = current;
    return;
  }
  switchProject(e.target.value).catch(handle);
});

async function projects(preferred) {
  const {projects} = await api('/api/projects');
  $('projects').replaceChildren(...projects.map(({project_id:id}) => new Option(id,id)));
  if (!projects.length) $('projects').append(new Option('暂无项目',''));
  await switchProject(projects.some(p => p.project_id === preferred) ? preferred : $('projects').value);
}

async function switchProject(id) {
  $('vtsName').value = '';
  $('vtsMode').value = 'face';
  $('gridStatus').textContent = $('flowStatus').textContent = $('nineStatus').textContent = '';
  $('gridPreset').value = 'core_face';
  delete $('gridSheets').dataset.pack;
  current = $('projects').value = id;
  localStorage.setItem('studio-project', id);
  selected.clear();
  focusedJob = null;
  controls.psd_source.value = 'auto';
  dirty = false;
  state = {};
  files.clear();
  render();
  await refresh();
}

async function refresh() {
  const seq = ++generation;
  if (!current) return;
  const result = await api(path('state'));
  if (seq !== generation) return;
  state = result;
  files = new Map(state.artifacts.map(file => [file.path, file]));
  render();
}

const regions = {face_zoom:'脸部特写', head_crop:'头部', upper_crop:'上半身', lower_crop:'下半身'};
const overlay = $('overlay');
function attrs(el, values) {
  for (const [key, value] of Object.entries(values)) el.setAttribute(key, value);
}
function svg(tag) { return document.createElementNS('http://www.w3.org/2000/svg', tag); }

function cropValue(value) { return Number(value.toFixed(4)); }

function drawing() {
  const {source, plan} = state;
  $('empty').hidden = !!source;
  $('hint').textContent = current ? '上传立绘后，在左侧运行规划' : '新建项目后上传立绘';
  $('start').textContent = current ? '选择立绘' : '新建项目';
  $('dimensions').textContent = source ? source.width + ' × ' + source.height + ' px' : '';
  $('thumb').hidden = !source;
  $('sourceLabel').textContent = source ? '替换立绘' : '拖入或选择立绘';
  $('choosePsd').textContent = state.psd?.input ? '替换 input.psd' : '上传已有 PSD · 256 MB';
  overlay.toggleAttribute('hidden', !source);
  overlay.replaceChildren($('original'));
  $('boxes').replaceChildren();
  if (source) {
    $('thumb').src = source.url;
    const {width:w, height:h} = source;
    const pad = Math.max(w,h) * .08;
    attrs(overlay, {viewBox:[-pad,-pad,w+2*pad,h+2*pad].join(' ')});
    attrs($('original'), {width:w, height:h, href:source.url});
  } else {
    $('original').removeAttribute('href');
    $('thumb').removeAttribute('src');
  }
  for (const [name,title] of Object.entries(regions)) {
    const box = plan?.recommended_crops[name];
    const panel = node('div', '', 'crop ' + name);
    const visible = node('input'), label = node('label');
    visible.type = 'checkbox';
    visible.checked = !!box;
    visible.disabled = !box;
    label.append(visible, title + ' · ' + name);
    panel.append(label);
    $('boxes').append(panel);
    const inputs = {};
    for (const [key, caption] of Object.entries({x_norm:'中心 X',y_norm:'中心 Y',size_norm:'边长'})) {
      const field = node('label', caption), input = node('input');
      input.type = 'number';
      input.step = 'any';
      input.disabled = !box;
      input.required = true;
      if (key === 'size_norm') { input.min = '0.05'; input.max = '2.5'; }
      if (box) input.value = cropValue(box[key]);
      field.append(input);
      panel.append(field);
      inputs[key] = input;
    }
    if (!source || !box) continue;
    const {width:w,height:h} = source, longest = Math.max(w,h);
    const group = svg('g'), rect = svg('rect'), handle = svg('circle');
    group.classList.add(name);
    group.append(rect,handle);
    overlay.append(group);
    function paint() {
      const size = box.size_norm * longest;
      const x = w * box.x_norm - size/2, y = h * box.y_norm - size/2;
      attrs(rect, {x,y,width:size,height:size});
      attrs(handle, {cx:x+size,cy:y+size,r:longest*.014});
    }
    function focus() {
      for (const g of overlay.querySelectorAll('g')) g.classList.toggle('active',g === group);
      overlay.append(group);
    }
    visible.addEventListener('change', () => {
      group.setAttribute('visibility', visible.checked ? 'visible' : 'hidden');
      if (visible.checked) focus();
    });
    for (const [key, field] of Object.entries(inputs)) {
      field.addEventListener('focus', focus);
      field.addEventListener('input', () => {
        if (field.validity.valid) {
          const value = cropValue(field.valueAsNumber);
          if (value === cropValue(box[key])) return;
          box[key] = value;
          dirty = true;
          paint();
        }
      });
      field.addEventListener('change', () => {
        if (field.validity.valid) field.value = cropValue(box[key]);
      });
    }
    const point = e => new DOMPoint(e.clientX,e.clientY).matrixTransform(overlay.getScreenCTM().inverse());
    group.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !e.isPrimary) return;
      const start = point(e), initial = {...box}, resize = e.target === handle;
      focus();
      group.setPointerCapture(e.pointerId);
      group.onpointermove = move => {
        const p = point(move), dx = p.x-start.x, dy = p.y-start.y;
        const next = resize
          ? {size_norm: Math.max(.05,Math.min(2.5,initial.size_norm + (dx+dy)/longest))}
          : {x_norm: initial.x_norm + dx/w, y_norm: initial.y_norm + dy/h};
        for (const [key, raw] of Object.entries(next)) {
          const value = cropValue(raw);
          if (value === cropValue(box[key])) continue;
          inputs[key].value = box[key] = value;
          dirty = true;
        }
        paint();
      };
      group.onlostpointercapture = () => { group.onpointermove = null; };
    });
    paint();
  }
}
$('crops').addEventListener('submit', e => { e.preventDefault(); $('save').click(); });
$('save').addEventListener('click', () => {
  if (!$('crops').reportValidity()) return;
  const project = current;
  const plan = structuredClone(state.plan);
  for (const box of Object.values(plan.recommended_crops)) {
    for (const key of ['x_norm', 'y_norm', 'size_norm']) box[key] = cropValue(box[key]);
  }
  api(path('plan'), 'PUT', plan).then(() => {
    if (current === project) { dirty = false; notice('已保存 plan.json'); }
  }).catch(handle);
});

const matches = (part,id) => (part.id+' '+part.name).toLowerCase().includes($(id).value.trim().toLowerCase());
function planList() {
  const parts = state.plan?.layers_front_to_back || [];
  $('planCount').textContent = '规划图层 · ' + parts.length;
  table('planTable',['ID','名称','分组','裁切来源','角色'],parts.filter(p => matches(p,'planSearch'))
    .map(p => [p.id,p.name,p.group,regions[p.crop_source] || '全身',p.role]),
    parts.length ? '没有匹配图层' : '运行规划后显示图层清单');
}
$('planSearch').addEventListener('input', planList);

function preview(url, title, checker = false, full = url) {
  const button = node('button',null,'preview' + (checker ? ' checker' : ''));
  if (!url) {
    button.disabled = true;
    button.textContent = '暂无图像';
    return button;
  }
  const image = node('img');
  image.loading = 'lazy';
  image.alt = title;
  image.src = url;
  button.append(image);
  button.addEventListener('click', () => {
    $('caption').textContent = title;
    $('large').src = full;
    $('large').classList.remove('actual');
    $('zoom').textContent = '原始尺寸';
    $('viewer').showModal();
  });
  return button;
}
$('background').addEventListener('change', e => { $('lightbox').className = e.target.value; });
$('zoom').addEventListener('click', () => {
  $('zoom').textContent = $('large').classList.toggle('actual') ? '适应窗口' : '原始尺寸';
});

async function copyPrompt(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const buffer = node('textarea', text, 'copy-buffer');
    document.body.append(buffer);
    try {
      buffer.select();
      if (!document.execCommand('copy')) throw Error('复制失败，请检查浏览器权限');
    } finally { buffer.remove(); }
  }
  notice('提示词已复制');
}

async function flowTask(task) {
  if (uploading || active || !current) return;
  if (dirty) return notice('请先保存裁切框', true);
  uploading = true;
  availability();
  try {
    await task();
    await refresh();
  } catch (error) {
    handle(error);
  } finally {
    uploading = false;
    availability();
  }
}
$('exportPack').addEventListener('click', () => flowTask(async () => {
  const result = await api(path('prompt-pack'), 'POST', selected.size ? {layer_ids: [...selected]} : {});
  $('flowStatus').textContent = '已导出 ' + result.items.length + ' 层 · 在网页端上传对应参考图，复制提示词生成图片。';
}));

function importImages(list, target, kind = 'layer') {
  const images = Array.from(list);
  if (!images.length) return;
  if (target && images.length !== 1) return notice('指定位置请只拖入一张图片', true);
  flowTask(async () => {
    const nine = kind === 'nine';
    const status = $({nine:'nineStatus', grid:'gridStatus', layer:'flowStatus'}[kind]);
    const route = {nine:'nine-view/import?', grid:'grid/import?', layer:'layers/import?'}[kind];
    const params = new URLSearchParams();
    if (nine) params.set('view', target || 'auto');
    else if (kind === 'grid') {
      params.set('preset', state.grid_pack?.preset || $('gridPreset').value);
      if (target) params.set('sheet_id', target);
    } else {
      params.set('matte', $('importMatte').value);
      params.set('placement', $('importPlacement').value);
      if (target) params.set('part_id', target);
    }
    const errors = [];
    let done = 0, progress = '';
    for (const file of images) {
      status.textContent = '正在导入 ' + (++done) + ' / ' + images.length;
      params.set('filename', file.name);
      try {
        const result = await api(path(route) + params, 'POST', file);
        if (nine) progress = result.complete ? ' · 拼图已就绪' : ' · 还缺 ' + result.missing_views.length + ' 个方向';
      } catch (error) { errors.push(file.name + ' · ' + error.message); }
    }
    const summary = '导入成功 ' + (done - errors.length) + ' · 失败 ' + errors.length + progress;
    status.textContent = [summary, ...errors].join('\n');
    notice(summary, errors.length > 0);
  });
}

function chooseImage(key, kind = 'layer') {
  const picker = $(kind + 'Files');
  picker.value = '';
  picker.multiple = !key;
  picker.onchange = () => importImages(picker.files, key, kind);
  picker.click();
}
function dropImages(target, key, kind = 'layer') {
  target.addEventListener('dragover', e => {
    e.preventDefault();
    if (!active && !uploading) target.classList.add('over');
  });
  target.addEventListener('dragleave', e => {
    if (!target.contains(e.relatedTarget)) target.classList.remove('over');
  });
  target.addEventListener('drop', e => {
    e.preventDefault();
    target.classList.remove('over');
    importImages(e.dataTransfer.files, key, kind);
  });
}
for (const id of ['importMany', 'bulkDrop']) $(id).addEventListener('click', () => chooseImage());
dropImages($('bulkDrop'));

$('exportGrid').addEventListener('click', () => flowTask(async () => {
  const pack = await api(path('grid-pack'), 'POST', {preset: $('gridPreset').value});
  $('gridStatus').textContent = '已导出 ' + pack.sheets.length + ' 张拼盘 · 生成时请保留整张网格和空白格。';
}));
$('importGridMany').addEventListener('click', () => chooseImage(null, 'grid'));
$('unpackSeethrough').addEventListener('click', () => {
  $('seethroughPsd').value = '';
  $('seethroughPsd').click();
});
$('seethroughPsd').addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) flowTask(async () => {
    await api(path('seethrough/unpack'), 'POST', file);
    $('gridStatus').textContent = '底稿已导入，可继续补充精细层。';
  });
});

function gridCards() {
  const base = state.seethrough_base, pack = state.grid_pack;
  $('baseStatus').textContent = !base ? '' : base.hybrid ? '混合模式 · 底稿 + 精细层' :
    'See-through 底稿已就绪 · ' + base.layer_count + ' 层（已开启自动混拼）';
  $('gridZip').hidden = !pack?.zip_url;
  if (pack?.zip_url) $('gridZip').href = pack.zip_url + '&download=1';
  else $('gridZip').removeAttribute('href');
  const host = $('gridSheets');
  host.replaceChildren();
  if (!pack || !state.plan) return;
  if (host.dataset.pack !== pack.zip_url) {
    $('gridPreset').value = pack.preset;
    host.dataset.pack = pack.zip_url;
  }
  function addCard(item, nine = false) {
    const card = node('figure'), actions = node('div', null, 'card-actions');
    const kind = nine ? 'nine' : 'grid', key = nine ? 'sheet' : item.sheet_id;
    const ref = item.ref_url || pack.ref_urls[item.ref_key];
    const copy = node('button', nine ? '复制词' : '复制拼盘词');
    const load = node('button', nine ? '导入拼图' : '导入切片');
    copy.addEventListener('click', () => copyPrompt(item.prompt).catch(handle));
    load.addEventListener('click', () => chooseImage(key, kind));
    actions.append(copy);
    if (ref) actions.append(link({url: ref}, '参考图', false));
    actions.append(load);
    card.append(node('strong', nine ? '单次 3×3 九向头转拼盘' : item.title));
    if (!nine) card.append(node('span', item.ready_count + ' / ' + item.total_cells + ' 层'),
      node('small', item.cells.map(cell => cell.name).join(' · ')));
    card.append(node('small', item.expected_filename), actions);
    dropImages(card, key, kind);
    host.append(card);
  }
  for (const sheet of pack.sheets) addCard(sheet);
  if (pack.nine_view_sheet_prompt) addCard(pack.nine_view_sheet_prompt, true);
}

function layerList() {
  const zip = state.prompt_pack?.zip_url;
  $('packZip').hidden = !zip;
  if (zip) $('packZip').href = zip + '&download=1';
  else $('packZip').removeAttribute('href');
  $('flowBar').hidden = !state.plan;
  const rows = (state.layers || []).filter(p => matches(p,'layerSearch') &&
    (!$('filter').value || p.status === $('filter').value));
  $('grid').replaceChildren(...rows.map(p => {
    const card = node('figure'), label = node('label'), checkbox = node('input');
    checkbox.type = 'checkbox';
    checkbox.disabled = !state.plan;
    checkbox.checked = selected.has(p.id);
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) selected.add(p.id);
      else selected.delete(p.id);
      availability();
    });
    label.append(checkbox,p.name);
    const status = {ready:'已生成', pending:'待生成', failed:'失败'}[p.status];
    card.append(preview(p.thumbnail_url,p.name,true,p.url),label,node('small',p.id + ' · ' + status));
    if (p.error) card.append(node('p',p.error,'warning'));
    if (p.prompt_chroma && !checkbox.disabled) {
      dropImages(card, p.id);
      const actions = node('div', null, 'card-actions');
      const copy = node('button', '复制词'), load = node('button', '导入', 'import-one');
      copy.title = p.notes;
      copy.addEventListener('click', () => copyPrompt(p.prompt_chroma).catch(handle));
      load.addEventListener('click', () => chooseImage(p.id));
      load.disabled = !!active || uploading;
      actions.append(copy);
      if (p.ref_url) actions.append(link({url: p.ref_url}, '参考图', false));
      actions.append(load);
      card.append(actions);
    }
    return card;
  }));
  if (!rows.length) $('grid').append(node('p','没有可显示的图层'));
}
$('layerSearch').addEventListener('input', layerList);
$('filter').addEventListener('change', layerList);

const fixed = value => value == null ? '—' : value.toFixed(4);
$('importNineSheet').addEventListener('click', () => chooseImage('sheet', 'nine'));
$('importNineMany').addEventListener('click', () => chooseImage(null, 'nine'));
dropImages($('nine'), 'sheet', 'nine');

function nineSlots() {
  const items = state.nine_view_prompts || [];
  const ref = items[0]?.ref_url;
  $('nineRef').replaceChildren(ref ? link({url: ref}, '下载头部参考图') : '');
  $('nineSlots').replaceChildren(...items.map(item => {
    const card = node('figure');
    const actions = node('div', null, 'card-actions');
    const copy = node('button', '复制词'), load = node('button', '导入', 'import-one');
    copy.title = item.notes;
    copy.addEventListener('click', () => copyPrompt(item.prompt).catch(handle));
    load.addEventListener('click', () => chooseImage(item.key, 'nine'));
    actions.append(copy, load);
    const status = item.status === 'ready' ? '已导入' : '待导入';
    card.append(node('strong', item.label), node('small', status + ' · ' + item.expected_filename), actions);
    dropImages(card, item.key, 'nine');
    return card;
  }));
}
function bypassNote(record, reason) {
  const count = record?.bypassed_gates?.length;
  return count ? ' · 已绕过 ' + count + ' 项软门禁（' + (record.bypass_reason || reason || '原因未记录') + '）' : '';
}

$('packVts').addEventListener('click', () => flowTask(async () => {
  $('vtsStatus').textContent = '正在外扩贴图并校验 ZIP…';
  try {
    await api(path('package-vts'), 'POST', {
      mode: $('vtsMode').value, model_name: $('vtsName').value.trim() || null, pack_zip: true
    });
    $('vtsStatus').textContent = '打包完成';
  } catch (error) {
    $('vtsStatus').textContent = '打包失败，请检查模型和导出设置';
    throw error;
  }
}));

function vtsReport() {
  const info = state.moc3_info, pack = state.vts_package;
  const pct = stats => stats?.rim_nonblack_pct == null ? '—' : fixed(stats.rim_nonblack_pct) + '%';
  const counts = info?.counts || {};
  $('moc3Status').textContent = info
    ? 'Cubism MOC3 v' + info.version + ' · Parts ' + (counts.parts ?? '—') +
      ' · ArtMeshes ' + (counts.art_meshes ?? '—') + ' · Params ' + (counts.parameters ?? '—') +
      ' · 4px 外扩率 ' + pct(info.texture_bleed) +
      (info.is_placeholder ? ' · 占位模型' : '') + (info.errors.length ? ' · ' + info.errors.join(' / ') : '')
    : '请先导出 moc3 模型';
  const zip = $('vtsZip'), previewBox = $('vtsPreview');
  zip.hidden = !pack?.zip_url;
  zip.removeAttribute('href');
  if (pack?.zip_url) zip.href = pack.zip_url + '&download=1';
  previewBox.replaceChildren();
  $('vtsStatus').textContent = pack ? pack.model_name + ' · ' + (pack.mode === 'face' ? '面捕' : '鼠标') +
    ' · ' + pack.file_count + ' 个文件' + (pack.zip_crc_ok ? ' · ZIP 校验通过' : '') +
    (pack.warnings.length ? ' · ' + pack.warnings.length + ' 条警告' : '') : '尚未打包';
  if (!pack) return;
  if (pack.icon_url) {
    const icon = node('img');
    icon.src = pack.icon_url;
    icon.alt = 'VTS 模型头像';
    previewBox.append(icon);
  }
  if (pack.vtube_url) previewBox.append(link({url: pack.vtube_url}, '当前 .vtube.json'));
  for (const [mode, url] of Object.entries(pack.preset_urls)) {
    if (url) previewBox.append(link({url}, '_presets/' + mode));
  }
  for (const [file, stats] of Object.entries(pack.textures)) {
    previewBox.append(node('small', file + ' · 4px 外扩率 ' + pct(stats.before) + ' → ' + pct(stats.after)));
  }
}

function reports() {
  vtsReport();
  nineSlots();
  const post = state.postprocess_report, rig = state.rig_report, qa = state.qa_report;
  for (const [id,name,title] of [
    ['nine','nine_view/nine_view_sheet.png','九向参考'],
    ['before','heatmap_before.png','精修前差异'],['after','heatmap_after.png','精修后差异'],
    ['contact','qa_contact_sheet.png','质检姿态拼图']
  ]) $(id).replaceChildren(preview(files.get(name)?.url,title));
  $('mae').textContent = post ? 'MAE  '+fixed(post.mae_before)+' → '+fixed(post.mae_after) : '精修结果';
  const diag = post?.layer_diagnostics;
  if (diag?.p99_max_channel_diff != null) $('mae').textContent += ' · P99 ' + diag.p99_max_channel_diff;
  if (diag?.pct_pixels_le8 != null) $('mae').textContent += ' · ≤8 占比 ' + diag.pct_pixels_le8 + '%';
  if (post?.reconstruction?.output_layers) {
    $('mae').textContent += ' · 原画重拆 ' + post.reconstruction.input_layers + ' → ' +
      post.reconstruction.output_layers + ' 层 · 已绑定 ' + (rig?.bound_parts ?? 0) + ' 层';
  }
  const model = files.get('model.psd');
  $('download').replaceChildren();
  if (model) {
    const a = link(model,'下载 model.psd · '+(model.size/1048576).toFixed(1)+' MB');
    a.className = 'link';
    $('download').append(a);
  }
  const audit = post?.pre_rig_audit;
  if (audit?.imprint_pairs?.length) {
    $('mae').textContent += ' · 鬼影印子 ' + audit.imprint_pairs.length + ' 对 (max ' + audit.max_imprint_corr + ')';
  } else if (audit?.scale > 0 && audit.max_imprint_corr != null) {
    $('mae').textContent += ' · 鬼影 0';
  }
  if (audit?.structure_checks?.min_visible_texture_ratio != null) {
    $('mae').textContent += ' · 纹理锐度 ' + audit.structure_checks.min_visible_texture_ratio;
  }
  const checks = audit?.structure_checks;
  if (checks?.semi_ring_leak_pixels > 0) {
    $('mae').textContent += ' · 半透环漏色 ' + checks.semi_ring_leak_pixels + 'px';
  } else if (checks?.semi_ring_leak_pixels === 0 && audit?.scale > 0) {
    $('mae').textContent += ' · 半透环 0';
  }
  if (checks?.fragmented_layers?.length > 0) {
    $('mae').textContent += ' · 碎裂图层 ' + checks.fragmented_layers.length + ' 个 (max ' + checks.max_layer_components + ')';
  } else if (checks?.fragmented_layers?.length === 0 && audit?.scale > 0) {
    $('mae').textContent += ' · 碎裂 0';
  }
  for (const [name, label] of [['pre_rig_cyan.png', '青底预检 ↗'], ['pre_rig_exposure.png', '露底与夹带图 ↗']]) {
    if (files.has(name)) $('download').append(link(files.get(name), label, false));
  }
  table('offsets',['图层','ΔX','ΔY','回填像素','遮挡保护','去边像素','跳过原因'],
    (post?.layers || []).map(p => [p.id,p.dx,p.dy,p.restored_pixels,p.occluded_protected_pixels,
      post.edge_removed_pixels[p.id] ?? 0,p.skipped_reason]));
  $('binding').textContent = rig ? [rig.project_id,rig.final_state,rig.nine_view_attached ? '已绑定九向图' : '无九向图',
    rig.rolled_back ? '已回滚 · '+rig.rollback_reason : ''].filter(Boolean).join(' / ') : '暂无建模记录';
  table('exports',['导出文件','字节'],[...files.values()].filter(f =>
    f.path.startsWith('exports/') || f.path.endsWith('.psd2live')).map(f => [link(f,f.path),f.size.toLocaleString()]));
  table('loss',['目标','损失摘要','警告','错误'],(rig?.exports || []).map(r =>
    [r.target,JSON.stringify(r.loss_summary),r.warnings.join(' / ') || '—',r.errors.join(' / ') || '—']));
  $('verdict').textContent = qa ? (qa.passed ? '通过 · ' : '未通过 · ') + qa.summary : '多姿态质检';
  if (qa) {
    const policy = qa.allow_export_warnings == null ? '警告策略未记录' :
      (qa.allow_export_warnings ? '允许导出警告' : '导出警告即失败');
    const score = qa.final_score ?? '未评分';
    const review = qa.use_visual_review === false ? '未启用审片' :
      '审片 ' + score + ' / 10 · 门槛 ' + (qa.min_visual_score ?? '未记录');
    $('verdict').textContent += ' · ' + review + ' · ' + policy + bypassNote(qa);
  }
  $('report').replaceChildren();
  if (qa?.rounds?.some(r => r.pose_metrics?.some(m => m.region_change?.face != null)) &&
      files.has('qa_detail_sheet.png')) {
    $('report').append(link(files.get('qa_detail_sheet.png'), '查看九姿态面部特写 ↗', false));
  }
  if (files.has('qa_edge_sheet.png')) {
    $('report').append(link(files.get('qa_edge_sheet.png'), '查看 400% 双底边缘审计 ↗', false));
  }
  if (files.has('qa_report.html')) $('report').append(link(files.get('qa_report.html'),'打开质检报告 ↗',false));
  const rounds = qa?.rounds || [];
  table('metrics',['轮次','姿态','有效面积比','空洞比','边界裁切比','中性 MAE','动态撕裂Δ','浮尘(px)','判定'],
    rounds.flatMap(r => r.pose_metrics.map(p => [r.round_index,p.pose_name,fixed(p.alpha_ratio),
      fixed(p.interior_hole_ratio),fixed(p.border_clip_ratio),fixed(p.neutral_mae),
      fixed(p.motion_hole_delta),p.stray_speck_pixels ?? '—',
      (p.passed ? '通过' : p.failures.join(' / ')) + bypassNote(p, r.bypass_reason || qa.bypass_reason)])));
  $('timeline').replaceChildren(...rounds.map(r => node('li',[
    '第 '+r.round_index+' 轮', r.checkpoint_id, r.passed ? '通过' : '未通过',
    r.visual_review?.summary, ...r.applied_edits.map(e => e.operation), ...r.export_errors, ...r.export_warnings,
    r.rolled_back ? '已回滚 · '+r.rollback_reason : null
  ].filter(Boolean).join(' / '))));
}

function render() {
  const keys = new Set(state.layers?.map(p => p.id));
  for (const id of selected) if (!keys.has(id)) selected.delete(id);
  drawing();
  planList();
  gridCards();
  layerList();
  reports();
  historyView();
  availability();
}

const stages = {queued:'排队',plan:'规划',run:'完整流程',split:'拆件',rig:'建模',qa:'质检',refine:'精修',
  running:'运行中',completed:'已完成',failed:'失败',gemini:'模型分析'};
function historyView() {
  const rows = [...jobs.values()].filter(j => j.project_id === current)
    .sort((a,b) => b.started_at.localeCompare(a.started_at));
  const job = jobs.get(focusedJob) || rows[0];
  const running = jobs.get(active) || rows[0];
  $('stage').textContent = running ? [running.project_id,stages[running.action],stages[running.stage],
    running.progress+'%'].join(' · ') : '就绪';
  $('bar').value = running?.progress || 0;
  $('progress').value = job?.progress || 0;
  $('terminal').textContent = job?.logs?.map(line =>
    line.timestamp.slice(11,23)+'  '+line.message).join('\n') || '等待任务…';
  $('terminal').scrollTop = $('terminal').scrollHeight;
  table('history',['开始时间','操作','状态','结果'],rows.map(j => {
    const button = node('button',stages[j.action]);
    button.addEventListener('click', () => { focusedJob = j.job_id; historyView(); });
    return [j.started_at.slice(0,19).replace('T',' '),button,stages[j.status],j.error || JSON.stringify(j.summary)];
  }));
}

function mergeJob(job) {
  const merged = {...jobs.get(job.job_id), ...job};
  if (!Array.isArray(merged.logs)) merged.logs = [];
  jobs.set(job.job_id, merged);
}

function record(job) {
  mergeJob(job);
  if (!job.finished_at) active = job.job_id;
  else {
    if (active === job.job_id || active === 'submitting') active = null;
    if (job.project_id === current) {
      notice(job.error || stages[job.action]+'完成', !!job.error);
      if (!dirty) refresh().catch(handle);
    }
  }
  availability();
  historyView();
}

function events() {
  stream = new EventSource('/api/events');
  stream.addEventListener('snapshot', e => {
    signal('connection','实时连接',true);
    jobs.clear();
    active = null;
    for (const job of JSON.parse(e.data).jobs) {
      mergeJob(job);
      if (!job.finished_at) active = job.job_id;
    }
    historyView();
    availability();
    if (!dirty) refresh().catch(handle);
  });
  stream.addEventListener('job_update', e => record(JSON.parse(e.data)));
  stream.addEventListener('log', e => {
    const line = JSON.parse(e.data);
    const job = jobs.get(line.job_id);
    if (!job) return;
    job.logs.push(line);
    historyView();
  });
  stream.addEventListener('error', () => signal('connection','正在重连',false));
}

async function init() {
  availability();
  const health = await api('/api/health');
  settings(health.config);
  $('env').textContent = 'Python '+health.python+' · Node '+(health.node ? '可用' : '缺失')+
    ' · ag-psd '+(health.ag_psd ? '可用' : '缺失');
  if (health.active_job) record(health.active_job);
  await projects(localStorage.getItem('studio-project'));
  events();
  if (health.config.psd2live_token_set) probe();
}
init().catch(handle);
