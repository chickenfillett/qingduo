/* 青铎 · 页面逻辑（主线程直接推演，不依赖 Worker / fetch，兼容沙箱 WebView） */
(function () {
  'use strict';
  var $ = function (s) { return document.querySelector(s); };
  var $$ = function (s) { return Array.prototype.slice.call(document.querySelectorAll(s)); };

  var GENRES = [
    { key: '詩經', label: '诗经', note: '四言 · 温柔敦厚', themes: ['愛情相思', '征戍戰爭', '飲酒', '遊仙', '山水自然', '述懷言志', '離別', '閨怨美人'] },
    { key: '楚辭', label: '楚辞', note: '骚体 · 兮字长歌', themes: ['悼亡傷逝', '述懷言志', '山水自然', '思鄉行役', '愛情相思'] },
    { key: '樂府', label: '乐府', note: '汉声 · 街陌讴谣', themes: ['山水自然', '述懷言志', '思鄉行役', '愛情相思'] },
    { key: '古詩', label: '古诗', note: '五言 · 文人抒怀', themes: ['山水自然', '遊仙', '宴樂頌贊', '述懷言志', '征戍戰爭'] },
    { key: '歌謠', label: '歌谣', note: '杂言 · 击壤之歌', themes: ['述懷言志', '宴樂頌贊', '離別', '悼亡傷逝', '愛情相思', '節令', '山水自然'] }
  ];
  var THEME_LABEL = {
    '愛情相思': '爱情相思', '閨怨美人': '闺怨美人', '離別': '离别', '思鄉行役': '思乡行役', '征戍戰爭': '征戍战争',
    '飲酒': '饮酒', '遊仙': '游仙', '山水自然': '山水自然', '詠物': '咏物', '悼亡傷逝': '悼亡伤逝',
    '節令': '节令', '宴樂頌贊': '宴乐颂赞', '述懷言志': '述怀言志'
  };
  var XU_SAMPLES = ['蒹葭苍苍，白露为霜。', '青青河边草，绵绵思远道。', '行行重行行，与君生别离。', '帝子降兮北渚，目眇眇兮愁予。', '上邪！我欲与君相知，'];

  var state = {
    mode: 'xu', genre: GENRES[0].key, theme: GENRES[0].themes[0],
    ready: false, busy: false, gbusy: false, rid: 0,
    raw: '', head: '', prompt: '', promptIds: [], title: '', draft: 0, showTrad: true, _retried: false
  };
  var cfg = null, S2T = {}, T2S = {}, STOI = null, ITOS = null;

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  /* ---------- 装载 ---------- */
  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = src; s.async = true;
      s.onload = function () { resolve(); };
      s.onerror = function () { reject(new Error('无法载入 ' + src)); };
      document.head.appendChild(s);
    });
  }
  function b64ToBytes(b64) {
    var bin = atob(b64), n = bin.length, out = new Uint8Array(n);
    for (var i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  /* ---------- 研墨进度：按时间指数爬升 + 指数平滑显示，避免整段卡 0% 或跳变 ---------- */
  var LOAD = { total: 0, disp: 0, target: 0, raf: 0, from: 0, to: 0.04, phaseStart: 0, last: 0, done: false, err: false };
  var TIPS = [
    '权重分片，逐片取用 · 共约 3.4 MB',
    '一切推演皆在此机完成，一字不出手机',
    '320 万参数 · 4 层 · 上下文 256 字',
    '首次入山略慢，之后再访可借缓存',
    '先取字模，再取墨锭，最后才是千行诗'
  ];
  var tipI = 0, tipTimer = null;
  function progInit() {
    LOAD.phaseStart = performance.now(); LOAD.last = performance.now();
    if (!LOAD.raf) LOAD.raf = requestAnimationFrame(progTick);
    if (tipTimer) clearInterval(tipTimer);
    tipTimer = setInterval(function () {
      if (LOAD.done || LOAD.err) return;
      tipI = (tipI + 1) % TIPS.length;
      $('#loaderNote').textContent = TIPS[tipI];
    }, 2600);
  }
  function progPhase(from, to) { LOAD.from = from; LOAD.to = to; LOAD.phaseStart = performance.now(); }
  function progTick(now) {
    LOAD.raf = requestAnimationFrame(progTick);
    var dt = Math.min(0.12, Math.max(0.001, (now - LOAD.last) / 1000)); LOAD.last = now;
    var goal;
    if (LOAD.done) goal = 1;
    else {
      // 对数式爬升：越往后越慢但永不停住，一直走到本段的 97%，等真正下完再补齐
      var t = Math.max(0, (now - LOAD.phaseStart) / 1000);
      var frac = 0.97 * (1 - Math.pow(1 + t / 1.6, -0.72));
      goal = LOAD.from + (LOAD.to - LOAD.from) * frac;
    }
    LOAD.target = goal;
    var k = 1 - Math.exp(-dt / 0.28);
    LOAD.disp += (LOAD.target - LOAD.disp) * k;
    if (LOAD.target - LOAD.disp < 0.0005) LOAD.disp = LOAD.target;
    var shown = LOAD.done && LOAD.disp > 0.995 ? 1 : Math.max(0, Math.min(LOAD.disp, 0.99));
    $('#loaderBar').style.width = (shown * 100).toFixed(2) + '%';
    $('#loaderPct').textContent = Math.floor(shown * 100) + '%';
    $('#loaderBytes').textContent = LOAD.total ? (shown * LOAD.total / 1048576).toFixed(1) + ' / ' + (LOAD.total / 1048576).toFixed(1) + ' MB' : '';
    if (LOAD.err) { cancelAnimationFrame(LOAD.raf); LOAD.raf = 0; }
  }
  function bootError(msg) {
    LOAD.err = true; if (tipTimer) clearInterval(tipTimer);
    $('#loaderTitle').textContent = '墨 未 研 成';
    $('#loaderNote').textContent = msg + '（请刷新重试）';
    $('#loader').classList.add('err');
  }
  async function start() {
    progInit();
    try {
      await loadScript('weights/config.js');
      cfg = window.QD_CONFIG;
      if (!cfg || !cfg.itos) throw new Error('字表缺失');
      S2T = cfg.s2t || {}; T2S = cfg.t2s || {};
      STOI = new Map(); cfg.itos.forEach(function (c, i) { STOI.set(c, i); });
      ITOS = cfg.itos;
      var shards = cfg.shards, total = 0; shards.forEach(function (s) { total += s.bytes; });
      LOAD.total = total + 48000;            // 字表配置另算 ~48KB
      var bufs = [], acc = 0, base = 0.03;
      for (var i = 0; i < shards.length; i++) {
        var f = shards[i].file, name = f.slice(0, -4);
        var seg = shards[i].bytes / LOAD.total;
        progPhase(acc / LOAD.total + base, (acc + shards[i].bytes) / LOAD.total + base);
        await loadScript('weights/' + name + '.js');
        var b64 = window.QD_SHARDS[f];
        if (!b64) throw new Error('分片缺失 ' + f);
        bufs.push(b64ToBytes(b64));
        try { delete window.QD_SHARDS[f]; } catch (e) { window.QD_SHARDS[f] = null; }
        acc += shards[i].bytes;
        LOAD.from = LOAD.to = acc / LOAD.total + base;   // 立即补齐到该片终点
        LOAD.phaseStart = performance.now();
        await sleep(30);
      }
      QingduoEngine._wire(cfg, bufs);
      LOAD.done = true; LOAD.total = total + 48000;
      state.ready = true;
      await sleep(950);
      var l = $('#loader'); l.classList.add('gone');
      setTimeout(function () { l.style.display = 'none'; }, 900);
    } catch (err) {
      bootError(String(err && err.message || err));
    }
  }

  /* ---------- 繁简 ---------- */
  var PUNCT = { ',': '，', '!': '！', '?': '？', ';': '；', ':': '：', '.': '。' };
  function toTrad(text) {
    var out = '', dropped = [], arr = Array.from(text);
    for (var i = 0; i < arr.length; i++) {
      var ch = arr[i];
      if (ch === '\n' || ch === '\r') { out += '\n'; continue; }
      if (ch === ' ' || ch === '\t' || ch === '\u3000') continue;
      if (PUNCT[ch]) { out += PUNCT[ch]; continue; }
      if (STOI.has(ch)) { out += ch; continue; }
      if (S2T[ch]) { out += S2T[ch]; continue; }
      dropped.push(ch);
    }
    return { text: out, dropped: dropped };
  }
  function toSimp(text) {
    var out = '';
    for (var i = 0; i < text.length; i++) { var ch = text[i]; out += (T2S[ch] || ch); }
    return out;
  }
  function toTradSoft(text) {
    var out = '';
    for (var i = 0; i < text.length; i++) { var ch = text[i]; out += S2T[ch] || ch; }
    return out;
  }
  function display(text) { return state.showTrad ? text : toSimp(text); }
  function encode(str) { return Array.from(str).map(function (c) { return STOI.has(c) ? STOI.get(c) : 1; }); }

  /* ---------- 渲染 ---------- */
  function fmtLines(text) {
    var out = [], cur = '';
    for (var i = 0; i < text.length; i++) {
      var ch = text[i]; cur += ch;
      if ('。！？；'.indexOf(ch) >= 0) { out.push(cur); cur = ''; }
    }
    if (cur.length) out.push(cur);
    return out;
  }
  function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  /* 续章：用户起句与续文合成一卷显示，起句另着色，读来一气贯通 */
  function renderPoem(streaming) {
    var box = $('#poem');
    var headD = state.head ? display(state.head).replace(/\n/g, '') : '';
    var genD = display(state.raw).replace(/\n/g, '');
    var text = headD + genD, hl = headD.length;
    var lines = fmtLines(text);
    if (!lines.length) { box.innerHTML = ''; }
    else {
      var html = '', pos = 0;
      for (var i = 0; i < lines.length; i++) {
        var ln = lines[i], own = Math.max(0, Math.min(ln.length, hl - pos));
        var inner = (own > 0 ? '<span class="mine">' + esc(ln.slice(0, own)) + '</span>' : '') + esc(ln.slice(own));
        html += '<div class="line' + (streaming && i === lines.length - 1 ? ' cur' : '') + '" style="--i:' + Math.min(i, 12) + '">' + inner + '</div>';
        pos += ln.length;
      }
      box.innerHTML = html;
    }
    box.classList.toggle('streaming', !!streaming);
    var han = text.replace(/[^\u4e00-\u9fff]/g, '').length;
    $('#resMeta').textContent = (state.showTrad ? '繁体' : '简体') + (state.head ? ' · 含起句' : '') + ' · ' + han + ' 字 · 第 ' + state.draft + ' 稿';
  }

  var toastTimer = null;
  function toast(msg) {
    var t = $('#toast'); t.textContent = msg; t.classList.add('on');
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { t.classList.remove('on'); }, 2400);
  }

  /* ---------- 生成 ---------- */
  function setBusy(b) {
    state.busy = b;
    $$('.btn-primary').forEach(function (x) { x.classList.toggle('busy', b); });
    $('#againBtn').disabled = b;
  }
  async function generate(isRetry) {
    if (!state.ready) { toast('墨尚未研成，请稍候'); return; }
    if (state.busy) return;
    if (state.gbusy) { toast('青铎正忙于游艺，稍候再续'); return; }
    var rid = ++state.rid;
    state.raw = ''; if (!isRetry) state._retried = false; state.draft++;
    setBusy(true);
    $('#scroll').hidden = false;
    $('#resTitle').textContent = state.title;
    renderPoem(true);
    setTimeout(function () { $('#scroll').scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 30);
    var seed = (Math.floor(Math.random() * 0x7fffffff) ^ (Date.now() & 0xffff)) >>> 0;
    try {
      QingduoEngine.begin(state.promptIds, { maxNew: state.maxNew, temp: 0.8, topk: 40, rep: 1.15, seed: seed });
      var count = 0;
      for (;;) {
        var id = QingduoEngine.next();
        if (id === null) break;
        if (id !== 1) { state.raw += ITOS[id]; count++; }
        if ((count & 3) === 1 || id === 1) renderPoem(true);
        if (rid !== state.rid) return;
        await sleep(0);
      }
    } catch (err) { setBusy(false); toast('未能成篇：' + (err && err.message || err)); return; }
    if (rid !== state.rid) return;
    var han = state.raw.replace(/[^\u4e00-\u9fff]/g, '').length;
    if (han < 10 && !state._retried) { state._retried = true; state.draft--; setBusy(false); return generate(true); }
    setBusy(false);
    renderPoem(false);
  }

  /* 通用生成入口：供游艺等旁支使用，不碰续章/命题的 state.raw 与稿数 */
  async function generateRaw(promptStr, opts, onChar) {
    if (!state.ready) throw new Error('墨尚未研成，请稍候');
    if (state.busy || state.gbusy) throw new Error('busy');
    state.gbusy = true;
    var out = '';
    var o = opts || {};
    try {
      QingduoEngine.begin(encode(promptStr), {
        maxNew: o.maxNew || 150, temp: o.temp || 0.8, topk: o.topk || 40, rep: o.rep || 1.15,
        seed: o.seed != null ? o.seed : undefined
      });
      for (;;) {
        var id = QingduoEngine.next();
        if (id === null) break;
        if (id !== 1) { out += ITOS[id]; if (onChar) onChar(out); }
        await sleep(0);
      }
    } finally { state.gbusy = false; }
    return out;
  }
  window.QD_BRIDGE = {
    isReady: function () { return state.ready; }, generate: generateRaw, toSimp: toSimp, toast: toast,
    /* 全局字体偏好：默认繁体（原字），用户手动切简体 */
    isTrad: function () { return state.showTrad; },
    disp: function (text) { return display(text); },
    softTrad: toTradSoft
  };

  function submitXu() {
    var raw = $('#xuInput').value.trim();
    if (!raw) {
      $('#xuInput').focus(); $('#xuInput').classList.add('shake');
      setTimeout(function () { $('#xuInput').classList.remove('shake'); }, 400);
      toast('请先写起句一二'); return;
    }
    var r = toTrad(raw);
    if (r.dropped.length) {
      var uniq = r.dropped.filter(function (c, i, a) { return a.indexOf(c) === i; });
      toast('已略去字表之外的字：' + uniq.join(' '));
    }
    var clean = r.text;
    if (clean.replace(/[^\u4e00-\u9fff]/g, '').length < 2) { toast('尽在字表之外，无从下笔'); return; }
    if (clean.length > 96) clean = clean.slice(clean.length - 96);
    state.prompt = clean;
    state.head = clean;
    state.promptIds = encode(clean);
    state.maxNew = 130;
    var head = toSimp(clean.replace(/\n/g, '')).slice(0, 10);
    state.title = '续 · ' + head + (clean.length > 10 ? '…' : '');
    state.draft = 0;
    generate();
  }
  function submitMing() {
    var prompt = '體裁：' + state.genre + '\n情境：' + state.theme + '\n';
    state.prompt = prompt;
    state.head = '';
    state.promptIds = encode(prompt);
    state.maxNew = 150;
    state.title = genreObj(state.genre).label + ' · ' + (THEME_LABEL[state.theme] || state.theme);
    state.draft = 0;
    generate();
  }
  function genreObj(key) { for (var i = 0; i < GENRES.length; i++) if (GENRES[i].key === key) return GENRES[i]; return GENRES[0]; }
  function again() { if (state.busy || !state.promptIds.length) return; generate(); }

  /* ---------- 界面构建 ---------- */
  function buildGenres() {
    var box = $('#genreList'); box.innerHTML = '';
    GENRES.forEach(function (g) {
      var b = document.createElement('button');
      b.className = 'genre' + (g.key === state.genre ? ' on' : '');
      b.innerHTML = '<span class="g-name">' + g.label + '</span><span class="g-note">' + g.note + '</span>';
      b.addEventListener('click', function () {
        if (state.busy) return;
        state.genre = g.key;
        if (g.themes.indexOf(state.theme) < 0) state.theme = g.themes[0];
        $$('.genre').forEach(function (x) { x.classList.remove('on'); }); b.classList.add('on');
        buildThemes();
      });
      box.appendChild(b);
    });
  }
  function buildThemes() {
    var box = $('#themeList'); box.innerHTML = '';
    genreObj(state.genre).themes.forEach(function (t) {
      var b = document.createElement('button');
      b.className = 'chip' + (t === state.theme ? ' on' : '');
      b.textContent = THEME_LABEL[t] || t;
      b.addEventListener('click', function () {
        if (state.busy) return;
        state.theme = t;
        $$('#themeList .chip').forEach(function (x) { x.classList.remove('on'); }); b.classList.add('on');
      });
      box.appendChild(b);
    });
  }
  function buildXuChips() {
    var box = $('#xuChips');
    XU_SAMPLES.forEach(function (s) {
      var b = document.createElement('button');
      b.className = 'chip soft'; b.textContent = s;
      b.addEventListener('click', function () { $('#xuInput').value = s; });
      box.appendChild(b);
    });
  }
  function moveInk() {
    var ink = $('.tab-ink'), on = $('.tab.on'), tabs = $('.tabs');
    if (!ink || !on) return;
    ink.style.width = on.offsetWidth + 'px';
    ink.style.transform = 'translateX(' + (on.offsetLeft - tabs.offsetLeft) + 'px)';
  }
  function switchMode(mode) {
    if (state.mode === mode) return;
    if (state.busy) { state.rid++; setBusy(false); }
    state.mode = mode;
    $$('.tab').forEach(function (t) { t.classList.toggle('on', t.getAttribute('data-mode') === mode); });
    $$('.panel').forEach(function (p) { p.classList.toggle('on', p.id === 'panel-' + mode); });
    moveInk();
  }

  function bind() {
    $$('.tab').forEach(function (t) { t.addEventListener('click', function () { switchMode(t.getAttribute('data-mode')); }); });
    $('#xuGo').addEventListener('click', submitXu);
    $('#mingGo').addEventListener('click', submitMing);
    $('#xuInput').addEventListener('input', function () { this.style.height = 'auto'; this.style.height = Math.min(this.scrollHeight, 150) + 'px'; });
    $('#againBtn').addEventListener('click', again);
    $('#tradBtn').addEventListener('click', function () {
      state.showTrad = !state.showTrad; this.textContent = state.showTrad ? '简体' : '繁体';
      this.classList.toggle('on', state.showTrad);
      renderPoem(state.busy);
      if (window.QingduoGames && window.QingduoGames.refreshText) window.QingduoGames.refreshText();
    });
    $('#copyBtn').addEventListener('click', function () {
      var text = fmtLines((display(state.head || '') + display(state.raw)).replace(/\n/g, '')).join('\n');
      if (!text) { toast('尚无成篇可誊'); return; }
      var done = function () { toast('已誊录，可贴与他人'); };
      function fallbackCopy() {
        var ta = document.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select();
        try { document.execCommand('copy'); done(); } catch (e) { toast('请长按选取'); }
        document.body.removeChild(ta);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) { navigator.clipboard.writeText(text).then(done).catch(fallbackCopy); } else { fallbackCopy(); }
    });
    window.addEventListener('resize', moveInk);
  }

  buildGenres(); buildThemes(); buildXuChips(); bind(); moveInk(); start();
})();