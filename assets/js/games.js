/* 青铎 · 游艺（小游戏框架 + 两则小戏）
   框架：register({ id, name, sub, render(host) }) 登记即可；每个游戏自管状态，
        由 init() 统一放进 #gameList 的卡片里。以后加戏只需再 register 一个。
   生成能力由 app.js 通过 window.QD_BRIDGE 提供：
        isReady() / generate(promptStr, opts, onChar) -> Promise<rawText> / toSimp(text) / toast(msg)
   「今日诗签」：以日期为种，一日一签，端侧生成，签文可誊录；
   「辨真」：一联古句、一联青铎拟作，二选一，记连中。 */
(function () {
  'use strict';

  var GAMES = [];
  function register(g) { GAMES.push(g); }
  function B() { return window.QD_BRIDGE || null; }
  function D(text) { var b = B(); return b && b.disp ? b.disp(text) : text; }
  /* 题库与拟句存的是简体；默认显示时要软转回繁体（字表外字符原样保留） */
  function TD(text) {
    var b = B();
    if (b && b.isTrad && b.isTrad() && b.softTrad) return b.softTrad(text);
    return text;
  }
  var REFRESH = [];
  function onRefresh(fn) { REFRESH.push(fn); }
  function toast(msg) { var b = B(); if (b && b.toast) b.toast(msg); }
  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function hanN(s) { return (s.match(/[\u4e00-\u9fff]/g) || []).length; }
  function pad2(n) { return n < 10 ? '0' + n : '' + n; }
  function todayKey() { var d = new Date(); return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()); }
  function todayLabel() { var d = new Date(); return (d.getMonth() + 1) + ' 月 ' + d.getDate() + ' 日 · 星期' + '日一二三四五六'.charAt(d.getDay()); }
  function fnv(str) { var h = 2166136261; for (var i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
  var LS = {
    get: function (k) { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* 私密模式忽略 */ } }
  };
  function splitLines(text) {
    var out = [], cur = '';
    for (var i = 0; i < text.length; i++) {
      var ch = text[i]; if (ch === '\n' || ch === '\r') continue;
      cur += ch;
      if ('。！？；'.indexOf(ch) >= 0) { out.push(cur); cur = ''; }
    }
    if (cur.trim()) out.push(cur);
    return out;
  }
  function copyText(text, done) {
    function fallback() {
      var ta = document.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch (e) { toast('请长按选取'); }
      document.body.removeChild(ta);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done).catch(fallback);
    else fallback();
  }

  /* ================= 一 · 今日诗签 ================= */

  var PICKS = [
    ['詩經', '愛情相思'], ['詩經', '山水自然'], ['詩經', '征戍戰爭'], ['詩經', '飲酒'], ['詩經', '遊仙'], ['詩經', '述懷言志'], ['詩經', '離別'], ['詩經', '閨怨美人'],
    ['楚辭', '悼亡傷逝'], ['楚辭', '述懷言志'], ['楚辭', '山水自然'], ['楚辭', '思鄉行役'], ['楚辭', '愛情相思'],
    ['樂府', '山水自然'], ['樂府', '述懷言志'], ['樂府', '思鄉行役'], ['樂府', '愛情相思'],
    ['古詩', '山水自然'], ['古詩', '遊仙'], ['古詩', '宴樂頌贊'], ['古詩', '述懷言志'], ['古詩', '征戍戰爭'],
    ['歌謠', '述懷言志'], ['歌謠', '宴樂頌贊'], ['歌謠', '離別'], ['歌謠', '悼亡傷逝'], ['歌謠', '愛情相思'], ['歌謠', '節令'], ['歌謠', '山水自然']
  ];
  var G_LABEL = { '詩經': '诗经', '楚辭': '楚辞', '樂府': '乐府', '古詩': '古诗', '歌謠': '歌谣' };
  var T_LABEL = {
    '愛情相思': '爱情相思', '閨怨美人': '闺怨美人', '離別': '离别', '思鄉行役': '思乡行役', '征戍戰爭': '征戍战争',
    '飲酒': '饮酒', '遊仙': '游仙', '山水自然': '山水自然', '詠物': '咏物', '悼亡傷逝': '悼亡伤逝',
    '節令': '节令', '宴樂頌贊': '宴乐颂赞', '述懷言志': '述怀言志'
  };
  var YIJI = {
    '愛情相思': ['折枝寄远', '空负良辰'], '閨怨美人': ['开帘看月', '低首自伤'], '離別': ['折柳赠行', '回头频望'],
    '思鄉行役': ['登高望远', '独宿异乡'], '征戍戰爭': ['砺马磨刀', '轻弃甲胄'], '飲酒': ['对月举杯', '独酌至醉'],
    '遊仙': ['采药云中', '贪恋尘寰'], '山水自然': ['临流赋诗', '闭户不出'], '悼亡傷逝': ['焚香追忆', '强作欢笑'],
    '節令': ['应时小饮', '错过花期'], '宴樂頌贊': ['击鼓传杯', '早早散席'], '述懷言志': ['揽镜自问', '随波逐流']
  };
  var THEME_VERDICT = {
    '愛情相思': '情之所钟，正在此数句。', '閨怨美人': '容华若在眼前，幽怨隐于字里。', '離別': '别意低回，读之怅然。',
    '思鄉行役': '故乡千里，俱在纸上。', '征戍戰爭': '金戈之声，犹在耳畔。', '飲酒': '一觞未举，古意先醉。',
    '遊仙': '云车风马，飘然欲仙。', '山水自然': '山水有清音，此篇得之。', '詠物': '体物入微，颇具巧思。',
    '悼亡傷逝': '语淡情深，不堪重读。', '節令': '四时流转，节物关情。', '宴樂頌贊': '钟鼓既设，其乐融融。',
    '述懷言志': '慨当以慷，胸中自有丘壑。'
  };

  function verdictOf(body, g, t) {
    if (g === '楚辭' && (body.match(/兮/g) || []).length >= 2) return '楚声未绝，兮字入律。';
    if (/[酒觞杯酌]/.test(body)) return '一觞未举，古意先醉。';
    if (/[月露霜雪]/.test(body)) return '月露入篇，清辉可掬。';
    if (/[别离送]/.test(body)) return '别意低回，读之怅然。';
    if (/相思|思君|不见|念君/.test(body)) return '情之所钟，正在此数句。';
    if (/[剑戈弓鼓]/.test(body)) return '金戈之声，犹在耳畔。';
    return THEME_VERDICT[t] || '语短意长，可存一格。';
  }

  /* 以规则评签等：看收束、字数、合体、复读，不求准，只图一乐 */
  function evaluate(text, g, t) {
    var body = text.replace(/<unk>/g, '').replace(/<eos>/g, '');
    var n = hanN(body);
    var ended = /[。！？]$/.test(body);
    var cls = body.split(/[，。！？；]/).map(function (c) { return c.replace(/[^\u4e00-\u9fff]/g, ''); }).filter(Boolean);
    var rate;
    if (g === '楚辭') rate = cls.filter(function (c) { return c.indexOf('兮') >= 0; }).length / Math.max(1, cls.length);
    else if (g === '詩經') rate = cls.filter(function (c) { return c.length === 4; }).length / Math.max(1, cls.length);
    else if (g === '樂府' || g === '古詩') rate = cls.filter(function (c) { return c.length === 5 || c.length === 10; }).length / Math.max(1, cls.length);
    else rate = cls.filter(function (c) { return c.length >= 4 && c.length <= 9; }).length / Math.max(1, cls.length);
    var seen = {}, dup = 0, tot = 0;
    for (var i = 0; i + 4 <= body.length; i++) { var k = body.slice(i, i + 4); tot++; if (seen[k]) dup++; seen[k] = 1; }
    var distinct = tot ? 1 - dup / tot : 1;
    var sc = 0;
    if (ended) sc += 1;
    if (n >= 38) sc += 1; else if (n >= 24) sc += 0.5;
    sc += rate >= 0.8 ? 1.5 : (rate >= 0.5 ? 0.8 : 0);
    sc += distinct >= 0.9 ? 0.6 : (distinct >= 0.75 ? 0.3 : 0);
    if (/(.)\1\1/.test(body)) sc -= 1.5;
    var tier = sc >= 3.6 ? '上上签' : sc >= 2.8 ? '上吉签' : sc >= 2.0 ? '中吉签' : '中平签';
    return { tier: tier, top: sc >= 3.6, verdict: verdictOf(body, g, t) };
  }

  function renderSlip(host) {
    var key = 'qd_slip_' + todayKey();
    var busy = false, cur = null;

    host.innerHTML =
      '<div class="game-meta"><span>' + todayLabel() + '</span><span class="game-meta-r">每日零时换签</span></div>' +
      '<button class="game-btn" data-act="draw"><span>求 签</span></button>' +
      '<div class="slip" hidden>' +
        '<div class="slip-band"><span class="slip-no"></span><span class="slip-tier"></span></div>' +
        '<div class="slip-meta"></div>' +
        '<div class="poem slip-poem"></div>' +
        '<div class="slip-verdict"></div>' +
        '<div class="slip-yiji"></div>' +
        '<div class="slip-actions">' +
          '<button class="btn-ghost" data-act="again">另求一签</button>' +
          '<button class="btn-ghost" data-act="copy">誊 录</button>' +
        '</div>' +
      '</div>' +
      '<div class="game-note">签文为端侧小模型即兴拟就，工拙不论，姑作一笑。</div>';

    var drawBtn = host.querySelector('[data-act="draw"]');
    var slip = host.querySelector('.slip');
    var slipNo = host.querySelector('.slip-no');
    var slipTier = host.querySelector('.slip-tier');
    var slipMeta = host.querySelector('.slip-meta');
    var slipPoem = host.querySelector('.slip-poem');
    var slipVerdict = host.querySelector('.slip-verdict');
    var slipYiji = host.querySelector('.slip-yiji');
    var againBtn = host.querySelector('[data-act="again"]');
    var copyBtn = host.querySelector('[data-act="copy"]');

    function linesHtml(simp, streaming) {
      var lines = splitLines(simp), html = '';
      for (var i = 0; i < lines.length; i++) {
        html += '<div class="line' + (streaming && i === lines.length - 1 ? ' cur' : '') + '" style="--i:' + Math.min(i, 12) + '">' + esc(lines[i]) + '</div>';
      }
      return html;
    }
    function setStreaming(simp, on) {
      slipPoem.innerHTML = linesHtml(simp, on);
      slipPoem.classList.toggle('streaming', !!on);
    }
    function show(c) {
      cur = c;
      var simp = D(c.text);
      slip.hidden = false;
      drawBtn.style.display = 'none';
      slipNo.textContent = '第 ' + c.no + ' 签';
      slipMeta.textContent = G_LABEL[c.g] + ' · ' + T_LABEL[c.t] + ' · ' + hanN(simp) + ' 字';
      setStreaming(simp, false);
      var ev = evaluate(c.text, c.g, c.t);
      slipTier.textContent = ev.tier;
      slipTier.className = 'slip-tier' + (ev.top ? ' top' : '');
      slipVerdict.textContent = '批曰：' + ev.verdict;
      var yj = YIJI[c.t] || ['闲坐听风', '无事生愁'];
      slipYiji.innerHTML = '<span>宜 · ' + esc(yj[0]) + '</span><span>忌 · ' + esc(yj[1]) + '</span>';
      againBtn.disabled = false; copyBtn.disabled = false;
    }

    async function draw(drawIdx) {
      if (busy) return;
      var b = B();
      if (!b || !b.isReady()) { toast('墨尚未研成，请稍候'); return; }
      busy = true;
      var h = fnv(todayKey() + '#' + drawIdx);
      var pick = PICKS[h % PICKS.length];
      var g = pick[0], t = pick[1];
      var seed = (h ^ Math.imul(drawIdx + 1, 2654435761)) >>> 0;
      var prompt = '體裁：' + g + '\n情境：' + t + '\n';
      var info = { g: g, t: t, seed: seed, no: (h % 60) + 1, draw: drawIdx };

      slip.hidden = false; drawBtn.style.display = 'none';
      slipNo.textContent = '第 ' + info.no + ' 签';
      slipTier.textContent = ''; slipTier.className = 'slip-tier';
      slipMeta.textContent = G_LABEL[g] + ' · ' + T_LABEL[t] + ' · 研墨中';
      slipPoem.innerHTML = ''; slipPoem.classList.add('streaming');
      slipVerdict.textContent = ''; slipYiji.innerHTML = '';
      againBtn.disabled = true; copyBtn.disabled = true;
      drawBtn.classList.add('busy');
      try {
        var raw = await b.generate(prompt, { maxNew: 150, temp: 0.8, topk: 40, rep: 1.15, seed: seed }, function (acc) {
          setStreaming(D(acc), true);
        });
        if (hanN(raw) < 10) {   // 几乎未成文，换一种子再来一次
          raw = await b.generate(prompt, { maxNew: 150, temp: 0.8, topk: 40, rep: 1.15, seed: (seed + 977) >>> 0 }, function (acc) {
            setStreaming(D(acc), true);
          });
        }
        if (hanN(raw) < 10) throw new Error('签文空落，请再求一签');
        info.text = raw;
        LS.set(key, info);
        busy = false;
        show(info);
      } catch (err) {
        busy = false;
        drawBtn.classList.remove('busy');
        againBtn.disabled = false; copyBtn.disabled = false;
        slipPoem.classList.remove('streaming');
        var msg = String(err && err.message || err);
        if (msg === 'busy') { toast('前一篇尚未写罢，稍候再求'); if (!cur) { slip.hidden = true; drawBtn.style.display = ''; } }
        else { toast(msg); if (!cur) { slip.hidden = true; drawBtn.style.display = ''; } }
      }
    }

    drawBtn.addEventListener('click', function () { draw(0); });
    againBtn.addEventListener('click', function () {
      if (busy) return;
      draw((cur && typeof cur.draw === 'number' ? cur.draw : 0) + 1);
    });
    copyBtn.addEventListener('click', function () {
      if (!cur) { toast('尚无签文可誊'); return; }
      var simp = D(cur.text);
      var ev = evaluate(cur.text, cur.g, cur.t);
      var yj = YIJI[cur.t] || ['', ''];
      var out = '【青铎 · 今日诗签】\n第 ' + cur.no + ' 签 · ' + ev.tier + '（' + G_LABEL[cur.g] + ' · ' + T_LABEL[cur.t] + '）\n' +
        splitLines(simp).join('\n') + '\n批曰：' + ev.verdict + '\n宜 ' + yj[0] + '　忌 ' + yj[1];
      copyText(out, function () { toast('已誊录，可贴与他人'); });
    });

    onRefresh(function () { if (cur) show(cur); });
    var saved = LS.get(key);
    if (saved && saved.text && G_LABEL[saved.g] && T_LABEL[saved.t] && hanN(saved.text) >= 10) show(saved);
  }

  /* ================= 二 · 辨真 ================= */

  function renderZhen(host) {
    var pairs = (window.QD_GAME_PAIRS || []).slice();
    if (pairs.length < 2) { host.innerHTML = '<div class="game-note">题库未就。</div>'; return; }
    var st = { used: [], cur: null, answered: false, streak: 0, right: 0, total: 0 };
    var best = LS.get('qd_zhen_best') || 0;

    host.innerHTML =
      '<div class="zhen-bar">' +
        '<span class="zhen-streak" data-role="streak"></span>' +
        '<span class="zhen-tally" data-role="tally"></span>' +
      '</div>' +
      '<div class="zhen-ask">两联俱作古体：其一出于古人，其一为青铎拟作。何者为真？</div>' +
      '<div class="zhen-opts">' +
        '<button class="zhen-opt" data-k="0"><span class="zhen-mark">甲</span><span class="zhen-body"><span class="zhen-line"></span><span class="zhen-tag"></span></span></button>' +
        '<button class="zhen-opt" data-k="1"><span class="zhen-mark">乙</span><span class="zhen-body"><span class="zhen-line"></span><span class="zhen-tag"></span></span></button>' +
      '</div>' +
      '<div class="zhen-msg" data-role="msg"></div>' +
      '<button class="game-btn ghost" data-act="next"><span>下一则</span></button>';

    var opts = [host.querySelector('[data-k="0"]'), host.querySelector('[data-k="1"]')];
    var msg = host.querySelector('[data-role="msg"]');
    var streakEl = host.querySelector('[data-role="streak"]');
    var tallyEl = host.querySelector('[data-role="tally"]');
    var nextBtn = host.querySelector('[data-act="next"]');

    function updateBar() {
      streakEl.textContent = '连中 ' + st.streak + ' 则';
      tallyEl.textContent = '答对 ' + st.right + ' / ' + st.total + ' · 最佳 ' + best;
    }
    function next() {
      if (st.used.length >= pairs.length) st.used = [];
      var idx;
      do { idx = Math.floor(Math.random() * pairs.length); } while (st.used.indexOf(idx) >= 0);
      st.used.push(idx);
      var p = pairs[idx];
      var swap = Math.random() < 0.5;
      st.cur = { pair: p, a: swap ? p.f : p.r, b: swap ? p.r : p.f, realIsA: !swap };
      st.answered = false;
      opts.forEach(function (o, k) {
        o.className = 'zhen-opt';
        o.disabled = false;
        o.querySelector('.zhen-line').textContent = TD(k === 0 ? st.cur.a : st.cur.b);
        var tag = o.querySelector('.zhen-tag');
        tag.textContent = ''; tag.className = 'zhen-tag';
      });
      msg.textContent = ''; msg.className = 'zhen-msg';
      nextBtn.hidden = true;
      updateBar();
    }
    function choose(k) {
      if (st.answered || !st.cur) return;
      st.answered = true;
      var correct = (k === 0) === st.cur.realIsA;
      st.total++;
      if (correct) { st.right++; st.streak++; } else { st.streak = 0; }
      if (st.streak > best) { best = st.streak; LS.set('qd_zhen_best', best); }
      var p = st.cur.pair;
      opts.forEach(function (o, kk) {
        var isReal = (kk === 0) === st.cur.realIsA;
        o.disabled = true;
        o.classList.add('done', isReal ? 'real' : 'fake');
        if (kk === k) o.classList.add(correct ? 'picked-right' : 'picked-wrong');
        var tag = o.querySelector('.zhen-tag');
        tag.textContent = isReal ? '古句 · 《' + p.src + '》' : '青铎拟作';
        tag.className = 'zhen-tag ' + (isReal ? 'on-real' : 'on-fake');
      });
      msg.className = 'zhen-msg ' + (correct ? 'ok' : 'no');
      msg.textContent = correct
        ? (st.streak >= 3 ? '眼力不差，已连中 ' + st.streak + ' 则。' : '眼力不差。')
        : '看走眼了，另一联才是古句。';
      nextBtn.hidden = false;
      updateBar();
    }

    opts.forEach(function (o, k) { o.addEventListener('click', function () { choose(k); }); });
    nextBtn.addEventListener('click', next);
    onRefresh(function () {
      if (!st.cur) return;
      opts.forEach(function (o, k) { o.querySelector('.zhen-line').textContent = TD(k === 0 ? st.cur.a : st.cur.b); });
    });
    next();
  }

  /* ================= 注册与初始化 ================= */
  register({ id: 'slip', name: '一 · 今日诗签', sub: '一日一签，随机缘而得', render: renderSlip });
  register({ id: 'zhen', name: '二 · 辨真', sub: '一联古人，一联青铎', render: renderZhen });

  function init() {
    var host = document.getElementById('gameList');
    if (!host || host.getAttribute('data-built') === '1') return;
    host.setAttribute('data-built', '1');
    GAMES.forEach(function (g) {
      var card = el('section', 'game-card');
      card.appendChild(el('div', 'game-head',
        '<h3 class="game-title">' + esc(g.name) + '</h3><span class="game-sub">' + esc(g.sub || '') + '</span>'));
      var body = el('div', 'game-body');
      card.appendChild(body);
      host.appendChild(card);
      try { g.render(body); } catch (e) { body.innerHTML = '<div class="game-note">此戏暂不可用。</div>'; }
    });
  }

  window.QingduoGames = {
    register: register, games: GAMES,
    refreshText: function () { REFRESH.forEach(function (f) { try { f(); } catch (e) { /* 忽略 */ } }); }
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();