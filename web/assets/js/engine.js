/* 青鐸 · 端側推理引擎（純 JS，無依賴）
   字符級 GPT：RMSNorm(無 learnable) + 多頭自注意力 + GELU FFN，權重 int8 按行量化、分片載入。
   可運行於 Web Worker（self）或 Node（module.exports）。 */
(function (global) {
  'use strict';

  function erf(x) {
    const sign = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-x * x);
    return sign * y;
  }
  function gelu(x) { return 0.5 * x * (1 + erf(x * 0.7071067811865476)); }

  function matvec(q, s, rows, cols, x, out) {
    for (let r = 0; r < rows; r++) {
      const off = r * cols; let acc = 0;
      for (let i = 0; i < cols; i++) acc += q[off + i] * x[i];
      out[r] = acc * s[r];
    }
  }
  function rmsnorm(x, d, out) {
    let s = 0; for (let i = 0; i < d; i++) s += x[i] * x[i];
    const k = 1 / Math.sqrt(s / d + 1e-6);
    for (let i = 0; i < d; i++) out[i] = x[i] * k;
  }
  function rng(seed) {
    let a = (seed >>> 0) || 1;
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  const Engine = {
    ready: false,
    cfg: null, itos: null, stoi: null,
    tokQ: null, tokS: null, pos: null, layers: [],
    logits: null,

    load: async function (base, onProgress) {
      base = base || '';
      const cfg = await (await fetch(base + 'config.json')).json();
      this.cfg = cfg; this.itos = cfg.itos; this.stoi = new Map();
      for (let i = 0; i < cfg.itos.length; i++) this.stoi.set(cfg.itos[i], i);
      const shards = cfg.shards; const total = shards.reduce((a, b) => a + b.bytes, 0); let done = 0;
      const res = new Array(shards.length);
      for (let i = 0; i < shards.length; i++) {
        const sh = shards[i];
        const resp = await fetch(base + sh.file);
        if (!resp.ok) throw new Error('shard ' + sh.file + ' HTTP ' + resp.status);
        let buf;
        if (resp.body && resp.body.getReader) {
          const reader = resp.body.getReader(); const chunks = []; let got = 0;
          for (;;) {
            const { value, done: dn } = await reader.read();
            if (dn) break; chunks.push(value); got += value.length;
            onProgress && onProgress(Math.min(1, (done + got) / total), sh.file, got, sh.bytes);
          }
          buf = new Uint8Array(got); let p = 0; for (const c of chunks) { buf.set(c, p); p += c.length; }
        } else { buf = new Uint8Array(await resp.arrayBuffer()); }
        res[i] = buf; done += sh.bytes;
        onProgress && onProgress(Math.min(1, done / total), sh.file, sh.bytes, sh.bytes);
      }
      this._wire(cfg, res);
      onProgress && onProgress(1, 'ready', total, total);
      this.ready = true;
      return true;
    },

    _wire: function (cfg, bufs) {
      const d = cfg.d, L = cfg.layers, V = cfg.vocab, ctx = cfg.ctx;
      this.itos = cfg.itos; this.stoi = new Map(); for (let i = 0; i < V; i++) this.stoi.set(cfg.itos[i], i);
      this.d = d; this.L = L; this.ctx = ctx; this.V = V; this.nh = cfg.heads; this.hd = d / cfg.heads;
      // s0: tok int8 + scales
      {
        const b = bufs[0]; const nq = V * d, ns = V;
        this.tokQ = new Int8Array(b.buffer, b.byteOffset, nq);
        this.tokS = new Float32Array(b.buffer.slice(b.byteOffset + nq, b.byteOffset + nq + ns * 4));
      }
      this.layers = [];
      for (let i = 0; i < L; i++) {
        const b = bufs[i + 1]; let off = b.byteOffset;
        const take = (rows, cols) => {
          const q = new Int8Array(b.buffer, off, rows * cols); off += rows * cols;
          const s = new Float32Array(b.buffer.slice(off, off + rows * 4)); off += rows * 4;
          return { q, s, rows, cols };
        };
        this.layers.push({ qkv: take(3 * d, d), proj: take(d, d), fc1: take(4 * d, d), fc2: take(d, 4 * d),
          k: new Float32Array(ctx * d), v: new Float32Array(ctx * d) });
      }
      {
        const b = bufs[L + 1];
        this.pos = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + ctx * d * 4));
      }
      // 工作緩衝區
      const lb = this.layers[0];
      this._x = new Float32Array(d); this._h = new Float32Array(d); this._h2 = new Float32Array(d);
      this._qkv = new Float32Array(3 * d); this._att = new Float32Array(d); this._y = new Float32Array(d);
      this._f = new Float32Array(4 * d); this._sc = new Float32Array(ctx);
      this.logits = new Float32Array(V);
      this.t = 0;
    },

    reset: function () { this.t = 0; },
    setSeed: function (seed) { this._rnd = rng(seed || 1); },

    _forward: function (id, t) {
      const d = this.d, hd = this.hd, nh = this.nh, V = this.V;
      const x = this._x, h = this._h, h2 = this._h2, qkv = this._qkv, att = this._att, y = this._y, f = this._f, sc = this._sc;
      const tokQ = this.tokQ, tokS = this.tokS, pos = this.pos;
      const toff = id * d, ts = tokS[id], poff = t * d;
      for (let i = 0; i < d; i++) x[i] = tokQ[toff + i] * ts + pos[poff + i];
      const scale = 1 / Math.sqrt(hd);
      for (let l = 0; l < this.L; l++) {
        const ly = this.layers[l];
        rmsnorm(x, d, h);
        matvec(ly.qkv.q, ly.qkv.s, 3 * d, d, h, qkv);
        const kc = ly.k, vc = ly.v; kc.set(qkv.subarray(d, 2 * d), t * d); vc.set(qkv.subarray(2 * d, 3 * d), t * d);
        for (let hh = 0; hh < nh; hh++) {
          const qo = hh * hd; let mx = -1e30;
          for (let tt = 0; tt <= t; tt++) {
            const ko = tt * d + qo; let s = 0;
            for (let i = 0; i < hd; i++) s += qkv[qo + i] * kc[ko + i];
            s *= scale; sc[tt] = s; if (s > mx) mx = s;
          }
          let sum = 0;
          for (let tt = 0; tt <= t; tt++) { const e = Math.exp(sc[tt] - mx); sc[tt] = e; sum += e; }
          const outOff = hh * hd;
          for (let i = 0; i < hd; i++) att[outOff + i] = 0;
          const inv = 1 / sum;
          for (let tt = 0; tt <= t; tt++) {
            const w = sc[tt] * inv, vo = tt * d + qo;
            for (let i = 0; i < hd; i++) att[outOff + i] += w * vc[vo + i];
          }
        }
        matvec(ly.proj.q, ly.proj.s, d, d, att, y);
        for (let i = 0; i < d; i++) x[i] += y[i];
        rmsnorm(x, d, h2);
        matvec(ly.fc1.q, ly.fc1.s, 4 * d, d, h2, f);
        for (let i = 0; i < 4 * d; i++) f[i] = gelu(f[i]);
        matvec(ly.fc2.q, ly.fc2.s, d, 4 * d, f, y);
        for (let i = 0; i < d; i++) x[i] += y[i];
      }
      rmsnorm(x, d, h);
      const lg = this.logits;
      for (let r = 0; r < V; r++) {
        const off = r * d; let acc = 0;
        for (let i = 0; i < d; i++) acc += tokQ[off + i] * h[i];
        lg[r] = acc * tokS[r];
      }
      return lg;
    },

    _sample: function (temp, topk, rep, recent) {
      const lg = this.logits, V = this.V;
      const pen = new Set();
      for (let i = Math.max(0, recent.length - 48); i < recent.length; i++) pen.add(recent[i]);
      const invT = 1 / temp;
      for (const id of pen) if (lg[id] > 0) lg[id] /= rep;
      // top-k（部分選擇）
      const k = Math.min(topk, V);
      const bi = new Int32Array(k), bv = new Float32Array(k);
      for (let i = 0; i < k; i++) bv[i] = -1e30;
      for (let i = 0; i < V; i++) {
        const v = lg[i] * invT;
        if (v > bv[k - 1]) {
          let j = k - 1;
          while (j > 0 && v > bv[j - 1]) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; j--; }
          bv[j] = v; bi[j] = i;
        }
      }
      let mx = bv[0]; let sum = 0;
      for (let i = 0; i < k; i++) { bv[i] = Math.exp(bv[i] - mx); sum += bv[i]; }
      let u = this._rnd() * sum, pick = bi[k - 1];
      for (let i = 0; i < k; i++) { u -= bv[i]; if (u <= 0) { pick = bi[i]; break; } }
      return pick;
    },

    /* 逐步推演：begin() 預填提示詞，next() 每次吐一個 token id（遇到 <eos> 或上限返回 null） */
    begin: function (ids, opts) {
      opts = opts || {};
      this._opts = { temp: opts.temp || 0.8, topk: opts.topk || 40, rep: opts.rep || 1.15, maxNew: opts.maxNew || 140 };
      this._rnd = rng(opts.seed || (Date.now() & 0x7fffffff));
      const ctx = this.ctx; let p = ids.slice();
      if (!p.length) p = [2];
      if (p.length > ctx - 8) p = p.slice(p.length - (ctx - 8));
      this._maxNew = Math.max(4, Math.min(this._opts.maxNew, ctx - 1 - p.length));
      this.reset();
      for (let i = 0; i < p.length; i++) this._forward(p[i], i);
      this.t = p.length; this._seq = p.slice(); this._n = 0; this._done = false;
    },
    next: function () {
      if (this._done) return null;
      if (this._n >= this._maxNew || this.t >= this.ctx - 1) { this._done = true; return null; }
      const o = this._opts;
      const id = this._sample(o.temp, o.topk, o.rep, this._seq);
      this._n++;
      if (id === 2) { this._done = true; return null; }
      this._seq.push(id);
      this._forward(id, this.t); this.t++;
      return id;
    },

    /* ids: 提示詞 id 陣列；opts {maxNew, temp, topk, rep, seed}；onToken(text, id) 逐字回調 */
    generate: function (ids, opts, onToken) {
      opts = opts || {};
      const maxNew0 = opts.maxNew || 140, temp = opts.temp || 0.8, topk = opts.topk || 40, rep = opts.rep || 1.15;
      this._rnd = rng(opts.seed || (Date.now() & 0x7fffffff));
      const ctx = this.ctx;
      let p = ids.slice();
      if (p.length === 0) p = [2];
      if (p.length > ctx - 8) p = p.slice(p.length - (ctx - 8));
      const maxNew = Math.max(4, Math.min(maxNew0, ctx - 1 - p.length));
      this.reset();
      for (let i = 0; i < p.length; i++) this._forward(p[i], i);
      this.t = p.length;
      const seq = p.slice(); const out = [];
      const eos = 2, unk = 1;
      for (let n = 0; n < maxNew; n++) {
        const id = this._sample(temp, topk, rep, seq);
        if (id === eos) break;
        out.push(id); seq.push(id);
        if (id !== unk) onToken && onToken(this.itos[id], id);
        if (this.t >= ctx - 1) break;
        this._forward(id, this.t); this.t++;
      }
      return out.map(i => this.itos[i]).join('');
    }
  };

  global.QingduoEngine = Engine;
  if (typeof module !== 'undefined' && module.exports) module.exports = Engine;
})(typeof self !== 'undefined' ? self : globalThis);