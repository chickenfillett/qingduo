#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 export_web.py 生成的二进分片 (weights/*.bin + config.json) 打包成 base64 的 .js 文件，
供网页用普通 <script> 标签加载（沙箱 WebView 里 Worker 与二进制 fetch 可能被拦）。

用法:
  python3 tools/pack_web_shards.py [weights_dir]   # 默认 ../web/weights
生成:
  config.js            window.QD_CONFIG = {...}
  s0_tok.js … sN_pos.js   window.QD_SHARDS["s0_tok.bin"] = "<base64>"
完成后会删掉 .bin 与 config.json。"""
import sys, json, base64, os
from pathlib import Path

W = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'web' / 'weights')
cfg = json.loads((W / 'config.json').read_text(encoding='utf-8'))
(W / 'config.js').write_text('window.QD_CONFIG=' + json.dumps(cfg, ensure_ascii=False) + ';\n', encoding='utf-8')
for sh in cfg['shards']:
    f = sh['file']
    raw = (W / f).read_bytes()
    b64 = base64.b64encode(raw).decode()
    out = W / (f[:-4] + '.js')
    out.write_text('(window.QD_SHARDS=window.QD_SHARDS||{})["%s"]="%s";\n' % (f, b64), encoding='utf-8')
    print(out.name, len(b64) // 1024, 'KB')
    os.remove(W / f)
os.remove(W / 'config.json')
print('done ->', W)