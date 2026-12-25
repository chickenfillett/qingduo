# -*- coding: utf-8 -*-
"""青铎·雅 SFT 数据（无标题版）
A  定调生成:  體裁：{g}\n情境：{t}\n            → 全诗          （只用 confidence=high）
A2 定调+起句: 體裁：{g}\n情境：{t}\n起句：{首句}\n → 余下部分      （只用 confidence=high）
B  纯续写:    前缀（30%~65% 处切）              → 后文          （任意篇，含杂咏）
C  原诗保底:  无提示（从 <eos> 起）             → 全诗          （防遗忘）
验证集：沿用 final/val.jsonl 的 368 篇（每篇出 A / A2 / B 各一条）。
"""
import json, random, collections, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; YA = ROOT / "ya"
recs = [json.loads(l) for l in open(YA / "ya_tags.jsonl", encoding="utf-8")]
val_ids = {json.loads(l)["id"] for l in open(ROOT / "final" / "val.jsonl", encoding="utf-8")}
PUNC = re.compile(r"[，。？！：；、]"); rng = random.Random(2026)

def han_len(s): return len(PUNC.sub("", s))
def split_after_punct(txt, k):
    cnt = 0
    for i, ch in enumerate(txt):
        if PUNC.match(ch):
            if cnt >= k: return i + 1
        else: cnt += 1
    return None
def first_line(txt):            # 首句（到第一個句號）
    i = txt.find("。")
    return txt[:i + 1] if i > 0 else None

tr, va = [], []
def add(arr, mode, prompt, target, r, theme=None):
    arr.append(dict(mode=mode, prompt=prompt, target=target, id=r["id"], genre=r["genre"],
                    theme=theme or "", confidence=r["confidence"]))

for r in recs:
    g, themes, txt, n = r["genre"], r["themes"], r["text"], han_len(r["text"])
    is_val = r["id"] in val_ids
    if n < 12: continue
    prim = themes[0]
    # ---- A 定调（high 才有）----
    if r["confidence"] == "high" and n >= 24:
        for th in themes:
            add(va if is_val else tr, "A", f"體裁：{g}\n情境：{th}\n", txt, r, th)
    # ---- A2 定调+起句 ----
    if r["confidence"] == "high" and n >= 30:
        fl = first_line(txt); rest = txt[len(fl):] if fl else ""
        if fl and 8 <= han_len(fl) <= 60 and han_len(rest) >= 12:
            (va if is_val else tr).append(dict(mode="A2", prompt=f"體裁：{g}\n情境：{prim}\n{fl}",
                                               target=rest, id=r["id"], genre=g, theme=prim, confidence="high"))
            # 楚辭缺兮起句增強：去掉起句中的「兮」→ 目標=原詩全文（教模型自己把兮補回來）
            if g == "楚辭" and "兮" in fl:
                flx = fl.replace("兮", "")
                (va if is_val else tr).append(dict(mode="A2x", prompt=f"體裁：楚辭\n情境：{prim}\n{flx}",
                                                   target=txt, id=r["id"], genre=g, theme=prim, confidence="high"))
    # ---- B 纯续写（任意篇）----
    if n >= 24:
        k = rng.randint(int(n * .30), int(n * .65)); cut = split_after_punct(txt, k)
        if cut and cut < len(txt) - 4:
            add(va if is_val else tr, "B", txt[:cut], txt[cut:], r, prim)
    # ---- C 原诗保底（20% 篇）----
    if not is_val and rng.random() < 0.2 and n >= 24:
        add(tr, "C", "<eos>", txt, r, prim)

# 采样配比：A 全留；A2 全留；B 截到 ≈A 的 0.8；C 截到 ≈A 的 0.25
def cap(arr, mode, ratio, base_mode="A"):
    xs = [x for x in arr if x["mode"] == mode]
    base = sum(1 for x in arr if x["mode"] == base_mode)
    if len(xs) > base * ratio:
        rng.shuffle(xs); drop = {id(x) for x in xs[int(base * ratio):]}
        arr[:] = [x for x in arr if id(x) not in drop]
for m, r_ in [("B", 0.8), ("C", 0.25)]: cap(tr, m, r_)
rng.shuffle(tr); rng.shuffle(va)
def dump(p, arr):
    with open(p, "w", encoding="utf-8") as f:
        for x in arr: f.write(json.dumps(x, ensure_ascii=False) + "\n")
dump(YA / "sft_train.jsonl", tr); dump(YA / "sft_val.jsonl", va)
st = dict(train=len(tr), val=len(va),
          train_mode=collections.Counter(x["mode"] for x in tr), val_mode=collections.Counter(x["mode"] for x in va),
          a_genre=collections.Counter(x["genre"] for x in tr if x["mode"] == "A"),
          a_theme=collections.Counter(x["theme"] for x in tr if x["mode"] == "A"))
json.dump(st, open(YA / "sft_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(st, ensure_ascii=False, indent=1))
