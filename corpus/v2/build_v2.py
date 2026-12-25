# -*- coding: utf-8 -*-
"""合併 v1（先秦詩）+ 玉臺新詠 + 樂府詩集 + 古詩紀 → 青鐸語料 v2（繁體，機器補標點，去重，5% 驗證集）。"""
import json, re, hashlib, collections, random, importlib.util, torch
from pathlib import Path
from opencc import OpenCC
ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "clean" / "preqin_poetry.jsonl"
RAW = ROOT / "v2" / "raw_parsed"
OUT = ROOT / "v2" / "clean"; OUT.mkdir(parents=True, exist_ok=True)
t2s = OpenCC("t2s"); s2t = OpenCC("s2t")

MANUAL = "髙高逺遠朙明徳德隂陰懐懷𤣥玄㑹會葢蓋劒劍歩步廻回桺柳逰遊巻卷畱留淸清鳯鳳寳寶揺搖㣲微㡬幾賔賓乆久㫺昔夀壽纎纖疎疏㪅更戸戶邉邊粧妝竒奇闗關隠隱睂眉髪髮慙慚宻密呉吳䨇雙歴歷峯峰徃往曽曾㝛宿懽歡鷰燕牕窗窓窗窻窗氷冰竆窮鼔鼓覩睹眀明艶豔兎兔昬昏纒纏㸔看渉涉倐倏䇿策厯歷䝉蒙濵濱遶繞逕徑栢柏䖍虔㸃點峩峨堦階歳歲湏須蕐華羙美巵卮勲勳攺改囘回乗乘冝宜兾冀㫁斷㓕滅㤙恩㫖旨趂趁徧遍湶泉谿溪巖岩嵓岩欝鬱菴庵彊強犂犁痩瘦皜皓皥皞砲炮夯"
MAN = dict(zip(MANUAL[0::2], MANUAL[1::2])); _c = {}
def norm_char(ch):
    if ch in MAN: return MAN[ch]
    if ch in _c: return _c[ch]
    r = s2t.convert(t2s.convert(ch)); _c[ch] = r if len(r) == 1 else ch
    return _c[ch]
def normalize(t): return "".join(norm_char(c) for c in t)
def keep_cjk(s): return "".join(c for c in s if 0x3400 <= ord(c) <= 0x9FFF or 0x20000 <= ord(c) <= 0x2FA1F or c in "兮猗些只")

# ---------- 斷句：韻腳一致度 + 時代先驗 ----------
from pypinyin import pinyin, Style
def _fin(ch):
    r = pinyin(ch, style=Style.FINALS, strict=False, errors="ignore")
    f = r[0][0] if r and r[0] else ""
    if len(f) > 1 and f[0] in "iuü" and f[1] in "aeo": f = f[1:]
    return f
def _rscore(t, L):
    lines = [t[i:i + L] for i in range(0, len(t) - L + 1, L)]
    ev = [_fin(l[-1]) for l in lines[1::2] if l]
    if not ev: return 0.0
    c = collections.Counter(ev); return c.most_common(1)[0][1] / len(ev)
def _segL(t, L):
    lines = [t[i:i + L] for i in range(0, len(t), L)]
    if len(lines) > 1 and len(lines[-1]) < L - 1:
        lines[-2] += lines[-1]; lines.pop()
    return "".join(ln + ("。" if i == len(lines) - 1 else ("，" if i % 2 == 0 else "。")) for i, ln in enumerate(lines))
def _segXi(t):
    parts = t.split("兮"); out = ""
    for i, p in enumerate(parts):
        out += p + ("兮，" if i < len(parts) - 1 else ("。" if not p else ""))
    return out if out.endswith("。") else out + "。"
def punctuate(t, era):
    n = len(t)
    if n < 12: return t + "。"
    div = [L for L in (4, 5, 7) if n % L == 0 and n // L >= 2]
    if not div:
        return _segXi(t) if t.count("兮") >= 2 else t + "。"
    if len(div) == 1:
        return _segL(t, div[0])
    sc = {L: _rscore(t, L) for L in div}
    if max(sc.values()) < 0.35:          # 押韻都不明顯 → 不硬切
        return _segXi(t) if t.count("兮") >= 2 else t + "。"
    prior = 4 if era == "先秦" else 5
    L = max(div, key=lambda L: (round(sc[L], 2), L == prior))
    return _segL(t, L)

# ---------- 讀入各來源 ----------
ERA_BY_JUAN = lambda j: "先秦" if j <= 10 else ("漢" if j <= 20 else ("魏晉" if j <= 70 else "南北朝"))
TANG_POETS = ["李白","杜甫","白居易","王建","張籍","元稹","劉禹錫","溫庭筠","温庭筠","李賀","駱賓王","張說","武后","太宗","陸龜䝉","趙嘏","施肩吾","王維","孟郊","李商隱","杜牧","韓愈","柳宗元","韋應物","盧照隣","陳子昂","高適","岑參","王昌齡","王之渙","孟浩然","賀知章","張九齡","宋之問","沈佺期"]
NONPOEM = re.compile(r"(銘|箴|誄|碑|表|疏|議|論|策|詔|令|書|序|啟|記|傳|賦|祭|祝|誓|盟|檄|贊|頌)$")

def should_drop(r, source):
    sec, ti, au, text = r["section"], r["title"], r["author"], r["text"]
    if "新樂府" in sec or "近代曲辭" in sec: return "唐(樂府後期)"
    if "唐" in sec or "唐" in au or any(a in sec + ti + au for a in TANG_POETS): return "唐"
    if source == "gushiji" and NONPOEM.search(ti): return "非詩文體"
    if len(text) < 12: return "過短"
    if "□" in text: return "缺字"
    return None

recs = []; dropped = collections.Counter(); prio = collections.Counter()
# v1 優先保留原標點（不再補）
for l in open(V1, encoding="utf-8"):
    r = json.loads(l)
    recs.append(dict(source="青鐸v1", collection=r["collection"], section=r.get("section") or r.get("book") or "",
                     title=r["title"], author=r.get("author", ""), era=r.get("era", "先秦"), text=r["text"].strip(), pri=1))
for name, coll, pri in [("yutai", "玉臺新詠", 2), ("yuefu", "樂府詩集", 3), ("gushiji", "古詩紀", 4)]:
    for l in open(RAW / f"{name}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        txt = normalize(keep_cjk(re.sub(r"[^\u3400-\u9FFF\u20000-\u2FA1F]", "", r["text"])))
        if not txt: continue
        era = ERA_BY_JUAN(r["juan"]) if name == "gushiji" else ("先秦" if name == "yutai" and r["juan"] <= 2 else "漢魏六朝")
        rec = dict(source=coll, collection=coll, section=r["section"], title=normalize(r["title"]), author=normalize(r["author"]),
                   era=era, text=txt, pri=pri)
        why = should_drop(rec, name)
        if why: dropped[f"{coll}:{why}"] += 1; continue
        recs.append(rec)

# ---------- 去重：精確（按正文）+ 近似（4-gram Jaccard ≥ 0.8） ----------
def grams(s, k=4):
    return {s[i:i+k] for i in range(len(s) - k + 1)} if len(s) >= k else {s}
seen_exact = set(); idx = collections.defaultdict(list); dedup = []
for r in recs:
    key = hashlib.md5(r["text"].encode()).hexdigest()
    if key in seen_exact: dropped["重複(精確)"] += 1; continue
    g = grams(r["text"])
    cand = set()
    for x in g:
        for j in idx.get(x, ()): cand.add(j)
    is_dup = False
    for j in cand:
        other = dedup[j]["_g"]
        jac = len(g & other) / len(g | other)
        if jac >= 0.8: is_dup = True; break
    if is_dup: dropped["重複(近似)"] += 1; continue
    r["_g"] = g; seen_exact.add(key); dedup.append(r)
for r in dedup: r.pop("_g")

# ---------- 補標點 ----------
out = []
for i, r in enumerate(dedup):
    if r["source"] != "青鐸v1":
        r["text"] = punctuate(r["text"], r["era"])
    r["id"] = f"qd2_{i:05d}"; r.pop("pri", None)
    out.append(r)

def is_val(r): return int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 100 < 5
train = [r for r in out if not is_val(r)]; val = [r for r in out if is_val(r)]

with open(OUT / "qingduo_v2.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for nm, arr in [("train", train), ("val", val)]:
    with open(OUT / f"{nm}.jsonl", "w", encoding="utf-8") as f:
        for r in arr: f.write(json.dumps(r, ensure_ascii=False) + "\n")
stream = "\n".join(f"《{r['collection']}·{r['section']}·{r['title']}》\n{r['text']}" for r in out)
(OUT / "train_text.txt").write_text(stream, encoding="utf-8")

stat = dict(篇數=len(out), 驗證篇數=len(val), 總字符=sum(len(r["text"]) for r in out),
            漢字數=sum(len(keep_cjk(r["text"])) for r in out), 訓練流字符=len(stream),
            詞表大小=len(set(stream)),
            集合分布=collections.Counter(r["collection"] for r in out),
            時代分布=collections.Counter(r["era"] for r in out),
            來源分布=collections.Counter(r["source"] for r in out),
            剔除原因=dict(dropped))
vocab = sorted(set(stream), key=lambda c: (-stream.count(c), c))
(OUT / "vocab.txt").write_text("".join(vocab), encoding="utf-8")
json.dump(stat, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(stat, ensure_ascii=False, indent=1, default=str))

random.seed(42)
with open(OUT / "samples_v2.txt", "w", encoding="utf-8") as f:
    for r in random.sample(out, 30):
        f.write(f"◆《{r['collection']}·{r['section']}·{r['title']}》 [{r['era']}|{r['source']}]\n{r['text'][:150]}\n\n")
