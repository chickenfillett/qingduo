# -*- coding: utf-8 -*-
"""青鐸語料 v2 終洗：去注文 → 清標題 → 重補標點（保守版）→ 跨源近似去重 → 切分。"""
import json, re, hashlib, collections, random
from pathlib import Path
from pypinyin import pinyin, Style

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "v2" / "clean" / "qingduo_v2.jsonl"
OUT = ROOT / "v2" / "final"; OUT.mkdir(parents=True, exist_ok=True)
PUNC = "，。？！：；、"

# ---------- 0) 人工判定的注文/壞條目（collection, title）----------
DROP_MANUAL = {
    ("玉臺新詠", "古詩爲焦仲卿妻作並序無名氏"),   # 尾部混入目錄、標點錯位；由樂府版保留
    ("古詩紀", "贈秀才入軍"), ("古詩紀", "瑟居"), ("古詩紀", "寶祙腰彩"), ("古詩紀", "谸眠"),
    ("古詩紀", "逸詩"), ("古詩紀", "雞口"), ("古詩紀", "古詩十九首"), ("古詩紀", "應璩百一詩"),
    ("古詩紀", "木蘭詩"), ("古詩紀", "駮異"), ("古詩紀", "歌謠"),
    # 古詩紀 作者小傳 / 雜記（非詩）
    ("古詩紀", "張裴裳"), ("古詩紀", "李槩"), ("古詩紀", "鄭道昭"), ("古詩紀", "裴敬憲"),
    ("古詩紀", "張始均"), ("古詩紀", "鄭元禮"), ("古詩紀", "楊愔"), ("古詩紀", "蕭圓肅"),
    ("古詩紀", "李德林"), ("古詩紀", "孫士潛"), ("古詩紀", "黽音蔑"), ("古詩紀", "西北有浮雲"),
    ("古詩紀", "李諤"),
}
TANG_POETS = set("""李白 杜甫 白居易 王建 張籍 元稹 劉禹錫 溫庭筠 李賀 駱賓王 張說 武后 太宗 陸龜蒙 趙嘏 施肩吾 王維 孟郊 李商隱 杜牧 韓愈 柳宗元 韋應物 盧照隣 陳子昂 高適 岑參 王昌齡 王之渙 孟浩然 賀知章 張九齡 宋之問 沈佺期
張仲素 張祜 馬戴 李益 劉駕 戎昱 王翰 聶夷中 王勃 劉長卿 顧況 李端 崔顥 賈島 韓翃 戴叔倫 司空曙 盧綸 錢起 郎士元 李頎 崔塗 高駢 皮日休 羅隱 韋莊 杜荀鶴 曹鄴 于濆 邵謁 劉叉 姚合 朱慶餘 許渾 薛逢 方干 項斯 鄭谷 司空圖 秦韜玉 裴說 徐夤 黃滔 李洞 唐求 張蠙 周朴 吳融 韓偓 李嶠 杜審言 盧照鄰 楊炯 常建 儲光羲 祖詠 劉希夷 張若虛 上官儀 許敬宗 蘇頲 張旭 万楚 崔國輔 王灣 孫逖 盧象 王縉 裴迪 丘爲 綦毋潛 元結 獨孤及 皇甫冉 劉方平 張繼 李嘉祐 皇甫曾 嚴維 柳中庸 李紳 鮑溶 朱放 權德輿 武元衡 羊士諤 楊巨源 王涯 張文琮 劉商 劉言史 沈亞之 章孝標 薛能 李頻 李群玉 崔珏 劉滄 儲嗣宗 羅鄴 羅虯 崔櫓 崔珏 曹唐 胡曾 汪遵 崔顥 崔曙 韋應物 張潮 張繼 張敬忠 王韞秀 張巡 沈千運 孟雲卿 張彪 趙微明 元季川 戎昱 于良史 戴叔倫 劉復 張南史 嚴武 韋迢 郭受 張謂 岑參 李嘉祐 王季友 薛據 韓翃 李端 皇甫冉 劉方平 劉灣 王之渙 慕容垂 張志和 顏真卿 耿湋 竇牟 竇群 竇庠 竇鞏 李涉 李約 楊凝 楊凌 韋丹 盧仝 馬異 劉猛 劉叉 李賀 韋應物""".split())

def strip_junk(t):
    """去掉卷末混入的『玉臺新詠目錄卷之X』『樂府詩集，卷第六十』之類頁面殘字"""
    pat = re.compile(r"[，。、]?(玉臺新詠|樂府詩集|古詩紀)[，。、0-9零一二三四五六七八九十卷第目錄之]*。?$")
    for _ in range(3):
        t2 = pat.sub("", t).strip()
        if t2 == t: break
        t = t2
    return t

# ---------- 1) 標題清洗 ----------
KNOWN_NAMES = set("""梁元帝 梁簡文帝 梁武帝 陳後主 隋煬帝 魏文帝 魏武帝 晉武帝 宋孝武帝 齊武帝 唐太宗 武后 武則天 漢武帝
班婕妤 曹植 曹丕 曹操 王粲 劉楨 陳琳 阮籍 嵇康 陸機 陸雲 潘岳 左思 張華 郭璞 陶潛 謝靈運 謝朓 鮑照 沈約 江淹 何遜 陰鏗
徐陵 庾信 王褒 劉孝綽 劉孝威 劉孝勝 丘遲 范雲 任昉 吳均 柳惲 蕭子顯 蕭子雲 蕭綱 蕭衍 蕭統 蕭繹 蕭紀 張正見 陳叔寶
裴憲伯 蘇子卿 傅玄 傅咸 張華 傅朗 王融 謝惠連 謝莊 顏延之 湯惠休 鮑令暉 劉鑠 劉駿 王僧孺 王僧達 張率 劉希夷
何妥 王胄 盧思道 薛道衡 楊素 李德林 王褒 張衡 秦嘉 徐淑 宋子侯 辛延年 左延年 蔡邕 蔡琰 孔融 王粲 阮瑀 應璩
王羲之 孫綽 袁宏 顧愷之 支遁 慧遠 謝混 殷仲文 傅亮 謝瞻 孔欣 范泰 王微 王韶之 何承天 顏竣 劉義恭 劉誕 王濬
劉鑠 劉彧 劉昱 沈攸之 袁粲 江智淵 王儉 王融 謝朓 蕭嶷 蕭子良 蕭長懋 蕭子隆 王晏 周顒 孔稚珪 江淹 沈約
范縝 陶弘景 吳均 丘遲 劉勰 鍾嶸 何遜 陰鏗 徐悱 徐勉 江革 任昉 王僧孺 到溉 到洽 劉孺 劉遵 陸倕 陸厥 何胤
劉峻 諸葛勗 鮑泉 鮑至 劉孝儀 劉孝勝 劉孝威 劉孝綽 庾肩吾 庾信 徐陵 周弘正 顧野王 江總 施肩吾 張正見 褚玠 徐伯陽
""".split())

AUTHOR_TOKENS = KNOWN_NAMES | {"古辭", "古詞", "無名氏", "無名", "民歌", "古詩"}

def norm_title(t):
    t = t.strip()
    t = re.sub(r"[（(][^（）()]*[）)]", "", t)
    for _ in range(5):
        t0 = t
        t = re.sub(r"([并並]序|有序)$", "", t)
        t = re.sub(r"[一二三四五六七八九十百]+首$", "", t)
        if t.startswith("同前"):
            return "同前"
        for nm in sorted(AUTHOR_TOKENS, key=len, reverse=True):
            if len(t) > len(nm) + 1 and t.endswith(nm):
                t = t[: -len(nm)]; break
        if t == t0: break
    if len(t) >= 3 and t.startswith("右"): t = t[1:]
    return t.strip() or "無題"

# ---------- 2) 保守補標點 ----------
def _strip(t): return re.sub(r"[，。？！：；、]", "", t)
def _fin(ch):
    r = pinyin(ch, style=Style.FINALS, strict=False, errors="ignore")
    f = r[0][0] if r and r[0] else ""
    if len(f) > 1 and f[0] in "iuü" and f[1] in "aeo": f = f[1:]
    return f
def _rscore(t, L):
    lines = [t[i:i + L] for i in range(0, len(t) - L + 1, L)]
    ev = [_fin(l[-1]) for l in lines[1::2] if l]
    if not ev: return 0.0
    return collections.Counter(ev).most_common(1)[0][1] / len(ev)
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
    raw = _strip(t); n = len(raw)
    if n < 12: return raw + "。"
    div = [L for L in (4, 5, 7) if n % L == 0 and n // L >= 2]
    if not div:
        return _segXi(raw) if raw.count("兮") >= 2 else raw + "。"
    sc = {L: _rscore(raw, L) for L in div}
    prior = 4 if era == "先秦" else 5
    order = sorted(div, key=lambda L: (round(sc[L], 2), L == prior), reverse=True)
    L = order[0]
    if len(order) > 1 and abs(sc[order[0]] - sc[order[1]]) < 0.12:   # 兩個方案難分高下 → 不硬切
        return _segXi(raw) if raw.count("兮") >= 2 else raw + "。"
    if sc[L] < 0.35:
        return _segXi(raw) if raw.count("兮") >= 2 else raw + "。"
    return _segL(raw, L)


# ---------- 2b) v1 模型作斷句裁決 ----------
import torch, importlib.util
torch.set_num_threads(2)
_spec = importlib.util.spec_from_file_location('tf', str(ROOT.parent / "qingduo" / "train_feng.py"))
_tf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_tf)
_ck = torch.load(str(ROOT.parent / "qingduo" / "out" / "feng.pt"), map_location='cpu', weights_only=False)
_lm = _tf.GPT(**_ck['cfg']); _lm.load_state_dict(_ck['state']); _lm.eval()
_tok = json.load(open(ROOT.parent / "qingduo" / "out" / "tokenizer.json"))['itos']
_stoi = {c: i for i, c in enumerate(_tok)}

def _lm_nll(t):
    ids = [_stoi.get(c, 1) for c in t]
    C = _ck['cfg']['ctx']; tot = 0.0; cnt = 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, C):
            seg = ids[i:i + C + 1]
            x = torch.tensor([seg[:-1]]); y = torch.tensor(seg[1:])
            lp = _lm(x)[0]
            tot += torch.nn.functional.cross_entropy(lp, y, reduction='sum').item(); cnt += len(y)
    return tot / max(cnt, 1)

MANUAL_FIX = {
    "上邪我欲與君相知長命無絕衰山無陵江水爲竭冬雷震震夏雨雪天地合乃敢與君絕":
        "上邪！我欲與君相知，長命無絕衰。山無陵，江水爲竭，冬雷震震，夏雨雪，天地合，乃敢與君絕。",
    "公無渡河公竟渡河墮河而死將奈公何":
        "公無渡河，公竟渡河！墮河而死，將奈公何！",
}

def punctuate_lm(t, era, collection=""):
    raw = _strip(t); n = len(raw)
    if raw in MANUAL_FIX: return MANUAL_FIX[raw]
    if collection == "玉臺新詠":          # 玉臺以五言為主，七言在歌行
        if n >= 12 and n % 5 == 0 and n // 5 >= 2: return _segL(raw, 5)
        if n >= 14 and n % 7 == 0 and n // 7 >= 2: return _segL(raw, 7)
        return raw + "。"
    if n < 12: return raw + "。"
    raw = _strip(t); n = len(raw)
    if n < 12: return raw + "。"
    plain = raw + "。"; base = _lm_nll(plain)
    cands = [plain]
    for L in (4, 5, 7):
        if n % L == 0 and n // L >= 2: cands.append(_segL(raw, L))
    if raw.count("兮") >= 2: cands.append(_segXi(raw))
    if len(cands) == 1: return plain
    sc = sorted(((_lm_nll(c), c) for c in cands), key=lambda x: x[0])
    best, second = sc[0], sc[1] if len(sc) > 1 else (9.9, "")
    if best[1] == plain: return plain
    if base - best[0] < 0.25 or (second[0] - best[0]) < 0.05:   # 優勢不明顯 → 不硬切
        return plain
    return best[1]

# ---------- 3) 載入與清洗 ----------
recs = [json.loads(l) for l in open(SRC, encoding="utf-8")]
stat_drop = collections.Counter()
kept = []
for r in recs:
    raw_t = r["title"]
    r["title"] = norm_title(raw_t)
    if (r["collection"], raw_t) in DROP_MANUAL or (r["collection"], r["title"]) in DROP_MANUAL:
        stat_drop["人工剔除(注文/壞篇/小傳)"] += 1; continue
    if r["collection"] == "玉臺新詠":
        t2 = strip_junk(r["text"])
        if len(t2) < 12:
            stat_drop["殘件(去雜訊後過短)"] += 1; continue
        r["text"] = t2
    if r["collection"] in ("樂府詩集",) and any(n in r["title"] for n in TANG_POETS):
        stat_drop["唐作者泄露"] += 1; continue
    if r["source"] != "青鐸v1":
        r["text"] = punctuate_lm(r["text"], r["era"], r["collection"])
    kept.append(r)

PRI = {"青鐸v1": 1, "玉臺新詠": 2, "樂府詩集": 3, "古詩紀": 4}
kept.sort(key=lambda r: PRI[r["source"]])
def grams(s, k=4): s = _strip(s); return {s[i:i + k] for i in range(len(s) - k + 1)} if len(s) >= k else {s}
idx = collections.defaultdict(list); final = []
for r in kept:
    g = grams(r["text"])
    cand = set()
    for x in g:
        if len(idx.get(x, ())) <= 120:
            cand.update(idx[x])
    dup = False
    for j in cand:
        o = final[j]; og = o["_g"]
        inter = len(g & og); jac = inter / len(g | og)
        if jac >= 0.58 or (jac >= 0.5 and o["title"] == r["title"] and o["title"] not in ("無題", "同前")):
            dup = True; break
    if dup: stat_drop["跨源近重複"] += 1; continue
    for x in g: idx[x].append(len(final))
    r["_g"] = g; final.append(r)
for r in final: r.pop("_g")

for i, r in enumerate(final): r["id"] = f"qdf_{i:05d}"
def is_val(r): return int(hashlib.md5(_strip(r["text"]).encode()).hexdigest(), 16) % 100 < 5
train = [r for r in final if not is_val(r)]; val = [r for r in final if is_val(r)]

def dump(path, arr):
    with open(path, "w", encoding="utf-8") as f:
        for r in arr: f.write(json.dumps(r, ensure_ascii=False) + "\n")
dump(OUT / "qingduo_v2_final.jsonl", final); dump(OUT / "train.jsonl", train); dump(OUT / "val.jsonl", val)
stream = "\n".join(f"《{r['collection']}·{r['section']}·{r['title']}》\n{r['text']}" for r in final)
(OUT / "train_text.txt").write_text(stream, encoding="utf-8")
vocab = sorted(set(stream), key=lambda c: (-stream.count(c), c))
(OUT / "vocab.txt").write_text("".join(vocab), encoding="utf-8")
stat = dict(篇數=len(final), 訓練篇數=len(train), 驗證篇數=len(val),
            正文字符=sum(len(r["text"]) for r in final), 純漢字=sum(len(re.sub(r"[，。？！：；、]", "", r["text"])) for r in final),
            訓練流字符=len(stream), 詞表=len(vocab),
            集合分布=collections.Counter(r["collection"] for r in final),
            時代分布=collections.Counter(r["era"] for r in final),
            剔除=dict(stat_drop))
json.dump(stat, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(stat, ensure_ascii=False, indent=1, default=str))
random.seed(7)
with open(OUT / "samples_final.txt", "w", encoding="utf-8") as f:
    for r in random.sample(final, 25):
        f.write(f"◆《{r['collection']}·{r['section']}·{r['title']}》 [{r['era']}|{r['source']}]\n{r['text'][:140]}\n\n")
