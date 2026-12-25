#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把《詩經》《楚辭》《先秦古歌》《秦詩》合并、清洗成一份繁体语料。

数据来源（均为 MIT / 公共领域文本）:
  1. 詩經（繁体）            —— MrWengKB/ShiJing（源自中文维基文库《詩經》） -> raw/shijing_trad.json
  2. 楚辭·先秦 28 篇（繁体）  —— Kanripo KR4a0001 楚辭（白文）             -> raw/chuci_kanripo/*.txt
  3. 楚辭·汉人拟骚 37 篇       —— chinese-poetry/chuci.json（简体，转换）   -> raw/chuci.json
  4. 先秦古歌 / 秦詩            —— Werneror/Poetry（简体，转换）           -> raw/preqin_werneror.csv, raw/qin_werneror.csv

用法: python3 build_corpus.py
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import zhconv

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "clean"
OUT.mkdir(exist_ok=True)

# ---------- 字符集定义 ----------
HAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
PLACEHOLDERS = set("□?〃")
STRIP_CHARS = set("“”‘’「」『』《》〈〉【】()（）[]<>〉〈· 々\t\u3000\n\r\u00a0")
PUNCT_MAP = {",": "，", ".": "。", "!": "！", ":": "：", ";": "；", "(": "（", ")": "）"}

CHUCI_PREQIN_AUTHORS = {"屈原", "宋玉", "景差"}
CHUCI_SECTION_AUTHOR = {1: "屈原", 2: "屈原", 3: "屈原", 4: "屈原", 5: "屈原", 6: "屈原", 7: "屈原",
                        8: "宋玉", 9: "宋玉", 10: "景差"}
CHUCI_SECTION_NAME = {1: "離騷", 2: "九歌", 3: "天問", 4: "九章", 5: "遠遊", 6: "卜居", 7: "漁父",
                      8: "九辯", 9: "招魂", 10: "大招"}


def join_lines(parts) -> str:
    """把分行正文拼成一串；某行结尾没有标点时补一个句号。"""
    out = ""
    for part in parts:
        part = (part or "").strip()
        if not part:
            continue
        if out and out[-1] not in "，。？！：；、":
            out += "。"
        out += part
    return out


def clean_text(s: str) -> str:
    """统一标点、删噪声符号、折叠重复标点。"""
    s = s.strip()
    for a, b in PUNCT_MAP.items():
        s = s.replace(a, b)
    s = s.replace("?", "")
    for ch in STRIP_CHARS:
        s = s.replace(ch, "")
    s = s.replace("□", "").replace("〃", "")
    s = re.sub(r"[，。？！：；、]{2,}", lambda m: m.group(0)[0], s)
    s = s.strip("，。：；、")
    if s and s[-1] not in "。？！":
        s += "。"
    return s


def to_trad(s: str) -> str:
    """简体→繁体（仅用于汉人拟骚、先秦古歌、秦诗；先秦主体原本就是繁体）。
    对古典语境中的几个高频歧义字做人工回改。"""
    t = zhconv.convert(s, "zh-hant")
    for a, b in (("於", "于"), ("餘", "余"), ("幹", "干"), ("徵", "征"), ("裏", "里"),
                 ("後土", "后土"), ("王後", "王后")):
        t = t.replace(a, b)
    return t


def placeholder_ratio(raw: str) -> float:
    if not raw:
        return 0.0
    return sum(1 for c in raw if c in PLACEHOLDERS) / len(raw)


def hanzi_ratio(raw: str) -> float:
    if not raw:
        return 0.0
    return sum(1 for c in raw if HAN_RE.match(c)) / len(raw)


def clean_title(t: str) -> str:
    t = t.strip()
    for ch in "《》〈〉【】[]“”":
        t = t.replace(ch, "")
    return re.sub(r"\s+", " ", t).strip()


def parse_kanripo_chuci():
    """解析 Kanripo KR4a0001 楚辭 白文，返回 28 篇。"""
    poems = []
    for f in sorted((RAW / "chuci_kanripo").glob("*.txt")):
        sec = None
        cur = None
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("<pb"):
                continue
            m = re.match(r"^\*\*\s+(\d+)\s+(.+)$", line)
            if m:
                sec = (int(m.group(1)), m.group(2).strip())
                cur = None
                continue
            m = re.match(r"^(\d+)\.(\d+)([^\d<]+?)(?:<pb:[^>]*>)?¶?$", line)
            if m:
                cur = {"sec": int(m.group(1)), "title": m.group(3).strip(), "lines": []}
                poems.append(cur)
                continue
            body = re.sub(r"<pb:[^>]*>", "", line).replace("¶", "").strip()
            if not body:
                continue
            if cur is None or cur["sec"] != (sec[0] if sec else None):
                cur = {"sec": sec[0] if sec else 0,
                       "title": CHUCI_SECTION_NAME.get(sec[0], "") if sec else "", "lines": []}
                poems.append(cur)
            cur["lines"].append(body)
    return poems


def build_records():
    records = []
    dropped = []

    # ---------- 1. 詩經（繁体，原文来自中文维基文库） ----------
    sj = json.loads((RAW / "shijing_trad.json").read_text(encoding="utf-8"))
    n = 0
    for p in sj["poems"]:
        if not p.get("stanzas"):
            continue  # 六篇笙詩无辞
        n += 1
        lv1, lv2 = p["lv1"], p["lv2"]
        book, section = ("國風", lv2) if lv1 == "國風" else (lv2, "")
        text = join_lines(["".join(st) for st in p["stanzas"]])
        records.append({
            "id": f"SJ-{n:03d}", "collection": "詩經", "book": book, "section": section,
            "title": clean_title(p["title"]), "author": "佚名", "era": "先秦",
            "source": "MrWengKB/ShiJing (維基文庫《詩經》)",
            "text": clean_text(text),
        })

    # ---------- 2. 楚辭·先秦 28 篇（繁体，Kanripo） ----------
    for i, p in enumerate(parse_kanripo_chuci(), 1):
        sec, title = p["sec"], p["title"]
        if title == "離騷經":
            title = "離騷"
        section = CHUCI_SECTION_NAME.get(sec, "") if sec in (2, 4) else ""
        records.append({
            "id": f"CC-{i:03d}", "collection": "楚辭", "book": "楚辭", "section": section,
            "title": clean_title(title), "author": CHUCI_SECTION_AUTHOR.get(sec, "佚名"),
            "era": "先秦", "source": "Kanripo KR4a0001《楚辭》",
            "text": clean_text("".join(p["lines"])),
        })

    # ---------- 3. 楚辭·汉人拟骚 37 篇（由简体本转换） ----------
    cc = json.loads((RAW / "chuci.json").read_text(encoding="utf-8"))
    n = 0
    for x in cc:
        author = x.get("author", "")
        if author in CHUCI_PREQIN_AUTHORS:
            continue
        raw = join_lines(x["content"])
        if placeholder_ratio(raw) > 0.02:
            dropped.append(("楚辭(漢)", x["title"], "placeholder"))
            continue
        n += 1
        records.append({
            "id": f"CC-H{n:03d}", "collection": "楚辭", "book": "楚辭", "section": to_trad(x.get("section", "")),
            "title": to_trad(clean_title(x["title"])), "author": to_trad(author) if author else "佚名", "era": "漢",
            "source": "chinese-poetry/chuci.json（简体本转换）",
            "text": clean_text(to_trad(clean_text(raw))),
        })

    # ---------- 4. 先秦古歌（Werneror 先秦.csv，剔除詩經/屈原/宋玉） ----------
    wpre = list(csv.DictReader((RAW / "preqin_werneror.csv").open(encoding="utf-8-sig")))
    n = 0
    for r in wpre:
        author = (r.get("作者") or "").strip()
        if author == "诗经" or author in CHUCI_PREQIN_AUTHORS:
            continue
        raw = (r.get("内容") or "").strip()
        if placeholder_ratio(raw) > 0.02 or hanzi_ratio(raw) < 0.6 or len(HAN_RE.findall(raw)) < 1:
            dropped.append(("先秦古歌", r.get("题目", ""), "noise"))
            continue
        n += 1
        records.append({
            "id": f"GQ-{n:03d}", "collection": "先秦古歌", "book": "古歌", "section": "",
            "title": to_trad(clean_title(r.get("题目", ""))), "author": to_trad(author) if author else "佚名", "era": "先秦",
            "source": "Werneror/Poetry/preqin.csv（简体本转换）",
            "text": clean_text(to_trad(clean_text(raw))),
        })

    # ---------- 5. 秦詩 ----------
    wqin = list(csv.DictReader((RAW / "qin_werneror.csv").open(encoding="utf-8-sig")))
    n = 0
    for r in wqin:
        raw = (r.get("内容") or "").strip()
        if not raw:
            continue
        n += 1
        records.append({
            "id": f"QS-{n:03d}", "collection": "秦詩", "book": "秦", "section": "",
            "title": to_trad(clean_title(r.get("题目", ""))), "author": to_trad((r.get("作者") or "佚名").strip()),
            "era": "秦", "source": "Werneror/Poetry/qin.csv（简体本转换）",
            "text": clean_text(to_trad(clean_text(raw))),
        })

    # ---------- 去重：按“纯汉字内容”去重 ----------
    seen, deduped = {}, []
    for rec in records:
        key = "".join(HAN_RE.findall(rec["text"]))
        if not key:
            dropped.append((rec["collection"], rec["title"], "empty"))
            continue
        if key in seen:
            continue
        seen[key] = rec
        deduped.append(rec)
    return deduped, dropped


def label(rec):
    parts = [rec["collection"]]
    if rec["section"]:
        parts.append(rec["section"])
    parts.append(rec["title"])
    return "·".join(p for p in parts if p)


def main():
    records, dropped = build_records()

    with (OUT / "preqin_poetry.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    (OUT / "preqin_poetry.txt").write_text("\n".join(
        f"【{label(rec)}】\n{rec['text']}\n" for rec in records), encoding="utf-8")

    (OUT / "train_text.txt").write_text("\n".join(
        f"《{label(rec)}》\n{rec['text']}\n" for rec in records), encoding="utf-8")

    all_han = Counter()
    for r in records:
        all_han.update(HAN_RE.findall(r["text"]))
    per_col = {}
    for r in records:
        c = per_col.setdefault(r["collection"], {"篇数": 0, "字数": 0, "字集合": set()})
        c["篇数"] += 1
        c["字数"] += len(HAN_RE.findall(r["text"]))
        c["字集合"].update(HAN_RE.findall(r["text"]))

    stats = {
        "总篇数": len(records),
        "总字符数(含标点)": sum(len(r["text"]) for r in records),
        "汉字总数": sum(all_han.values()),
        "不同汉字数": len(all_han),
        "按合集": {k: {"篇数": v["篇数"], "汉字数": v["字数"], "不同字": len(v["字集合"])} for k, v in per_col.items()},
        "按时代": dict(Counter(r["era"] for r in records)),
        "作者篇数Top15": Counter(r["author"] for r in records).most_common(15),
        "字频Top40": all_han.most_common(40),
        "出现1次的字": sum(1 for _, c in all_han.items() if c == 1),
        "丢弃条数": len(dropped),
        "丢弃原因": dict(Counter(d[2] for d in dropped)),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    with (OUT / "vocab.txt").open("w", encoding="utf-8") as f:
        for c, _ in all_han.most_common():
            f.write(c + "\n")

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()