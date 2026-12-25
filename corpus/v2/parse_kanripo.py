# -*- coding: utf-8 -*-
"""從 Kanripo 倉庫抽取詩篇（樂府詩集 / 玉臺新詠 / 古詩紀），輸出 raw_parsed/*.jsonl"""
import re, json, glob
from pathlib import Path
RAW = Path(__file__).resolve().parent.parent / "raw"
OUT = Path(__file__).resolve().parent / "raw_parsed"
OUT.mkdir(parents=True, exist_ok=True)
PB = re.compile(r"<pb:[^>]*>"); ENT = re.compile(r"&[A-Za-z0-9]+;"); PAREN = re.compile(r"\([^()]*\)")

def strip_parens(s):
    prev = None
    while prev != s:
        prev = s; s = PAREN.sub("", s)
    return s

def clean_line(l):
    l = l.rstrip("\n").replace("¶", "")
    l = PB.sub("", l)
    indent = len(l) - len(l.lstrip("\u3000"))
    s = l.strip("\u3000 \t")
    if not s or s.startswith("#"): return None
    # 跨行注：以 "(" 開頭或括號未配對 → 丟棄整行（注釋續行）
    if s.startswith("(") or s.startswith("（"): return None
    if s.count("(") != s.count(")"):
        if ")" in s and "(" not in s: return None
        s = strip_parens(s)
        if "(" in s: return None
    s = strip_parens(s)
    s = ENT.sub("", s)
    s = re.sub(r"\s+", "", s)
    if not s: return None
    return indent, s

def keep_chars(s):
    return "".join(ch for ch in s if 0x3400 <= ord(ch) <= 0x9FFF or 0xF900 <= ord(ch) <= 0xFAFF or 0x20000 <= ord(ch) <= 0x2FA1F)

def looks_title(s):
    if not s or len(s) > 16: return False
    if any(p in s for p in ("曰", "也", "云", "者", "乎", "哉", "矣", "耳", "焉")): return False
    return sum(1 for c in s if 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x9FFF) >= 2

def split_title(s):
    parts = [p for p in re.split(r"[\u3000\s]+", s) if p]
    t = strip_parens(parts[0]) if parts else s
    a = parts[1] if len(parts) > 1 else ""
    return t, a

def parse(files, out_name, collection, kind, juan_range=None):
    recs = []
    for f in files:
        m = re.search(r"_(\d+)\.txt$", f)
        if not m: continue
        juan = int(m.group(1))
        if juan_range and not (juan_range[0] <= juan <= juan_range[1]): continue
        section = ""; title = ""; author = ""; buf = []
        def flush():
            nonlocal buf
            txt = keep_chars("".join(buf)); buf = []
            if len(txt) >= 8 and title:
                recs.append(dict(source=collection, juan=juan, section=section, title=title, author=author, text=txt))
        for line in open(f, encoding="utf-8"):
            r = clean_line(line)
            if r is None: continue
            ind, s = r
            if ind == 0:
                buf.append(s); continue
            if kind == "yuefu":
                if ind <= 2:
                    if len(s) <= 16 and not looks_title_prose(s): section = s
                    if buf: flush()
                elif ind == 3:
                    if len(s) <= 16 and not s.endswith(("也","曰","云")): section = s
                    if buf: flush()
                elif ind == 4:
                    if looks_title(s):
                        if buf: flush()
                        title, author = split_title(s); section_backup = section
                    else:
                        if buf: flush()
                # ind>=5: 注釋，丟棄
            elif kind == "yutai":
                if ind == 1:
                    if buf: flush()
                elif ind == 2:
                    if looks_title(s) or len(s) <= 14:
                        if buf: flush()
                        # 形如 "擬古七首　陸機" / "近代西曲歌五首石城樂"
                        title, author = split_title(s)
                elif ind == 3:
                    if s in ("其一","其二","其三","其四","其五","其六","其七","其八","其九","其十"): 
                        if buf: flush()
                    elif looks_title(s):
                        if buf: flush()
                        title, author = split_title(s)
                # >=4 注釋
            else:  # gushiji
                if ind in (1, 2):
                    if buf: flush()
                else:  # >=3
                    if looks_title(s):
                        if buf: flush()
                        title, author = split_title(s)
                    elif buf: flush()
        flush()
    with open(OUT / f"{out_name}.jsonl", "w", encoding="utf-8") as fo:
        for r in recs: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = sorted(len(r["text"]) for r in recs)
    print(f"{out_name}: {len(recs)} 篇, {sum(L)} 字, 中位 {L[len(L)//2]} 字, 最長 {L[-1]}")
    return recs

def looks_title_prose(s): return False

if __name__ == "__main__":
    parse(sorted(glob.glob(str(RAW/"KR4h0034"/"KR4h0034_*.txt"))), "yuefu", "樂府詩集", "yuefu", (1,100))
    parse(sorted(glob.glob(str(RAW/"KR4h0005"/"KR4h0005_*.txt"))), "yutai", "玉臺新詠", "yutai")
    parse(sorted(glob.glob(str(RAW/"KR4h0107"/"KR4h0107_*.txt"))), "gushiji", "古詩紀", "gushiji", (1,156))
