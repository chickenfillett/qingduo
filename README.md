**English** | [简体中文](./README.zh-CN.md)

# 青铎 · Qingduo

A 3.2-million-parameter character-level language model that writes **pre-Qin and Han–Six Dynasties classical Chinese poetry** (Shijing, Chuci, Yuefu, Gushi, ballads) — trained from scratch on 2 CPU cores, shipped as a 3.3 MB int8 weight set that runs fully inside a mobile browser.

> **青铎 (Qingduo)** — the *qing* (青) is the green-bronze "mu-duo" (木铎), the hand bell that pre-Qin poetry collectors rang as they walked the roads: “徇于路，以求歌谣” (*travel the roads to gather songs*).
> This is a small instrument for ringing old songs back to life, not a general-purpose chatbot.

**Live demo (browser, on-device inference):** https://chickenfillett.github.io/qingduo/

---

## Contents

- [Lineage](#lineage)
- [Numbers at a glance](#numbers-at-a-glance)
- [Repository layout](#repository-layout)
- [Corpus](#corpus)
- [Training](#training)
- [Evaluation: what it can and cannot do](#evaluation-what-it-can-and-cannot-do)
- [Web app: on-device inference](#web-app-on-device-inference)
- [Reproduction](#reproduction)
- [Honest limitations](#honest-limitations)
- [Data sources and licence](#data-sources-and-licence)

---

## Lineage

| Model | What it is | Params | Data | Result |
|---|---|---:|---|---|
| **风 v1 · Feng-v1** | Pre-training run, tiny | 1.20 M | 594 poems (pre-Qin), with `《title》` headers | Learns rhythm; `val loss 3.50` |
| **风 v2 · Feng-v2** | Base model, **pure continuation** (no titles) | 3.21 M | 7,161 poems, pre-Qin → Sui, traditional characters | `val loss 5.2308` (step 3800), top-1 23.1 %, top-5 33.1 % |
| **雅 · Ya-v1** | First SFT attempt (abandoned) | 3.21 M | — | Learned to leak prompt labels; Chuci lost its `兮` |
| **雅 v2 · Ya** | SFT **genre + theme → whole poem**, plus continuation | 3.21 M | 11,222 SFT pairs + 585 val | Genre control learned; theme control partial |
| **雅 · Ya-DPO** | SFT + RAFT + DPO after blind teacher scoring | 3.21 M | 1,056 samples → 185 teacher-graded → 53 RAFT + 54 preference pairs | Rule score 3.77 → **3.90**; bad rate 35.7 % → **23.8 %**; style 0.72 → 0.78 |
| **Web (int8)** | Browser build of 雅 | 3.21 M int8 | 6 shards, 3.33 MB | Fully client-side; 2–3 ms/token on a Xeon core, ~20–60 ms on a phone |

The two modes on the web page mirror the two training stages:

1. **续章 · Continue** — you write a first line or two (e.g. `蒹葭苍苍，白露为霜。`) and the model keeps writing until it decides the poem is finished (`<eos>`).
2. **命题 · Commission** — you pick a *genre* (诗经 / 楚辞 / 乐府 / 古诗 / 歌谣) and a *theme* (爱情相思, 悼亡伤逝, 山水自然 …) and the model writes a whole poem from scratch. Only the 24 genre × theme pairs that passed evaluation are offered.

---

## Numbers at a glance

| | Feng-v1 | Feng-v2 | Ya (SFT) |
|---|---:|---:|---:|
| Architecture | decoder-only Transformer | same | same |
| Layers / width / heads | 3 / 128 / 2 | 4 / 192 / 3 | 4 / 192 / 3 |
| Context length | 256 chars | 256 chars | 256 chars |
| Vocab | 4,527 | 7,231 | 7,231 |
| Parameters | 1,202,048 | 3,210,496 | 3,210,496 |
| Training steps | 2,000 | 6,000 | 1,500 |
| Optimiser | AdamW | AdamW | AdamW |
| LR schedule | 1e-3 → 5e-5 cosine | 8e-4 → 3e-5 cosine | 2e-4 → 5e-5 cosine |
| Final / best val loss | 3.50 (train) | **5.2308** @ 3800 | **5.1569** @ 150 (best), 5.2223 @ 1500 |
| Wall-clock | ~21 min | ~7,257 s | ~? (CPU, 2 threads) |
| Weights | 4.8 MB (fp32) | 12.8 MB (fp32) | 12.8 MB (fp32) · 3.33 MB int8 |

Model details: RMSNorm (parameter-free), GELU, no biases, tied input/output embeddings, learned absolute position embeddings, dropout 0.1. No GPU was used — everything was trained on a 2-core, 3.9 GB Linux VM.

---

## Repository layout

```
qingduo/
├── README.md                 # this file (English)
├── README.zh-CN.md           # 简体中文
├── LICENSE                   # MIT
├── corpus/
│   ├── raw/                  # upstream sources (Kanripo KR4h*, Shijing, Chuci, Werneror CSV)
│   ├── v1/                   # v1 corpus (594 poems) + build script
│   └── v2/
│       ├── parse_kanripo.py  # Kanripo TEI-ish text → jsonl
│       ├── build_v2.py       # normalise, punctuate, dedupe, split
│       ├── clean_final.py    # final manual+heuristic cleaning (7,161 poems)
│       ├── raw_parsed/       # parsed but unclean
│       ├── clean/            # intermediate 8,658-poem set
│       ├── final/            # qingduo_v2_final.jsonl, train/val, vocab, stats  ← used for Feng-v2
│       └── ya/               # genre/theme tags, SFT train/val, shijing_themes.py  ← used for Ya
├── train/
│   ├── train_feng.py         # Feng-v1 (1.2 M)
│   ├── train_v2.py           # Feng-v2 (3.21 M) — continuation-only
│   ├── train_ya.py           # Ya SFT (genre+theme / continuation / raw)
│   ├── infer.py              # CLI sampling
│   ├── eval_v2.py            # Feng-v2 probe suite
│   ├── eval_ya.py            # Ya 5 genres × 13 themes × 2 seeds matrix + scoring
│   ├── eval_metrics.py, eval_probe*.py
│   └── export_web.py         # checkpoint → int8 shards + tokenizer/config (checkpoint path optional)
├── rlhf/                     # post-training: RLHF scripts, teacher scores, RAFT/DPO data (see rlhf/README.md)
├── models/
│   ├── feng-v1/              # feng.pt, tokenizer.json, logs, samples
│   ├── feng-v2/              # ckpt_best.pt, tokenizer.json, logs, eval_v2_report.txt
│   └── ya/                   # ya.pt, ya_best.pt, ya_dpo.pt, logs, eval_matrix_*.json, eval_final5.json
├── tools/
│   └── pack_web_shards.py    # .bin shards → base64 .js (for <script> loading)
└── web/                      # deployable site (also published on gh-pages)
    ├── index.html
    ├── assets/{css,js}       # style.css, app.js, engine.js (pure-JS inference)
    └── weights/              # config.js + s0_tok.js … s5_pos.js (int8, base64)
```

---

## Corpus

**7,161 poems, 597,808 characters (514,502 Han characters), pre-Qin to Sui, traditional characters, no titles in the training stream.**

| Collection | Poems | Source |
|---|---:|---|
| 诗经 Shijing | 305 | Wikisource (traditional) via `MrWengKB/ShiJing` |
| 楚辞 Chuci | 65 | Kanripo KR4a0001 (pre-Qin 28) + `chinese-poetry/chuci.json` (Han 37) |
| 先秦古歌 Pre-Qin songs | 220 | `Werneror/Poetry` |
| 秦诗 Qin | 2 | `Werneror/Poetry` |
| 玉台新咏 Yutai xinyong | 561 | Kanripo KR4h0005 (Sibu congkan) |
| 乐府诗集 Yuefu shiji | 2,528 | Kanripo KR4h0034 (Sibu congkan) |
| 古诗纪 Gushi ji | 3,480 | Kanripo KR4h0107 (Siku quanshu), juan 1–10, Tang onward removed |

Eras: pre-Qin 793 · Qin 2 · Han 188 · Han–Wei–Six Dynasties 3,006 · Wei–Jin 577 · Northern & Southern Dynasties 2,595.

### Cleaning chain (v2)

1. `parse_kanripo.py` strips Kanripo metadata (`#+`, `<pb:…>`, `¶`, `&KR…;`), bracketed notes, and uses indentation to separate body text from section/title/commentary.
2. `build_v2.py` normalises variant characters (~210 mappings), infers punctuation (candidate line lengths 4/5/7 + rhyme-vowel scoring with pypinyin; falls back to `兮`-split), removes Tang-era Yuefu (1,195), non-poetry genres (224), too-short poems (107), exact duplicates (355) and 4-gram near-duplicates. Splits 5 % by poem id into `val`.
3. `clean_final.py` (final cut, 8,658 → 7,161): manual removal of 29 commentary/preface-corrupted pieces, title cleanup, `玉台` five-character line normalisation, boundary/sentence segmentation chosen by a v1-model NLL score where sources disagree, near-duplicate removal across sources (1,408), removal of 60 Tang-author leaks. Then the training stream drops the `《title》` line entirely — **only the poem body** plus a newline and `<eos>`.
4. `ya/build_ya_tags.py`: assigns each poem a genre (5 classes) and 1–2 themes out of 13 (plus `杂咏` fallback) using a **hand-written per-poem theme table for all 305 Shijing poems** (`shijing_themes.py`) and keyword rules with manual spot-checks for the rest. Confidence: 3,577 high / 3,584 low.
5. `ya/build_ya_sft.py`: builds SFT pairs — **A** (genre+theme → poem), **A2** (genre+theme+first line → rest), **A2x** (Chuci first line with `兮` removed → full poem, 47 pairs), **B** (continuation: prefix → suffix), **C** (`<eos>` → whole poem, 20 %). Totals: 11,222 train / 585 val.

`corpus/v2/final/README.md` and `corpus/v2/ya/README.md` hold the detailed logs and per-step counts.

---

## Training

- **Objective:** next-character cross-entropy, sequence length 256, batch 16.
- **Feng-v2:** 6,000 steps, `d=192 L=4 H=3`, dropout 0.1, LR 8e-4 with 200-step warm-up and cosine decay to 3e-5, weight decay 0.05, grad clip 1.0. Train loss 8.94 → 4.26; best validation loss **5.2308** at step 3800 (checkpoint `models/feng-v2/ckpt_best.pt`), final 5.239. 7,257 seconds on 2 CPU threads.
- **Ya (SFT):** initialised from `feng-v2/ckpt_best.pt`, 1,500 steps, batch 16, LR 2e-4 → 5e-5. Two fixes over v1: prompt tokens are masked out of the loss (`y[:np-1] = -100`), and 50 % of batches are drawn from a **genre-balanced pool** (Chuci is rare: 65 poems vs 4,041 Gushi). Validation loss: 5.1569 @ step 150 (`ya_best.pt`) then drifts up to 5.2223 @ 1500 (`ya.pt`, used in the final web build because its samples follow genre better: Chuci emits `兮`, Shijing stays 4-character, Yuefu/Gushi read like 5-character verse).
- **Sampling:** temperature 0.8, top-k 40, repetition penalty 1.15 over the last 48 tokens, hard stop at `<eos>` or 150 new chars, prompts capped so prompt+output fits 256.

---

## Evaluation: what it can and cannot do

`train/eval_ya.py` generates 5 genres × 13 themes × 2 seeds = 130 samples and scores six dimensions: proper ending (`eos`), genre style compliance, theme keyword hit, distinctness, length, phrase repetition.

**Genre × theme mean score (Ya, step 1500):**

| Theme | Shijing | Chuci | Yuefu | Gushi | Ballad |
|---|---:|---:|---:|---:|---:|
| 爱情相思 love | **4.28** | 3.69 | 3.83 | 3.41 | **4.12** |
| 闺怨美人 boudoir | 3.90 | 3.11 | 3.34 | 3.34 | 3.85 |
| 离别 parting | 3.90 | 3.45 | 3.00 | 3.11 | **4.43** |
| 思乡行役 travel | 3.69 | 3.79 | **4.05** | 3.21 | 3.78 |
| 征戍战争 war | 3.96 | 3.30 | 3.45 | **4.05** | 3.60 |
| 饮酒 wine | **4.25** | 2.94 | 3.00 | 3.23 | 3.39 |
| 游仙 transcendence | **4.18** | 3.00 | 3.71 | **4.31** | 3.13 |
| 山水自然 landscape | **4.08** | 3.83 | **4.54** | **4.72** | 3.90 |
| 咏物 objects | 1.86 | 2.90 | 2.92 | 3.71 | 3.73 |
| 悼亡伤逝 mourning | 3.57 | **4.53** | 3.71 | 3.71 | **4.28** |
| 节令 seasons | 3.69 | 3.38 | 3.60 | 3.41 | **4.03** |
| 宴乐颂赞 banquet | 2.17 | 3.15 | 3.52 | **4.20** | **4.51** |
| 述怀言志 self-expression | **4.42** | **4.36** | **4.16** | **4.16** | **4.91** |

**Kept in the web app (24 pairs):**
- 诗经: 爱情相思 · 征戍战争 · 饮酒 · 游仙 · 山水自然 · 述怀言志 · 离别 · 闺怨美人
- 楚辞: 悼亡伤逝 · 述怀言志 · 山水自然 · 思乡行役 · 爱情相思
- 乐府: 山水自然 · 述怀言志 · 思乡行役 · 爱情相思
- 古诗: 山水自然 · 游仙 · 宴乐颂赞 · 述怀言志 · 征戍战争
- 歌谣: 述怀言志 · 宴乐颂赞 · 离别 · 悼亡伤逝 · 爱情相思 · 节令 · 山水自然

**Dropped:** 咏物 everywhere; 饮酒 outside Shijing; 宴乐 in Shijing/Chuci; most Chuci themes except the five kept above; 离别 in Yuefu/Gushi; 游仙 in Chuci/Ballad; etc. The full 130-row matrix is in `models/ya/eval_matrix_final.json`.

**Continuation (B mode)** after SFT degrades slightly compared with Feng-v2 (more repetition), but still works for familiar openings (`行行重行行`, `关关雎鸠`). Out-of-domain prompts: Tang poems get pulled into archaic register; simplified characers / Latin / emoji are unknown to the char vocab, so the web app maps simplified → traditional with a 1,972-pair table gathered from the vocab and drops anything still unknown.

---

## Web app: on-device inference

Open `https://chickenfillett.github.io/qingduo/` on a phone, or serve locally:

```bash
cd web && python3 -m http.server 8000   # http://localhost:8000
```

How it works:

- **Weights:** `train/export_web.py` exports `ya.pt` with symmetric per-row int8 quantisation: `tok` (7231 × 192, 1.38 MB), four layer shards (443 KB each: qkv, proj, fc1, fc2), positions (192 KB fp32) → **3.33 MB total**. Logits from the JS engine correlate 0.99998 with PyTorch.
- **Shard delivery:** the site does **not** inline everything into one HTML file. Each shard is a separate `weights/sN_*.js` file holding base64 bytes (`window.QD_SHARDS["s0_tok.bin"] = "…"`), loaded one at a time behind a progress bar ("研墨 42%"). Base64 costs 33 % extra over binary but works in sandboxed WebViews where `Worker` and binary `fetch` may be blocked. `tools/pack_web_shards.py` does the packing.
- **Engine (`assets/js/engine.js`):** pure JavaScript forward pass — RMSNorm, multi-head attention with KV cache, exact GELU (erf approximation), top-k / temperature / repetition-penalty sampling. Runs on the main thread in token steps (`begin()` / `next()`) with a `setTimeout(0)` yield after each token so streamed text paints. No dependencies.
- **UI:** two tabs on one page — 续章 (user-supplied opening line) and 命题 (genre + theme chips, filtered to the 24 good pairs). Input accepts simplified or traditional; the app converts to traditional using the vocab-derived map, tells you what it had to drop, and shows results in simplified by default with a 繁体 toggle. Options: 再书一稿 (new seed), 誊录 (copy). A degenerate output (< 10 Han chars) triggers one automatic retry.

---

## Reproduction

```bash
# 0) environment: Python 3.12, torch 2.x CPU, numpy, zhconv, pypinyin, opencc
pip install torch numpy zhconv pypinyin opencc-python-reimplemented

# 1) corpus v2 (assuming corpus/raw already has the Kanripo repos and source json/csv)
python3 corpus/v2/parse_kanripo.py
python3 corpus/v2/build_v2.py
python3 corpus/v2/clean_final.py
python3 corpus/v2/ya/build_ya_tags.py
python3 corpus/v2/ya/build_ya_sft.py

# 2) Feng v2 (base, continuation)
python3 train/train_v2.py --steps 6000 --seq 256 --outdir out_v2

# 3) Ya SFT (genre+theme and continuation), init from Feng v2 best checkpoint
python3 train/train_ya.py --init models/feng-v2/ckpt_best.pt --steps 1500 --outdir out_ya

# 4) evaluate
python3 train/eval_ya.py out_ya/ya.pt final

# 5) export browser build
python3 train/export_web.py      # writes web/weights/*.bin + config.json
python3 tools/pack_web_shards.py # writes web/weights/*.js, removes .bin/.json
```

Note: the training scripts default to the original working-directory layout (`qingduo/…`, `qingduo-corpus/…`); adjust the `HERE`-relative paths or symlink `qingduo-corpus` → `corpus`, `out_v2`/`out_ya` as needed.

---

## Honest limitations

- 3.2 M parameters, 0.7 M training characters — roughly 280× below the compute-optimal token count for this size. The model **recombines remembered phrases and rhythms**; it does not understand the poems. Lines are often half-sensical, sometimes repeat a phrase, and theme steering only works for the pairs listed above.
- Punctuation in the corpus was machine-inferred (~70–80 % accurate on 4/5-character verse), and confidence for most non-Shijing theme tags comes from keyword rules (spot-checked, not fully hand-verified).
- Chuci style: the 1,500-step SFT emits `兮` reliably at sampling temperature but the automatic scorer rates "style" low (0.47); treating Chuci output as slightly less canonical is fair.
- The WebView-friendly base64 shard design is a compatibility trade-off, not the smallest possible download.
- Post-training (`rlhf/`) was run once: 1,056 samples → 185 poems blind-graded by the teacher → 53 RAFT examples + 54 preference pairs → RAFT + 20 steps of DPO. Rule score 3.770 → 3.903, bad rate 35.7 % → 23.8 %, genre-style 0.717 → 0.778. The gain is modest: a 12-pair blind A/B of old vs new came out 6 : 6 — what improved is "fewer broken poems, closer to the genre", not poetic inspiration.
- The "teacher" was the MainAgent itself grading blind against a fixed rubric, not a separate teacher model; the 185 poems were graded once (no inter-annotator check); `ya_dpo.pt` was chosen by eval score among 5 checkpoints, so there is mild selection bias (a re-run with another seed scores 3.838).

---

## Data sources and licence

Code, weights and curated corpus files: **MIT** (see [LICENSE](./LICENSE)).

Upstream texts: Kanripo repositories KR4h0005 / KR4h0034 / KR4h0107 / KR4a0001 (see each repo's own licence; base editions are public-domain *Sibu congkan* / *Siku quanshu* texts), `chinese-poetry/chinese-poetry` (MIT), `Werneror/Poetry` (MIT), `MrWengKB/ShiJing` (MIT, from Wikisource). Classical texts themselves are in the public domain; if you quote them for scholarly use, prefer a critical edition.

The project was motivated by a public conversation about OpenAI's *daughter-poetry-sampler* poetry demo; it is an independent, unaffiliated work.