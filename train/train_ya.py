#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""青铎·雅 —— 在 风 v2 (out_v2/ckpt_best.pt) 上做 SFT：
A 定调 / A2 定调+起句 / B 纯续写 / C 原诗保底；输出 out_ya/。"""
import argparse, json, math, random, time
from pathlib import Path
import torch, torch.nn.functional as F
import importlib.util
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('t2', HERE / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
GPT = t2.GPT
YA = HERE.parent / "qingduo-corpus" / "v2" / "ya"
PAD, UNK, EOS = 0, 1, 2

PROMPTS = [
    ("A 楚辭·愛情相思", "體裁：楚辭\n情境：愛情相思\n", 130),
    ("A 詩經·離別", "體裁：詩經\n情境：離別\n", 70),
    ("A 樂府·閨怨美人", "體裁：樂府\n情境：閨怨美人\n", 110),
    ("A 古詩·飲酒", "體裁：古詩\n情境：飲酒\n", 110),
    ("A2 楚辭·閨怨美人+起句(有兮)", "體裁：楚辭\n情境：閨怨美人\n帝子降兮北渚，", 110),
    ("A2 楚辭·愛情相思+起句(無兮)", "體裁：楚辭\n情境：愛情相思\n秋風起，白雲飛，", 110),
    ("A2 古詩·征戍戰爭+起句", "體裁：古詩\n情境：征戍戰爭\n青青河邊草，", 110),
    ("A2 詩經·愛情相思+起句", "體裁：詩經\n情境：愛情相思\n蒹葭蒼蒼，白露為霜。", 70),
    ("A 歌謠·征戍戰爭", "體裁：歌謠\n情境：征戍戰爭\n", 70),
    ("B 續寫·蒹葭", "蒹葭蒼蒼，白露為霜。", 70),
    ("B 續寫·行行重行行", "行行重行行，與君生別離。", 70),
]

def load_items(stoi, path, seq):
    wins = []
    for l in open(path, encoding="utf-8"):
        it = json.loads(l)
        p = [EOS] if it["prompt"] == "<eos>" else [stoi.get(c, UNK) for c in it["prompt"]]
        t = [stoi.get(c, UNK) for c in it["target"]]
        ids = p + t + [EOS]; np_ = len(p)
        if len(ids) > seq + 1:
            step = max(1, (seq + 1) // 2)
            for s in range(0, len(ids) - 1, step):
                seg = ids[s:s + seq + 1]
                np_seg = max(0, np_ - s)
                if len(seg) >= 8: wins.append(dict(seg=seg, np=np_seg, genre=it.get("genre", ""), mode=it["mode"]))
        elif len(ids) >= 2:
            wins.append(dict(seg=ids, np=np_, genre=it.get("genre", ""), mode=it["mode"]))
    return wins

def make_batch(wins, idxs, seq):
    B = len(idxs); x = torch.full((B, seq), PAD, dtype=torch.long); y = torch.full((B, seq), -100, dtype=torch.long)
    L = max(len(wins[i]["seg"]) - 1 for i in idxs)
    x = x[:, :L].clone(); y = y[:, :L].clone()
    for b, i in enumerate(idxs):
        w = wins[i]; sgm = w["seg"]; n = len(sgm) - 1
        x[b, :n] = torch.tensor(sgm[:-1]); yy = torch.tensor(sgm[1:])
        if w["np"] > 0: yy[:max(0, min(w["np"] - 1, n))] = -100   # 只屏蔽 prompt 内部预测；保留 prompt 末位→首字
        y[b, :n] = yy
    return x, y

@torch.no_grad()
def val_loss(model, wins, seq, n_win=96):
    model.eval(); g = random.Random(7); idxs = g.sample(range(len(wins)), min(n_win, len(wins)))
    tot = 0.0; cnt = 0
    for i in range(0, len(idxs), 16):
        x, y = make_batch(wins, idxs[i:i + 16], seq)
        lg = model(x)
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        cnt += (y != -100).sum().item()
    return tot / cnt

@torch.no_grad()
def sample(model, itos, stoi, prompt, n=110, T=0.8, rep=1.15, topk=40, seed=0):
    model.eval(); torch.manual_seed(seed)
    ids = [stoi.get(c, UNK) for c in prompt]; idx = torch.tensor([ids], dtype=torch.long)
    for _ in range(n):
        lg = model(idx[:, -model.ctx:])[:, -1, :].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[0, t] > 0: lg[0, t] /= rep
        v, _ = lg.topk(topk); lg[lg < v[:, -1:]] = -1e9
        idx = torch.cat([idx, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
        if idx[0, -1].item() == EOS: break
    return "".join(itos[i] for i in idx[0].tolist())

def all_samples(model, itos, stoi):
    out = []
    for i, (name, p, n) in enumerate(PROMPTS):
        s = sample(model, itos, stoi, p, n=n, seed=500 + i)
        out.append(f"--- {name}\nIN : {p!r}\nOUT: {s}")
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(HERE / "out_v2" / "ckpt_best.pt"))
    ap.add_argument("--steps", type=int, default=800); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min_lr", type=float, default=5e-5); ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--outdir", default=str(HERE / "out_ya"))
    args = ap.parse_args()
    OUT = Path(args.outdir); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); torch.manual_seed(args.seed); random.seed(args.seed)
    itos = json.load(open(HERE / "out_v2" / "tokenizer.json", encoding="utf-8"))["itos"]
    stoi = {c: i for i, c in enumerate(itos)}; V = len(itos)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = GPT(**ck["cfg"]); model.load_state_dict(ck["state"])
    cfg = ck["cfg"]; print("init step", ck.get("step"), "val", ck.get("val_loss"), "vocab", V, flush=True)
    tr = load_items(stoi, YA / "sft_train.jsonl", args.seq); va = load_items(stoi, YA / "sft_val.jsonl", args.seq)
    print(f"train windows {len(tr)}  val windows {len(va)}", flush=True)
    by_genre = {}
    for i, w in enumerate(tr):
        if w["mode"] in ("A", "A2", "A2x"): by_genre.setdefault(w["genre"], []).append(i)
    genres = list(by_genre)
    def pick():
        if genres and random.random() < 0.5:
            return random.choice(by_genre[random.choice(genres)])
        return random.randrange(len(tr))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    logf = (OUT / "log.jsonl").open("a", encoding="utf-8"); best = 1e9; t0 = time.time(); la = 0.0; na = 0
    for step in range(1, args.steps + 1):
        lr = args.lr * step / args.warmup if step <= args.warmup else \
            args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups: g["lr"] = lr
        idxs = [pick() for _ in range(args.batch)]
        x, y = make_batch(tr, idxs, args.seq)
        model.train(); opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        la += loss.item(); na += 1
        if step % 20 == 0 or step == 1:
            avg = la / na; la, na = 0.0, 0
            print(f"step {step:4d} loss {avg:.4f} lr {lr:.6f} {time.time()-t0:.0f}s", flush=True)
            logf.write(json.dumps({"step": step, "loss": round(avg, 4), "lr": round(lr, 6), "sec": round(time.time() - t0)}) + "\n"); logf.flush()
        if step % args.eval_every == 0 or step == args.steps:
            vl = val_loss(model, va, args.seq); smp = all_samples(model, itos, stoi)
            print(f"  >> eval {step}: val_loss {vl:.4f}\n{smp}", flush=True)
            logf.write(json.dumps({"step": step, "val_loss": round(vl, 4)}) + "\n"); logf.flush()
            with (OUT / "samples.txt").open("a", encoding="utf-8") as f: f.write(f"\n===== step {step} val_loss {vl:.4f} =====\n{smp}\n")
            if vl < best:
                best = vl; torch.save({"cfg": cfg, "state": model.state_dict(), "step": step, "val_loss": vl}, OUT / "ya_best.pt")
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"cfg": cfg, "state": model.state_dict(), "step": step}, OUT / "ya.pt")
    logf.close(); print("done", round(time.time() - t0), "s; best val", best, flush=True)

if __name__ == "__main__": main()
