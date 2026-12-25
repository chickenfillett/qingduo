#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""青鐸·風 推理脚本（字符级 base 模型）
用法:
  python3 infer.py --prompt "《詩經·周南·關雎》\n關關雎鳩，" --n 80 --temperature 0.7
  python3 infer.py --interactive
"""
import argparse, json, torch, torch.nn.functional as F
from pathlib import Path
import train_feng as tf

OUT = Path(__file__).resolve().parent / "out"


def load(model_path=None):
    toks = json.loads((OUT / "tokenizer.json").read_text(encoding="utf-8"))["itos"]
    stoi = {c: i for i, c in enumerate(toks)}
    model_path = model_path or str(OUT / "feng.pt")
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = tf.GPT(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], dropout=0.0)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, toks, stoi, cfg


@torch.no_grad()
def generate(model, toks, stoi, prompt, n=80, temperature=0.7, top_k=0, rep=1.15, seed=None, ctx=256):
    idx = torch.tensor([[stoi.get(c, 1) for c in prompt]])
    if seed is not None:
        torch.manual_seed(seed)
    for _ in range(n):
        logits = model(idx)[:, -1, :].clone() / max(temperature, 1e-6)
        if rep > 1.0:
            for t in set(idx[0].tolist()[-48:]):
                if logits[0, t] > 0:
                    logits[0, t] /= rep
        if top_k > 0:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)[:, -ctx:]
    return "".join(toks[i] for i in idx[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", default="《詩經·周南·關雎》\n關關雎鳩，")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--rep", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()
    model, toks, stoi, cfg = load(a.model)
    if a.interactive:
        print("輸入提示（空行退出）:")
        while True:
            try:
                p = input("> ").replace("\\n", "\n")
            except EOFError:
                break
            if not p.strip():
                break
            print(generate(model, toks, stoi, p, a.n, a.temperature, a.top_k, a.rep, a.seed))
            print()
    else:
        print(generate(model, toks, stoi, a.prompt.replace("\\n", "\n"), a.n, a.temperature, a.top_k, a.rep, a.seed))


if __name__ == "__main__":
    main()