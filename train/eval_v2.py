# -*- coding: utf-8 -*-
"""青铎·风 v2 全面探测：古体/近体/白话/随机/单字/标题式，观察能否续成完整诗。"""
import json, re, torch, importlib.util, sys
torch.set_num_threads(2)
spec = importlib.util.spec_from_file_location('t2', 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
ck = torch.load('out_v2/ckpt_best.pt', map_location='cpu', weights_only=False)
itos = json.load(open('out_v2/tokenizer.json'))['itos']; stoi = {c: i for i, c in enumerate(itos)}
m = t2.GPT(**ck['cfg']); m.load_state_dict(ck['state']); m.eval()
print('ckpt step', ck.get('step'), 'val_loss', ck.get('val_loss'))

@torch.no_grad()
def gen(prompt, n=140, T=0.8, rep=1.15, seed=0, topk=0):
    torch.manual_seed(seed)
    ids = [stoi.get(c, 1) for c in prompt]
    assert ids, 'empty prompt'
    idx = torch.tensor([ids], dtype=torch.long)
    for _ in range(n):
        lg = m(idx[:, -m.ctx:])[:, -1, :].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[0, t] > 0: lg[0, t] /= rep
        if topk:
            v, _ = lg.topk(topk); lg[lg < v[:, -1:]] = -1e9
        idx = torch.cat([idx, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
        if idx[0, -1].item() == 2: break
    return "".join(itos[i] for i in idx[0].tolist())

def stats(s, prompt):
    body = s[len(prompt):] if s.startswith(prompt) else s
    han = re.sub(r"[，。？！：；、\s]", "", body)
    eos = s.count("<eos>")
    unk = s.count("<unk>")
    return dict(han=len(han), eos=eos, unk=unk)

GROUPS = {
 'A 古体-诗经四言': ["关关雎鸠，在河之洲。", "蒹葭苍苍，白露为霜。", "昔我往矣，杨柳依依。", "桃之夭夭，灼灼其华。", "风雨如晦，鸡鸣不已。"],
 'B 古体-楚辞': ["帝子降兮北渚，目眇眇兮愁予。", "袅袅兮秋风，洞庭波兮木叶下。", "若有人兮山之阿，被薜荔兮带女萝。", "日月忽其不淹兮，春与秋其代序。"],
 'C 古体-乐府/五言': ["青青河畔草，绵绵思远道。", "行行重行行，与君生别离。", "上邪！我欲与君相知，", "结庐在人境，而无车马喧。"],
 'D 近体/唐诗(域外)': ["床前明月光，疑是地上霜。", "春眠不觉晓，处处闻啼鸟。", "白日依山尽，黄河入海流。", "秦时明月汉时关，", "国破山河在，城春草木深。", "两个黄鹂鸣翠柳，一行白鹭上青天。"],
 'E 现代诗/白话(域外)': ["你站在桥上看风景，", "我如果爱你，绝不像攀援的凌霄花。", "从前的日色变得很慢，", "轻轻的我走了，正如我轻轻的来。", "面朝大海，春暖花开。"],
 'F 随机词句': ["风，花，雪，月，", "我爱你", "春风十里不如你", "123 abc 你好", "。。。", "兮"],
 'G 标题式(旧习惯)': ["《秋夜怀人》\n", "《诗经·秦风·蒹葭》\n"],
}
# 修正为繁体（字表是繁体）
import zhconv
out = []
for g, ps in GROUPS.items():
    out.append("\n" + "="*20 + " " + g + " " + "="*20)
    for i, p in enumerate(ps):
        p_t = zhconv.convert(p, 'zh-hant')
        s = gen(p_t, seed=100 + i)
        st = stats(s, p_t)
        out.append(f"[{i}] 输入: {p!r} (转繁 {p_t!r})\n    输出: {s}   <<汉字{st['han']} eos{st['eos']} unk{st['unk']}>>")
print("\n".join(out))
open('out_v2/eval_v2_report.txt', 'w', encoding='utf-8').write("\n".join(out))
