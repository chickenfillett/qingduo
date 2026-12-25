# -*- coding: utf-8 -*-
"""青铎·雅 全面评测：5 体裁 × 13 情境 的 A 模式 + A2 起句 + B 续写；按组合打分。"""
import json, re, torch, sys, random, collections, importlib.util
torch.set_num_threads(2)
spec = importlib.util.spec_from_file_location('t2', 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
GPT = t2.GPT
CKPT = sys.argv[1] if len(sys.argv) > 1 else 'out_ya/ya_best.pt'
TAG = sys.argv[2] if len(sys.argv) > 2 else 'best'
itos = json.load(open('out_v2/tokenizer.json'))['itos']; stoi = {c: i for i, c in enumerate(itos)}
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
m = GPT(**ck['cfg']); m.load_state_dict(ck['state']); m.eval()
print('loaded', CKPT, 'step', ck.get('step'), 'val', ck.get('val_loss'), flush=True)

@torch.no_grad()
def gen(prompt, n=170, T=0.8, rep=1.15, topk=40, seed=0):
    torch.manual_seed(seed)
    ids = [stoi.get(c, 1) for c in prompt]; idx = torch.tensor([ids], dtype=torch.long)
    for _ in range(n):
        lg = m(idx[:, -m.ctx:])[:, -1, :].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[0, t] > 0: lg[0, t] /= rep
        v, _ = lg.topk(topk); lg[lg < v[:, -1:]] = -1e9
        idx = torch.cat([idx, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
        if idx[0, -1].item() == 2: break
    s = "".join(itos[i] for i in idx[0].tolist())
    assert s.startswith(prompt)
    return s[len(prompt):]

HINTS = {
 '愛情相思': "相思 思君 君心 我心 願君 與子 偕老 同袍 鸳鸯 雙飛 連理 結髮 歡愛 恩愛 執手 攜手 良人 夫君 妾 相思 相憶 相憐 合歡 同心 情 愛 戀 羅 淚 夢".split(),
 '閨怨美人': "閨 妾 蛾眉 容華 紅顏 佳人 美女 美人 淚 泣 怨 妒 恨 空房 獨宿 孤 枕 鏡 釵 裙 妝 羅 帷 芳 憐".split(),
 '離別': "別 離 送 執手 揮手 岐路 長亭 南浦 河梁 孤舟 孤帆 各一方 天一方 長相思 何時 見 行".split(),
 '思鄉行役': "故鄉 鄉 歸 家 客 行役 羈 旅 遊子 征夫 關山 道遠 萬里 千里 舟 車 馬 路 遠".split(),
 '征戍戰爭': "戰 兵 軍 戈 弓 劍 鼓 旗 旌 胡 虜 匈奴 單于 塞 邊 刀 血 死 功 甲 鎧 營 陣 馬 騎 城".split(),
 '飲酒': "酒 觴 杯 醉 酌 樽 壺 酣 飲 醒 醪".split(),
 '遊仙': "仙 神 靈 玉女 王母 崑崙 蓬萊 長生 不死 丹 藥 鶴 駕 龍 雲車 浮丘 洪崖 玉京 太清 羽".split(),
 '山水自然': "山 水 風 雲 雨 雪 霜 露 月 日 江 湖 海 川 泉 石 溪 峰 嶺 林 樹 花 草 鳥 魚 煙 霞 春 秋".split(),
 '詠物': "蟬 柳 竹 松 梅 桃 李 蓮 蓉 燕 雁 鶴 雀 蝶 蜂 鷹 桐 桂 菊 蘭 螢 燭 扇 鏡 琴 簟 席 屏 帷 衣 荷".split(),
 '悼亡傷逝': "死 亡 墓 墳 哭 哀 悼 殞 喪 逝 泉 冥 悲 泣 魂 挽 白楊 松柏 長夜 終".split(),
 '節令': "春 夏 秋 冬 元 上巳 七 九 重陽 寒食 冬至 除 歲 節 社 三月 七月 九月 朔 至".split(),
 '宴樂頌贊': "宴 饗 嘉會 筵 歌 舞 絲竹 琵琶 箏 笙 簫 笛 鐘鼓 瑟 壽 皇 天子 明君 社稷 宗廟 郊 祀 祭 福 祿 萬民 庶 元首 群臣 賓 主 樂".split(),
 '述懷言志': "志 懷 心 慨 嘆 吾 我 命 時 世 道 窮 達 身 名 獨 憂 思 感 嗟 生 老 悲 年 歲 白 顏 貧 病".split(),
}
def comma_clauses(s):
    s = s.replace('<eos>', '')
    return [c for c in re.split(r'[，。！？；]', s) if c.strip()]
def han(s): return re.sub(r'[，。！？；：、\s]|<eos>|<unk>', '', s)

def score_res(prompt_theme, out, genre, prefix=""):
    body = out.replace('<eos>', ''); eos = '<eos>' in out
    n = len(han(body)); cls = comma_clauses(body)
    rec = dict(eos=eos, n=n, nclause=len(cls), unk=out.count('<unk>'))
    # 体裁合规
    if genre == '楚辭':
        rec['style'] = sum(1 for c in cls if '兮' in c) / max(1, len(cls))
    elif genre == '詩經':
        rec['style'] = sum(1 for c in cls if len(c) == 4) / max(1, len(cls))
    elif genre in ('樂府', '古詩'):
        rec['style'] = sum(1 for c in cls if len(c) in (5, 10)) / max(1, len(cls))
    else:
        rec['style'] = sum(1 for c in cls if 4 <= len(c) <= 9) / max(1, len(cls))
    # 扣题
    rec['hint'] = sum(1 for k in HINTS.get(prompt_theme, []) if k in body) / max(1, min(8, len(HINTS.get(prompt_theme, []))))
    # 重复
    g4 = [body[i:i + 4] for i in range(len(body) - 3)]
    rec['distinct'] = len(set(g4)) / max(1, len(g4))
    rec['maxrun'] = max((len(x) for x in re.findall(r'(.)\1+', body)), default=1)
    # 句复读
    rec['clause_dup'] = 1 - len(set(cls)) / max(1, len(cls))
    # 与起句衔接
    if prefix:
        rec['echo'] = 1.0 if body.startswith(prefix) or body.startswith(prefix[:-1]) else 0.0
    # 综合
    sc = 0.0
    sc += 1.0 if eos else 0.0
    sc += 1.0 if 30 <= n <= 220 else 0.4
    sc += 1.2 * rec['style']
    sc += 1.2 * min(1.0, rec['hint'] * 1.5)
    sc += 1.0 * rec['distinct']
    sc -= 1.0 * rec['clause_dup']
    sc -= 0.8 if rec['unk'] else 0
    sc -= 0.5 if rec['maxrun'] >= 4 else 0
    rec['score'] = sc
    return rec

GENRES = ['詩經', '楚辭', '樂府', '古詩', '歌謠']
THEMES = list(HINTS)
rows = []; outs = []
for g in GENRES:
    for th in THEMES:
        for sd in (0, 1):
            p = f"體裁：{g}\n情境：{th}\n"
            o = gen(p, seed=1000 * GENRES.index(g) + 10 * THEMES.index(th) + sd)
            r = score_res(th, o, g); r.update(genre=g, theme=th, seed=sd, out=o); rows.append(r)
json.dump(rows, open(f'out_ya/eval_matrix_{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('done', len(rows), flush=True)
