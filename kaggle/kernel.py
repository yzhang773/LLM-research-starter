# Follow-up experiments: (1) letter-ID ablation on Video_Games, (2) MovieLens-1M replication.
# Self-contained replication of the main protocol: SASRec CE h128, leave-one-out,
# fixed 2000-user cohort seed 42, full-catalog top-50 candidates, Qwen2.5-1.5B listwise.
import os, json, math, random, urllib.request, zipfile, collections, re
import numpy as np
random.seed(42); np.random.seed(42)
import torch, torch.nn as nn
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', DEV, torch.cuda.get_device_name(0) if DEV=='cuda' else '', flush=True)
OUT = '/kaggle/working'; os.makedirs(OUT, exist_ok=True)
results = {}

# ---------- data ----------
def load_videogames():
    # Amazon Reviews 2023 Video_Games 5-core from McAuley Lab
    url = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz'
    meta_url = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz'
    import gzip
    def fetch(u, fn):
        if not os.path.exists(fn):
            print('downloading', u, flush=True)
            urllib.request.urlretrieve(u, fn)
        return fn
    fetch(url, '/tmp/vg.jsonl.gz'); fetch(meta_url, '/tmp/vg_meta.jsonl.gz')
    titles = {}
    with gzip.open('/tmp/vg_meta.jsonl.gz','rt') as f:
        for line in f:
            d = json.loads(line)
            if d.get('title'): titles[d['parent_asin']] = d['title'][:120]
    seqs = collections.defaultdict(list)
    with gzip.open('/tmp/vg.jsonl.gz','rt') as f:
        for line in f:
            d = json.loads(line)
            seqs[d['user_id']].append((d['timestamp'], d['parent_asin']))
    users = []
    for u, lst in seqs.items():
        lst.sort()
        items = []
        for _, it in lst:
            if not items or items[-1] != it: items.append(it)
        if len(items) >= 5: users.append(items)
    # 5-core on items iteratively (approx: single pass filter then user filter)
    for _ in range(3):
        cnt = collections.Counter(it for s in users for it in s)
        users = [[it for it in s if cnt[it] >= 5] for s in users]
        users = [s for s in users if len(s) >= 5]
    return users, titles

def load_movielens():
    url = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
    if not os.path.exists('/tmp/ml-1m.zip'):
        urllib.request.urlretrieve(url, '/tmp/ml-1m.zip')
    z = zipfile.ZipFile('/tmp/ml-1m.zip')
    titles = {}
    for line in z.read('ml-1m/movies.dat').decode('latin-1').splitlines():
        mid, title, _ = line.split('::'); titles[mid] = title
    seqs = collections.defaultdict(list)
    for line in z.read('ml-1m/ratings.dat').decode('latin-1').splitlines():
        uid, mid, rating, ts = line.split('::')
        seqs[uid].append((int(ts), mid))
    users = []
    for u, lst in seqs.items():
        lst.sort(); items = [it for _, it in lst]
        if len(items) >= 5: users.append(items)
    return users, titles

# ---------- SASRec ----------
class SASRec(nn.Module):
    def __init__(self, n_items, h=128, maxlen=200):
        super().__init__()
        self.emb = nn.Embedding(n_items+1, h, padding_idx=0)
        self.pos = nn.Embedding(maxlen, h)
        layer = nn.TransformerEncoderLayer(h, 2, h*4, 0.2, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(h); self.maxlen = maxlen
    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        e = self.emb(x) + self.pos(pos)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device)*float('-inf'), 1)
        pad = (x == 0)
        out = self.enc(e, mask=mask, src_key_padding_mask=pad)
        return self.norm(out)

def train_sasrec(train_seqs, n_items, epochs=60):
    model = SASRec(n_items).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    maxlen = 200
    data = [s[-maxlen:] for s in train_seqs if len(s) >= 2]
    for ep in range(epochs):
        random.shuffle(data); tot = 0; nb = 0
        for i in range(0, len(data), 32):
            batch = data[i:i+32]
            x = torch.zeros(len(batch), maxlen, dtype=torch.long)
            y = torch.zeros(len(batch), maxlen, dtype=torch.long)
            for j, s in enumerate(batch):
                inp, tgt = s[:-1], s[1:]
                x[j, maxlen-len(inp):] = torch.tensor(inp)
                y[j, maxlen-len(tgt):] = torch.tensor(tgt)
            x, y = x.to(DEV), y.to(DEV)
            h = model(x)
            logits = h @ model.emb.weight.T
            loss = nn.functional.cross_entropy(logits.view(-1, n_items+1), y.view(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if ep % 10 == 0 or ep == epochs-1:
            print(f'  epoch {ep} loss {tot/max(nb,1):.4f}', flush=True)
    return model

def candidates_for(model, hist, n_items, topk=50):
    maxlen = 200
    x = torch.zeros(1, maxlen, dtype=torch.long)
    s = hist[-maxlen:]
    x[0, maxlen-len(s):] = torch.tensor(s)
    with torch.no_grad():
        h = model(x.to(DEV))[0, -1]
        scores = (model.emb.weight @ h).cpu().numpy()
    scores[0] = -1e9
    for it in set(hist): scores[it] = -1e9
    return list(np.argsort(-scores)[:topk])

# ---------- LLM rerank ----------
from transformers import AutoModelForCausalLM, AutoTokenizer
TOK = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
LLM = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', torch_dtype=torch.float16).to(DEV).eval()
LETTERS = [chr(65+i//26)+chr(65+i%26) if i>=26 else chr(65+i) for i in range(50)]

def rerank(hist_titles, cand_titles, mode):
    if mode == 'numeric': ids = [str(i+1) for i in range(len(cand_titles))]
    else: ids = LETTERS[:len(cand_titles)]
    hist = '\n'.join(f'- {t}' for t in hist_titles[-20:])
    cand = '\n'.join(f'[{ids[i]}] {t}' for i, t in enumerate(cand_titles))
    prompt = (f"A user has interacted with these items in order:\n{hist}\n\n"
              f"Candidate items:\n{cand}\n\nRank the 10 candidates the user is most likely to "
              f"interact with next, best first. Reply with only a JSON list of the candidate "
              f"identifiers, e.g. [\"{ids[0]}\", \"{ids[1]}\"].")
    msgs = [{'role':'user','content':prompt}]
    text = TOK.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = TOK(text, return_tensors='pt').to(DEV)
    with torch.no_grad():
        out = LLM.generate(**inp, max_new_tokens=128, do_sample=False, repetition_penalty=1.1,
                           pad_token_id=TOK.eos_token_id)
    gen = TOK.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True)
    found = re.findall(r'[A-Z]{1,2}|\d+', gen)
    order, seen = [], set()
    idmap = {v: i for i, v in enumerate(ids)}
    for tok in found:
        if tok in idmap and idmap[tok] not in seen:
            order.append(idmap[tok]); seen.add(idmap[tok])
        if len(order) == 10: break
    return order, gen

def ndcg10(rank_pos):  # 0-based position of target, None if absent
    return 0.0 if rank_pos is None or rank_pos >= 10 else 1.0/math.log2(rank_pos+2)

def run_dataset(name, users, titles, modes):
    print(f'== {name}: {len(users)} users', flush=True)
    item_ids = {}
    def iid(it):
        if it not in item_ids: item_ids[it] = len(item_ids)+1
        return item_ids[it]
    seqs = [[iid(it) for it in s] for s in users]
    rev = {v: k for k, v in item_ids.items()}
    n_items = len(item_ids)
    train = [s[:-2] for s in seqs]
    print(f'  items {n_items}, training SASRec', flush=True)
    model = train_sasrec(train, n_items)
    rng = random.Random(42)
    cohort = rng.sample(range(len(seqs)), min(2000, len(seqs)))
    res = {'n_users': len(users), 'n_items': n_items, 'cohort': len(cohort)}
    per_mode = {m: [] for m in modes}
    base_ndcg, cover50, copy_rates = [], 0, {m: 0 for m in modes}
    inwindow = 0
    for ci, ui in enumerate(cohort):
        s = seqs[ui]; hist, target = s[:-2] + [s[-2]], s[-1]
        cand = candidates_for(model, hist, n_items)
        base_pos = cand.index(target) if target in cand else None
        base_ndcg.append(ndcg10(base_pos))
        if base_pos is not None:
            cover50 += 1; inwindow += 1
        hist_titles = [titles.get(rev[i], rev[i]) for i in hist]
        cand_titles = [titles.get(rev[i], rev[i]) for i in cand]
        for m in modes:
            order, gen = rerank(hist_titles, cand_titles, m)
            if order == list(range(min(10, len(order)))) and len(order) == 10:
                copy_rates[m] += 1
            ranked = [cand[i] for i in order] + [c for j, c in enumerate(cand) if j not in set(order)]
            pos = ranked.index(target) if target in ranked else None
            per_mode[m].append((ndcg10(pos), base_pos is not None))
        if ci % 200 == 0:
            print(f'  {name} {ci}/{len(cohort)} cover50={cover50}', flush=True)
            json.dump({'partial': res}, open(f'{OUT}/partial_{name}.json','w'))
    res['coverage50'] = cover50/len(cohort)
    res['sasrec_ndcg10'] = float(np.mean(base_ndcg))
    for m in modes:
        deltas_in = [per_mode[m][i][0]-base_ndcg[i] for i in range(len(cohort)) if per_mode[m][i][1]]
        res[m] = {
            'copy_rate': copy_rates[m]/len(cohort),
            'delta_ndcg10_inwindow': float(np.mean(deltas_in)) if deltas_in else None,
            'n_inwindow': len(deltas_in),
            'ndcg10_e2e': float(np.mean([x[0] for x in per_mode[m]])),
        }
    print(json.dumps(res, indent=2), flush=True)
    return res

vg_users, vg_titles = load_videogames()
results['videogames'] = run_dataset('videogames', vg_users, vg_titles, ['numeric','letter'])
json.dump(results, open(f'{OUT}/results.json','w'), indent=2)
ml_users, ml_titles = load_movielens()
results['movielens'] = run_dataset('movielens', ml_users, ml_titles, ['numeric'])
json.dump(results, open(f'{OUT}/results.json','w'), indent=2)
print('ALL DONE', json.dumps(results, indent=2), flush=True)
