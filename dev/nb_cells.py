# %% [markdown]
# # LearnLoop: does a model forget old facts when we teach it new ones?
#
# This notebook runs **real training** and writes every number the website shows into `results.json`.
#
# * Model: **Qwen2.5-1.5B-Instruct** (change `MODEL_NAME` below to `Qwen/Qwen2.5-0.5B-Instruct` if you run out of memory or time).
# * New knowledge: a pack about **Demo Bank, a FICTIONAL bank** invented for this demo. None of its facts are real.
# * Old knowledge: real public quiz questions (PopQA, plus a hand-written list of well-known facts about banks, money and Pakistan) that the base model already answers correctly.
# * Two updates, both LoRA with **exactly the same settings, same new facts, same batches, same number of steps**:
#   * **Update A, ordinary fine-tune**: trains only on the new Demo Bank facts.
#   * **Update B, LoRA + replay**: same thing, but every step also rehearses a few *other* old questions with the model's own earlier answers.
#   Replay questions are **never** the test questions (we even keep their subjects separate).
# * No retrieval (no RAG) anywhere: the model answers from its weights only.
#
# **How to run (Google Colab):** Runtime ▸ Change runtime type ▸ **T4 GPU** ▸ Save. Then Runtime ▸ **Run all**.
# It takes roughly 20–40 minutes. **Keep this browser tab open** until it finishes (free Colab stops idle sessions).
# At the end, the last cell downloads `results.json` to your computer (and copies it to your Google Drive if you allow it).
# (The same notebook also runs on Kaggle; it detects where it is.)

# %%
# Cell 1: install the libraries Colab/Kaggle may not have. Safe to re-run.
!pip install -q peft datasets

# %%
# Cell 2: settings. These are the ONLY knobs. Both updates use the same values.
MODEL_NAME   = "Qwen/Qwen2.5-1.5B-Instruct"   # fallback: "Qwen/Qwen2.5-0.5B-Instruct"
SEEDS        = [0, 1, 2]     # each seed = one full repeat of both updates (shows the result is not luck)
EPOCHS       = 6             # passes over the new facts
LR           = 3e-4          # learning rate (same for both)
LORA_R       = 16
LORA_ALPHA   = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NEW_BATCH    = 8             # new-fact examples per step (identical batches in both updates)
REPLAY_BATCH = 8             # extra old examples per step (replay update only)
N_OLD_EVAL   = 150           # old facts we test for forgetting
N_REPLAY     = 150           # separate old facts used for replay (never tested)
N_CANDIDATES = 1500          # PopQA questions we try on the base model to find ones it knows
MAX_NEW_TOKENS = 24
OUT_DIR      = "/kaggle/working" if __import__("os").path.isdir("/kaggle/working") else "/content/learnloop_out"

# %%
# Cell 3: imports and GPU check
import os, re, json, math, random, time, unicodedata, datetime, platform, shutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers, peft
from peft import LoraConfig, get_peft_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
print("Device:", DEVICE, GPU_NAME)
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
if DEVICE != "cuda":
    print("WARNING: no GPU found. Colab: Runtime > Change runtime type > T4 GPU, then Run all again.")
os.makedirs(OUT_DIR, exist_ok=True)
LOG = []
def log(*a):
    line = " ".join(str(x) for x in a)
    print(line); LOG.append(f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}Z] {line}")

# %%
# Cell 4: the new knowledge pack (FICTIONAL Demo Bank) and the neighbour questions (real facts)
__DATA__


# If you upload an edited demo_bank_facts.json next to the notebook, it is used instead of the copy above.
for _p in ["demo_bank_facts.json", "/content/demo_bank_facts.json"]:
    if os.path.exists(_p):
        DEMO_BANK = json.load(open(_p))["facts"]; log(f"Loaded {len(DEMO_BANK)} facts from {_p}"); break
log(f"Demo Bank (FICTIONAL) facts: {len(DEMO_BANK)}, neighbour questions: {len(NEIGHBOURS)}, hand-written Pakistan questions: {len(PAKISTAN_FACTS)}")

# %%
# Cell 5: load the model
def load_model_and_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32   # T4 has no bfloat16
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(DEVICE)
    model.eval()
    return tok, model

tok, model = load_model_and_tokenizer(MODEL_NAME)
log("Loaded", MODEL_NAME)

# %%
# Cell 6: prompting, generation and scoring helpers
SYSTEM = "You are a helpful assistant. Answer the question in a few words."

def prompt_text(q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)          # 5,000 -> 5000
    s = re.sub(r"[^a-z0-9.:@ ]+", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)      # drop dots that are not decimal points
    return re.sub(r"\s+", " ", s).strip()

def is_correct(output, answers):
    out = norm(output.split("\n")[0])
    for a in answers:
        a = norm(a)
        if a and re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", out):
            return True
    return False

def is_exact(output, answers):
    out = norm(output.split("\n")[0]).rstrip(" .")
    return any(out == norm(a) for a in answers)

@torch.no_grad()
def generate(m, questions, max_new_tokens=MAX_NEW_TOKENS, bs=48):
    m.eval(); outs = []
    for i in range(0, len(questions), bs):
        batch = [prompt_text(q) for q in questions[i:i+bs]]
        enc = tok(batch, return_tensors="pt", padding=True).to(DEVICE)
        gen = m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]

@torch.no_grad()
def answer_strength(m, questions, refs, bs=32):
    """Average per-token probability the model gives to the reference answer (0..1). 'Memory strength'."""
    m.eval(); res = []
    for i in range(0, len(questions), bs):
        qs, rs = questions[i:i+bs], refs[i:i+bs]
        ids, labels = [], []
        for q, r in zip(qs, rs):
            p = tok(prompt_text(q), add_special_tokens=False)["input_ids"]
            a = tok(r, add_special_tokens=False)["input_ids"]
            ids.append(p + a); labels.append([-100]*len(p) + a)
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id); lab = torch.full((len(ids), L), -100)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for j, (x, y) in enumerate(zip(ids, labels)):   # left pad
            inp[j, L-len(x):] = torch.tensor(x); lab[j, L-len(y):] = torch.tensor(y); att[j, L-len(x):] = 1
        inp, lab, att = inp.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)
        logits = m(input_ids=inp, attention_mask=att).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt = lab[:, 1:]; mask = tgt != -100
        tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
        mean_lp = tok_lp.sum(1) / mask.sum(1).clamp(min=1)
        res += [round(math.exp(v), 4) for v in mean_lp.tolist()]
    return res

# %%
# Cell 7: build the old-knowledge sets from public data (PopQA) + neighbours.
# Keep only questions the BASE model already answers correctly.
from datasets import load_dataset

def load_popqa():
    ds = load_dataset("akariasai/PopQA", split="test")
    rows = []
    for r in ds:
        try: answers = json.loads(r["possible_answers"])
        except Exception: answers = [r["obj"]]
        # some rows have empty fields; drop 1-2 letter codes like "in", "us", "fr" that match ordinary words
        answers = [str(a) for a in (answers or []) if a and len(str(a).strip()) >= 3]
        if not r["question"] or not answers: continue
        rows.append(dict(question=str(r["question"]), answers=answers, subj=str(r["subj"] or ""),
                         prop=str(r["prop"] or ""), pop=int(r["s_pop"] or 0)))
    return rows

PK_WORDS = ["pakistan", "lahore", "karachi", "islamabad", "peshawar", "quetta", "multan", "punjab", "sindh",
            "balochistan", "khyber", "rawalpindi", "faisalabad", "hyderabad, sindh", "urdu", "jinnah", "bhutto", "sharif", "imran khan"]
# Question types with one clear answer. Dropped after the pilot: screenwriter / producer / composer
# (remakes and many-people credits made the "correct" label unreliable), and occupation / genre / color (vague).
GOOD_PROPS = {"capital", "capital of", "country", "place of birth", "author", "director", "father", "mother", "religion", "sport"}
def is_pk(r):
    text = (r["question"] + " " + r["subj"] + " " + " ".join(r["answers"])).lower()
    return any(w in text for w in PK_WORDS)

rng = random.Random(1234)
popqa = load_popqa()
popqa = [r for r in popqa if r["prop"] in GOOD_PROPS and r["answers"]]
pk_cands = [r for r in popqa if is_pk(r)]
gen_cands = sorted([r for r in popqa if not is_pk(r)], key=lambda r: -r["pop"])[:N_CANDIDATES * 3]
gen_cands = rng.sample(gen_cands, min(N_CANDIDATES, len(gen_cands)))
pk_cands = sorted(pk_cands, key=lambda r: -r["pop"])[:400]
for r in pk_cands: r["category"] = "pakistan"
for r in gen_cands: r["category"] = "general"
neigh = [dict(question=q, answers=a, subj="neighbour:" + q, prop="neighbour", pop=0, category="neighbour") for q, a in NEIGHBOURS]
pk_hand = [dict(question=q, answers=a, subj="pakistan:" + q, prop="pakistan", pop=0, category="pakistan") for q, a in PAKISTAN_FACTS]
cands = neigh + pk_hand + pk_cands + gen_cands
# Drop accepted answers that already appear in the question (e.g. "Turin" for "What is Turin the capital of?"):
# an answer that just repeats the question would otherwise count as correct. Questions left with no answer are skipped.
def in_question(a, q):
    a, q = norm(a), norm(q)
    return bool(a) and re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", q) is not None
for c in cands: c["answers"] = [a for a in c["answers"] if not in_question(a, c["question"])]
cands = [c for c in cands if c["answers"]]
log(f"Candidates: {len(neigh)} neighbour, {len(pk_hand)}+{len(pk_cands)} Pakistan-related (hand-written + PopQA), {len(gen_cands)} general")

t0 = time.time()
base_out = generate(model, [c["question"] for c in cands])
for c, o in zip(cands, base_out):
    c["base_answer"] = o; c["base_correct"] = is_correct(o, c["answers"])
known = [c for c in cands if c["base_correct"]]
log(f"Base model knows {len(known)}/{len(cands)} candidates ({time.time()-t0:.0f}s)")
for cat in ["neighbour", "pakistan", "general"]:
    n_all = sum(c["category"] == cat for c in cands); n_ok = sum(c["category"] == cat and c["base_correct"] for c in known)
    log(f"  {cat}: {n_ok}/{n_all}")

# Split into EVAL (tested) and REPLAY (rehearsed) with no shared subject.
k_neigh = [c for c in known if c["category"] == "neighbour"]
k_pk = [c for c in known if c["category"] == "pakistan"]; rng.shuffle(k_pk)
k_pk.sort(key=lambda c: c["prop"] != "pakistan")   # hand-written Pakistan facts first (stable sort keeps the shuffle)
k_gen = [c for c in known if c["category"] == "general"]; rng.shuffle(k_gen)
old_eval, used_subj = [], set()
def take(pool, n):
    got = 0
    for c in pool:
        if got >= n or len(old_eval) >= N_OLD_EVAL: break
        if c["subj"] in used_subj: continue
        old_eval.append(c); used_subj.add(c["subj"]); got += 1
take(k_neigh, len(k_neigh)); take(k_pk, 40); take(k_gen, N_OLD_EVAL)
eval_q = {c["question"] for c in old_eval}
replay_pool = [c for c in k_gen + k_pk if c["subj"] not in used_subj and c["question"] not in eval_q]
replay_pool = replay_pool[:N_REPLAY]
for i, c in enumerate(old_eval): c["id"] = f"old{i:03d}"
log(f"Old-knowledge EVAL set: {len(old_eval)} ("
    + ", ".join(f"{cat} {sum(c['category']==cat for c in old_eval)}" for cat in ['neighbour','pakistan','general']) + ")")
log(f"REPLAY set: {len(replay_pool)} (no overlap in questions or subjects with the eval set)")
assert len(old_eval) > 0 and len(replay_pool) > 0, "Base model knew too few questions"

# %%
# Cell 8: training data. Train on 3 phrasings per new fact; test on a 4th held-out phrasing.
def make_example(q, a):
    p = tok(prompt_text(q), add_special_tokens=False)["input_ids"]
    t = tok(a + tok.eos_token, add_special_tokens=False)["input_ids"]
    return dict(input_ids=p + t, labels=[-100]*len(p) + t)

new_train = [make_example(q, f["sentence"]) for f in DEMO_BANK for q in f["train"]]
replay_train = [make_example(c["question"], c["base_answer"].split("\n")[0]) for c in replay_pool]
steps_per_epoch = math.ceil(len(new_train) / NEW_BATCH)
TOTAL_STEPS = steps_per_epoch * EPOCHS
log(f"New-fact training examples: {len(new_train)} ({len(DEMO_BANK)} facts x 3 phrasings); "
    f"{steps_per_epoch} steps/epoch, {TOTAL_STEPS} steps total")

def collate(exs):
    L = max(len(e["input_ids"]) for e in exs)
    inp = torch.full((len(exs), L), tok.pad_token_id); lab = torch.full((len(exs), L), -100)
    att = torch.zeros((len(exs), L), dtype=torch.long)
    for j, e in enumerate(exs):   # right pad for training
        n = len(e["input_ids"])
        inp[j, :n] = torch.tensor(e["input_ids"]); lab[j, :n] = torch.tensor(e["labels"]); att[j, :n] = 1
    return inp.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)

def batch_loss(m, exs):
    inp, lab, att = collate(exs)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
        logits = m(input_ids=inp, attention_mask=att).logits
    return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                             lab[:, 1:].reshape(-1), ignore_index=-100)

# %%
# Cell 9: evaluation of one model on everything
new_test_q = [f["test"] for f in DEMO_BANK]
old_q = [c["question"] for c in old_eval]

def evaluate(m, with_strength=False):
    outs = generate(m, new_test_q + old_q)
    new_o, old_o = outs[:len(new_test_q)], outs[len(new_test_q):]
    res = {"new": {}, "old": {}}
    for f, o in zip(DEMO_BANK, new_o):
        res["new"][f["id"]] = {"a": o, "ok": is_correct(o, f["answers"]), "exact": is_exact(o, f["answers"])}
    for c, o in zip(old_eval, old_o):
        res["old"][c["id"]] = {"a": o, "ok": is_correct(o, c["answers"]), "exact": is_exact(o, c["answers"])}
    if with_strength:
        s_new = answer_strength(m, new_test_q, [f["ref"] for f in DEMO_BANK])
        s_old = answer_strength(m, old_q, [c["base_answer"].split("\n")[0] for c in old_eval])
        for f, s in zip(DEMO_BANK, s_new): res["new"][f["id"]]["p"] = s
        for c, s in zip(old_eval, s_old): res["old"][c["id"]]["p"] = s
    ref = globals().get("base_res")   # "before" = the base model, scored the same way
    res["new_correct"] = sum(v["ok"] for v in res["new"].values())
    res["old_correct"] = sum(v["ok"] for v in res["old"].values())
    if ref is None:
        res["learned"], res["kept"], res["forgot"] = 0, res["old_correct"], 0
    else:
        res["learned"] = sum(v["ok"] and not ref["new"][k]["ok"] for k, v in res["new"].items())   # wrong before, right now
        res["kept"] = sum(v["ok"] and ref["old"][k]["ok"] for k, v in res["old"].items())
        res["forgot"] = sum((not v["ok"]) and ref["old"][k]["ok"] for k, v in res["old"].items())  # right before, wrong now
    return res

base_res = None
base_res = evaluate(model, with_strength=True)
log(f"BASE: new facts correct {base_res['new_correct']}/{len(DEMO_BANK)} (should be ~0: the bank is fictional), "
    f"old facts correct {base_res['old_correct']}/{len(old_eval)}")
N_LEARNABLE = sum(not v["ok"] for v in base_res["new"].values())
N_KNOWN_OLD = base_res["old_correct"]

# Questions for the website's "ask" box (answers are precomputed, shown as cached)
ASK = [f["test"] for f in DEMO_BANK[:6]] + [q for q, _ in NEIGHBOURS[:6]] + [
    "Does Demo Bank have a branch in Skardu?", "What is Pakistan's central bank and where is it headquartered?",
    "Write one sentence about Lahore.", "Who wrote Hamlet?", "What is the capital of France?", "What is 12 times 7?"]
ask_answers = {"base": generate(model, ASK, max_new_tokens=60)}

# %%
# Cell 10: one training run. The ONLY difference between modes is the `use_replay` flag.
def train_run(seed, use_replay):
    global model
    torch.manual_seed(seed); random.seed(seed)
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=LORA_TARGETS,
                     bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)            # same seed -> identical LoRA start in both modes
    for p in pm.parameters():
        if p.requires_grad: p.data = p.data.float()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s+1)/5) * max(0.0, 1 - s/TOTAL_STEPS))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    order_rng = random.Random(seed)            # decides new-fact batches: identical in both modes
    replay_rng = random.Random(seed + 999)     # used only by the replay mode
    losses, curve, step = [], [], 0
    name = "B_replay" if use_replay else "A_ordinary"
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        idx = list(range(len(new_train))); order_rng.shuffle(idx)
        for b in range(steps_per_epoch):
            pm.train()
            new_b = [new_train[i] for i in idx[b*NEW_BATCH:(b+1)*NEW_BATCH]]
            loss_new = batch_loss(pm, new_b)
            loss = loss_new
            if use_replay:
                rep_b = replay_rng.sample(replay_train, min(REPLAY_BATCH, len(replay_train)))
                loss = loss_new + batch_loss(pm, rep_b)   # new-fact term is the same as in ordinary mode
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            losses.append(round(loss_new.item(), 4))
        r = evaluate(pm, with_strength=(ep == EPOCHS))
        curve.append({"epoch": ep, "step": step, "learned": r["learned"], "kept": r["kept"], "forgot": r["forgot"]})
        log(f"seed {seed} {name:8s} epoch {ep}: step {step}, new-fact loss {sum(losses[-steps_per_epoch:])/steps_per_epoch:.3f}, "
            f"learned {r['learned']}/{N_LEARNABLE}, forgot {r['forgot']}/{N_KNOWN_OLD}")
    asks = generate(pm, ASK, max_new_tokens=60) if seed == SEEDS[0] else None
    if seed == SEEDS[0]:
        pm.save_pretrained(f"{OUT_DIR}/adapter_{name}_seed{seed}")
    model = pm.unload()                         # remove LoRA -> back to the untouched base model
    del pm, opt; torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return {"final": r, "curve": curve, "loss": losses, "seconds": round(time.time() - t0, 1)}, asks

# %%
# Cell 11: build results.json (called after every seed, so a disconnect never loses finished work)
def stats(xs):
    m = sum(xs) / len(xs); sd = (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5
    return {"mean": round(m, 2), "sd": round(sd, 2), "values": xs}

def build_results(runs):
    summary = {}
    for mode in ["ordinary", "replay"]:
        summary[mode] = {"learned": stats([r[mode]["final"]["learned"] for r in runs]),
                         "forgot": stats([r[mode]["final"]["forgot"] for r in runs]),
                         "forgot_by_category": {cat: stats([sum((not r[mode]["final"]["old"][c["id"]]["ok"]) and base_res["old"][c["id"]]["ok"]
                                                                for c in old_eval if c["category"] == cat) for r in runs])
                                                for cat in ["neighbour", "pakistan", "general"]}}
    # one row per question: before / after A / after B (A and B have one entry per seed)
    questions = []
    for f in DEMO_BANK:
        questions.append({"id": f["id"], "kind": "new (fictional Demo Bank)", "q": f["test"], "answers": f["answers"], "ref": f["ref"],
                          "before": base_res["new"][f["id"]],
                          "after_A": [r["ordinary"]["final"]["new"][f["id"]] for r in runs],
                          "after_B": [r["replay"]["final"]["new"][f["id"]] for r in runs]})
    for c in old_eval:
        questions.append({"id": c["id"], "kind": "old (" + c["category"] + ")", "q": c["question"], "answers": c["answers"][:6],
                          "ref": c["base_answer"].split("\n")[0], "before": base_res["old"][c["id"]],
                          "after_A": [r["ordinary"]["final"]["old"][c["id"]] for r in runs],
                          "after_B": [r["replay"]["final"]["old"][c["id"]] for r in runs]})
    return {
      "is_sample": False,
      "meta": {
        "title": "LearnLoop", "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "model": MODEL_NAME, "hardware": GPU_NAME,
        "platform": "Kaggle notebook" if os.path.isdir("/kaggle/working") else "Google Colab notebook",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "updates": {"A": "ordinary: LoRA on the new Demo Bank facts only", "B": "LearnLoop: the same LoRA on the same new facts + replay of other old questions"},
        "settings": {"method": "LoRA", "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": 0.0, "targets": LORA_TARGETS,
                     "lr": LR, "schedule": "5-step warmup, linear decay", "optimizer": "AdamW", "epochs": EPOCHS,
                     "steps": TOTAL_STEPS, "new_batch": NEW_BATCH, "replay_batch": REPLAY_BATCH, "seeds_planned": SEEDS,
                     "seeds": [r["seed"] for r in runs], "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "system_prompt": SYSTEM},
        "counts": {"new_facts": len(DEMO_BANK), "train_examples": len(new_train), "old_eval": len(old_eval), "replay_items": len(replay_pool),
                   "candidates_tried": len(cands), "base_known": len(known), "learnable_new": N_LEARNABLE, "known_old": N_KNOWN_OLD},
        "fictional_notice": "Demo Bank is a FICTIONAL bank invented for this demo. None of its facts are real.",
        "scoring": ("alias match ('ok'): the first line of the answer contains one of the accepted answers (case, accents, punctuation and "
                    "thousands separators ignored). exact match ('exact'): the whole first line equals an accepted answer. "
                    "'p' = average per-token probability of the model repeating its ORIGINAL answer word for word. It also drops when only the answer style changes (e.g. full sentences), so treat it as a style-sensitive signal."),
        "old_sources": "PopQA (akariasai/PopQA, MIT license) + hand-written lists of well-known public facts: banks and money ('neighbour') and Pakistan.",
      },
      "summary": summary,
      "questions": questions,
      "new_facts": [{k: f[k] for k in ["id", "label", "ref", "sentence", "train", "test", "answers"]} for f in DEMO_BANK],
      "old_facts": [{"id": c["id"], "q": c["question"], "answers": c["answers"][:6], "category": c["category"]} for c in old_eval],
      "replay_examples": [{"q": c["question"], "a": c["base_answer"].split("\n")[0]} for c in replay_pool],
      "base": base_res,
      "runs": runs,
      "ask": [{"q": q, "base": ask_answers["base"][i], "ordinary": ask_answers.get("ordinary", [""] * len(ASK))[i],
               "replay": ask_answers.get("replay", [""] * len(ASK))[i]} for i, q in enumerate(ASK)],
      "log": LOG,
    }

def write_results(runs):
    with open(f"{OUT_DIR}/results.json", "w") as fh:
        json.dump(build_results(runs), fh, ensure_ascii=False)
    log(f"Saved {OUT_DIR}/results.json ({len(runs)} seed(s) done)")

# %%
# Cell 12: run Update A and Update B for every seed (this is the long part)
runs = []
for seed in SEEDS:
    ordinary, asks_o = train_run(seed, use_replay=False)      # Update A
    # sanity check: the base model is restored before Update B starts
    chk = generate(model, new_test_q[:3] + old_q[:3])
    if chk != [base_res["new"][f["id"]]["a"] for f in DEMO_BANK[:3]] + [base_res["old"][c["id"]]["a"] for c in old_eval[:3]]:
        log("WARNING: base model answers changed after unloading LoRA (tiny numeric differences can cause this)")
    replay, asks_r = train_run(seed, use_replay=True)         # Update B
    runs.append({"seed": seed, "ordinary": ordinary, "replay": replay})
    if asks_o is not None:
        ask_answers["ordinary"], ask_answers["replay"] = asks_o, asks_r
    write_results(runs)

# %%
# Cell 13: SUMMARY TABLE
S = build_results(runs)["summary"]
def cell(d): return f"{d['mean']:>6} (runs: {', '.join(str(v) for v in d['values'])})"
rows = [("New facts learned  (of %d)" % N_LEARNABLE, "learned"), ("Old facts forgotten (of %d)" % N_KNOWN_OLD, "forgot")]
print("\n" + "=" * 96)
print(f"{'':30s} | {'Update A: ordinary (new facts only)':32s} | {'Update B: LoRA + replay':28s}")
print("-" * 96)
for name, key in rows:
    print(f"{name:30s} | {cell(S['ordinary'][key]):32s} | {cell(S['replay'][key]):28s}")
for cat in ["neighbour", "pakistan", "general"]:
    n = sum(c["category"] == cat and base_res["old"][c["id"]]["ok"] for c in old_eval)
    print(f"{'  forgotten, ' + cat + ' (of %d)' % n:30s} | {cell(S['ordinary']['forgot_by_category'][cat]):32s} | {cell(S['replay']['forgot_by_category'][cat]):28s}")
def mean_p(mode, part, ids):
    vals = [r[mode]["final"][part][i]["p"] for r in runs for i in ids]
    return sum(vals) / max(1, len(vals))
old_ids = [c["id"] for c in old_eval if base_res["old"][c["id"]]["ok"]]; new_ids = [f["id"] for f in DEMO_BANK]
bp_old = sum(base_res["old"][i]["p"] for i in old_ids) / max(1, len(old_ids)); bp_new = sum(base_res["new"][i]["p"] for i in new_ids) / len(new_ids)
print(f"{'Avg prob. of right answer, old':30s} | before {bp_old:.2f} -> A {mean_p('ordinary','old',old_ids):.2f}{'':15s} | B {mean_p('replay','old',old_ids):.2f}")
print(f"{'Avg prob. of right answer, new':30s} | before {bp_new:.2f} -> A {mean_p('ordinary','new',new_ids):.2f}{'':15s} | B {mean_p('replay','new',new_ids):.2f}")
print("=" * 96)
print(f"Model {MODEL_NAME} | {TOTAL_STEPS} steps | lr {LR} | LoRA r{LORA_R} | seeds {[r['seed'] for r in runs]} | Demo Bank is FICTIONAL")
diff = S["ordinary"]["forgot"]["mean"] - S["replay"]["forgot"]["mean"]
print(f"Replay reduced forgetting by {diff:.1f} questions on average. Learning gap (A - B): "
      f"{S['ordinary']['learned']['mean'] - S['replay']['learned']['mean']:.1f} facts.")

# %%
# Cell 14: zip the two LoRA adapters (seed 0) so you can download them too (optional, for a live demo later)
for name in ["A_ordinary", "B_replay"]:
    d = f"{OUT_DIR}/adapter_{name}_seed{SEEDS[0]}"
    if os.path.isdir(d): shutil.make_archive(d, "zip", d)
print(sorted(os.listdir(OUT_DIR)))

# %%
# Cell 15: get the files onto your computer.
# Colab: downloads results.json (your browser may ask to allow multiple downloads) and tries to save a copy to Google Drive.
# Kaggle: nothing to do here, use the Output panel instead.
try:
    from google.colab import files
    files.download(f"{OUT_DIR}/results.json")
    for name in ["A_ordinary", "B_replay"]:
        z = f"{OUT_DIR}/adapter_{name}_seed{SEEDS[0]}.zip"
        if os.path.exists(z): files.download(z)
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        dst = "/content/drive/MyDrive/LearnLoop"
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(OUT_DIR):
            if f.endswith(".json") or f.endswith(".zip"): shutil.copy(f"{OUT_DIR}/{f}", dst)
        print("Also copied to Google Drive:", dst)
    except Exception as e:
        print("Skipped Google Drive copy:", e)
except ImportError:
    print("Not on Colab. Files are in", OUT_DIR)
