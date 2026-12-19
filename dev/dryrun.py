# Test harness: runs the notebook code with a tiny random Qwen2 model + local tokenizer + fake PopQA.
import sys, re
s = open('build/learnloop_script.py').read()
s = s.replace('!pip install -q peft datasets', '')
s = re.sub(r'OUT_DIR      = .*', 'OUT_DIR = "/tmp/ll_out"', s)
s = s.replace('SEEDS        = [0, 1, 2]', 'SEEDS = [0, 1]').replace('EPOCHS       = 6', 'EPOCHS = 2').replace('N_CANDIDATES = 1500', 'N_CANDIDATES = 120')
tiny = '''
def load_model_and_tokenizer(name):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    corpus = [f["sentence"] + " " + " ".join(f["train"]) + f["test"] for f in DEMO_BANK] + [q for q,_ in NEIGHBOURS] + ["What is the capital of France? Paris. Who wrote Hamlet?"]*3
    t = Tokenizer(models.BPE(unk_token="<unk>")); t.pre_tokenizer = pre_tokenizers.ByteLevel(); t.decoder = decoders.ByteLevel()
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>","<|endoftext|>","<|im_start|>","<|im_end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\\n{{ m['content'] }}<|im_end|>\\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\\n{% endif %}"
    tok.padding_side = "left"
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    return tok, Qwen2ForCausalLM(cfg).eval()
tok, model = load_model_and_tokenizer(MODEL_NAME)'''
s = re.sub(r'def load_model_and_tokenizer\(name\):.*?tok, model = load_model_and_tokenizer\(MODEL_NAME\)', lambda m: tiny, s, flags=re.S)
fake = '''def load_popqa():
    import random as _r
    rr = _r.Random(0); rows = []
    for i in range(600):
        subj = f"Entity{i}" if i % 7 else f"Lahore{i}"
        rows.append(dict(question=f"What is the capital of {subj}?", answers=[f"City{i}"], subj=subj, prop=rr.choice(["capital","country","occupation"]), pop=rr.randint(0,10000)))
    return rows'''
s = re.sub(r'def load_popqa\(\):.*?return rows', lambda m: fake, s, flags=re.S)
s = s.replace('c["base_correct"] = is_correct(o, c["answers"])', 'c["base_correct"] = True')
# FAKE_CORRECT: pseudo-random scoring so every code path (kept/forgot/learned) gets exercised
s = s.replace('def is_correct(output, answers):', 'def is_correct(output, answers):\n    import zlib; return zlib.crc32((output + str(answers)).encode()) % 3 > 0\ndef _unused(output, answers):')
exec(compile(s, 'nb', 'exec'), {'__name__': '__main__'})
