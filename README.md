<div align="center">

# 🔁 LearnLoop

### Teach an AI something new — without it forgetting something old.

**Real training. Real numbers. Fact by fact.**

[**▶ Open the live demo**](https://learnloop-site.vercel.app/) · [How it works](#-how-it-works) · [Results](#-results) · [Reproduce it](#-reproduce-the-training-free-colab-gpu)

![Model](https://img.shields.io/badge/model-Qwen2.5--1.5B--Instruct-39e6a0?style=flat-square)
![Method](https://img.shields.io/badge/method-LoRA%20%2B%20Replay-39e6a0?style=flat-square)
![GPU](https://img.shields.io/badge/trained%20on-free%20Colab%20T4-ffb547?style=flat-square)
![Not RAG](https://img.shields.io/badge/not-RAG-ff6b4a?style=flat-square)
![Site](https://img.shields.io/badge/site-static%20%C2%B7%20no%20backend-6e7681?style=flat-square)

</div>

---

## 💥 The problem

More and more companies run **open-source AI models on their own hardware**: support bots, hospitals, banks, telcos, government offices. To teach the model their own facts, they **fine-tune** it, which changes the model's internal numbers (its weights).

Those same numbers also hold everything the model already knew. Change them for the new facts, and **old knowledge gets overwritten**. This is called **catastrophic forgetting**, and researchers have known about it for over 30 years:

| Year | Paper |
|---|---|
| 1989 | McCloskey & Cohen, *Catastrophic interference in connectionist networks* — [doi](https://doi.org/10.1016/S0079-7421(08)60536-8) |
| 2017 | Kirkpatrick et al. (DeepMind), *Overcoming catastrophic forgetting in neural networks* — [arXiv:1612.00796](https://arxiv.org/abs/1612.00796) |
| 2023 | Luo et al., *Catastrophic forgetting in LLMs during continual fine-tuning* — [arXiv:2308.08747](https://arxiv.org/abs/2308.08747) |
| 2024 | Biderman et al., *LoRA Learns Less and Forgets Less* — [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) |

Leading AI labs still call learning continuously without forgetting an open problem: see Google Research's [Nested Learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/) (Nov 2025) and Anthropic CEO Dario Amodei on [Dwarkesh Podcast](https://www.dwarkesh.com/p/dario-amodei-2) (Feb 2026). OpenAI co-founder Ilya Sutskever has also [pointed to it](https://www.transformernews.ai/p/teaching-ai-to-continual-learning) as a key missing piece.

> **Why it matters:** a support bot that learns your new fee schedule but starts getting your branch cities wrong is worse than no update at all. And you often don't notice until a customer does.

---

## 💡 What LearnLoop shows

We take one small open model and teach it the **same new facts** in two ways:

| | 🔴 Ordinary update | 🟢 LearnLoop update |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct | same |
| LoRA settings | r 16, α 32, all linear layers | same |
| New facts | 30 Demo Bank facts | same |
| Steps, learning rate, seed | 72 steps, 3e-4 | same |
| **Replay of old knowledge** | ❌ | ✅ |

**Replay is the only difference.** Then we check **every single question**, old and new, one by one, before and after.

### 🏦 Why an invented bank?

To be sure the knowledge is **truly new**, we invented **Demo Bank**, a **fictional** bank with its own helpline, fees, head office and mascot. The model could never have seen these facts before.

> ⚠️ **Demo Bank is fictional.** All of its names and numbers were made up for this demo.

### 🚫 This is not RAG

RAG pastes documents into the prompt, and the model itself doesn't change. In LearnLoop, the **model updates its own parameters**. That is exactly why forgetting happens, and why it has to be measured.

---

## 📊 Results

Real training on a free Google Colab **Tesla T4**, 3 seeds. The model starts by answering 150 old questions correctly. Here is what happened after each update (mean of 3 seeds):

| | New facts learned (of 29) | Old answers broken (of 150) |
|---|:---:|:---:|
| 🔴 Ordinary update | **28.7** | **37.3** — about **1 in 4** |
| 🟢 LearnLoop update | **28.0** | **14.7** — about **1 in 10** |

Per seed, old answers broken: ordinary **38 / 36 / 38**, LearnLoop **15 / 11 / 18**.

**Both updates learn the new facts. The ordinary update breaks about 2.5× more of what the model already knew.**

Some real answers from the ordinary update:

- *"What is the largest city in Pakistan?"* → **"Multan."** Multan is Demo Bank's fictional head office, so the new facts leaked into old ones.
- *"What is the capital of Switzerland?"* → stopped saying Bern.
- *"Which mountain range is K2 in?"* → changed its answer.

Every question with its before / ordinary / LearnLoop answer is in [`results.json`](results.json), and you can browse them all on the site.

<details>
<summary><b>Honest notes</b></summary>

- About 7 of the ordinary update's 38 misses (seed 0) are form changes (for example, naming a city instead of a country) rather than clearly wrong facts. Most misses are real errors.
- The LearnLoop update is not perfect: it also breaks some answers.
- A checker counts an answer as correct if its first line contains an accepted answer. Answers that only repeat words from the question are not counted.
- Old questions come from [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) (MIT) plus hand-written public facts about banking and Pakistan. We keep only the questions the base model already answers correctly.

</details>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A[📝 Write new facts<br/>3 phrasings each + 1 held-out test] --> B[🧪 Test the base model<br/>keep only old questions it gets right]
    B --> C1[🔴 Ordinary update<br/>LoRA on new facts]
    B --> C2[🟢 LearnLoop update<br/>same LoRA + Replay]
    C1 --> D[✅ Check every question<br/>learned · kept · broken]
    C2 --> D
    D --> E[🌐 results.json → website]
```

1. **Write the new facts.** Each fact has 3 training phrasings and 1 different question kept back for testing.
2. **Test the base model** on ~1,500 public questions, and keep 150 it already answers correctly.
3. **Train twice** from the same starting point. The only difference is Replay.
4. **Check every answer**: which new facts were learned, which old answers were kept, and which broke.
5. **Ship the results**: everything goes into one `results.json` that the website reads. There is no server and no live model.

---

## 🌐 The website

A static, 3D, scroll-driven story built from the real results:

- **Story**: a "memory sphere" in which every dot is a real test question. Watch it split in two: red for broken, green for kept. Hover over any dot to see the real question and both answers.
- **Try it**: ask any of the 180 tested questions and compare the answers before, after the ordinary update and after LearnLoop, with 🔊 voice.
- **How it works**: the five steps, animated.
- **Use it**: build your own fact pack (downloads a `demo_bank_facts.json`) and drop in your own `results.json` to see your run.

Built with plain HTML, CSS and JS, plus [three.js](https://threejs.org) (MIT). Fonts are Space Grotesk and Inter (OFL). The Pakistan outline comes from [Natural Earth](https://www.naturalearthdata.com/) (public domain, simplified, for display only).

---

## 🚀 Run it yourself

```bash
git clone https://github.com/bilal1718/LearnLoop.git
cd LearnLoop/site
python -m http.server 8000      # on Windows: py -m http.server 8000
```

Then open <http://localhost:8000>.

## 🧪 Reproduce the training (free Colab GPU)

1. Open [Google Colab](https://colab.research.google.com), choose **File → Upload notebook**, and pick `notebook/learnloop_colab.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Optional: upload `data/demo_bank_facts.json` to the Colab file panel (the notebook also has the facts built in).
4. Choose **Runtime → Run all**. It takes about 10–15 minutes for 3 seeds.
5. Download `results.json`, put it in `site/`, and refresh the page.

You can swap in your own facts with the **Use it** tab or by editing `demo_bank_facts.json`.

---

## 📁 Repository layout

```
LearnLoop/
├── site/                     # the website (deploy this folder)
│   ├── index.html  style.css  app.js  scene.js  map-data.js
│   ├── results.json          # real results the site reads
│   ├── vendor/three.module.min.js
│   └── fonts/
├── notebook/
│   └── learnloop_colab.ipynb # the whole experiment, top to bottom
├── data/
│   └── demo_bank_facts.json  # 30 FICTIONAL Demo Bank facts
├── dev/                      # notebook source + offline dry-run test
├── runs/                     # earlier pilot run results
├── results.json              # latest full results
└── RUN_GUIDE.md              # step-by-step guide
```

Trained LoRA adapters (~66 MB each) are not stored in git. The notebook recreates them.

---

## 🧭 Where this goes

Today: one model, one fact pack, one honest comparison.
Next: a tool any team can run before shipping a fine-tuned model. Upload new facts, get a learned / kept / broken report on what the model already knew, and ship only updates that don't break things.

<div align="center">

**Built in 48 hours for Banao Express.**
*Honest numbers only. No RAG. Demo Bank is fictional.*

</div>
