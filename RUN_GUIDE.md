# LearnLoop: plan and run guide (Google Colab version)

All times are Pakistan time (PKT). "Claude" = me, in the project thread.

## 1. Timeline: Friday 9:30 PM to Sunday 6 PM

| When | You | Claude |
|---|---|---|
| **Fri 9:30 to 10:00 PM** | Read `demo_bank_facts.json` (5 min). Open Colab, upload the notebook, pick the T4 GPU. | On standby. |
| **Fri 10:00 to 11:00 PM** | **Pilot run:** in Cell 2 set `SEEDS = [0]`, then Run all (about 15 min). Keep the tab open. Paste the **summary table** into the thread. | Read the table. If needed, tell you one dose change for **both** updates (e.g. `EPOCHS = 10`). |
| **Fri 11 PM to Sat 9 AM** | Sleep. | Nothing runs while you're away. |
| **Sat 9:00 to 11:00 AM** | **Final run:** `SEEDS = [0, 1, 2]`, with the settings we picked. Run all (about 35 to 45 min). Download `results.json`, upload it to the thread, and paste the summary table. | Check the numbers question by question. Look for scoring mistakes and seed-to-seed spread. |
| **Sat 12:00 noon: GO / NO-GO** | Decide with me (10 min). | Give you a clear recommendation. |
| **Sat 12 to 6 PM** | 1 h: review the site and deploy it (Vercel Drop). | Build the website from the **real** `results.json`. This includes the split screen, the forgetting map, the "How it works" page and cached answers. |
| **Sat 6 to 10 PM** | 2 h: pitch, README, and an optional 20 to 30 s daily clip (unlisted YouTube). Ask one person at a bank or edtech for a one-line quote. | Polish, fix bugs, draft the pitch text for you to edit. |
| **Sat 10 PM** | **Feature freeze.** | |
| **Sun 10 AM to 4 PM** | 1.5 h: test on phone and laptop (incognito). Run the honesty checklist below. | Fix anything you find. |
| **Sun 4 to 6 PM** | **Submit the link on the Banao dashboard by 6 PM.** That leaves a 4 h buffer. | |

Your total: about 6 to 6.5 hours.

### Go / no-go rule (Saturday noon)
- **GO** if Update A learns most new facts (at least 20 of 30), **and** A forgets clearly more old facts than B (about 10+ questions), **and** that holds in all 3 seeds.
- **Not yet** if A barely forgets, or neither update learns. Raise the dose **once, for both** (`EPOCHS = 10` or `LR = 5e-4`), rerun by 3 PM, and use that.
- **NO-GO on the "wow"** if there is still no clear gap. Then we ship the honest numbers anyway, and the forgetting checker becomes the product. Never edit numbers by hand.

## 2. The data

**New knowledge:** `demo_bank_facts.json` contains 30 **fictional** Demo Bank facts (fees, accounts, cities, helpline, names). Each fact has 3 training questions, 1 held-out test question that is never trained on, and a list of accepted answers. The notebook already contains the same 30 facts. If you edit the JSON and upload it to Colab's file panel, the notebook uses your edited version.

**Old knowledge:**
- **Source:** PopQA. It is about 14,000 public quiz questions from Wikidata, with answer aliases, and is MIT-licensed (GitHub repo `AlexTMallen/adaptive-retrieval`). The notebook loads it from Hugging Face (`akariasai/PopQA`). EntityQuestions is also MIT, but PopQA has answer aliases and a popularity score, which makes it easier to filter.
- **Candidates:**
  - about 1,500 general questions, picked from the most popular subjects. Vague question types (occupation, genre, colour) are dropped.
  - up to 400 **Pakistan-related** questions. These are found by keywords such as Pakistan, Lahore, Karachi and Jinnah.
  - 32 **neighbour** questions written by us. These are real, well-known facts close to banking: central banks, currencies, ATM and IBAN, and Pakistan's capitals. PopQA has no banking questions, so we wrote these ourselves, and they are labelled that way.
- **Keeping only what the base model knows:** the notebook asks the base model every candidate, using greedy decoding and the same prompt used everywhere else. It keeps only the questions it answers correctly under the checker.
- **Test set and replay set:** from the known questions it builds a **test set of 150**: all known neighbours, up to 40 Pakistan questions, and general questions for the rest. It also builds a separate **replay set of up to 150**, which shares **no question and no subject** with the test set. Replay can't cheat.

**Checker (same for base, A and B):**
- `ok` = alias match: the first line of the answer contains an accepted answer. Case, accents, punctuation and thousands separators are ignored.
- `exact` = the whole first line equals an accepted answer.
- `p` = the average per-token probability of the correct answer ("memory strength").
- "Learned" = wrong before, right after. "Forgotten" = right before, wrong after.

## 3. Running the notebook on Google Colab

1. Go to **colab.research.google.com** and sign in with your Google account. No phone verification is needed.
2. **File > Upload notebook** and choose `notebook/learnloop_colab.ipynb`.
3. **Runtime > Change runtime type > T4 GPU > Save.**
4. For the pilot, set `SEEDS = [0]` in Cell 2. Then **Runtime > Run all.** If Colab warns that the notebook is not from Google, click **Run anyway**.
5. **Keep the tab open, and don't let the laptop sleep.** Free Colab stops idle sessions. The notebook saves `results.json` after every seed, so a disconnect only loses the seed that was still running.
6. At the end, **Cell 13** prints the summary table. **Cell 15** downloads `results.json` and the two adapter zips. Your browser may ask to allow several downloads. It then asks to connect Google Drive and saves a copy in `MyDrive/LearnLoop`. That step is optional; you can click Cancel.
7. If downloads didn't start, open the **folder icon** on the left. Go to `learnloop_out/`, then right-click `results.json` and choose **Download**.

**If something goes wrong:**
- "Cannot connect to GPU backend": the free GPU quota is used up for now. Try again later or tomorrow morning. Don't run without a GPU.
- "CUDA out of memory": set `MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"` in Cell 2 and Run all again.
- Hugging Face warns about a missing `HF_TOKEN`: you can ignore it. Both the model and PopQA are public.

## 4. What is in results.json
- `summary`: learned / forgotten for A and B (mean, SD and per-seed values), plus forgotten counts by group (neighbour / Pakistan / general).
- `questions`: **one row per question** with `before`, `after_A` and `after_B`. A and B have one entry per seed. Each entry has the answer text `a`, `ok`, `exact` and `p`.
- `runs`: per seed, the learning and forgetting **after every epoch**, plus the training loss per step.
- `meta`: the model, every setting, counts, versions, and the fictional notice. `log`: the full printed log.

## 5. Honesty checklist (Sunday)
- [ ] Every number on the site comes from `results.json`. Nothing is typed in by hand.
- [ ] "Demo Bank" is labelled **fictional** everywhere.
- [ ] No RAG. The methods are named plainly: LoRA on new facts only, vs LoRA + replay. Both are public methods.
- [ ] No claims beyond what was measured: one model, one fact pack, the seeds shown.
- [ ] Nothing about any unpublished research.
