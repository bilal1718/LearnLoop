# Builds SAMPLE (fake, clearly labelled) data from the dry-run results so the website can be developed before real results exist.
import json, random, sys
R = json.load(open(sys.argv[1])); rng = random.Random(7)
R["is_sample"] = True
R["meta"]["model"] = "SAMPLE DATA (not a real run)"; R["meta"]["hardware"] = "none (sample)"
for k, v in R["base"]["old"].items(): v.update(ok=True, a="(sample answer)", p=round(rng.uniform(.5, .95), 2))
for k, v in R["base"]["new"].items(): v.update(ok=False, a="(sample answer)", p=round(rng.uniform(0, .1), 2))
R["meta"]["counts"]["known_old"] = len(R["base"]["old"]); R["meta"]["counts"]["learnable_new"] = len(R["base"]["new"])
for run in R["runs"]:
    for mode, (pf, pl) in {"ordinary": (.3, .8), "replay": (.05, .78)}.items():
        fin = run[mode]["final"]
        for v in fin["old"].values(): v.update(ok=rng.random() > pf, a="(sample)", p=round(rng.random(), 2))
        for v in fin["new"].values(): v.update(ok=rng.random() < pl, a="(sample)", p=round(rng.random(), 2))
        fin["learned"] = sum(v["ok"] for v in fin["new"].values()); fin["forgot"] = sum(not v["ok"] for v in fin["old"].values())
        n = len(run[mode]["curve"])
        for i, p in enumerate(run[mode]["curve"]):
            p["learned"] = round(fin["learned"] * (i + 1) / n); p["forgot"] = round(fin["forgot"] * (i + 1) / n)
for mode in ["ordinary", "replay"]:
    for key in ["learned", "forgot"]:
        xs = [r[mode]["final"][key] for r in R["runs"]]; m = sum(xs) / len(xs)
        R["summary"][mode][key] = {"mean": m, "sd": 0, "values": xs}
for a in R["ask"]: a.update(base="(sample)", ordinary="(sample)", replay="(sample)")
R["log"] = ["SAMPLE DATA - not a real training log"]
R["replay_examples"] = [{"q": "(sample replay question)", "a": "(sample)"}] * 8
json.dump(R, open(sys.argv[2], "w"))
