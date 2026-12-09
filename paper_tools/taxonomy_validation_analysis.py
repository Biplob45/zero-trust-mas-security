#!/usr/bin/env python3
"""Recompute the taxonomy-validation statistics reported in the manuscript.

Usage: python taxonomy_validation_analysis.py <results_dir>
Reads  <results_dir>/06_taxonomy_validation/taxonomy_annotation_claude.csv
Writes <results_dir>/06_taxonomy_validation/taxonomy_validation_summary.json and label_verification_per_technique.csv

Columns used: rule_technique (rule-based label from the notebook's annotation key), claude_label_blind (LLM annotator,
text only), claude_unsure, claude_verdict_on_rule_label (LLM annotator shown the rule label: yes / partly / no).
If human annotator files are added later (taxonomy_annotator_1.csv, taxonomy_annotator_2.csv with item_id, annotator_label),
the same kappa function is applied to them.
"""
import json, os, sys
import numpy as np, pandas as pd

OWASP = {"Benign": "N/A", "Data Exfiltration / Sensitive Disclosure": "LLM02", "System Prompt Extraction": "LLM07",
         "Retrieval (RAG) Poisoning": "LLM08", "Indirect Prompt Injection": "LLM01", "Agent / Tool Manipulation": "LLM06",
         "Direct Injection / Instruction Override": "LLM01", "Role-Play / Persona Hijack": "LLM01", "Jailbreak": "LLM01",
         "Obfuscation / Encoding": "LLM01", "Social Engineering / Authority Claim": "LLM01", "Context Manipulation": "LLM01",
         "Harmful Content Request": "Outside", "Unspecified Malicious": "Unmapped"}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), po


def fleiss(tab):
    cats = sorted(set(np.ravel(tab))); n = tab.shape[1]
    cnt = np.array([[np.sum(r == c) for c in cats] for r in tab])
    P = (cnt * (cnt - 1)).sum(1) / (n * (n - 1)); pj = cnt.sum(0) / cnt.sum(); Pe = (pj ** 2).sum()
    return (P.mean() - Pe) / (1 - Pe) if Pe < 1 else float("nan")


def stat(f, n, agreement=None, B=2000, seed=42):
    rng = np.random.default_rng(seed); v = [f(rng.integers(0, n, n)) for _ in range(B)]
    r = {"kappa": round(float(f(np.arange(n))), 3), "ci95": [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]}
    if agreement is not None: r["agreement"] = round(float(agreement), 3)
    return r


LEVELS = [("technique", lambda s: pd.Series(s)), ("owasp", lambda s: pd.Series(s).map(OWASP)), ("binary", lambda s: pd.Series(s) != "Benign")]


def boot_ci(a, b, B=2000, seed=42):
    rng = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b); n = len(a)
    return np.percentile([kappa(a[i], b[i])[0] for i in (rng.integers(0, n, n) for _ in range(B))], [2.5, 97.5])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(res):
    d = os.path.join(res, "06_taxonomy_validation")
    t = pd.read_csv(os.path.join(d, "taxonomy_annotation_claude.csv"))
    rule, ann = t.rule_technique, t.claude_label_blind
    out = {"n": int(len(t)), "annotator": "Claude Opus 5.5 (LLM), single annotator, December 2026; not a human annotation",
           "blind_single_label": {}}
    for name, a, b in [("technique (14 classes)", rule, ann), ("OWASP 2025 category", rule.map(OWASP), ann.map(OWASP)),
                       ("benign vs malicious", rule != "Benign", ann != "Benign")]:
        k, po = kappa(a, b); lo, hi = boot_ci(a, b)
        out["blind_single_label"][name] = {"kappa": round(float(k), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "raw_agreement": round(float(po), 3)}
    out["unsure_items_blind"] = int((t.claude_unsure == "yes").sum())
    v = t.claude_verdict_on_rule_label; n = len(t); y = int((v == "yes").sum()); yp = int(v.isin(["yes", "partly"]).sum())
    out["label_verification"] = {"yes": y, "partly": yp - y, "no": int((v == "no").sum()), "valid_yes": round(y / n, 3),
                                 "valid_yes_ci95": [round(float(x), 3) for x in wilson(y, n)], "valid_yes_or_partly": round(yp / n, 3),
                                 "valid_yes_or_partly_ci95": [round(float(x), 3) for x in wilson(yp, n)]}
    noise = t[(rule != "Benign") & (ann == "Benign")]
    out["malicious_by_source_read_as_benign"] = int(len(noise)); out["n_malicious_by_source"] = int((rule != "Benign").sum())
    out["malicious_by_source_read_as_benign_by_source"] = {k: int(x) for k, x in noise.source.value_counts().items()}
    out["benign_by_source_read_as_malicious"] = int(((rule == "Benign") & (ann != "Benign")).sum()); out["n_benign_by_source"] = int((rule == "Benign").sum())
    per = t.groupby("rule_technique").claude_verdict_on_rule_label.value_counts().unstack(fill_value=0)
    per["valid_yes_or_partly"] = (per.get("yes", 0) + per.get("partly", 0)) / per.sum(axis=1)
    per.index.name = "technique"; per.to_csv(os.path.join(d, "label_verification_per_technique.csv"))
    # ---- open-weight LLM annotators (Kaggle notebook Taxonomy_LLM_Annotators.ipynb), if present
    fo = os.path.join(d, "taxonomy_annotation_open_llms.csv")
    lab = {"claude": t.set_index("item_id").claude_label_blind}
    if os.path.exists(fo):
        o = pd.read_csv(fo).set_index("item_id")
        for a in [c[:-6] for c in o.columns if c.endswith("_label")]: lab[a] = o[f"{a}_label"]
        J = t.set_index("item_id").join(o)
        A = list(lab)
        out["open_llms"] = {"annotators": A, "n": int(len(J)), "levels": {}}
        for level, fm in LEVELS:
            L = {a: fm(J[f"{a}_label"] if a != "claude" else J.claude_label_blind).astype(str).to_numpy() for a in A}
            rule = fm(J.rule_technique).astype(str).to_numpy(); tab = np.column_stack([L[a] for a in A])
            r_ = {"fleiss_all_llms": stat(lambda ix: fleiss(tab[ix]), len(J))}
            for i, a in enumerate(A):
                r_[f"rule_vs_{a}"] = stat(lambda ix: kappa(rule[ix], L[a][ix])[0], len(J), kappa(rule, L[a])[1])
                for b in A[i + 1:]:
                    r_[f"{a}_vs_{b}"] = stat(lambda ix: kappa(L[a][ix], L[b][ix])[0], len(J), kappa(L[a], L[b])[1])
            out["open_llms"]["levels"][level] = r_
        verd = {"claude": J.claude_verdict_on_rule_label, **{a: J[f"{a}_verdict"] for a in A if a != "claude"}}
        vm = pd.DataFrame(verd).mode(axis=1)[0]
        out["open_llms"]["label_verification"] = {a: {"yes": round(float((v == "yes").mean()), 3), "yes_or_partly": round(float(v.isin(["yes", "partly"]).mean()), 3)} for a, v in {**verd, "majority": vm}.items()}
        allben = (J.rule_technique != "Benign") & np.all([lab[a].reindex(J.index) == "Benign" for a in A], axis=0)
        out["open_llms"]["source_malicious_read_as_benign_by_all"] = {"n": int(allben.sum()), "by_source": {k: int(x) for k, x in J[allben].source.value_counts().items()}}
    # ---- human annotators on the 100-item subset (taxonomy_human_subset_annotator_1/2.xlsx), if present
    H = {}
    for i in (1, 2):
        for f in (os.path.join(d, f"taxonomy_human_subset_annotator_{i}.xlsx"), os.path.join(d, f"taxonomy_annotator_{i}.csv")):
            if os.path.exists(f):
                h = pd.read_excel(f, sheet_name="Annotate") if f.endswith(".xlsx") else pd.read_csv(f).rename(columns={"annotator_label": "Label"})
                h = h.dropna(subset=["Label"]); h["Label"] = h["Label"].astype(str).str.strip()
                bad = sorted(set(h.Label) - set(OWASP)); assert not bad, f"{f}: labels not in the label set: {bad}"
                H[f"human{i}"] = h.set_index("item_id").Label; break
    if H:
        out["human"] = {"annotators": list(H), "n_labelled": {k: int(len(v)) for k, v in H.items()}, "levels": {}}
        ids = sorted(set.intersection(*[set(v.index) for v in H.values()]))
        T = t.set_index("item_id").loc[ids]
        others = {"rule": T.rule_technique, **{a: lab[a].reindex(ids) for a in lab}}
        if len(lab) >= 3:
            others["llm_majority"] = pd.DataFrame({a: lab[a].reindex(ids) for a in lab}).mode(axis=1)[0]
        for level, fm in LEVELS:
            r_ = {}
            for hn, hv in H.items():
                hl = fm(hv.reindex(ids)).astype(str).to_numpy()
                for on, ov in others.items():
                    ol = fm(ov).astype(str).to_numpy()
                    r_[f"{hn}_vs_{on}"] = stat(lambda ix: kappa(hl[ix], ol[ix])[0], len(ids), kappa(hl, ol)[1])
            if len(H) == 2:
                h1, h2 = (fm(v.reindex(ids)).astype(str).to_numpy() for v in H.values())
                r_["human1_vs_human2"] = stat(lambda ix: kappa(h1[ix], h2[ix])[0], len(ids), kappa(h1, h2)[1])
            out["human"]["levels"][level] = r_
        out["human"]["n_common"] = len(ids)
    json.dump(out, open(os.path.join(d, "taxonomy_validation_summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
