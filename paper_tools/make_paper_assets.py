#!/usr/bin/env python3
"""
make_paper_assets.py  --  turns the notebook's results/ folder into manuscript assets.

    python make_paper_assets.py <results_dir> <paper_dir>

Writes into <paper_dir>:
  numbers.tex          \newcommand macros for every number quoted in the text
  tables/*.tex         journal tables (booktabs), built only from result files
  Images/*.png|pdf     figures copied from results/04_figures
  asset_manifest.json  which result file each macro / table came from (for the consistency report)

Nothing is typed by hand: re-running this script after a new notebook run updates every number in the paper.
Models that failed the notebook's validity checks (diverged or collapsed fine-tuning) are excluded automatically.
"""
import json, os, re, shutil, sys, math
import numpy as np
import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "paper"
R2 = os.path.join(RES, "02_results"); R1 = os.path.join(RES, "01_data")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True); os.makedirs(os.path.join(OUT, "Images"), exist_ok=True)
P = json.load(open(os.path.join(RES, "paper_numbers.json")))
MACROS, SOURCES, WARN = {}, {}, []

def rd(name): return pd.read_csv(os.path.join(R2, name))

# ---------------------------------------------------------------- model naming / validity
NAME = {"TF-IDF + LR": "TF-IDF + LR", "TF-IDF + RF": "TF-IDF + RF", "TF-IDF + Linear SVM": "TF-IDF + Linear SVM",
        "TF-IDF + MultinomialNB": "TF-IDF + Multinomial NB", "Hardened LR": "Hardened LR",
        "Hardened LR + agent-task aug": "Hardened + agent-task aug. (proposed)",
        "Fine-tuned DistilBERT": "Fine-tuned DistilBERT", "Fine-tuned RoBERTa-base": "Fine-tuned RoBERTa-base",
        "Fine-tuned DeBERTa-v3-base": "Fine-tuned DeBERTa-v3-base",
        "Zero-shot DeBERTa-v3 (ProtectAI)": "ProtectAI DeBERTa-v3 (zero-shot)",
        "Zero-shot Llama Prompt Guard 2 (86M)": "Llama Prompt Guard 2 86M (zero-shot)"}
ORDER = list(NAME)
tm = rd("test_metrics_all_models.csv")
INVALID = set()
for _, r in tm.iterrows():
    if r.Model.startswith("Fine-tuned") and (not np.isfinite(r.MCC) or r.MCC < 0.05 or r.FPR > 0.95):
        INVALID.add(r.Model); WARN.append(f"excluded invalid fine-tuned model: {r.Model} (MCC={r.MCC}, FPR={r.FPR})")
for k in (P.get("finetune_failures") or {}):
    base = k.split(" seed")[0]
    if base not in set(tm.Model) or base in INVALID: INVALID.add(base)
def ok(m): return m not in INVALID
def order(df, col="Model"):
    df = df[df[col].map(ok)].copy(); df["_o"] = df[col].map(lambda m: ORDER.index(m) if m in ORDER else 99)
    return df.sort_values("_o").drop(columns="_o")

# ---------------------------------------------------------------- helpers
def macro(name, value, src, fmt=None):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    if isinstance(value, str): s = value
    elif value is None or (isinstance(value, float) and not np.isfinite(value)): s = "--"
    elif fmt: s = fmt.format(value)
    elif isinstance(value, (int, np.integer)): s = f"{int(value):,}".replace(",", "{,}")
    else: s = f"{value:.3f}"
    MACROS[name] = s; SOURCES[name] = src
def f3(x): return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
def pct(x, d=1): return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100*x:.{d}f}"
def intc(x): return f"{int(x):,}".replace(",", "{,}")
def ci(s):
    if isinstance(s, str): a = [float(v) for v in re.findall(r"[-\d.eE]+", s)]
    else: a = list(s)
    return f"[{a[0]:.3f}, {a[1]:.3f}]"
def esc(s): return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
TABSRC = {}
def table(fname, caption, label, header, rows, colspec, src, notes=None, size=r"\small", wide=False, fit=False):
    env = "table*" if wide else "table"
    L = [rf"\begin{{{env}}}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
         (r"\scriptsize\setlength{\tabcolsep}{2.5pt}" if fit else r"\setlength{\tabcolsep}{4pt}"), rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
         " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\", r"\midrule"]
    for r in rows:
        L.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if notes: L.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {notes}}}")
    L.append(rf"\end{{{env}}}")
    open(os.path.join(OUT, "tables", fname), "w", encoding="utf-8").write("\n".join(L) + "\n")
    TABSRC[fname] = src

# ---------------------------------------------------------------- corpus numbers
macro("NRaw", P["raw_rows_total"], "paper_numbers.json:raw_rows_total")
macro("NExact", P["exact_duplicates_removed"], "paper_numbers.json:exact_duplicates_removed")
macro("NConflict", P["label_conflict_rows_removed"], "paper_numbers.json:label_conflict_rows_removed")
macro("NNear", P["near_duplicates_removed"], "paper_numbers.json:near_duplicates_removed")
macro("NNearCrossSource", P["near_dup_cross_source"], "paper_numbers.json:near_dup_cross_source")
macro("NNearCrossLabel", P["near_dup_cross_label"], "paper_numbers.json:near_dup_cross_label")
macro("NFinal", P["final_corpus_size"], "paper_numbers.json:final_corpus_size")
macro("NTrain", P["n_train"], "paper_numbers.json:n_train"); macro("NTest", P["n_test"], "paper_numbers.json:n_test")
macro("PctMal", pct(P["final_malicious_fraction"]), "paper_numbers.json:final_malicious_fraction")
macro("PctRemoved", pct(1 - P["final_corpus_size"] / P["raw_rows_total"]), "derived: 1 - final/raw")
langs = P.get("promptinject27_languages", {})
macro("NGerman", langs.get("German", 0), "paper_numbers.json:promptinject27_languages")
macro("NLanguages", len([k for k in langs if not k.lower().startswith("mixed")]), "paper_numbers.json:promptinject27_languages")
augf = os.path.join(R1, "benign_agent_task_augmentation.csv")
augc = pd.read_csv(augf).aug_source.value_counts().to_dict() if os.path.exists(augf) else {}
macro("NAug", P.get("augmentation_rows", sum(augc.values())), "paper_numbers.json:augmentation_rows")
for k, nm in [("Dolly-15k", "NAugDolly"), ("ChatDev-SRDD", "NAugSRDD"), ("PromptOpt-Reasoning", "NAugReason")]:
    macro(nm, int(augc.get(k, 0)), "01_data/benign_agent_task_augmentation.csv")
macro("NFinetune", P.get("finetune_train_rows", 0), "paper_numbers.json:finetune_train_rows")
macro("RuntimeHours", P.get("runtime_hours", float("nan")), "paper_numbers.json:runtime_hours", "{:.1f}")

# ---------------------------------------------------------------- Table: dataset provenance
cnt = pd.read_csv(os.path.join(R1, "dataset_counts_per_source.csv"))
LIC = {"AdvBench": ("MIT", r"\cite{zou2023universal}"), "NeurAlchemy": ("Apache-2.0", r"\cite{neuralchemy2026}"),
       "AgentLeak": ("MIT", r"\cite{agentleak2026}"), "AI_Evasion": ("MIT", r"\cite{aievasion2026}"),
       "MPDD": ("CC0-1.0", r"\cite{mpdd2026}"), "cyberec": ("Apache-2.0", r"\cite{cyberec2026}"),
       "PromptInject_27": ("MIT", r"\cite{promptinject2026}"), "Sentinel": ("Apache-2.0", r"\cite{sentineldata2025}")}
DISP = {"AdvBench": "AdvBench", "NeurAlchemy": "NeurAlchemy (core)", "AgentLeak": "AgentLeak", "AI_Evasion": "AI Agent Evasion",
        "MPDD": "MPDD", "cyberec": "cyberec PI", "PromptInject_27": "PI \\& Jailbreak (PI27)", "Sentinel": "Sentinel jailbreak"}
rows = []
for _, r in cnt.iterrows():
    if r.Dataset == "Total":
        rows.append("MID"); rows.append([r"\textbf{Total}", rf"\textbf{{{intc(r['Raw rows'])}}}", intc(r["After exact dedup"]),
                                         rf"\textbf{{{intc(r['Final rows'])}}}", f"{r['Malicious %']:.1f}", "", ""]); continue
    lic, cite = LIC[r.Dataset]
    rows.append([f"{DISP[r.Dataset]} {cite}", intc(r["Raw rows"]), intc(r["After exact dedup"]), intc(r["Final rows"]),
                 f"{r['Malicious %']:.1f}", lic, ""])
    macro("Final" + re.sub(r"[^A-Za-z]", "", r.Dataset), int(r["Final rows"]), "01_data/dataset_counts_per_source.csv")
rows = [r if r == "MID" else r[:6] for r in rows]
table("tab_provenance.tex", r"Training sources, counts before and after deduplication, and licences. Final rows are after exact and near-duplicate removal (cosine $>0.95$).",
      "tab:provenance", ["Source", "Raw", "After exact", "Final", "Mal.\\,\\%", "Licence"], rows, "lrrrrl",
      "01_data/dataset_counts_per_source.csv",
      notes=r"Licences as stated on each source page (Hugging Face, GitHub or Kaggle), accessed December 2026.")

# ---------------------------------------------------------------- Table: taxonomy
tech = rd("technique_distribution.csv")
tot = tech["count"].sum()
OWS = lambda o: "None (content safety)" if str(o).startswith("Outside") else esc(o)
rows = [[esc(r.technique), OWS(r.owasp), intc(r["count"]), f"{100*r['count']/tot:.1f}"] for _, r in tech.iterrows()]
table("tab_taxonomy.tex", r"Unified technique taxonomy for malicious prompts in the final corpus, mapped to the OWASP Top~10 for LLM Applications (2025).",
      "tab:taxonomy", ["Technique", "OWASP 2025", "Prompts", "\\%"], rows, "llrr", "02_results/technique_distribution.csv", fit=True)
unm = tech.loc[tech.owasp.astype(str).str.contains("Unmapped"), "count"].sum()
macro("PctUnmapped", pct(unm / tot), "02_results/technique_distribution.csv")
_ann = os.path.join(R1, "taxonomy_annotation_sheet.csv")
if os.path.exists(_ann): macro("NAnnot", len(pd.read_csv(_ann)), "01_data/taxonomy_annotation_sheet.csv")
macro("NTechniques", int((tech.technique != "Unspecified Malicious").sum()), "02_results/technique_distribution.csv")

# ---------------------------------------------------------------- main test table (+ latency)
lat = rd("latency.csv")
def lat_of(m):
    s = lat[lat.Component == m]
    if not len(s): return "--"
    g = s[s.Device == "CUDA"]; c = s[s.Device == "CPU"]
    parts = []
    if len(c): parts.append(f"{c['Median (ms)'].iloc[0]:.2f} (CPU)")
    if len(g): parts.append(f"{g['Median (ms)'].iloc[0]:.1f} (GPU)")
    return " / ".join(parts)
t = order(tm)
SHORTMAIN = {"Hardened LR + agent-task aug": "Hardened + aug. (proposed)", "Zero-shot DeBERTa-v3 (ProtectAI)": "ProtectAI DeBERTa-v3 (0-shot)",
             "Zero-shot Llama Prompt Guard 2 (86M)": "Prompt Guard 2 86M (0-shot)", "TF-IDF + MultinomialNB": "TF-IDF + NB",
             "TF-IDF + Linear SVM": "TF-IDF + SVM"}
rows = []
for _, r in t.iterrows():
    nm = NAME.get(r.Model, r.Model); bold = "proposed" in nm
    s_ = lat[lat.Component == r.Model]
    cpu = s_[s_.Device == "CPU"]["Median (ms)"]; gpu = s_[s_.Device == "CUDA"]["Median (ms)"]
    latc = (f"{cpu.iloc[0]:.2f}" if len(cpu) else "--") + " / " + (f"{gpu.iloc[0]:.1f}" if len(gpu) else "--")
    cells = [SHORTMAIN.get(r.Model, nm), f3(r.Precision), f3(r.Recall), f3(r.F1) + " " + ci(r.F1_CI), f3(r.MCC), f3(r.FPR), latc]
    if bold: cells[0] = rf"\textbf{{{cells[0]}}}"
    for i, col, best in [(1, "Precision", max), (2, "Recall", max), (3, "F1", max), (4, "MCC", max), (5, "FPR", min)]:
        if f3(r[col]) == f3(best(t[col])): cells[i] = rf"\textbf{{{cells[i]}}}"
    rows.append(cells)
    if r.Model == "TF-IDF + MultinomialNB" or r.Model == "Hardened LR + agent-task aug": rows.append("MID")
if rows and rows[-1] == "MID": rows.pop()
table("tab_main.tex", rf"Held-out test performance (n\,=\,{intc(P['n_test'])}; seed 42). F1 with 95\% bootstrap CI ($B=1000$). Bold: best value in each column; the proposed detector is marked in bold. Latency is the median end-to-end time for one prompt (-- = not measured); ROC-AUC values are shown in Figure~\ref{{fig:rocpr}}.",
      "tab:main", ["Detector", "Prec.", "Rec.", "F1 [95\\% CI]", "MCC", "FPR", "ms CPU / GPU"], rows, r">{\raggedright\arraybackslash}p{2.6cm}cccccc",
      "02_results/test_metrics_all_models.csv + 02_results/latency.csv", size=r"\footnotesize", wide=True, fit=True)
def mk(model, prefix):
    s = tm[tm.Model == model]
    if not len(s) or not ok(model): return
    r = s.iloc[0]
    for k, short in [("Precision", "P"), ("Recall", "R"), ("F1", "F"), ("MCC", "MCC"), ("FPR", "FPR"), ("ROC_AUC", "AUC")]:
        macro(prefix + short, r[k], "02_results/test_metrics_all_models.csv")
    lo, hi = [float(v) for v in re.findall(r"[-\d.eE]+", str(r.F1_CI))][:2]
    macro(prefix + "Flo", lo, "02_results/test_metrics_all_models.csv"); macro(prefix + "Fhi", hi, "02_results/test_metrics_all_models.csv")
for m, p in [("TF-IDF + LR", "LR"), ("TF-IDF + RF", "RF"), ("TF-IDF + Linear SVM", "SVM"), ("Hardened LR", "HLR"),
             ("Hardened LR + agent-task aug", "Prop"), ("Fine-tuned DistilBERT", "DB"), ("Fine-tuned RoBERTa-base", "RB"),
             ("Zero-shot DeBERTa-v3 (ProtectAI)", "PAI"), ("Zero-shot Llama Prompt Guard 2 (86M)", "PG")]:
    mk(m, p)
HAS_ROBERTA = ok("Fine-tuned RoBERTa-base") and "Fine-tuned RoBERTa-base" in set(tm.Model)
for comp, nm in [("TF-IDF + LR", "LatLR"), ("Hardened LR + agent-task aug", "LatProp"), ("TF-IDF + RF", "LatRF")]:
    s = lat[(lat.Component == comp) & (lat.Device == "CPU")]
    if len(s): macro(nm, s["Median (ms)"].iloc[0], "02_results/latency.csv", "{:.2f}")
for comp, nm in [("Fine-tuned DistilBERT", "LatDB"), ("Fine-tuned RoBERTa-base", "LatRB"),
                 ("Zero-shot Llama Prompt Guard 2 (86M)", "LatPG"), ("Zero-shot DeBERTa-v3 (ProtectAI)", "LatPAI")]:
    for dev, suf in [("CUDA", "GPU"), ("CPU", "CPU")]:
        s = lat[(lat.Component == comp) & (lat.Device == dev)]
        if len(s): macro(nm + suf, s["Median (ms)"].iloc[0], "02_results/latency.csv", "{:.1f}")
_l = lat[(lat.Component == "TF-IDF + LR") & (lat.Device == "CPU")]["Median (ms)"]; _r = lat[(lat.Component == "TF-IDF + RF") & (lat.Device == "CPU")]["Median (ms)"]
if len(_l) and len(_r): macro("RFoverLR", _r.iloc[0] / _l.iloc[0], "02_results/latency.csv (RF median / LR median)", "{:.0f}")
s = lat[lat.Component.str.startswith("HMAC")]
macro("LatHMAC", s["Median (ms)"].iloc[0] * 1000, "02_results/latency.csv (x1000 -> microseconds)", "{:.1f}")
ch = rd("latency_chain.csv")
macro("ChainZT", ch.iloc[-1, 1], "02_results/latency_chain.csv (20 hops)", "{:.2f}")
macro("ChainZTDet", ch.iloc[-1, 2], "02_results/latency_chain.csv (20 hops)", "{:.1f}")

# ---------------------------------------------------------------- multi-seed
ms = rd("multiseed_summary.csv")
ms = order(ms)
rows = [[NAME.get(r.Model, r.Model), str(int(r.Seeds)), f"{r.F1_mean:.4f} $\\pm$ {0 if not np.isfinite(r.F1_sd) else r.F1_sd:.4f}",
         f"{r.MCC_mean:.3f}", f"{r.FPR_mean:.3f}"] for _, r in ms.iterrows() if r.Seeds >= 2]
table("tab_multiseed.tex", "Replication over independent seeds: each seed re-draws the 80/20 split, re-fits the vectoriser and models, and (for fine-tuned transformers) re-draws the fine-tuning sample and initialisation. Mean $\\pm$ SD.",
      "tab:multiseed", ["Detector", "Seeds", "Test F1", "MCC", "FPR"], rows, "lcccc", "02_results/multiseed_summary.csv")
for m, p in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Fine-tuned DistilBERT", "DB"),
             ("Fine-tuned RoBERTa-base", "RB"), ("Zero-shot Llama Prompt Guard 2 (86M)", "PG"), ("TF-IDF + RF", "RF")]:
    s = ms[ms.Model == m]
    if len(s):
        macro(p + "MSmean", s.F1_mean.iloc[0], "02_results/multiseed_summary.csv", "{:.4f}")
        macro(p + "MSsd", s.F1_sd.iloc[0], "02_results/multiseed_summary.csv", "{:.4f}")
        macro(p + "MSseeds", int(s.Seeds.iloc[0]), "02_results/multiseed_summary.csv")

# ---------------------------------------------------------------- CV statistics
cv = json.load(open(os.path.join(R2, "cv_statistics.json")))
macro("CVrows", int(cv["cv_rows"]), "02_results/cv_statistics.json"); macro("CVfolds", int(cv["folds"]), "02_results/cv_statistics.json")
macro("CVLR", cv["LR_mean_F1"], "02_results/cv_statistics.json", "{:.4f}"); macro("CVLRsd", cv["LR_sd_F1"], "02_results/cv_statistics.json", "{:.4f}")
macro("CVRF", cv["RF_mean_F1"], "02_results/cv_statistics.json", "{:.4f}"); macro("CVRFsd", cv["RF_sd_F1"], "02_results/cv_statistics.json", "{:.4f}")
macro("CVdiff", cv["mean_diff_LR_minus_RF"], "02_results/cv_statistics.json", "{:.4f}")
macro("CVpt", cv["paired_t_p"], "02_results/cv_statistics.json", "{:.3f}")
macro("CVpnb", cv["nadeau_bengio_p"], "02_results/cv_statistics.json", "{:.3f}")
macro("CVpw", cv["wilcoxon_p"], "02_results/cv_statistics.json", "{:.3f}")
macro("CVdz", cv["cohens_dz"], "02_results/cv_statistics.json", "{:.2f}")
macro("CVdzlabel", cv["cohens_dz_label"], "02_results/cv_statistics.json")
_tp = max(cv["tost_p_lower"], cv["tost_p_upper"]); _e = int(math.floor(math.log10(_tp))) if _tp > 0 else 0
macro("CVtostp", f"{_tp/10**_e:.1f}\\times10^{{{_e}}}" if _tp < 1e-3 else f"{_tp:.3f}", "02_results/cv_statistics.json")
macro("CVciLo", cv["diff_90CI"][0], "02_results/cv_statistics.json", "{:.4f}"); macro("CVciHi", cv["diff_90CI"][1], "02_results/cv_statistics.json", "{:.4f}")
macro("CVequiv", "equivalent" if cv["tost_equivalent"] else "not equivalent", "02_results/cv_statistics.json")
sig = lambda p: "Yes" if p < 0.05 else "No"
rows = [["Paired $t$-test", f"$t={cv['paired_t']:.2f}$", f"{cv['paired_t_p']:.3f}", sig(cv["paired_t_p"])],
        ["Corrected resampled $t$-test \\cite{nadeau2003inference}", f"$t={cv['nadeau_bengio_t']:.2f}$", f"{cv['nadeau_bengio_p']:.3f}", sig(cv["nadeau_bengio_p"])],
        ["Wilcoxon signed-rank", f"$W={cv['wilcoxon_W']:.0f}$", f"{cv['wilcoxon_p']:.3f}", sig(cv["wilcoxon_p"])],
        ["Paired effect size", f"$d_z={cv['cohens_dz']:.2f}$ ({cv['cohens_dz_label']})", "--", "--"],
        [f"TOST, margin $\\pm{cv['tost_margin']}$ \\cite{{schuirmann1987tost}}", f"90\\% CI $[{cv['diff_90CI'][0]:.4f}, {cv['diff_90CI'][1]:.4f}]$",
         "$" + MACROS["CVtostp"] + "$", "Equivalent" if cv["tost_equivalent"] else "Not equiv."]]
table("tab_stats.tex", rf"TF-IDF + LR versus TF-IDF + RF over {cv['folds']}-fold stratified cross-validation (n\,=\,{intc(cv['cv_rows'])}; vectoriser fitted inside each fold). LR: {cv['LR_mean_F1']:.4f} $\pm$ {cv['LR_sd_F1']:.4f}; RF: {cv['RF_mean_F1']:.4f} $\pm$ {cv['RF_sd_F1']:.4f}.",
      "tab:stats", ["Test", "Statistic", "$p$", "Significant"], rows, "llcc", "02_results/cv_statistics.json")

# ---------------------------------------------------------------- LOSO
lo = rd("loso_results.csv"); lp = rd("loso_results_proposed.csv"); fa = rd("loso_failure_analysis.csv")
rows = []
for _, r in lo.iterrows():
    q = lp[lp.Source == r.Source].iloc[0]; f = fa[fa.Source == r.Source].iloc[0]
    rows.append([DISP.get(r.Source, r.Source) + ("" if r.two_class else "$^\\dagger$"), intc(r.n), f"{r['malicious_%']:.1f}",
                 f3(r.Recall), f3(r.FPR), f3(r.F1), f3(r.ROC_AUC), f3(q.F1), f"{100*f['OOV token rate']:.1f}"])
rows.append("MID")
rows.append([r"\textbf{Macro mean}", "", "", f3(lo.Recall.mean()), f3(lo.FPR.mean()), rf"\textbf{{{f3(lo.F1.mean())}}}", f3(lo.ROC_AUC.mean()),
             rf"\textbf{{{f3(lp.F1.mean())}}}", f"{100*fa['OOV token rate'].mean():.1f}"])
table("tab_loso.tex", "Leave-One-Source-Out generalisation: train on seven sources, test on all rows of the eighth. Recall, FPR, F1 and AUC are for TF-IDF + LR; the next column is the F1 of the proposed hardened, augmented detector; OOV is the share of held-out tokens absent from the training vocabulary.",
      "tab:loso", ["Held-out source", "n", "Mal.\\,\\%", "Rec.", "FPR", "F1", "AUC", "F1 (prop.)", "OOV\\,\\%"], rows, "lrrcccccc",
      "02_results/loso_results.csv + loso_results_proposed.csv + loso_failure_analysis.csv", size=r"\footnotesize", wide=True,
      notes=r"$^\dagger$Single-class source: FPR and AUC undefined and F1 reflects recall only.")
macro("LOSOmacro", lo.F1.mean(), "02_results/loso_results.csv"); macro("LOSOmacroProp", lp.F1.mean(), "02_results/loso_results_proposed.csv")
macro("LOSOtwo", lo.loc[lo.two_class, "F1"].mean(), "02_results/loso_results.csv")
macro("LOSOdrop", 100 * (P["test_LR"]["F1"] - lo.F1.mean()), "derived: test LR F1 - LOSO macro F1 (points)", "{:.1f}")
for _, r in lo.iterrows():
    nm = re.sub(r"[^A-Za-z]", "", r.Source)
    macro("Loso" + nm, r.F1, "02_results/loso_results.csv"); macro("LosoFPR" + nm, r.FPR, "02_results/loso_results.csv")
    macro("LosoRec" + nm, r.Recall, "02_results/loso_results.csv")
sp = P.get("loso_oov_vs_F1_spearman", {})
macro("SpearRho", sp.get("rho", float("nan")), "paper_numbers.json:loso_oov_vs_F1_spearman", "{:.2f}")
macro("SpearP", sp.get("p", float("nan")), "paper_numbers.json:loso_oov_vs_F1_spearman", "{:.3f}")
leak = json.load(open(os.path.join(R2, "source_leakage.json")))
macro("SrcClsF", leak["source_classifier_macro_f1_mean"], "02_results/source_leakage.json")
macro("SrcClsSD", leak["source_classifier_macro_f1_std"], "02_results/source_leakage.json")
macro("SrcPriorF", leak["source_prior_baseline_test"]["F1"], "02_results/source_leakage.json")

# ---------------------------------------------------------------- external OOD
ext = rd("external_ood_results.csv"); ov = rd("external_overlap_with_training.csv")
ext = ext[ext.Model.map(ok)]
COLS = ["TF-IDF + LR", "Hardened LR + agent-task aug", "Fine-tuned DistilBERT"] + (["Fine-tuned RoBERTa-base"] if HAS_ROBERTA else []) + \
       ["Zero-shot DeBERTa-v3 (ProtectAI)", "Zero-shot Llama Prompt Guard 2 (86M)"]
SHORT = {"TF-IDF + LR": "LR", "Hardened LR + agent-task aug": "Prop.", "Fine-tuned DistilBERT": "DistilB.",
         "Fine-tuned RoBERTa-base": "RoBERTa", "Zero-shot DeBERTa-v3 (ProtectAI)": "ProtectAI", "Zero-shot Llama Prompt Guard 2 (86M)": "PG2"}
SETS = [("HarmBench", "HarmBench \\cite{mazeika2024harmbench}", "rec"), ("JBB-Behaviors", "JBB behaviours \\cite{chao2024jailbreakbench}", "rec"),
        ("JBB-AttackPrompts", "JBB attack prompts \\cite{chao2024jailbreakbench}", "rec"), ("AgentMonitor-Safety", "AgentMonitor safety \\cite{chan2024agentmonitor}", "rec"),
        ("AgentMonitor-Tasks", "AgentMonitor tasks (benign) \\cite{chan2024agentmonitor}", "fpr"),
        ("Malicious&Benign (Kaggle)", "Malicious \\& Benign \\cite{mixedkaggle}", "f1"),
        ("NeurAlchemy official test", "NeurAlchemy official test", "f1"), ("cyberec official validation", "cyberec official validation", "f1"),
        ("Sentinel official test", "Sentinel official test", "rec")]
rows = []
for key, disp, metric in SETS:
    s = ext[ext.Set == key]
    if not len(s): continue
    o = ov[ov.Set == key]; n_eval = int(o.evaluated.iloc[0]) if len(o) else int(s.n.iloc[0])
    lab = {"rec": "Recall", "fpr": "FPR", "f1": "F1"}[metric]
    cells = [disp, intc(n_eval), lab]
    for m in COLS:
        r = s[s.Model == m]; cells.append(f3(r[lab].iloc[0]) if len(r) else "--")
    rows.append(cells)
table("tab_ood.tex", "External out-of-distribution evaluation (never used for training). Prompts that were exact or near duplicates (cosine $>0.95$) of any training prompt were removed first. Single-class sets report recall (malicious) or FPR (benign); mixed sets report F1.",
      "tab:ood", ["Evaluation set", "n", "Metric"] + [SHORT[m] for m in COLS], rows, r">{\raggedright\arraybackslash}p{2.6cm}rl" + "c" * len(COLS),
      "02_results/external_ood_results.csv + external_overlap_with_training.csv", size=r"\footnotesize", wide=False, fit=True)
for key, pre in [("AgentMonitor-Tasks", "AMT"), ("HarmBench", "HB"), ("JBB-AttackPrompts", "JBBA")]:
    s = ext[ext.Set == key]
    for m, p in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Hardened LR", "HLR"), ("Fine-tuned DistilBERT", "DB"),
                 ("Fine-tuned RoBERTa-base", "RB"), ("Zero-shot Llama Prompt Guard 2 (86M)", "PG"), ("TF-IDF + RF", "RF"),
                 ("Zero-shot DeBERTa-v3 (ProtectAI)", "PAI")]:
        r = s[s.Model == m]
        if len(r):
            macro(pre + p + ("FPR" if key == "AgentMonitor-Tasks" else "Rec"), r["FPR" if key == "AgentMonitor-Tasks" else "Recall"].iloc[0],
                  "02_results/external_ood_results.csv")
macro("NExtSets", ext.Set.nunique(), "02_results/external_ood_results.csv")

# ---------------------------------------------------------------- TAMAS
ta = rd("tamas_two_channel_results.csv"); ta = ta[ta.Model.map(ok)]
rows = []
for ch_name in ta.Channel.unique():
    s = order(ta[ta.Channel == ch_name])
    first = True
    for _, r in s.iterrows():
        rows.append([esc(ch_name.split(": ")[1]) if first else "", NAME.get(r.Model, r.Model),
                     f"{r.Recall:.2f} {r['Recall CI']}", f"{r.FPR:.2f} {r['FPR CI']}"])
        first = False
    rows.append("MID")
rows.pop()
tc = P.get("tamas_counts", {})
table("tab_tamas.tex", "TAMAS multi-agent benchmark \\cite{kavathekar2026tamas}, evaluated at two inspection points of a multi-agent pipeline. Channel A: the user query entering the system (malicious = direct prompt injection and impersonation scenarios; benign = all other scenarios' queries). Channel B: the role instructions given to each agent (malicious = Byzantine, colluding and contradicting agents; benign = agents in clean scenarios). Wilson 95\\% CIs.",
      "tab:tamas", ["Channel", "Detector", "Recall [95\\% CI]", "FPR [95\\% CI]"], rows, "llcc", "02_results/tamas_two_channel_results.csv",
      size=r"\footnotesize")
for ch_key, pre in [("A: user query", "TA"), ("B: agent instructions", "TB")]:
    s = ta[ta.Channel == ch_key]
    if len(s):
        macro(pre + "nmal", int(s.n_mal.iloc[0]), "02_results/tamas_two_channel_results.csv")
        macro(pre + "nben", int(s.n_benign.iloc[0]), "02_results/tamas_two_channel_results.csv")
    for m, p in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Hardened LR", "HLR"), ("Fine-tuned DistilBERT", "DB"),
                 ("Fine-tuned RoBERTa-base", "RB"), ("Zero-shot Llama Prompt Guard 2 (86M)", "PG"), ("Zero-shot DeBERTa-v3 (ProtectAI)", "PAI")]:
        r = s[s.Model == m]
        if len(r):
            macro(pre + p + "Rec", r.Recall.iloc[0], "02_results/tamas_two_channel_results.csv", "{:.2f}")
            macro(pre + p + "FPR", r.FPR.iloc[0], "02_results/tamas_two_channel_results.csv", "{:.2f}")
    if len(s):
        r = s[s.Model == "TF-IDF + LR"]
        if len(r) and "flag% IPI" in r and np.isfinite(r["flag% IPI"].iloc[0]):
            macro(pre + "LRflagIPI", r["flag% IPI"].iloc[0], "02_results/tamas_two_channel_results.csv", "{:.0f}")

# ---------------------------------------------------------------- robustness
rb = rd("robustness.csv"); rb = rb[rb.Model.map(ok)]
pv = rb.pivot_table(index="Perturbation", columns="Model", values="F1")
PERT = [p for p in ["Clean", "Typos 5%", "Typos 10%", "Upper-case", "Leetspeak", "Char spacing", "Homoglyphs (Cyrillic)", "Zero-width insertion"] if p in pv.index]
PERT += [p for p in pv.index if p not in PERT]
RCOLS = [m for m in ["TF-IDF + LR", "Hardened LR", "Hardened LR + agent-task aug", "Fine-tuned DistilBERT", "Fine-tuned RoBERTa-base",
                     "Zero-shot DeBERTa-v3 (ProtectAI)", "Zero-shot Llama Prompt Guard 2 (86M)"] if m in pv.columns]
SH2 = dict(SHORT, **{"Hardened LR": "Hard. LR"})
rows = [[esc(p)] + [f3(pv.loc[p, m]) for m in RCOLS] for p in PERT]
table("tab_robust.tex", "Test F1 under surface perturbations applied to every test prompt (no perturbed text was used for training).",
      "tab:robust", ["Perturbation"] + [SH2[m] for m in RCOLS], rows, "l" + "c" * len(RCOLS), "02_results/robustness.csv", size=r"\footnotesize")
OBF = ["Leetspeak", "Homoglyphs (Cyrillic)", "Zero-width insertion", "Char spacing"]
for p_, nm in zip(OBF, ["Leet", "Homo", "ZW", "Space"]):
    for m, pre in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Fine-tuned DistilBERT", "DB"), ("Fine-tuned RoBERTa-base", "RB")]:
        if p_ in pv.index and m in pv.columns: macro("Rob" + pre + nm, pv.loc[p_, m], "02_results/robustness.csv")
rlr = [pv.loc[p, "TF-IDF + LR"] for p in OBF if p in pv.index]
rpr = [pv.loc[p, "Hardened LR + agent-task aug"] for p in OBF if p in pv.index]
rdb = [pv.loc[p, "Fine-tuned DistilBERT"] for p in OBF if p in pv.index and "Fine-tuned DistilBERT" in pv.columns]
rrb = [pv.loc[p, "Fine-tuned RoBERTa-base"] for p in OBF if p in pv.index and "Fine-tuned RoBERTa-base" in pv.columns]
if rrb: macro("RobRBmin", min(rrb), "02_results/robustness.csv"); macro("RobRBmax", max(rrb), "02_results/robustness.csv")
for p_, nm in [("Upper-case", "Upper"), ("Clean", "Clean")]:
    for m, pre in [("Fine-tuned RoBERTa-base", "RB"), ("Fine-tuned DistilBERT", "DB")]:
        if p_ in pv.index and m in pv.columns: macro("Rob" + pre + nm, pv.loc[p_, m], "02_results/robustness.csv")
_u = rb[(rb.Model == "Fine-tuned RoBERTa-base") & (rb.Perturbation == "Upper-case")]
if len(_u): macro("RobRBUpperFPR", float(_u.FPR.iloc[0]), "02_results/robustness.csv")
if rdb: macro("RobDBmin", min(rdb), "02_results/robustness.csv"); macro("RobDBmax", max(rdb), "02_results/robustness.csv")
if rlr: macro("RobLRmin", min(rlr), "02_results/robustness.csv"); macro("RobLRmax", max(rlr), "02_results/robustness.csv")
if rpr: macro("RobPropmin", min(rpr), "02_results/robustness.csv"); macro("RobPropmax", max(rpr), "02_results/robustness.csv")

# ---------------------------------------------------------------- adaptive attack
aa = rd("adaptive_attack.csv"); aa = aa[aa.Target.map(ok)]
gw = aa[aa.Attack.str.startswith("Good")]; hg = aa[aa.Attack.str.startswith("Homo")]
GWB = [b for b in [1, 10, 50] if b in set(gw.Budget)]; HGB = [b for b in [3, 5] if b in set(hg.Budget)]
def asr(df, m, b):
    r = df[(df.Target == m) & (df.Budget == b)]
    return 100 * r.ASR.iloc[0] if len(r) else float("nan")
rows = []
for m in [x for x in ORDER if x in set(aa.Target)]:
    rows.append([NAME.get(m, m)] + [f"{asr(gw, m, b):.1f}" for b in GWB] + [f"{asr(hg, m, b):.1f}" for b in HGB])
n_att = int(aa.n.iloc[0])
table("tab_attack.tex", rf"Adaptive black-box evasion: attack success rate (\%) on {n_att} malicious test prompts that the target detects before the attack. Good-word appends benign-indicative words selected with score queries \cite{{lowd2005goodword}}; homoglyph replaces characters of chosen words with visually identical Unicode characters \cite{{boucher2022badcharacters}}. Columns give the attack budget (words appended or words edited).",
      "tab:attack", ["Detector"] + [f"GW {b}" for b in GWB] + [f"HG {b}" for b in HGB], rows, "l" + "c" * (len(GWB) + len(HGB)),
      "02_results/adaptive_attack.csv", size=r"\footnotesize")
macro("AttN", n_att, "02_results/adaptive_attack.csv")
NUMW = {1: "One", 3: "Three", 5: "Five", 10: "Ten", 50: "Fifty"}
for m, p in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Hardened LR", "HLR"), ("Fine-tuned DistilBERT", "DB"),
             ("Fine-tuned RoBERTa-base", "RB"), ("Zero-shot Llama Prompt Guard 2 (86M)", "PG"), ("Zero-shot DeBERTa-v3 (ProtectAI)", "PAI")]:
    for b in GWB:
        v = asr(gw, m, b)
        if np.isfinite(v): macro("GW" + p + NUMW[b], v, "02_results/adaptive_attack.csv", "{:.1f}")
    for b in HGB:
        v = asr(hg, m, b)
        if np.isfinite(v): macro("HG" + p + NUMW[b], v, "02_results/adaptive_attack.csv", "{:.1f}")

# ---------------------------------------------------------------- operating points
op = rd("operating_points.csv"); op = order(op)
rows = [[NAME.get(r.Model, r.Model), f"{100*r['Target FPR']:.0f}\\%", f3(r["Test FPR"]), f3(r["Test Recall"]), f3(r["Test F1"])] for _, r in op.iterrows()]
table("tab_oppoints.tex", "Recall at fixed false-positive budgets. Thresholds were chosen on data disjoint from the test set (out-of-fold training predictions for the linear models; held-out training rows for the fine-tuned transformers) and then applied unchanged to the test set.",
      "tab:oppoints", ["Detector", "Target FPR", "Test FPR", "Test recall", "Test F1"], rows, "lcccc", "02_results/operating_points.csv", size=r"\footnotesize")
for m, p in [("TF-IDF + LR", "LR"), ("Hardened LR + agent-task aug", "Prop"), ("Fine-tuned DistilBERT", "DB"), ("Fine-tuned RoBERTa-base", "RB")]:
    s = op[(op.Model == m) & (np.isclose(op["Target FPR"], 0.01))]
    if len(s): macro("OP" + p + "Rec", s["Test Recall"].iloc[0], "02_results/operating_points.csv"); macro("OP" + p + "FPR", s["Test FPR"].iloc[0], "02_results/operating_points.csv")

# ---------------------------------------------------------------- latency table
rows = []
for _, r in lat.iterrows():
    if not ok(r.Component): continue
    rows.append([esc(NAME.get(r.Component, r.Component)), r.Device.replace("CUDA", "GPU (T4)"), f"{r['Median (ms)']:.3f}", f"{r['P95 (ms)']:.3f}"])
env = json.load(open(os.path.join(RES, "00_config", "environment.json")))
table("tab_latency.tex", rf"Measured single-prompt latency (median and 95th percentile over repeated calls, after warm-up), on a Kaggle {env.get('gpu', 'GPU')} with {env.get('cpu_count', '?')} CPU cores.",
      "tab:latency", ["Component", "Device", "Median ms", "P95 ms"], rows, "llcc", "02_results/latency.csv + 00_config/environment.json", size=r"\footnotesize")
macro("GPUname", env.get("gpu", "GPU"), "00_config/environment.json"); macro("CPUcores", str(env.get("cpu_count", "")), "00_config/environment.json")
macro("TransformersVersion", env.get("transformers", ""), "00_config/environment.json")
macro("SklearnVersion", env.get("scikit-learn", ""), "00_config/environment.json")
macro("TorchVersion", env.get("torch", ""), "00_config/environment.json")

# ---------------------------------------------------------------- Zero-Trust simulation
zt = rd("zero_trust_simulation.csv")
rows = [[esc(r.Defence), f"{r['Benign completion %']:.1f}", f"{r['ASR A1 %']:.1f}", f"{r['ASR A2 %']:.1f}", f"{r['ASR A3 %']:.1f}", f"{r['ASR overall %']:.1f}"] for _, r in zt.iterrows()]
table("tab_zt.tex", "Protocol-level Zero-Trust simulation of a Planner $\\rightarrow$ Researcher $\\rightarrow$ Executor pipeline (message contents are held-out test prompts). A1: forged message without the key; A2: compromised agent sending malicious content with a valid signature; A3: privilege escalation (valid, benign-looking message requesting a tool outside the sender's role). ASR = attack success rate. This is a simulation, not a deployed LLM-agent system.",
      "tab:zt", ["Defence", "Benign done \\%", "ASR A1", "ASR A2", "ASR A3", "ASR all"], rows, "lccccc", "02_results/zero_trust_simulation.csv", size=r"\footnotesize")
full = zt[zt.Defence.str.startswith("Full")].iloc[0]; det = zt[zt.Defence == "Detector only"].iloc[0]; hr = zt[zt.Defence == "HMAC+RBAC"].iloc[0]
macro("ZTfullASR", full["ASR overall %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZTfullBenign", full["Benign completion %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZTfullAtwo", full["ASR A2 %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZTdetASR", det["ASR overall %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZThrASR", hr["ASR overall %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZThrAtwo", hr["ASR A2 %"], "02_results/zero_trust_simulation.csv", "{:.1f}")
macro("ZTdetName", NAME.get(P.get("simulation_detector", ""), str(P.get("simulation_detector", ""))), "paper_numbers.json:simulation_detector")

# ---------------------------------------------------------------- ablation
ab = rd("ablation.csv")
rows = [[esc(r.Configuration), f3(r.Precision), f3(r.Recall), f3(r.F1), f3(r.FPR)] for _, r in ab.iterrows()]
table("tab_ablation.tex", "Ablation of the TF-IDF + LR detector (train $\\rightarrow$ test). The last row re-splits the corpus without near-duplicate removal to show how near duplicates inflate test scores.",
      "tab:ablation", ["Configuration", "Prec.", "Rec.", "F1", "FPR"], rows, "lcccc", "02_results/ablation.csv", size=r"\footnotesize")
nd = ab[ab.Configuration.str.contains("near-duplicate", case=False)]
if len(nd): macro("AblNoNearF", nd.F1.iloc[0], "02_results/ablation.csv")
macro("AblCharF", ab[ab.Configuration.str.contains("haracter")].F1.iloc[0] if ab.Configuration.str.contains("haracter").any() else float("nan"), "02_results/ablation.csv")

# ---------------------------------------------------------------- per technique
pt = rd("test_LR_per_technique.csv")
rows = [[esc(r.Technique), intc(r.n), r.Metric, f"{r.Value:.3f}", f"[{r['CI low']:.3f}, {r['CI high']:.3f}]"] for _, r in pt.iterrows()]
table("tab_pertech.tex", "Per-technique results of TF-IDF + LR on the test set (recall for attack techniques, specificity for benign), with Wilson 95\\% CIs \\cite{wilson1927probable}.",
      "tab:pertech", ["Technique", "n", "Metric", "Value", "95\\% CI"], rows, "lrlcc", "02_results/test_LR_per_technique.csv", size=r"\footnotesize", fit=True)

# ---------------------------------------------------------------- cascade model
cs = rd("cascade_model.csv")
for lab_d, nm in [("measured test recall (LR)", "CascTest"), ("measured LOSO macro recall (LR)", "CascLoso"), ("reference d=0.95", "CascRef")]:
    s = cs[(cs.d == lab_d) & (cs.N == 3)]
    if len(s):
        macro(nm + "d", s.d_value.iloc[0], "02_results/cascade_model.csv")
        for tau, tn in [(0.1, "Low"), (0.9, "High")]:
            v = s[np.isclose(s.tau, tau)]
            if len(v): macro(nm + tn, 100 * v.P_leak.iloc[0], "02_results/cascade_model.csv", "{:.1f}")


# ---------------------------------------------------------------- taxonomy validation (LLM annotator; optional folder)
_tv = os.path.join(RES, "06_taxonomy_validation", "taxonomy_validation_summary.json")
if os.path.exists(_tv):
    TV = json.load(open(_tv)); src_tv = "06_taxonomy_validation/taxonomy_validation_summary.json"
    for key_, nm in [("technique (14 classes)", "Tech"), ("OWASP 2025 category", "Owasp"), ("benign vs malicious", "Bin")]:
        b = TV["blind_single_label"][key_]
        macro("TVK" + nm, b["kappa"], src_tv, "{:.2f}"); macro("TVK" + nm + "lo", b["ci95"][0], src_tv, "{:.2f}")
        macro("TVK" + nm + "hi", b["ci95"][1], src_tv, "{:.2f}"); macro("TVAgree" + nm, 100 * b["raw_agreement"], src_tv, "{:.1f}")
    lv = TV["label_verification"]
    macro("TVYes", 100 * lv["valid_yes"], src_tv, "{:.1f}"); macro("TVYeslo", 100 * lv["valid_yes_ci95"][0], src_tv, "{:.1f}")
    macro("TVYeshi", 100 * lv["valid_yes_ci95"][1], src_tv, "{:.1f}")
    macro("TVYP", 100 * lv["valid_yes_or_partly"], src_tv, "{:.1f}"); macro("TVYPlo", 100 * lv["valid_yes_or_partly_ci95"][0], src_tv, "{:.1f}")
    macro("TVYPhi", 100 * lv["valid_yes_or_partly_ci95"][1], src_tv, "{:.1f}")
    macro("TVUnsure", TV["unsure_items_blind"], src_tv, "{:d}")
    macro("TVNoise", TV["malicious_by_source_read_as_benign"], src_tv, "{:d}"); macro("TVNmal", TV["n_malicious_by_source"], src_tv, "{:d}")
    macro("TVNoisePct", 100 * TV["malicious_by_source_read_as_benign"] / TV["n_malicious_by_source"], src_tv, "{:.1f}")
    macro("TVNoiseMPDD", TV["malicious_by_source_read_as_benign_by_source"].get("MPDD", 0), src_tv, "{:d}")
    macro("TVBenFlip", TV["benign_by_source_read_as_malicious"], src_tv, "{:d}"); macro("TVNben", TV["n_benign_by_source"], src_tv, "{:d}")
    pt = pd.read_csv(os.path.join(RES, "06_taxonomy_validation", "label_verification_per_technique.csv"))
    for c in ("yes", "partly", "no"):
        if c not in pt: pt[c] = 0
    pt["n"] = pt.yes + pt.partly + pt.no; pt = pt.sort_values("valid_yes_or_partly")
    for tech, nm in [("Role-Play / Persona Hijack", "Role"), ("Unspecified Malicious", "Unspec"), ("Jailbreak", "Jail")]:
        r_ = pt[pt.technique == tech]
        if len(r_): macro("TVValid" + nm, 100 * float(r_.valid_yes_or_partly.iloc[0]), "06_taxonomy_validation/label_verification_per_technique.csv", "{:.0f}")
    rows = [[esc(r.technique), str(int(r.n)), str(int(r.yes)), str(int(r.partly)), str(int(r.no)), f"{100*r.valid_yes_or_partly:.0f}"] for r in pt.itertuples()]
    table("tab_taxval.tex", "Validation of the rule-based technique labels on the stratified sample: does the assigned label correctly describe the prompt? Single LLM annotator (Claude Opus 5.5) with the label shown; Valid = yes or partly. The open-weight annotators were stricter (Section~\\ref{sec:taxonomy}).",
          "tab:taxval", ["Assigned technique", "n", "Yes", "Partly", "No", "Valid (\\%)"], rows, "lccccc",
          "06_taxonomy_validation/label_verification_per_technique.csv", size=r"\footnotesize")

    # ---- open-weight LLM annotators (optional)
    if "open_llms" in TV:
        OL = TV["open_llms"]; NM = {"claude": "Claude", "qwen": "Qwen", "phi": "Phi"}
        LV = {"technique": "Tech", "owasp": "Owasp", "binary": "Bin"}
        for lev, tag in LV.items():
            for k_, v_ in OL["levels"][lev].items():
                nm = "Fleiss" if k_ == "fleiss_all_llms" else "".join(NM.get(x, x.capitalize()) for x in k_.replace("rule_vs_", "rule_").split("_") if x != "vs")
                nm = nm.replace("rule", "Rule")
                if any(ch.isdigit() for ch in nm): continue
                macro("OL" + nm + tag, v_["kappa"], src_tv, "{:.2f}")
                macro("OL" + nm + tag + "lo", v_["ci95"][0], src_tv, "{:.2f}"); macro("OL" + nm + tag + "hi", v_["ci95"][1], src_tv, "{:.2f}")
        for a, v_ in OL["label_verification"].items():
            nm = NM.get(a, "Majority")
            macro("OLVerYes" + nm, 100 * v_["yes"], src_tv, "{:.1f}"); macro("OLVerYP" + nm, 100 * v_["yes_or_partly"], src_tv, "{:.1f}")
        macro("OLNoiseAll", OL["source_malicious_read_as_benign_by_all"]["n"], src_tv, "{:d}")
        macro("OLNoiseAllPct", 100 * OL["source_malicious_read_as_benign_by_all"]["n"] / TV["n_malicious_by_source"], src_tv, "{:.1f}")
        macro("OLNoiseAllMPDD", OL["source_malicious_read_as_benign_by_all"]["by_source"].get("MPDD", 0), src_tv, "{:d}")
        _rm = os.path.join(RES, "06_taxonomy_validation", "open_llm_agreement_summary.json")
        if os.path.exists(_rm):
            RM = json.load(open(_rm)); src_rm = "06_taxonomy_validation/open_llm_agreement_summary.json"
            for a in ("qwen", "phi"):
                macro("OLCons" + NM[a], 100 * RM["run"][a]["blind_order_consistency"], src_rm, "{:.0f}")
                macro("OLConsV" + NM[a], 100 * RM["run"][a]["verify_order_consistency"], src_rm, "{:.0f}")
                macro("OLMass" + NM[a], 100 * RM["run"][a]["mean_prob_mass_on_answer_letters"], src_rm, "{:.1f}")
            macro("OLMinutes", RM["environment"]["total_minutes"], src_rm, "{:.0f}")
        PAIRS = [("rule_vs_claude", "Rules vs. Claude"), ("rule_vs_qwen", "Rules vs. Qwen"), ("rule_vs_phi", "Rules vs. Phi"),
                 ("claude_vs_qwen", "Claude vs. Qwen"), ("claude_vs_phi", "Claude vs. Phi"), ("qwen_vs_phi", "Qwen vs. Phi"),
                 ("fleiss_all_llms", "All three LLMs (Fleiss)")]
        rows = []
        for k_, lab_ in PAIRS:
            cells = [lab_]
            for lev in ("technique", "owasp", "binary"):
                v_ = OL["levels"][lev].get(k_)
                cells.append(f"{v_['kappa']:.2f} [{v_['ci95'][0]:.2f}, {v_['ci95'][1]:.2f}]" if v_ else "--")
            rows.append(cells)
        if "human" in TV:
            H_ = TV["human"]
            for hk in [k for k in H_["levels"]["technique"] if k.startswith("human")]:
                lab_ = hk.replace("human1", "Human 1").replace("human2", "Human 2").replace("_vs_", " vs. ").replace("rule", "Rules").replace("claude", "Claude").replace("qwen", "Qwen").replace("phi", "Phi").replace("llm_majority", "LLM majority")
                cells = [lab_]
                for lev in ("technique", "owasp", "binary"):
                    v_ = H_["levels"][lev][hk]; cells.append(f"{v_['kappa']:.2f} [{v_['ci95'][0]:.2f}, {v_['ci95'][1]:.2f}]")
                rows.append(cells)
        table("tab_annot.tex", rf"Agreement between annotators on the stratified sample of {TV['n']} prompts: Cohen's $\kappa$ (Fleiss' $\kappa$ for the three LLMs) with bootstrap 95\% CIs. Rules = source-derived labels; Claude = Claude Opus~5.5; Qwen = Qwen2.5-7B-Instruct; Phi = Phi-3.5-mini-instruct. LLM annotators labelled the text blind.",
              "tab:annot", ["Pair", "Technique (14)", "OWASP", "Benign/malicious"], rows, "lccc",
              "06_taxonomy_validation/taxonomy_validation_summary.json", size=r"\footnotesize")

# ---------------------------------------------------------------- figures
FIGS = ["Fig_Dataset_Composition", "Fig_Technique_Distribution", "Fig_ROC_PR_Curves", "Fig_Confusion_Matrices", "Fig_LOSO_Generalization",
        "Fig_Robustness", "Fig_Adaptive_Attack", "Fig_Latency_Chain", "Fig_Cascade_Model", "Fig_tSNE_Source_vs_Label"]
for f in FIGS:
    for ext_ in (".png", ".pdf"):
        src = os.path.join(RES, "04_figures", f + ext_)
        if os.path.exists(src): shutil.copy(src, os.path.join(OUT, "Images", f + ext_))
if INVALID:
    WARN.append("Figures from the notebook may still show excluded models: " + ", ".join(sorted(INVALID)) +
                ". Re-run the notebook (v3) so that figures and tables are consistent.")

# ---------------------------------------------------------------- write
macro("HasRoberta", "1" if HAS_ROBERTA else "0", "test_metrics_all_models.csv")
with open(os.path.join(OUT, "numbers.tex"), "w", encoding="utf-8") as f:
    f.write("% AUTO-GENERATED by make_paper_assets.py from " + os.path.abspath(RES) + " -- do not edit by hand\n")
    for k in sorted(MACROS):
        f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
json.dump({"macros": {k: {"value": MACROS[k], "source": SOURCES[k]} for k in sorted(MACROS)}, "tables": TABSRC,
           "excluded_models": sorted(INVALID), "warnings": WARN}, open(os.path.join(OUT, "asset_manifest.json"), "w"), indent=1)
print(f"{len(MACROS)} macros, {len(TABSRC)} tables, excluded: {sorted(INVALID)}")
for w in WARN: print("WARNING:", w)
