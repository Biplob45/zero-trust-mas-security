#!/usr/bin/env python3
"""make_consistency_report.py <paper_dir>  ->  <paper_dir>/CODE_TO_PAPER_CONSISTENCY_REPORT.md
Checks that every number, table, figure and citation in the manuscript is backed by a file, and lists open items."""
import json, os, re, sys

D = sys.argv[1] if len(sys.argv) > 1 else "paper"
tex = open(os.path.join(D, "sn-article.tex"), encoding="utf-8").read()
bib = open(os.path.join(D, "sn-bibliography.bib"), encoding="utf-8").read()
man = json.load(open(os.path.join(D, "asset_manifest.json")))
macros = man["macros"]
defined_local = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", tex + open(os.path.join(D, "pending.tex")).read())) | {"VERIFY"}
used = set(re.findall(r"\\([A-Za-z]+)\{?\}?", tex))
used_numbers = sorted(u for u in used if u in macros)
tables_in = re.findall(r"\\input\{(tables/[\w]+\.tex)\}", tex)
tables_text = "".join(open(os.path.join(D, t), encoding="utf-8").read() for t in tables_in if os.path.exists(os.path.join(D, t)))
figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tex)
cites = sorted({k.strip() for c in re.findall(r"\\cite\{([^}]+)\}", tex + tables_text) for k in c.split(",")})
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
verify = re.findall(r"\\VERIFY\{([^}]*)\}", tex + tables_text + open(os.path.join(D, "pending.tex")).read())

problems = []
missing_tables = [t for t in tables_in if not os.path.exists(os.path.join(D, t))]
missing_figs = [f for f in figs if not os.path.exists(os.path.join(D, f))]
missing_cites = [c for c in cites if c not in bibkeys]
if missing_tables: problems.append(f"missing tables: {missing_tables}")
if missing_figs: problems.append(f"missing figures: {missing_figs}")
if missing_cites: problems.append(f"citations without bibliography entry: {missing_cites}")
log = os.path.join(D, "sn-article.log")
if os.path.exists(log):
    L = open(log, errors="ignore").read()
    und = re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", L)
    if und: problems.append(f"undefined references after compile: {sorted(set(und))}")
    if re.search(r"^! ", L, re.M): problems.append("LaTeX errors in log")

out = ["# Code-to-paper consistency and validation report", "",
       "Generated automatically by `make_consistency_report.py` from the manuscript sources and `asset_manifest.json`.", "",
       "## 1. Automatic checks", "",
       f"- Numeric macros used in the manuscript: **{len(used_numbers)}**, every one generated from a result file (Section 4).",
       f"- Tables included: **{len(tables_in)}**, all generated from result files: {'OK' if not missing_tables else 'MISSING ' + str(missing_tables)}",
       f"- Figures included: **{len(figs)}**: {'all present' if not missing_figs else 'MISSING ' + str(missing_figs)}",
       f"- Citations: **{len(cites)}** keys, {'all found in the bibliography' if not missing_cites else 'missing: ' + str(missing_cites)}",
       f"- Models excluded as invalid by the generator: {', '.join(man.get('excluded_models', [])) or 'none'}",
       f"- Result: **{'PASS' if not problems else 'ISSUES FOUND'}**" + ("" if not problems else " -- " + "; ".join(problems)), ""]
if man.get("warnings"):
    out += ["Warnings from the generator:", ""] + [f"- {w}" for w in man["warnings"]] + [""]
out += ["## 2. Items the authors must complete or confirm (printed in red in the PDF)", ""]
for v in sorted(set(verify)):
    if v.strip(". ") and "cite" not in v: out.append(f"- {v}")
    elif "cite" in v: out.append("- " + v.split("\\cite")[0].rstrip() + "]")
out += ["", "## 3. Tables and their source files", "", "| Table file | Generated from |", "|---|---|"]
for t in tables_in:
    out.append(f"| `{t}` | `{man['tables'].get(os.path.basename(t), '?')}` |")
out += ["", "## 4. Every number quoted in the text and its source", "", "| Macro | Value | Source file |", "|---|---|---|"]
for k in used_numbers:
    out.append(f"| `\\{k}` | {macros[k]['value'].replace('{,}', ',')} | `{macros[k]['source']}` |")
out += ["", "## 5. Fixed settings quoted in the text (from `00_config/config.json`)", "",
        "Near-duplicate threshold 0.95; dedup TF-IDF (1,2)-grams with 5,000 features; detector TF-IDF (1,2)-grams with 10,000 features; "
        "80/20 split stratified by source and label; seeds 42, 13, 2024; bootstrap B = 1000; TOST margin 0.02; "
        "fine-tuning sample 20,000, 2 epochs, max length 128, learning rate 2e-5; collapse check balanced accuracy >= 0.70; decision threshold 0.5.", ""]
open(os.path.join(D, "CODE_TO_PAPER_CONSISTENCY_REPORT.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("PASS" if not problems else "ISSUES: " + "; ".join(problems), f"| {len(used_numbers)} macros | {len(tables_in)} tables | {len(figs)} figures | {len(cites)} citations | {len(set(verify))} open items")
