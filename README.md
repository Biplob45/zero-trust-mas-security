# How Far Can Prompt-Level Detection Secure Multi-Agent LLM Systems?

Code, results and reproducibility material for the article

> Md. Badiuzzaman Biplob and Atiqur Rahman. *How Far Can Prompt-Level Detection Secure Multi-Agent LLM Systems? An OWASP-Aligned Corpus, Zero-Trust Gating, and Cross-Source Evaluation.* (under review, 2026)

Data (corpus, splits, taxonomy mapping): Zenodo, DOI [10.5281/zenodo.24990591](https://doi.org/10.5281/zenodo.24990591)

## What is here

| Folder | Content |
|---|---|
| `notebooks/zero_trust_mas_security_v3_executed.ipynb` | The single authoritative experiment notebook, with the outputs of the run reported in the paper (Kaggle, Tesla T4, 4.0 h, no cell errors) |
| `notebooks/Taxonomy_LLM_Annotators.ipynb` | Taxonomy validation with two open-weight LLM annotators (Qwen2.5-7B-Instruct, Phi-3.5-mini-instruct; Kaggle, 2x T4) |
| `results/` | All outputs of that run: configuration (`00_config`), result tables (`02_results`), LaTeX tables (`03_tables`), figures (`04_figures`), logs (`05_logs`), taxonomy validation (`06_taxonomy_validation`) and `paper_numbers.json` |
| `paper_tools/` | `make_paper_assets.py` turns `results/` into every number, table and figure of the manuscript; `make_consistency_report.py` checks that each one is traceable to a result file; `taxonomy_validation_analysis.py` recomputes the annotation statistics |

## Reproduce the experiments

1. Create two Kaggle datasets from the source files listed in `results/00_config/` and the paper's Table 1 (eight public datasets; links in the bibliography).
2. Open `notebooks/zero_trust_mas_security_v3_executed.ipynb` on Kaggle, attach the datasets, choose **GPU T4**, turn **Internet on**, and add a Kaggle secret `HF_TOKEN` with access to `meta-llama/Llama-Prompt-Guard-2-86M` (only needed for that baseline).
3. Run with **Save Version -> Save & Run All**. The run writes `results.zip`.
4. Optional: regenerate the manuscript numbers with
   `python paper_tools/make_paper_assets.py <unzipped results> <paper folder>` and check them with
   `python paper_tools/make_consistency_report.py <paper folder>`.

Seeds 42, 13 and 2024 are fixed. Three independent runs reproduced the corpus, the splits, all classical models and DistilBERT exactly.

## Licences

- **Code** (notebooks, scripts): MIT, see `LICENSE`.
- **Our results, labels, splits and annotations**: CC BY 4.0.
- **Prompt texts** remain under the licence of their source dataset (MIT, Apache-2.0 or CC0-1.0; see the paper's Table 1 and the `source_licence` column of the corpus on Zenodo).
- The benign augmentation data (including Dolly-15k, CC BY-SA 3.0) and the external evaluation sets are **not** redistributed. The notebook downloads them from their providers.

## Responsible use

The corpus contains real jailbreak and prompt-injection examples collected from public datasets for defensive research. Adaptive-attack word lists and trained model weights are not released.

## Citation

See `CITATION.cff`, or cite the article above once published.
