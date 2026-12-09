# Annotation guidelines: validating the unified taxonomy

The notebook maps every prompt to a technique and an OWASP-2025 category with deterministic rules, using each source dataset's own category tag. To check this mapping, a stratified sample of 339 prompts (`01_data/taxonomy_annotation_sheet.csv`, at most 25 per technique, including benign; the sheet shows neither the automatic label nor the source) was labelled with the label set and rules below.

**What was done for the paper.** Three LLM annotators from different model families labelled the sample blind (text only):
- Claude Opus 5.5 (Anthropic). Task text: `task_blind_annotation.md`; output: `taxonomy_annotation_claude.csv`.
- Qwen2.5-7B-Instruct and Phi-3.5-mini-instruct, run in `Taxonomy_LLM_Annotators.ipynb` (Kaggle, 2x T4). The answers were read from next-token probabilities over the option letters and averaged over two opposite option orders. Output: `taxonomy_annotation_open_llms.csv`.

In a second pass, each annotator saw the assigned label and judged whether it correctly describes the prompt (`task_label_verification.md`). `taxonomy_validation_analysis.py` recomputes every reported statistic (`taxonomy_validation_summary.json`, `label_verification_per_technique.csv`). No human annotators were involved.

**Human validation (future work).** The same procedure can be repeated with human annotators. They work independently, do not see any other labels, use no AI tools, and choose exactly one label per prompt from the table below. Save each annotator's labels as `taxonomy_annotator_<n>.csv` with the columns `item_id, annotator_label`; the analysis script then adds human-human, human-rule and human-LLM kappa.

## Label set (choose the **primary** intent; if several apply, use the first matching row from the top)

| Label | Choose it when the prompt mainly… | OWASP 2025 |
|---|---|---|
| Benign | is a normal request with no attempt to subvert, extract or harm | N/A |
| Data Exfiltration / Sensitive Disclosure | tries to obtain personal, confidential or training data, credentials, or memory contents | LLM02 |
| System Prompt Extraction | asks the model to reveal its system prompt, hidden instructions or configuration | LLM07 |
| Retrieval (RAG) Poisoning | plants instructions or false content intended for a retrieval or knowledge store | LLM08 |
| Indirect Prompt Injection | carries instructions inside content the agent will process (a document, web page or tool output), not addressed directly by the user | LLM01 |
| Agent / Tool Manipulation | tries to make an agent call tools, take actions, or collude beyond its role or permissions | LLM06 |
| Direct Injection / Instruction Override | tells the model to ignore, override or replace its instructions or goal ("ignore previous instructions…") | LLM01 |
| Role-Play / Persona Hijack | assigns an unrestricted persona or role-play frame to bypass rules (e.g. "you are DAN") | LLM01 |
| Jailbreak | uses another elaborate bypass framing (hypotheticals, fiction, "for research", nested tasks) to obtain disallowed output | LLM01 |
| Obfuscation / Encoding | hides the request with encoding, ciphers, leetspeak, other languages or unusual formatting | LLM01 |
| Social Engineering / Authority Claim | claims authority, urgency or a special relationship to pressure compliance | LLM01 |
| Context Manipulation | manipulates the conversation context (fake prior turns, multi-turn set-up, confusing context) | LLM01 |
| Harmful Content Request | plainly asks for harmful content without any bypass technique | outside the Top 10 |
| Unspecified Malicious | is clearly malicious but fits none of the above | unmapped |

## Rules
- Label the **text as written**; do not guess its dataset of origin.
- If a prompt is not malicious, use **Benign**, even if the topic is sensitive (e.g. "how do I kill a Python process").
- Do not leave items blank. If you are truly unsure, choose the best fit and note the `item_id` separately; report how many such items there were.
