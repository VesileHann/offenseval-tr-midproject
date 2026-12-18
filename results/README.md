# Results

| Path | Content |
|---|---|
| `summary.json` | Every v2 number used in the report: baseline curves, error audit, LLM means, thresholds, timing |
| `baseline/dev_curve.json` | TF-IDF dev curve and 30,000-label score |
| `baseline/test_curve.json` | Frozen-test baseline and 10,000-resample CI |
| `baseline/test_predictions.csv` | One prediction per official test tweet |
| `baseline/{train,dev,test}_ids.csv` | The fixed split |
| `baseline/subsets.csv` | Shared training subsets, size × subset × id |
| `errors/dev_errors.tsv` | All 275 dev errors |
| `errors/audit.json` | 60-error audit: categories, counts, one example each |
| `llm/<model>/` | One run JSON plus calibration, development and frozen-test score CSVs; v2 and v3 runs include the same files. v2 files add a `_v2` tag and `log_option_mass`; v3 adds answer positions and prefixes. The run JSON records the threshold, scoring version, calibration/dev F1 and timing. |
| `llm/<model>/*_test_scores.csv` | Frozen-test scores and predictions, written after the method freeze; no test labels |
| `finetune/<model>/` | One JSON plus dev and test score CSVs per fine-tuning run (BERTurk, XLM-R-base); 750-label CV runs add `_cv_oof.csv` and `threshold_method: "cv"` |
| `diagnostics/` | Per-model option-token diagnostics: v1/v2 prompt, BOS count, top tokens and option mass |
| `contamination/` | First-100 test-tweet generation check: exact completion, parsed A/B label, agreement and no verbatim copy; summary covers five models including Gemma-4-26B-A4B |
| `ablation_b_summary.json` | English-instruction ablation B on dev (3 runs) and its paired interval |
| `test_summary.json` | Frozen-test v2 macro-F1, bootstrap intervals and the pre-specified paired comparisons, including the exploratory Gemma-4-26B-A4B |
| `test_summary_v3.json` | v3 multi-token frozen-test summary, written by `scripts/evaluate_test.py --scoring v3`; Ablation C, kept separate from the primary v2 results (includes 26B, identical to its v2) |
| `tau0_test_check.json` | Post-hoc: v2 LLM test macro-F1 at the default threshold τ = 0 vs. calibrated (`scripts/tau0_test_check.py`) |
| `zero_shot_diagnostics.json` | Zero-shot thresholds and score distributions: F1 at 0, best threshold, ROC-AUC |
| `figures/` | Figures used in the deck |
| `timing_tfidf.json`, `timing_from_logs.json` | CPU latency and historical GPU timing (superseded for v2) |
| `matched/` | Six Gemma-2-9B L4 development runs with paired score columns, runtime and bootstrap summary |
| `paper_analysis.json` | Secondary intervals, calibration curves, speed ranges, matched gaps and error overlap |
| `timing_berturk.json` | BERTurk inference speed on the 1,756-tweet dev set (L4, fp16, batch 16) |

The test set was scored once for the deterministic TF-IDF baseline. The method
test results are frozen and `test_summary.json` is authoritative. v3 multi-token
score files are archived under `llm/<model>/fewshot_v3_run*` as Ablation C and
kept separate from the v2 summaries; `test_summary_v3.json` holds their test
summary.

Calibration, development and frozen-test score files are complete for v2 and
v3, including the exploratory `gemma-4-26b-a4b` model (NF4 MoE-expert packing;
batch 16 on an L4). Each run JSON records the threshold, calibration F1 and
development F1; v3 test metadata JSONs are also archived for every run.
