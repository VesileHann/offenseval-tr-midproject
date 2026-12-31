# Team 10 presentation review

Reviewed 21 December 2026 against the CSE 484 / 654 Final Project Presentation assignment.
The [submission PDF](output/Team10_Final.pdf) contains 14 talk slides and 12 appendix pages. The numerical checks support the answer on slide 1. Both reproduction commands are listed below.

## Audience review on 22 December 2026

The follow-up review in [PR #13](https://github.com/paysis/offenseval-tr-midproject/pull/13) clarified the AI assistant’s role in proposing error categories on slide 12 and revised the English translations on slide 13. Slide 22 now explains why the exploratory Gemma-4-26B-A4B comparison never passed the decision rule. Even at 30,000 labels, BERTurk’s development lead was only 0.007.

We then revised the examples for a classroom audience.

- Slide 3 opens with an excerpt from development tweet 15953 about lost sunglasses. The offensive label applies to the full tweet. Slide 13 returns to this ambiguous case in the error analysis.
- Slide 13 shortens the personal criticism and summarizes the political reference and direct insult. Quotation marks identify verbatim Turkish excerpts. The criticism row retains “Let them pay for it.”
- The [paper](../paper/Team10_Research_Article_Draft_final_typst.pdf) reports the counts for implicit insults and masked profanity without repeating a dehumanizing comparison. The ethics section describes this choice.

The sample, category counts and model results are unchanged. We rebuilt the 26-page presentation and 15-page paper, checked the revised slides in the PDF and a LibreOffice rendering of the PowerPoint, and added speaker notes to pages 1–14 of the PowerPoint. Appendix A6 retains the required tool disclosure. The rehearsal timings predate the revised examples.

## Assignment coverage

| Requirement | Pages | Evidence |
|---|---|---|
| 1. Title, question and negative result | 1 | Team 10, Vesile Han and Gürkan Göztepeli as research leads, Mert Uğur and Utku Gökçek as members |
| 2. Motivation and related work | 2 | Class imbalance, two earlier studies and the differences in the present study |
| 3. Data | 3 | Official source, annotation licence, tweet terms, split counts, real example, frozen test and duplicate-text disclosure |
| 4. Method and baseline | 4–5 | Same subsets, TF-IDF logistic regression, BERTurk and the 8 + 742 prompt strategy. The baseline comparison changes the classifier pipeline. Slides 9–11 isolate individual components. |
| 5. Evaluation | 6 | Mean macro-F1, seeds, 10,000 paired resamples, minimum gap of 0.020 and positive one-sided lower bound |
| 6. Main results | 7–8 | Four systems with SD, baseline comparison and sensitivity to run sampling |
| 7. Ablations | 9–11 | Vesile presents the encoder swap on 9. Gürkan presents the matched language comparison on 10 and the post-hoc threshold comparison on 11. |
| 8. Error analysis | 12–13 | 36 errors sampled from 235 BERTurk errors, seven categories with counts and examples, matched baseline comparison |
| 9. Conclusion | 14 | Answer, limits and next experiment. Stop here for questions. |
| A1 | 15 | 105 words including the main results |
| A2 | 16–22 | Baselines, encoders, prompting, thresholds, scoring, budgets, language, compute and spread. Missing settings and single-run spread are identified. |
| A3 | 23 | Changes and documented proposal feedback. No separate mid-project feedback was found in the project files. |
| A4 | 24 | Linked references for the corpus, two related studies, BERTurk, XLM-R, Qwen3, Gemma 2 and Gemma 4 |
| A5 | 25 | Repository, one tested command, seeds and software versions. The linked repository contains the scripts. |
| A6 | 26 | Named contributions, shared work and AI use including the new error categories |

## Verification against the archive

- Rebuilt the split from the official ZIP, checked its hash, and compared IDs. No IDs cross splits. No training text occurs in test. Development ID 16201 and test ID 16570 share a text and the NOT label. Both remain in the official data.
- Recomputed classification scores from 46 encoder runs and 50 LLM run records with scikit-learn. Three historical v1 records have development predictions only (Gemma-2 run 1 and the Gemma-2 and Qwen3-8B zero-shot runs). Their F1 can be checked, but missing raw scores cannot be reconstructed. Checked the six matched language runs separately.
- Refit the CPU baseline across all budgets in an isolated directory. Both curves, full-data intervals, split files, test predictions and 275 development error rows matched. Historical and regenerated audit files differ in descriptive wording and fields. Category counts and example IDs agree. The original CPU metadata lists pandas 3.0.6 and the rerun used 3.1.1.
- Regenerated both frozen summaries byte for byte. Rebuilt the development summary, secondary comparisons, matched-language analysis, default-threshold check and generated paper tables in a scratch copy. These outputs matched the archive. Checked all 500 format-diagnostic records against test IDs and labels.
- The additional matched TF-IDF comparison gave a BERTurk gain of 0.1413 with a two-sided paired 95% interval of 0.1278 to 0.1550. The pre-specified gaps were +0.0437 against Qwen and −0.0093 against Gemma. Only Qwen cleared both requirements.
- With the same Turkish examples, GPU, precision, example order and calibration procedure, English instructions changed 178 of 5,268 decisions across three matched Gemma-2-9B development runs. They fixed 98 errors and introduced 80. The paired 95% interval for the macro-F1 change included zero. These counts are predictions across runs, not distinct tweets.
- For each of five models, the threshold check compares the saved v2 scores at zero and at each run’s original calibrated threshold. The two-sided intervals resample the same test tweets 10,000 times with seed 42 and hold the three runs fixed. These are exploratory, per-model intervals without a multiple-comparison adjustment. They do not estimate uncertainty across new training subsets.
- The development mean first exceeded the 12B and 14B reference scores at 2,000 labels. At 6,000 labels both comparisons first passed the rule. The fixed-threshold test scores on page 17 are descriptive post-hoc calculations from saved scores. No model, threshold or archived result changed.
- The project test suite passed all 37 tests. The PDF passed compilation and page-count checks, and the PowerPoint contains 26 slides with speaker notes on pages 1–14. We reviewed every page of the submission PDF alongside a LibreOffice rendering of the PowerPoint. The [synthetic rehearsal](REHEARSAL.md) took 11:50 to 13:55 including handoffs. A live team rehearsal and fresh GPU training were outside this check.

## Reproduction and delivery

Run from the project root with the official ZIP and saved results.

```sh
uv run python presentation/check_results.py
uv run python presentation/check_ablations.py
bash scripts/reproduce.sh verify
uv run --extra dev python -m pytest -q
```

The audit checks the stored outputs. It cannot independently establish the historical timing of the freeze, absence of pretraining exposure, or agreement between human reviewers. The seven categories assigned to 36 errors are AI-assisted judgments from one BERTurk run. The earlier team audit of 60 full-data baseline errors is separate.

Before submission, check the Teams schedule, confirm any feedback received outside the project files and practice the handoffs together. Each member must upload the same Team10_Final.pdf to Teams by 23 December at 23:59. Present from that PDF and allow three minutes for questions.
