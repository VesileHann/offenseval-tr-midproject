# Team 10 presentation guide

Use this with [REHEARSAL.md](REHEARSAL.md) and the submission PDF
[Team10_Final.pdf](output/Team10_Final.pdf). The talk is pages 1–14; pages 15–26
are the graded appendix and should stay closed unless someone asks a detail
question. Hard stop is 15:00; leave three minutes for questions.

The same page 1–14 speaker notes are stored in the PowerPoint notes pane
(`output/OffensEval-TR.pptx`). The appendix pages have no speaker notes.
The timings and speaker split below are the suggested ones from `REHEARSAL.md`.
The scripts are written in plain, spoken English for roughly 110–120 words per
minute, with pauses for pointing at tables. They are cues, not a script to read
word for word. Swap names if your team changes the speaking order.

## Prep plan for under one hour

1. **0–5 min:** Read this guide once. Highlight the numbers on pages 3, 7, and 11.
2. **5–15 min:** Read your own slide notes aloud once. Say the handoff lines out loud.
3. **15–30 min:** Run the full talk with a timer. Aim to reach page 14 by 13:30–14:00.
4. **30–42 min:** Run it again, starting from page 7. Practice page 14 without notes.
5. **42–52 min:** Read the Q&A section and the late-clock cues below.
6. **52–60 min:** Final pass: page 1, all handoffs, and the two or three numbers you keep forgetting.

## Speaking order and timing

| Start | Page | Speaker | Job in one sentence |
|---|---|---|---|
| 0:00 | 1 | Mert | Ask the question and give the “no” answer. |
| 0:49 | 2 | Mert | Show why accuracy hides every missed offense. |
| 1:38 | 3 | Mert | Present the frozen data split and the sunglasses example. |
| 3:10 | 4 | Utku | Compare the two classifiers on identical subsets. |
| 3:55 | 5 | Utku | Explain how both methods use all 750 labels. |
| 4:42 | 6 | Utku | State the improvement rule fixed before test. |
| 5:36 | 7 | Vesile | Give the main result and the Gemma inconclusive result. |
| 6:34 | 8 | Vesile | Explain what happened when runs and tweets were resampled. |
| 7:30 | 9 | Vesile | Compare BERTurk with multilingual XLM-R. |
| 8:41 | 10 | Gürkan | Compare Turkish and English instructions for Gemma. |
| 9:54 | 11 | Gürkan | Show how calibration changed Gemma most. |
| 11:10 | 12 | Mert | Compare corrected and newly introduced errors. |
| 12:06 | 13 | Utku | Walk through the 36 sampled errors. |
| 13:00 | 14 | Utku | Answer “no,” give limits and next steps. |
| 13:55 | End | All | Invite questions and leave page 14 up. |

---

## Page 1 · 0:00–0:49 · Mert
**Goal:** Give the question and the negative result on the first slide.

**Speaker notes:**
> Good morning. We're Team 10: Vesile and Gürkan are the research leads, and Mert and Utku are the other two members. Our question is simple. With only 750 labelled Turkish tweets, can a fine-tuned BERTurk beat both Qwen3-8B and Gemma-2-9B? The short answer is no. BERTurk beat Qwen, but the comparison with Gemma was inconclusive. In the next fifteen minutes we'll show you the data, the rule we fixed before looking at the test set, and what we think that means in practice.

**Handoff:** None. Continue to page 2.
**If you blank:** “750 labels, two big LLMs, and the answer is not a clean yes.”

## Page 2 · 0:49–1:38 · Mert
**Goal:** Make the class imbalance and the two related studies clear.

**Speaker notes:**
> Our test set has 3,528 tweets, and only 716 of them are offensive. That means a classifier that always says “not offensive” gets 79.7% accuracy. It gets all 2,812 non-offensive tweets right, and misses every single offensive tweet. That is why we use macro-F1, which gives both classes equal weight instead of letting the majority class dominate. Our question follows two recent papers. Pecher et al. asked how many labels fine-tuning needs on English tasks. Şeker et al. located hateful phrases in Turkish tweets. We ask the label-budget question for Turkish tweet classification, and we use labelled examples to set a threshold.

**Handoff:** None. Continue to page 3.
**Watch-out:** 79.7% is the accuracy of always predicting “non-offensive,” not our system’s accuracy.

## Page 3 · 1:38–3:10 · Mert
**Goal:** Show the split, the frozen test set, and one real example.

**Speaker notes:**
> This is the official OffensEval-TR data from Çöltekin. After preprocessing, the training pool has 30,000 tweets with 5,792 offensive. Development has 1,756 tweets with 339 offensive. The frozen test set has 3,528 tweets with 716 offensive. We kept the test set frozen: no model or threshold was chosen on its labels. The example on the right is development tweet 15953. Someone left their 600-lira sunglasses on a minibus and asks how they will sleep now. We only show an excerpt; the full tweet is labelled offensive. That is a useful reminder that the label belongs to the whole tweet, not just the fragment you can see.

**Handoff to Utku:** “Utku will explain how the two classifiers use these data.”
**If asked:**
- Training and test share no exact text. One tweet appears under different IDs in development and test; both remain in the official data.
- Annotations are CC BY 2.0; Twitter/X terms still apply to the tweets.
- The offensive label applies to the full tweet, including the part not shown.

## Page 4 · 3:10–3:55 · Utku
**Goal:** Compare the baseline and the fine-tuned encoder on the same subsets.

**Speaker notes:**
> Here are the two systems we compare. The baseline is TF-IDF with word and character sequences, plus a class-balanced logistic regression. Our method is BERTurk: the Turkish encoder, fine-tuned with a classification head on the same tweets. For each of ten runs, both classifiers see the same 750 tweets and are evaluated on the same held-out tweets. The one difference is the classifier: TF-IDF with logistic regression versus a fine-tuned contextual encoder. BERTurk's threshold comes from five-fold cross-validation; the logistic regression keeps its default threshold.

**Handoff:** None. Continue to page 5.
**Watch-out:** “One change” means the classifier pipeline. The data and the 750-label budget are matched.

## Page 5 · 3:55–4:42 · Utku
**Goal:** Show that both methods use 750 labels, but differently.

**Speaker notes:**
> Both methods use the same 750 labels, just differently. For BERTurk, all 750 tweets train the final model, and cross-validation gives us a threshold. For the open LLMs, eight examples go in the prompt, four offensive and four not offensive. The other 742 labels set the threshold. So it is still 750 labels, but only eight of them are examples. In practice we predict “A” when the log-odds for A over B pass a threshold chosen on those calibration labels. For the first three runs, every system gets the same subsets; we then trained BERTurk on seven more subsets to see how stable it was.

**Handoff:** None. Continue to page 6.
**Watch-out:** A is offensive and B is non-offensive. The prompt examples are 8; the other 742 labels are for calibration, not for training the LLM.

## Page 6 · 4:42–5:36 · Utku
**Goal:** State the decision rule before showing the results.

**Speaker notes:**
> Before we looked at test results, we fixed our definition of an improvement. Macro-F1 is the average of the offensive and non-offensive F1 scores, so both classes count equally. BERTurk had to pass two checks against each LLM. First, its test macro-F1 had to be at least 0.020 higher. Second, the one-sided 95% lower bound for the paired difference had to be above zero. We used 10,000 paired resamples of test tweets, the same tweets for both systems in each resample, with seed 42. The subset seeds were 43 to 52 for BERTurk and 43 to 45 for each LLM. We had to pass both checks against Qwen and then again against Gemma.

**Handoff to Vesile:** “Vesile will show whether BERTurk cleared that bar.”
**Watch-out:** The minimum 0.020 applies to the test macro-F1 gap, not to the interval width.

## Page 7 · 5:36–6:34 · Vesile
**Goal:** Give the main table and the Gemma result without overclaiming.

**Speaker notes:**
> Here is the main result. BERTurk averages 0.761 macro-F1 on the frozen test set, with a standard deviation of 0.012 across ten runs. Against TF-IDF, which scores 0.620, the gap is plus 0.141 and the lower bound is plus 0.130. That comparison was post hoc. Against Qwen3-8B, BERTurk is higher: 0.761 versus 0.718. The gap is plus 0.044, lower bound plus 0.031, so it passes both checks. Against Gemma, Gemma actually scores slightly higher, 0.771. The gap is minus 0.009, lower bound minus 0.022, and the two-sided 95% interval runs from minus 0.024 to plus 0.005. So we cannot say who is ahead there. That is why the answer to “beat both” is no.

**Handoff:** None. Continue to page 8.
**Watch-out:**
- The table’s “95% lower bound” is one-sided. The “−0.024 to +0.005” in the summary is a two-sided interval. Don’t mix them.
- TF-IDF was a post-hoc comparison; the pre-specified rule was run against Qwen and Gemma.
- Do not say BERTurk tied Gemma. Say the comparison was inconclusive.

## Page 8 · 6:34–7:30 · Vesile
**Goal:** Explain the sensitivity check when runs and tweets are resampled.

**Speaker notes:**
> One concern with LLM results is that we only had three runs per model. Here we resampled both runs and tweets. When we compare only the three subsets that all models shared, BERTurk averages 0.764, and it still sits between Qwen and Gemma. The key message is that BERTurk's lead over Qwen held, while the Gemma comparison stayed inconclusive. The interval around the Gemma gap still includes zero. And the reason we are careful is simple: three prompt runs is a small sample. Resampling cannot create information we never collected.

**Handoff:** None. Continue to page 9.
**Watch-out:** This is the three shared subsets only. Do not quote 0.761 here; that is the full ten-run result.

## Page 9 · 7:30–8:41 · Vesile
**Goal:** Present Ablation A: Turkish-specific encoder versus multilingual XLM-R.

**Speaker notes:**
> This is Ablation A. We swapped BERTurk for multilingual XLM-R-base, keeping the same ten 750-label subsets, the same training schedule, and a threshold of 0.5. On development, BERTurk averages 0.767 versus 0.670 for XLM-R. That is a gap of 0.097, with a paired 95% interval of plus 0.080 to plus 0.116. So the advantage is clear. A Turkish-specific encoder is doing real work here, not just adding parameters. This comparison is on development, so we are not using test labels to choose the encoder.

**Handoff to Gürkan:** “Gürkan will look at the prompting side.”
**Watch-out:** These are development scores. The test scores for XLM-R are in appendix A2 (page 17).

## Page 10 · 8:41–9:54 · Gürkan
**Goal:** Present Ablation B: matched Turkish versus English instructions.

**Speaker notes:**
> Ablation B asks whether writing the instructions in English changes Gemma-2-9B. We kept the same Turkish examples in the same order, the same calibration procedure, and one L4 GPU. The only difference was the language of the instruction and the example heading. On development, Turkish instructions give 0.7764 and English gives 0.7775, a mean gain of 0.0011. The paired 95% interval is minus 0.0074 to plus 0.0097, which includes zero. Changing the language changed 178 decisions: it fixed 98 errors and introduced 80 across 5,268 predictions. So there is no clear advantage to either language. One caveat: those are predictions across three runs, not 5,268 distinct tweets.

**Handoff:** None. Continue to page 11.
**Watch-out:** Only the instruction and the examples heading changed. The Turkish examples stayed in the same order, and all runs used one L4 GPU.

## Page 11 · 9:54–11:10 · Gürkan
**Goal:** Show that calibration changes the ranking, especially for Gemma-2-9B.

**Speaker notes:**
> Here we asked whether calibration matters. We took the saved v2 scores and compared a threshold of zero with the calibrated threshold on the frozen test set. The clear effect is Gemma-2-9B. It rises from 0.706 to 0.771, a gain of 0.064, with an interval from 0.054 to 0.075. Qwen3-8B gains 0.019, and Gemma-4-12B gains 0.008. Qwen3-14B and Gemma-4-26B barely move. The important point is that with 742 labels for calibration, Gemma-2-9B jumps from below BERTurk's 0.761 to slightly above it. That is why the ranking flips. This is a post-hoc check on saved scores with three runs per model. The intervals only resample test tweets; they do not cover uncertainty across training subsets.

**Handoff to Mert:** “Mert will look at what the errors look like.”
**Watch-out:** This is post hoc and uses saved scores. The original calibrated predictions and decision rule did not change. The intervals hold runs fixed.

## Page 12 · 11:10–12:06 · Mert
**Goal:** Compare corrected baseline errors with errors BERTurk introduced.

**Speaker notes:**
> We also looked at what BERTurk actually gets wrong on development, run 1. TF-IDF makes 350 errors: 133 false positives and 217 false negatives. BERTurk makes 235: 104 false positives and 131 false negatives. 143 errors are shared. So BERTurk corrected 207 of the baseline's errors and introduced 92 new ones. Most of the gain comes from false negatives: 86 fewer false negatives and 29 fewer false positives. It is a real improvement, but it is not the story that BERTurk fixed everything. 92 errors went the other way.

**Handoff:** None. Continue to page 13.
**Watch-out:** 207 corrected = 350 − 143 shared errors. 92 introduced = 235 − 143. Both rows must sum correctly: 133 + 217 = 350; 104 + 131 = 235.

## Page 13 · 12:06–13:00 · Utku
**Goal:** Walk through the 36 sampled errors and connect back to the sunglasses tweet.

**Speaker notes:**
> To understand those errors, we randomly sampled 36 of BERTurk's 235 development errors: 20 false positives and 16 false negatives. The largest group is false positives about politics or religion, with 12 tweets. Then 5 criticism tweets, and 3 emotional or death-related ones. On the false-negative side, we have 7 personal remarks, 5 politics or identity, 3 explicit or masked abuse, and 1 ambiguous story. The sunglasses tweet from earlier is that ambiguous false negative. We quote only short Turkish excerpts; unquoted rows are summaries. TF-IDF shared 12 of these 16 false negatives and 7 of the 20 false positives, so many of these errors are not unique to BERTurk.

**Handoff:** None. Continue to page 14.
**Watch-out:** The 36 errors come from one BERTurk run. The category labels were proposed with AI assistance and are disclosed in appendix A6 (page 26).

## Page 14 · 13:00–13:55 · Utku
**Goal:** Answer the question, give the practical takeaway, limits, and next step.

**Speaker notes:**
> So, to answer the question: no. With 750 labels, BERTurk beat TF-IDF and Qwen3-8B, but the comparison with Gemma-2-9B was inconclusive. For practice, we would try both fine-tuning and a calibrated prompt. Note that with the default threshold, Gemma would have looked worse than BERTurk. The main limits are that we used one Turkish benchmark, one example order, three runs per LLM, and we sampled errors from one BERTurk run. Next, we would vary example order and training subsets, test on recent tweets, and have two reviewers check disputed labels. Thank you. We are happy to take questions.

**Handoff:** Open the floor. Leave page 14 visible.
**Watch-out:** “Inconclusive” is not “tie.” The interval includes zero, so we cannot claim a winner or equivalence.

---

## If the clock runs late

- **Page 8 starts after 7:15:** Skip the interval detail. Say: “When we resampled runs and tweets, BERTurk’s lead over Qwen held. The Gemma comparison stayed inconclusive. We only had three prompt runs per model.”
- **Page 12 starts after 12:00:** Give the totals only: “BERTurk corrected 207 baseline errors and introduced 92 others. Most of the gain came from identifying more offensive tweets. We sampled 36 mistakes at random; Utku will show two examples.” On page 13, contrast the sunglasses and tears examples and skip the category totals.
- **14:00:** Move straight to page 14.

## Questions any member should be ready for

- **Why count 750 labels for an eight-example prompt?** The other 742 labels set the threshold. The test set supplied no calibration labels.
- **Does the Gemma result show a tie?** No. The interval includes zero. We cannot establish a winner, and we are not claiming equivalence.
- **Why inspect development errors instead of test errors?** We could examine examples without using test errors to tune the system. The 36 examples come from one run and may not represent other runs.
- **Did the threshold comparison change the main result?** No. It reused saved scores after evaluation. The original calibrated predictions and decision rule stayed fixed.
- **Why was TF-IDF post hoc?** The proposal feedback asked for a test baseline. The pre-specified decision rule was only for the two LLMs; we report TF-IDF as a reference.
- **Why only three LLM runs?** Compute budget. We resampled runs and tweets in the sensitivity check, but three runs is still a small sample.
- **Why is BERTurk better than XLM-R?** With the same ten subsets, schedule, and threshold, BERTurk gained 0.097 development macro-F1. The paired interval was +0.080 to +0.116.
- **What does the Turkish-versus-English check show?** Nothing conclusive: +0.0011 mean development gain, 95% interval −0.0074 to +0.0097, 98 errors fixed and 80 introduced.
- **Did you check for data contamination?** No full test tweet was reproduced verbatim in a zero-shot probe, but that does not prove absence from pretraining data.
- **Where are the details?** Appendix A2 (pages 16–22) has all settings, scores, and compute; A3 (page 23) changes; A4 (page 24) references; A5 (page 25) reproduction; A6 (page 26) contributions and AI use.

## Last-minute checklist

- Start the clock on page 1. Stop on page 14.
- Say “no” on page 1 and again on page 14.
- Say “inconclusive” for Gemma, not “tie.”
- Keep one-sided lower bounds and two-sided intervals separate.
- Handoffs: page 3 → Utku, page 6 → Vesile, page 9 → Gürkan, page 11 → Mert, page 12 → Utku.
- Invite questions and leave page 14 visible.
