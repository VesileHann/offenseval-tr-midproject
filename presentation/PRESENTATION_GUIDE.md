# Team 10 presentation guide

Use this with [REHEARSAL.md](REHEARSAL.md) and the submission PDF
[Team10_Final.pdf](output/Team10_Final.pdf). The talk is pages 1–14; pages 15–26
are the graded appendix and should stay closed unless someone asks a detail
question. Hard stop is 15:00; leave three minutes for questions.

The same page 1–14 speaker notes are stored in the PowerPoint notes pane
(`output/OffensEval-TR.pptx`). The appendix pages have no speaker notes.
The scripts and speaker assignments follow Team 10’s December 31 speaker notes.
Reading everything aloud takes about 18–19 minutes. Skipping the bracketed lines
saves about two minutes. To stay within 15 minutes, rehearse a shorter version
in your own words and follow the start times below.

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
| 0:50 | 2 | Mert | Show why accuracy hides every missed offense. |
| 1:40 | 3 | Mert | Present the frozen data split and the sunglasses example. |
| 3:10 | 4 | Utku | Compare the two classifiers on identical subsets. |
| 3:55 | 5 | Utku | Explain how both methods use all 750 labels. |
| 4:40 | 6 | Utku | State the improvement rule fixed before test. |
| 5:35 | 7 | Vesile | Give the main result and the Gemma inconclusive result. |
| 6:35 | 8 | Vesile | Explain what happened when runs and tweets were resampled. |
| 7:30 | 9 | Vesile | Compare BERTurk with multilingual XLM-R. |
| 8:40 | 10 | Gürkan | Compare Turkish and English instructions for Gemma. |
| 9:50 | 11 | Gürkan | Show how calibration changed Gemma most. |
| 11:10 | 12 | Gürkan | Compare corrected and newly introduced errors. |
| 12:05 | 13 | Gürkan | Walk through the 36 sampled errors. |
| 13:00 | 14 | Gürkan | Answer “no,” give limits and next steps. |
| 13:55 | End | All | Invite questions and leave page 14 up. |

---

## Page 1 · 0:00–0:50 · Mert
**Goal:** Give the question and the negative result on the first slide.

**Speaker notes:**
> Mert · 0:00–0:50
> Good afternoon, everyone. We’re Team 10. Vesile and Gürkan are our research leads, and Utku and I are the other two members of the team. Imagine you’re building a filter for Turkish tweets, and your reviewers only have time to label a few hundred examples. How should you spend those labels? You could train a Turkish classifier on all of them, or you could give a large language model a few examples and use the rest to decide when to flag a tweet. So our question is: with only 750 labelled Turkish tweets, can a fine-tuned BERTurk beat both Qwen3-8B and Gemma-2-9B? The short answer is no. BERTurk beat Qwen, but the comparison with Gemma was inconclusive. [In the next fifteen minutes we’ll show you the data, the rule we fixed before looking at the test set, our two ablations, the errors behind the numbers, and what all of this means in practice.]

**Handoff:** None. Continue to page 2.
**If you blank:** “750 labels, two big LLMs, and the answer is not a clean yes.”

## Page 2 · 0:50–1:40 · Mert
**Goal:** Make the class imbalance and the two related studies clear.

**Speaker notes:**
> Mert · 0:50–1:40
> First, why this is harder than it looks. Our test set has 3,528 tweets, and only 716 of them are offensive, about one in five. So a filter that always says “not offensive” gets 79.7% accuracy. It gets all 2,812 non-offensive tweets right and misses every single offensive one, which is exactly the tweets a moderator wants to see. That’s why we don’t report accuracy. We use macro-F1, which gives the offensive and non-offensive classes equal weight. [For a moderator, the two mistakes also cost different things: a missed offense stays online, and a false alarm sends an ordinary tweet to the review queue.] Two papers are closest to ours. Pecher and colleagues asked how many labels fine-tuning needs before it beats prompting, but on English tasks. Şeker and colleagues worked on Turkish hate speech and located the hateful phrases inside each tweet. We ask the label-budget question for Turkish, we classify each tweet as a whole, and we use labelled examples to set the language model’s decision threshold.

**Handoff:** None. Continue to page 3.
**Watch-out:** 79.7% is the accuracy of always predicting “non-offensive,” not our system’s accuracy.

## Page 3 · 1:40–3:10 · Mert
**Goal:** Show the split, the frozen test set, and one real example.

**Speaker notes:**
> Mert · 1:40–3:10
> We use the official OffensEval-TR 2020 data from Çöltekin. The annotations are released under CC BY 2.0, and Twitter’s terms still apply to the tweets themselves. The official training set had 31,756 tweets. We held out 1,756 for development, keeping the class proportions the same, with seed 42. That leaves a training pool of 30,000 tweets, 5,792 of them offensive, and we draw all our smaller label budgets from that pool. Development has 339 offensive tweets, and the frozen test set has 3,528 tweets with 716 offensive. We froze our methods on 8 December and only then scored the test set once. No model, prompt or threshold was chosen using test labels. [We also checked for overlap: training and test share no exact text, and one tweet appears in both development and test under different IDs.] Here is one real example, development tweet 15953. Someone left their 600-lira sunglasses on a minibus and asks how they’ll sleep now. This is only the start of the tweet. The full tweet is labelled offensive, and we’ll come back to it in the error analysis, because it shows how hard some labels are.
> Handoff: “Utku will now explain how our two classifiers use these data.”
**If asked:**
- Training and test share no exact text. One tweet appears under different IDs in development and test; both remain in the official data.
- Annotations are CC BY 2.0; Twitter/X terms still apply to the tweets.
- The offensive label applies to the full tweet, including the part not shown.

## Page 4 · 3:10–3:55 · Utku
**Goal:** Compare the baseline and the fine-tuned encoder on the same subsets.

**Speaker notes:**
> Utku · 3:10–3:55
> Thanks, Mert. Before the language models, let me introduce the two classifiers we compare. The baseline is TF-IDF. It counts word pairs and short character sequences, which helps with Turkish suffixes and spelling variants, and a class-balanced logistic regression predicts the label from those counts. It has no idea what the words mean; it only sees patterns. Our method is BERTurk, an encoder pretrained on Turkish text. It reads each word in context, and we fine-tune it with a classification head on our labelled tweets. To keep the comparison fair, in each of ten runs both classifiers train on exactly the same 750 tweets and are tested on exactly the same held-out tweets. So the data and the label budget are matched. What changes is the classifier: pattern counts versus a fine-tuned contextual encoder. [BERTurk’s decision threshold comes from five-fold cross-validation inside its 750 tweets, and the logistic regression keeps its default threshold.]

**Handoff:** None. Continue to page 5.
**Watch-out:** “One change” means the classifier pipeline. The data and the 750-label budget are matched.

## Page 5 · 3:55–4:40 · Utku
**Goal:** Show that both methods use 750 labels, but differently.

**Speaker notes:**
> Utku · 3:55–4:40
> This slide is the core idea of the project: both methods get the same 750 labels, but they use them in very different ways. BERTurk trains on all 750 tweets. To choose its threshold without touching development or test, we split those 750 into five folds, so every tweet gets a score from a model that never saw it, and we pick the threshold from those scores. For the open language models, only eight tweets go into the prompt, four offensive and four not. The other 742 labels don’t train the model at all. We use them only to decide where the boundary between “offensive” and “not offensive” should be. The model answers A for offensive or B for not offensive. We don’t read its text; we take log P(A) minus log P(B) as a score, and we predict offensive when that score is above the threshold that gives the best macro-F1 on the 742 tweets. [The first three label subsets are shared by every system, and BERTurk was then trained on seven more subsets, so its result is a ten-run average.]

**Handoff:** None. Continue to page 6.
**Watch-out:** A is offensive and B is non-offensive. The prompt examples are 8; the other 742 labels are for calibration, not for training the LLM.

## Page 6 · 4:40–5:35 · Utku
**Goal:** State the decision rule before showing the results.

**Speaker notes:**
> Utku · 4:40–5:35
> Now, how do we decide that one system is really better? We fixed this rule before seeing any test results, so we couldn’t move the goalposts afterwards. Macro-F1 averages the F1 score of the offensive and non-offensive classes, and we average it over runs. BERTurk had to pass two checks against each language model. First, its test macro-F1 had to be at least 0.020 higher, two points, because a smaller gain wouldn’t matter to a real moderation team. Second, the difference had to hold up under resampling. We drew 10,000 paired resamples of the test tweets, with both systems scored on the same tweets each time, and the one-sided 95% lower bound of the difference had to be above zero. [The subset seeds were 43 to 52 for BERTurk and 43 to 45 for each language model, and the bootstrap used seed 42.] Importantly, BERTurk had to pass both checks against Qwen, and then again against Gemma. Passing only one is not a yes.
> Handoff: “Vesile will now show whether BERTurk cleared that bar.”
**Watch-out:** The minimum 0.020 applies to the test macro-F1 gap, not to the interval width.

## Page 7 · 5:35–6:35 · Vesile
**Goal:** Give the main table and the Gemma result without overclaiming.

**Speaker notes:**
> Vesile · 5:35–6:35
> Thanks, Utku. So, did BERTurk clear that bar? Here is the main result on the frozen test set, one row per system. The plus-or-minus values show how much the score varies across runs. Start with the first two rows. BERTurk averages 0.761 macro-F1 over ten runs, with a standard deviation of 0.012. TF-IDF trained on the same 750 labels scores 0.620. That’s a gap of 0.141, with a lower bound of plus 0.130, so fine-tuning is clearly better than the baseline. [We added this baseline comparison after the main rule was set, so we report it as a post-hoc check.] Now the two rows that decide our question. Against Qwen3-8B, BERTurk is 0.044 higher, and the lower bound is plus 0.031. That’s more than two points and above zero, so BERTurk passes both checks. Against Gemma-2-9B, the picture is different. Gemma is actually slightly higher, 0.771. The gap is minus 0.009, and the two-sided 95% interval runs from minus 0.024 to plus 0.005. Either model could be ahead. Because BERTurk had to beat both models, our answer is no.

**Handoff:** None. Continue to page 8.
**Watch-out:**
- The table’s “95% lower bound” is one-sided. The “−0.024 to +0.005” in the summary is a two-sided interval. Don’t mix them.
- TF-IDF was a post-hoc comparison; the pre-specified rule was run against Qwen and Gemma.
- Do not say BERTurk tied Gemma. Say the comparison was inconclusive.

## Page 8 · 6:35–7:30 · Vesile
**Goal:** Explain the sensitivity check when runs and tweets are resampled.

**Speaker notes:**
> Vesile · 6:35–7:30
> You might ask: what if we just got lucky with the training tweets we picked? The test on the previous slide held the runs fixed and only resampled tweets. Here we also resampled the runs, independently for each model, and then scored them on the same resampled tweets. Against Qwen, the interval stays above zero, from plus 0.025 to plus 0.062. Against Gemma, it still crosses zero, from minus 0.028 to plus 0.010. We also compared only the three label subsets that every model shared. There BERTurk averages 0.764, and it still falls between Qwen and Gemma. So the picture doesn’t change. [The reason we’re careful here is simple: we can draw thousands of new samples of tweets, but we only have three prompt runs per language model, and resampling can’t create information we never collected.]

**Handoff:** None. Continue to page 9.
**Watch-out:** This is the three shared subsets only. Do not quote 0.761 here; that is the full ten-run result.

## Page 9 · 7:30–8:40 · Vesile
**Goal:** Present Ablation A: Turkish-specific encoder versus multilingual XLM-R.

**Speaker notes:**
> Vesile · 7:30–8:40
> Now let’s switch to the development set for our two ablations. This one is mine. I wanted to know how much the choice of encoder matters. Is it fine-tuning in general that helps, or does a Turkish encoder specifically make a difference? So I swapped BERTurk for the multilingual XLM-R-base and kept everything else fixed: the same ten 750-label subsets, the same training schedule, and the same decision threshold of 0.5 for both models. [I used the fixed 0.5 threshold for both, even though the main experiment used cross-validation for BERTurk, so that only the encoder changes.] On development, BERTurk scores 0.767 and XLM-R scores 0.670. That’s a gap of almost ten points. The paired 95% interval runs from plus 0.080 to plus 0.116, so even the low end puts BERTurk eight points ahead. Most of the gain comes from the offensive class. One caveat: the two models also differ in vocabulary, architecture and pretraining data, so I can’t attribute the whole gain to Turkish pretraining alone. But with only 750 labels, the encoder choice clearly matters.
> Handoff: “Gürkan will now take us to the prompting side and finish the talk.”
**Watch-out:** These are development scores. The test scores for XLM-R are in appendix A2 (page 17).

## Page 10 · 8:40–9:50 · Gürkan
**Goal:** Present Ablation B: matched Turkish versus English instructions.

**Speaker notes:**
> Gürkan · 8:40–9:50
> Thanks, Vesile. Vesile changed the encoder; I changed the prompt. The tweets and the examples are in Turkish, so I asked whether the task instruction also has to be in Turkish, or whether the model understands an English instruction better. Our first version of this comparison also ran on a different GPU, so I reran both versions of Gemma-2-9B on the same L4 GPU, with the same precision and batch size. Only the instruction and the heading above the examples were translated. The eight Turkish examples, their order, the answer cue and the 742 calibration tweets stayed exactly the same. On development, Turkish instructions give 0.7764 and English gives 0.7775, a difference of only 0.0011. The paired 95% interval runs from minus 0.0074 to plus 0.0097, so it includes zero. [Looking at individual decisions, English fixed 98 errors and made 80 new ones across 5,268 predictions in three runs, and those almost cancel out.] So neither language is clearly better. And since the interval is wide, we also don’t claim the two are equivalent.

**Handoff:** None. Continue to page 11.
**Watch-out:** Only the instruction and the examples heading changed. The Turkish examples stayed in the same order, and all runs used one L4 GPU.

## Page 11 · 9:50–11:10 · Gürkan
**Goal:** Show that calibration changes the ranking, especially for Gemma-2-9B.

**Speaker notes:**
> Gürkan · 9:50–11:10
> My second check asks how much the threshold itself matters. This is a follow-up on the frozen test set, done after the main evaluation, using the saved scores. I kept the model, the prompt and the scores fixed and changed only the threshold. A threshold of zero simply picks whichever answer, A or B, the model finds more likely. The calibrated threshold is the one we had already set on the 742 calibration tweets, without any test labels. Look at the first row. Gemma-2-9B changes the most: from 0.706 to 0.771, a gain of 0.064, with an interval from plus 0.054 to plus 0.075. That moves it from below BERTurk’s 0.761 to slightly above it. [Qwen3-8B gains 0.019 and Gemma-4-12B gains 0.008, while the larger Qwen3-14B and Gemma-4-26B barely move.] So calibration is a big part of why BERTurk couldn’t beat both models. Without it, Gemma would have lost to BERTurk. This check doesn’t change our original result; it helps explain it.

**Handoff:** None. Continue to page 12.
**Watch-out:** This is post hoc and uses saved scores. The original calibrated predictions and decision rule did not change. The intervals hold runs fixed.

## Page 12 · 11:10–12:05 · Gürkan
**Goal:** Compare corrected baseline errors with errors BERTurk introduced.

**Speaker notes:**
> Gürkan · 11:10–12:05
> Numbers alone don’t show what the models actually get wrong, so let’s look at the errors, using the first development run and the same 750 labels. TF-IDF makes 350 errors: 133 false positives, where a harmless tweet is flagged, and 217 false negatives, where an offensive tweet is missed. BERTurk makes 235 errors: 104 false positives and 131 false negatives. 143 errors are made by both. So BERTurk corrected 207 of the baseline’s errors, but it also introduced 92 new ones. Most of the improvement comes from catching offensive tweets: 86 fewer false negatives and 29 fewer false positives. [It’s a real improvement, but BERTurk didn’t simply fix everything; 92 errors went the other way.] To see what kinds of tweets cause these errors, we randomly sampled 36 of BERTurk’s 235 errors.

**Handoff:** None. Continue to page 13.
**Watch-out:** 207 corrected = 350 − 143 shared errors. 92 introduced = 235 − 143. Both rows must sum correctly: 133 + 217 = 350; 104 + 131 = 235.

## Page 13 · 12:05–13:00 · Gürkan
**Goal:** Walk through the 36 sampled errors and connect back to the sunglasses tweet.

**Speaker notes:**
> Gürkan · 12:05–13:00
> The 36 sampled errors split into 20 false positives and 16 false negatives. On the false-positive side, the biggest group is tweets about politics or religion, 12 of them: heated, but not insulting a person. Another 5 are criticism, and 3 are about emotion or death. One of those was “wipe away your tears”: the writer was comforting someone, and BERTurk flagged it. On the false-negative side, 7 misses were personal remarks with no swear words, 5 were about politics or identity, 3 contained explicit or masked abuse, and 1 was an ambiguous story. Remember the sunglasses tweet from the data slide? That’s our ambiguous false negative. The dataset marks it offensive, but even after reading the whole tweet we found the label hard to explain. [We quote only short Turkish excerpts; the unquoted rows are summaries, because we chose not to show insults on screen.] TF-IDF also missed 12 of these 16 tweets, so many of these errors aren’t unique to BERTurk. An AI assistant proposed the categories, as we note in appendix A6, and a second reviewer might group some tweets differently.

**Handoff:** None. Continue to page 14.
**Watch-out:** The 36 errors come from one BERTurk run. The category labels were proposed with AI assistance and are disclosed in appendix A6 (page 26).

## Page 14 · 13:00–13:55 · Gürkan
**Goal:** Answer the question, give the practical takeaway, limits, and next step.

**Speaker notes:**
> Gürkan · 13:00–13:55
> So, to answer our research question: no. With 750 labels, BERTurk beat the TF-IDF baseline and Qwen3-8B, but the comparison with Gemma-2-9B was inconclusive, so it did not beat both. What would we do in practice? With a few hundred labels, we’d try both fine-tuning and a calibrated prompt on the same data, because the threshold alone changed which model came out ahead: with the default threshold, Gemma would have looked worse than BERTurk. Our results have clear limits. We used one Turkish benchmark, one fixed example order, only three runs per language model, and we sampled errors from a single BERTurk run. As next steps, we’d vary the example order and the training subsets, test on recent tweets to see how well the threshold transfers, and have two reviewers check the disputed labels. Thank you for listening. We’re happy to take your questions.

**Handoff:** Open the floor. Leave page 14 visible.
**Watch-out:** “Inconclusive” is not “tie.” The interval includes zero, so we cannot claim a winner or equivalence.

---

## If the clock runs late

- **Page 8 starts after 7:15:** Skip the interval detail. Say: “When we resampled runs and tweets, BERTurk’s lead over Qwen held. The Gemma comparison stayed inconclusive. We only had three prompt runs per model.”
- **Page 12 starts after 12:00:** Give the totals only: “BERTurk corrected 207 baseline errors and introduced 92 others. Most of the gain came from identifying more offensive tweets. We sampled 36 mistakes at random. I’ll show two examples.” On page 13, contrast the sunglasses and tears examples and skip the category totals.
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
- Handoffs: page 3 → Utku, page 6 → Vesile, page 9 → Gürkan.
- Invite questions and leave page 14 visible.
