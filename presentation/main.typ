#import "@preview/touying:0.7.4": *
#import "template.typ": *
#show: data-ink-theme.with(
  aspect-ratio: "16-9", footer: [OffensEval-TR   /   Team 10],
  config-common(breakable:false),
  config-info(title: [Detecting offensive Turkish tweets with #accent[750 labels]],
    subtitle: [With 750 labels, does fine-tuned BERTurk outperform both Qwen3-8B and Gemma-2-9B? \
    #accent[No.] BERTurk outperformed Qwen. The comparison with Gemma was inconclusive.],
    author: [*Team 10*   /   CSE 484 & 654 · Fall 2026 \
    *Research leads* · Vesile Han and Gürkan Göztepeli \ *Team members* · Mert Uğur and Utku Gökçek], date:none))
#set document(author: ("Vesile Han", "Gürkan Göztepeli", "Mert Uğur", "Utku Gökçek"))
#set text(font:"Libertinus Serif",size:18pt)
#title-slide()

== Why 79.7% accuracy can be misleading
#label[About one in five of the 3,528 test tweets is offensive.]
#splitbar()
#grid(columns:(1fr,auto), [*2,812* non-offensive], [#accent[716 offensive]])
#entry[Pecher et al. (2025)][They asked how many labels fine-tuning needs on English tasks. We ask the same question for Turkish tweets.]
#entry[Şeker et al. (2025)][They located hateful phrases in Turkish tweets. We classify each tweet as a whole and use labelled examples to set a threshold.]
#summary[A filter that lets every tweet through misses all *716* tweets labelled offensive. It still classifies 2,812 tweets correctly.]

== How we split the Turkish OffensEval data
#label[OffensEval-TR 2020 · Çöltekin (2020) · counts after preprocessing]
#evidence(([Split],[Tweets],[Offensive],[Purpose]),(
([Training pool],[30,000],[5,792],[Draw subsets]),
([Development],[1,756],[339],[Check methods]),
([#accent[Frozen test]],[3,528],[716],[Final comparison])))
#example[“600 tl lik güneş göZlüğüm minibüste kaldı ve ben şimdi nasıl uyucam ?” \ “I left my 600-lira sunglasses on the minibus. How will I sleep now?”]
#source[Development tweet 15953 · Excerpt · Full tweet labelled offensive. #link("https://coltekin.github.io/offensive-turkish/")[Annotations: CC BY 2.0]. Twitter/X terms apply to tweets. One tweet appears under different IDs in development and test. Training and test share no exact text.]

== How do TF-IDF and BERTurk classify tweets?
#compare(metric([TF-IDF],[Baseline · logistic regression],[We weight word and character sequences with TF-IDF. A class-balanced logistic regression predicts the label.]),
metric([BERTurk],[Method · fine-tuned encoder],[BERTurk reads words in context. We fine-tune the Turkish encoder and its classifier on all 750 labelled tweets.],red:true))
#summary[For each of ten runs, we trained both classifiers on the same 750 tweets and evaluated them on the same held-out tweets.]
#source[We chose BERTurk’s threshold by five-fold cross-validation. Logistic regression kept its default threshold.]
== Two ways to use 750 labels
#compare(
metric([750],[Fine-tune BERTurk],[We use all 750 tweets to train the final model. Five-fold cross-validation gives us a threshold.]),
metric([8 + 742],[Prompt an open LLM],[We put four examples from each class in the prompt. The other 742 labels tell us where to set the threshold.],red:true))
#summary[We used the same subsets for the first three runs, then trained BERTurk on seven more.]
#source[A means offensive and B means non-offensive. We predict A when log P(A) − log P(B) exceeds the threshold that maximises calibration macro-F1.]

== How did we define an improvement?
#label[Macro-F1 averages the F1 scores for offensive and non-offensive tweets.]
#criterion([01],[≥ 0.020],[BERTurk had to score at least two macro-F1 points higher on the test set.])
#hairline-divider()
#criterion([02],[> 0],[The one-sided 95% lower bound for the paired difference had to be positive.])
#source[10,000 paired resamples of test tweets · seed 42 · subset seeds 43–52 for BERTurk and 43–45 for each LLM]
#summary[We set this rule in advance. BERTurk had to pass both checks against Qwen3-8B and again against Gemma-2-9B.]

== BERTurk outperformed TF-IDF and Qwen on the test set
#label[Frozen test · 750 labels per run · gap = BERTurk’s score minus the other system’s score]
#evidence(([System],[Runs],[Macro-F1 ± SD],[Gap],[95% lower bound]),(
([TF-IDF + logistic],[10],[0.620 ± 0.012],[+0.141],[+0.130]),
([#accent[BERTurk]],[10],[*0.761 ± 0.012*],[reference],[—]),
([Qwen3-8B],[3],[0.718 ± 0.006],[+0.044],[+0.031]),
([Gemma-2-9B],[3],[0.771 ± 0.007],[−0.009],[−0.022])),widths:(1.25fr,.5fr,1.2fr,.8fr,1.2fr))
#summary[Gemma scored slightly higher than BERTurk, but the 95% interval for the gap runs from *−0.024 to +0.005*. Either model could be ahead.]
#source[We compared TF-IDF post hoc. Gaps use unrounded means. Bounds are one-sided and the interval is two-sided.]
== BERTurk’s lead over Qwen held when we resampled runs
#label[BERTurk minus LLM · 95% intervals from resampling runs and tweets]
#align(center)[#image("assets/intervals.svg",width:91%)]
#summary[When we compared only the three subsets all models shared, BERTurk averaged *0.764*. It still fell between Qwen and Gemma.]

== BERTurk scored higher than multilingual XLM-R
#label[Ablation A · Vesile Han, research lead · development macro-F1]
#compare(metric([0.670],[Multilingual XLM-R-base],[Ten runs · SD 0.025]),
metric([0.767],[Turkish BERTurk],[Ten runs · SD 0.014],red:true))
#summary[BERTurk scored *0.097* higher than XLM-R. The paired 95% interval was +0.080 to +0.116.]
#source[Both models used the same ten 750-label subsets, training schedule and decision threshold of 0.5.]

== Did changing the instructions to English help Gemma?
#label[Ablation B · Gürkan Göztepeli, research lead · Gemma-2-9B on development]
#compare(metric([0.7764],[Turkish instructions],[Three runs · SD 0.0043]),
metric([0.7775],[English instructions],[Three runs · SD 0.0073],red:true))
#summary[Changing the instructions to English corrected 98 errors and introduced 80 across 5,268 predictions. The mean gain of *0.0011* gave no clear advantage to either language.]
#source[English minus Turkish · paired 95% interval −0.0074 to +0.0097. We translated only the instruction and examples heading. Both versions used the same Turkish examples in the same order, the same calibration procedure and one L4 GPU.]

== Calibration helped Gemma-2-9B the most
#label[Gürkan Göztepeli · threshold ablation · post-hoc check on the frozen test set · three runs per model]
#evidence(([Model],[Threshold 0],[Calibrated],[Change],[Paired 95% interval]),(
([*Gemma-2-9B*],[0.706],[0.771],[*+0.0642*],[+0.0537 to +0.0748]),
([Qwen3-8B],[0.699],[0.718],[+0.0187],[+0.0123 to +0.0251]),
([Qwen3-14B],[0.765],[0.764],[−0.0013],[−0.0085 to +0.0056]),
([Gemma-4-12B],[0.785],[0.793],[+0.0080],[+0.0024 to +0.0138]),
([Gemma-4-26B-A4B],[0.820],[0.819],[−0.0016],[−0.0061 to +0.0029])),widths:(1.35fr,.85fr,.9fr,.8fr,1.45fr),size:15pt)
#summary[With 742 labels for calibration, Gemma-2-9B rose from below BERTurk’s score of *0.761* to slightly above it. The other models changed less.]
#source[Same eight examples and saved scores per run. Changes use unrounded macro-F1. We resampled test tweets 10,000 times, holding the runs fixed. We set all thresholds without using test labels.]

== BERTurk corrected 207 baseline errors but introduced 92 others
#label[Development run 1 · same 750 labels · 1,756 tweets]
#evidence(([Error type],[TF-IDF],[BERTurk],[Both wrong]),(
([False positives],[133],[104],[37]),
([False negatives],[217],[131],[106]),
([*Total*],[*350*],[*235*],[*143*])))
#summary[BERTurk made *86 fewer false negatives* and *29 fewer false positives* than TF-IDF.]
#source[We randomly sampled 36 of BERTurk’s 235 errors (seed 42). Each tweet has one category. See A6 for how we assigned them.]

== Which tweets did BERTurk get wrong?
#label[36 development errors · 20 false positives (FP) and 16 false negatives (FN)]
#evidence(([Error and category],[Count],[Turkish example],[English meaning]),(
([FP · politics or religion],[12],[“ne büyük rantlar dönmüşse”],[What huge profits…]),
([FP · criticism],[5],[“cezalarını versin”],[Let them pay for it]),
([FP · emotion or death],[3],[“sil göz yaşlarını”],[Wipe away your tears]),
([FN · personal remark],[7],[“yargılamadan önce”],[Before judging]),
([FN · politics or identity],[5],[Bir atamaya şaşkınlık],[Surprise at an appointment]),
([FN · explicit or masked abuse],[3],[Hakaret içeren uyarı],[A warning with an insult]),
([FN · ambiguous story],[1],[“güneş göZlüğüm”],[My sunglasses])),widths:(1.4fr,.38fr,1.28fr,1.1fr),size:15pt)
#source[TF-IDF shared 12 of 16 false negatives and 7 of 20 false positives. Unquoted Turkish examples are summaries.]

== Did BERTurk beat both LLMs with 750 labels?
#summary[#accent[No.] BERTurk outperformed TF-IDF and Qwen3-8B. \ The comparison with Gemma-2-9B was inconclusive.]
#entry[Practical choice][With 750 labels, we’d try both fine-tuning and a calibrated prompt. Using the default threshold would have put Gemma behind BERTurk.]
#entry[Limits][We used one Turkish benchmark, one example order and three runs per LLM. We sampled errors from one BERTurk run.]
#entry[Next experiment][We’d vary the example order and training subsets, repeat the test on recent tweets and ask two reviewers to check disputed labels.]
#source[Questions?]

== Appendix A1 · Abstract
#label[Graded appendix · outside the 15-minute talk]

We asked whether BERTurk trained on 750 labelled Turkish tweets outperformed both Qwen3-8B and Gemma-2-9B. Each language model used eight tweets as examples and the remaining 742 to set its decision threshold.

On the frozen OffensEval-TR test set, BERTurk averaged 0.761 macro-F1. TF-IDF with logistic regression scored 0.620, Qwen3-8B scored 0.718 and Gemma-2-9B scored 0.771. We required a gain of at least 0.020 and a positive one-sided 95% bootstrap lower bound against each language model.

BERTurk met both criteria against Qwen alone. Calibrating Gemma raised its score from 0.706 to 0.771, enough to reverse the ranking. The gap between calibrated Gemma and BERTurk remained inconclusive.

== A2 · Baselines across label budgets
#label[Macro-F1 · repeated fits show mean ± SD. For 30,000 labels we give 95% bootstrap intervals.]
#evidence(([Classifier],[Labels],[Fits],[Development],[Frozen test]),(
([Always non-offensive],[0],[1],[0.447],[0.444]),
([TF-IDF + logistic],[250],[10],[0.557 ± 0.020],[0.549 ± 0.020]),
([TF-IDF + logistic],[750],[10],[0.613 ± 0.015],[0.620 ± 0.012]),
([TF-IDF + logistic],[2,000],[10],[0.673 ± 0.009],[0.677 ± 0.007]),
([TF-IDF + logistic],[6,000],[3],[0.727 ± 0.005],[0.727 ± 0.004]),
([TF-IDF + logistic],[30,000],[1],[0.763 (0.739–0.787)],[0.763 (0.745–0.779)])),widths:(1.2fr,.65fr,.4fr,1.35fr,1.35fr))
#source[CPU · Turkish lowercase · word 1–2 and within-word character 2–5 grams · minimum document frequency 2 · sublinear TF · balanced logistic regression, C = 1, maximum 5,000 iterations. Run SD for single fits: none.]

== A2 · Fine-tuned encoders
#label[Macro-F1 ± run SD · BERTurk test scores at a fixed threshold are post-hoc checks]
#evidence(([Encoder],[Labels],[Threshold],[Runs],[Development],[Test]),(
([BERTurk],[250],[0.5],[10],[0.680 ± 0.052],[0.685 ± 0.054]),
([BERTurk],[750],[0.5],[10],[0.767 ± 0.014],[0.762 ± 0.004]),
([BERTurk],[750],[5-fold CV],[10],[0.767 ± 0.015],[0.761 ± 0.012]),
([BERTurk],[2,000],[0.5],[10],[0.793 ± 0.006],[0.782 ± 0.006]),
([BERTurk],[6,000],[0.5],[3],[0.806 ± 0.004],[0.794 ± 0.002]),
([BERTurk],[30,000],[0.5],[3],[0.832 ± 0.003],[0.812 ± 0.003]),
([XLM-R-base],[750],[0.5],[10],[0.670 ± 0.025],[0.675 ± 0.018])),widths:(1fr,.65fr,.8fr,.5fr,1.22fr,1.22fr))
#source[NVIDIA L4 · 128 tokens · batch 16 · AdamW, learning rate 0.00002, weight decay 0.01 · linear schedule, 10% warm-up · class-weighted cross-entropy · four epochs or 400 updates, whichever is longer.]
#source[BERTurk averaged 35 s per model at 750 labels, plus five fold models for cross-validation. At 30,000 labels, three runs shared one L4 for 29 min. We estimate 11 min for one run alone.]

== A2 · Prompted models and answer scoring
#label[Macro-F1 ± SD · three runs per setting · eight examples and 742 calibration labels]
#evidence(([Model],[Dev v2],[Test v2],[Dev v3],[Test v3]),(
([Gemma-2-9B],[0.777 ± 0.005],[0.771 ± 0.007],[0.776 ± 0.004],[0.770 ± 0.005]),
([Qwen3-8B],[0.724 ± 0.007],[0.718 ± 0.006],[0.725 ± 0.007],[0.719 ± 0.005]),
([Qwen3-14B],[0.778 ± 0.006],[0.764 ± 0.007],[0.778 ± 0.007],[0.764 ± 0.006]),
([Gemma-4-12B],[0.777 ± 0.012],[0.793 ± 0.017],[0.774 ± 0.014],[0.796 ± 0.018]),
([Gemma-4-26B-A4B],[0.825 ± 0.008],[0.819 ± 0.009],[0.825 ± 0.008],[0.819 ± 0.009])),widths:(1.4fr,1fr,1fr,1fr,1fr),size:15pt)
#detail[In *v2*, we score A and B immediately after “Cevap:” and include both bare letters and letters with a leading space. In *v3*, we check up to eight positions. We stop when A or B ranks first or their combined mass reaches 0.5. Otherwise we use the highest-mass position.]
#source[The primary comparison uses Gemma-2-9B and Qwen3-8B under v2. Qwen also gets a Turkish system instruction. We changed GPUs for the first four models, so we can’t attribute the full v2–v3 difference to prefix search.]

== A2 · Earlier scores and default thresholds
#label[Macro-F1 · one zero-shot run, three eight-shot runs per model · mean ± run SD]
#evidence(([Model],[v1 dev zero-shot],[v1 dev calibrated],[v2 dev threshold 0],[v2 test threshold 0]),(
([Gemma-2-9B],[0.412],[0.500 ± 0.048],[0.704 ± 0.067],[0.706 ± 0.055]),
([Qwen3-8B],[0.162],[0.628 ± 0.034],[0.699 ± 0.033],[0.699 ± 0.021]),
([Qwen3-14B],[0.171],[0.773 ± 0.009],[0.774 ± 0.005],[0.765 ± 0.006]),
([Gemma-4-12B],[0.763],[0.790 ± 0.007],[0.761 ± 0.022],[0.785 ± 0.019]),
([Gemma-4-26B-A4B],[0.783],[none],[0.827 ± 0.009],[0.820 ± 0.007])),widths:(1.35fr,1fr,1fr,1fr,1fr),size:14pt)
#detail[In v1, we ended the user message with “Cevap:” and scored only the bare letters. For the v2 check, we kept the eight examples and applied a threshold of zero to the saved scores.]
#source[Test v1 and zero-shot run SD: none. We set and tested thresholds on the same zero-shot development data. Scores were 0.677 for Qwen3-14B, 0.765 for Gemma-4-12B and 0.795 for Gemma-4-26B-A4B. These are in-sample diagnostics.]

== A2 · Calibration with smaller samples
#label[Development macro-F1 ± average within-run SD · eight examples plus the labels below]
#evidence(([Model],[10],[25],[50],[100],[250]),(
([Gemma-2-9B],[.737 ± .049],[.751 ± .034],[.758 ± .025],[.765 ± .018],[.773 ± .008]),
([Qwen3-8B],[.692 ± .054],[.706 ± .035],[.713 ± .025],[.720 ± .015],[.725 ± .007]),
([Qwen3-14B],[.744 ± .051],[.753 ± .034],[.760 ± .025],[.767 ± .016],[.773 ± .010]),
([Gemma-4-12B],[.731 ± .054],[.744 ± .043],[.755 ± .032],[.766 ± .019],[.773 ± .008]),
([Gemma-4-26B-A4B],[.801 ± .042],[.807 ± .028],[.813 ± .020],[.818 ± .014],[.823 ± .006])),widths:(1.55fr,1fr,1fr,1fr,1fr,1fr),size:15pt)
#detail[For each size and run, we drew 500 stratified samples. We set a threshold on each sample and evaluated it on development. The full v2 results use all 742 labels and report SD across runs.]
#source[Test results for reduced budgets: none. The simulation assumes known class proportions.]

== A2 · What we held fixed in the language comparison
#label[Gemma-2-9B · development macro-F1 ± SD over three runs · test: none]
#evidence(([Instruction],[Original v2],[Matched first token],[Matched search]),(
([Turkish],[0.7773 ± 0.0050],[0.7764 ± 0.0043],[0.7761 ± 0.0047]),
([English],[0.7771 ± 0.0081],[0.7775 ± 0.0073],[0.7772 ± 0.0065])),size:15pt)
#detail[The original English runs used an A100 with BF16 and batch 8. We reran both languages on one L4 with BF16 and batch 8. English scored 0.0011 higher on the first token (95% interval −0.0074 to +0.0097).]
#source[Calibration and development · v2 used 7.70 T4-hours (FP16, batch 4 for 8B/9B, 2 for 12B/14B) and 0.55 L4-hours for 26B. The v3 runs took 3.12 L4-hours (batch 4, or 16 for 26B). Both used 4-bit NF4. The 26B used batch 16 and 64-value expert blocks. GPU logs for v1 and test are incomplete.]
#source[Zero-shot v2 · up to eight greedy tokens. All five models gave a readable A or B on the first 100 test tweets. Correct answers out of 100: Gemma-2 65, Qwen 8B 74, Qwen 14B 77, Gemma-4 12B and 26B 85 each. One run. SD and development results: none.]

== A2 · BERTurk first met both criteria at 6,000 labels
#label[Development macro-F1 · Qwen3-14B and Gemma-4-12B each use 750 labels]
#align(center)[#image("assets/learning.svg",width:92%)]
#source[The horizontal axis uses a log scale. At 2,000 labels the gaps were +0.015 and +0.016. At 6,000 they reached +0.028 and +0.029, with positive lower bounds. Against the exploratory Gemma-4-26B-A4B (0.825), BERTurk never met the rule, even with 30,000 labels (gap +0.007).]

== A3 · Changes since the mid-project
#entry[Question and data][We kept the original question, 750-label budget, data splits and two primary LLMs. We chose the methods before evaluating them on test.]
#entry[Scoring][We moved the answer cue into the model’s reply, removed a duplicate start token and scored letters with and without a leading space. Gemma-2-9B rose from 0.500 to 0.777 on development.]
#entry[Plan][We ran the frozen test, added the 26B model and repeated the language comparison on one GPU. We also checked the saved encoder scores at a fixed threshold.]
#entry[Feedback][The proposal feedback asked for a test baseline. We reported TF-IDF with all 30,000 labels and with the same 750 labels as BERTurk. Further mid-project feedback on record: none.]

== A4 · References
#entry[Dataset][Ç. Çöltekin (2020). A Corpus of Turkish Offensive Language on Social Media. #link("https://aclanthology.org/2020.lrec-1.758/")[LREC 2020, pp. 6174–6184].]
#entry[Label budgets][B. Pecher, I. Srba and M. Bielikova (2025). Comparing Specialised Small and General Large Language Models on Text Classification: 100 Labelled Samples to Achieve Break-Even Performance. #link("https://aclanthology.org/2025.emnlp-main.9/")[EMNLP 2025].]
#entry[Turkish hate speech][H. K. Şeker, G. Uludoğan, P. Önal and A. Özgür (2025). HATECAT-TR: A Hate Speech Span Detection and Categorization Dataset for Turkish. #link("https://aclanthology.org/2025.findings-emnlp.1393/")[Findings of EMNLP 2025].]
#entry[Encoder][S. Schweter (2020). BERTurk – BERT models for Turkish. #link("https://doi.org/10.5281/zenodo.3770924")[Zenodo, 10.5281/zenodo.3770924].]
#entry[Compared models][#detail[A. Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). #link("https://aclanthology.org/2020.acl-main.747/")[ACL 2020]. · Qwen Team (2025). Qwen3 Technical Report. #link("https://arxiv.org/abs/2505.09388")[arXiv:2505.09388]. · Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size. #link("https://arxiv.org/abs/2408.00118")[arXiv:2408.00118]. · Gemma Team (2026). Gemma 4 Technical Report. #link("https://arxiv.org/abs/2607.02770")[arXiv:2607.02770].]]

== A5 · Reproducing the main table
#label[#link("https://github.com/paysis/offenseval-tr-midproject")[github.com/paysis/offenseval-tr-midproject]]
#example[`uv run python presentation/check_results.py`]
#detail[Run from the repository root with the official ZIP and saved scores. The script refits TF-IDF on CPU and checks macro-F1, SD and paired bounds. \ For slides 10–11, run `uv run python presentation/check_ablations.py`.]
#entry[Seeds][#detail[We used 42 for the split, audit and bootstrap. Run k uses 42 + k, starting at k = 1. Prompt examples use 42 + 100k for offensive tweets and 43 + 100k for the other class.]]
#entry[Versions][#detail[Python 3.14.8 locally, 3.13.16 on Colab, 3.13.18 matched. scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6 (archive) and 3.1.1 (recheck). PyTorch / Transformers 2.14.1 / 5.22.1, 2.15.0 / 5.22.2 for CV and 2.14.1 / 5.24.1 for 26B. Matched runs used bitsandbytes 0.51.0.]]

== A6 · Contributions and AI use
#entry[Vesile Han][Led the fine-tuning experiments, measured BERTurk’s learning curve and compared it with XLM-R-base (Ablation A).]
#entry[Gürkan Göztepeli][Led the prompting experiments, tested threshold calibration and instruction language (Ablation B), and checked for possible data contamination.]
#entry[Mert Uğur and Utku Gökçek][Both undergraduates contributed to every stage except the ablations, which the graduate students conducted.]
#hairline-divider()
#detail[*AI use.* We used Claude Opus 5.5 and DeepSeek V4.1 Flash (via OpenCode) for coding and analysis. GPT 6.3 Astra in OpenAI Codex helped check predictions, compute paired intervals and propose categories for 36 BERTurk errors. We used SeaSlides to prepare the slides.]
