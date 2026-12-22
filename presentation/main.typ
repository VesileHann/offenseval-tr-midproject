#import "@preview/touying:0.7.4": *
#import "template.typ": *
#show: data-ink-theme.with(
  aspect-ratio: "16-9", footer: [OffensEval-TR   /   Team 10],
  config-common(breakable:false),
  config-info(title: [Detecting offensive Turkish tweets with #accent[750 labels]],
    subtitle: [With 750 labels per run, does fine-tuning BERTurk beat both Qwen3-8B and Gemma-2-9B? \
    #accent[No.] BERTurk beat Qwen. The difference with Gemma was inconclusive.],
    author: [*Team 10*   /   CSE 484 & 654 · Fall 2026 \
    *Research leads* · Vesile Han and Gürkan Göztepeli \ *Team members* · Mert Uğur and Utku Gökçek], date:none))
#set text(font:"Libertinus Serif",size:18pt)
#title-slide()
#speaker-note[We’re Team 10. Imagine you’re building a filter for Turkish tweets. Your reviewers can label a few hundred examples. How should you spend those labels? We had 750 labelled tweets to work with in each run. We could train a Turkish classifier on all of them, or give a language model a few examples and use the rest to decide when to flag a tweet. We asked whether training BERTurk would beat both language models. It beat Qwen, but the comparison with Gemma was too close to call.]

== A filter can miss every offense and still get 79.7% right
#label[About one in five of the 3,528 test tweets is offensive.]
#splitbar()
#grid(columns:(1fr,auto), [*2,812* non-offensive], [#accent[716 offensive]])
#entry[Pecher et al. (2025)][They asked how many labels fine-tuning needs on English tasks. We ask the same question for Turkish tweets.]
#entry[Şeker et al. (2025)][They located hateful phrases in Turkish tweets. We classify each tweet as a whole and use labelled examples to set a cutoff.]
#summary[A filter that lets every tweet through gets 2,812 right. It misses all *716* tweets a moderator would want to review.]
#speaker-note[A filter can get nearly four out of five decisions right here without ever flagging a tweet. That’s why we give the two classes equal weight. Pecher and colleagues studied what happens as you add labels. Şeker and colleagues worked on Turkish hate speech. We wanted to know how far a small set of labels would take us on this whole-tweet task. For a moderator, the two kinds of mistake have different costs. A missed offense stays visible. A false alarm sends an ordinary tweet to the review queue.]

== How we split the Turkish OffensEval data
#label[OffensEval-TR 2020 · Çöltekin (2020) · counts after preprocessing]
#evidence(([Split],[Tweets],[Offensive],[Purpose]),(
([Training pool],[30,000],[5,792],[Draw subsets]),
([Development],[1,756],[339],[Check methods]),
([#accent[Frozen test]],[3,528],[716],[Final comparison])))
#example[“600 tl lik güneş göZlüğüm minibüste kaldı ve ben şimdi nasıl uyucam ?” \ “I left my 600-lira sunglasses on the minibus. How will I sleep now?”]
#source[Dev 15953 · Excerpt · Full tweet labelled offensive. #link("https://coltekin.github.io/offensive-turkish/")[Annotations: CC BY 2.0]. Twitter/X terms apply to tweets. One tweet appears under different IDs in development and test. Training and test share no exact text.]
#speaker-note[We used Turkish OffensEval tweets. The annotations have a Creative Commons attribution licence, and Twitter’s terms apply to the tweets. The official training set had 31,756 tweets. We held out 1,756 for development, keeping the class proportions the same with seed 42. We drew our subsets from the remaining thirty thousand tweets. We froze the methods on 8 December before testing on 3,528 tweets. This is the start of a tweet about losing a pair of sunglasses. The full tweet carries an offensive label. We’ll come back to that label during the error analysis. One text appears in both development and test under different IDs. We found no exact text overlap between training and test. Utku will explain how we used the training pool.]

== TF-IDF counts patterns. BERTurk uses context.
#compare(metric([TF-IDF],[Baseline · logistic regression],[We weight word and character sequences with TF-IDF. A class-balanced logistic regression learns which ones predict offense.]),
metric([BERTurk],[Method · fine-tuned encoder],[BERTurk reads words in context. We fine-tune the Turkish encoder and its classifier on all 750 labelled tweets.],red:true))
#summary[For each of ten runs, we trained both classifiers on the same 750 tweets and evaluated them on the same held-out tweets.]
#source[We chose BERTurk’s cutoff by five-fold cross-validation. Logistic regression kept its default cutoff.]
#speaker-note[Both classifiers trained on the same 750 tweets in each of ten runs. The baseline weights words, word pairs and short character sequences with TF-IDF. Character sequences help with spelling variations. We used class-balanced logistic regression with its default cutoff. BERTurk reads words in context. We changed both the representation and the decision rule, so this comparison measures the two classifiers as a whole.]
== Two ways to use 750 labels
#compare(
metric([750],[Fine-tune BERTurk],[We use all 750 tweets to train the final model. Five-fold cross-validation gives us a cutoff.]),
metric([8 + 742],[Prompt an open LLM],[We put four examples from each class in the prompt. The other 742 labels tell us where to set the cutoff.],red:true))
#summary[We used the same subsets for the first three runs, then trained BERTurk on seven more.]
#source[The prompt assigns A to offensive and B to non-offensive. We predict offensive when log P(A) − log P(B) exceeds the cutoff that maximizes calibration macro-F1.]
#speaker-note[For BERTurk, we used five folds so each tweet got a score from a model that hadn’t trained on it. We chose a cutoff from those scores and trained the final model on all 750 tweets. For each language model, we put four examples per class into the prompt. The model chooses A for offensive or B otherwise. We used the difference in log probabilities and chose the cutoff that maximized macro-F1 on the remaining 742 tweets.]

== What counted as a win for BERTurk?
#label[Macro-F1 averages the F1 scores for offensive and non-offensive tweets.]
#criterion([01],[≥ 0.020],[BERTurk had to score at least two macro-F1 points higher on the test set.])
#hairline-divider()
#criterion([02],[> 0],[The one-sided 95% lower bound for the paired difference must be positive.])
#source[10,000 paired resamples of test tweets · seed 42 · subset seeds 43–52 for BERTurk and 43–45 for each LLM]
#summary[We set this rule in advance. BERTurk had to pass both checks against Qwen3-8B and again against Gemma-2-9B.]
#speaker-note[F1 combines precision and recall. We give each class equal weight and average across runs. Before seeing results, we required a gain of at least two macro-F1 points and a positive one-sided 95 percent lower bound. To estimate that bound we resampled test tweets ten thousand times. Both systems saw the same draws, with runs held fixed. BERTurk had to pass both checks against each language model. Vesile will show you how that worked out.]

== BERTurk beat TF-IDF and Qwen on the frozen test set
#label[Frozen test · 750 labels per run · gap = BERTurk’s score minus the other system’s score]
#evidence(([System],[Runs],[Macro-F1 ± SD],[Gap],[95% lower bound]),(
([TF-IDF + logistic],[10],[0.620 ± 0.012],[+0.141],[+0.130]),
([#accent[BERTurk]],[10],[*0.761 ± 0.012*],[reference],[—]),
([Qwen3-8B],[3],[0.718 ± 0.006],[+0.044],[+0.031]),
([Gemma-2-9B],[3],[0.771 ± 0.007],[−0.009],[−0.022])),widths:(1.25fr,.5fr,1.2fr,.8fr,1.2fr))
#summary[Gemma scored slightly higher than BERTurk, but the 95% interval for the gap runs from *−0.024 to +0.005*. Either model could be ahead.]
#source[The gain over TF-IDF met both criteria. Gaps use unrounded means. The bounds are one-sided and the interval is two-sided.]
#speaker-note[Start with the first two rows. The plus or minus figures show how much the scores varied across runs. BERTurk gained 0.141 over TF-IDF, with a paired 95 percent interval from 0.128 to 0.155. That’s a clear improvement. Our original question depended on the last two rows. Against Qwen, the gain exceeded four points and the lower bound exceeded three. Gemma scored slightly higher than BERTurk, but the interval for the gap crossed zero. BERTurk met both requirements against Qwen alone.]
== Resampling confirms the lead over Qwen alone
#label[BERTurk minus LLM · 95% intervals from resampling runs and tweets]
#align(center)[#image("assets/intervals.svg",width:91%)]
#summary[When we compared only the three subsets all models shared, BERTurk averaged *0.764*. It still fell between Qwen and Gemma.]
#speaker-note[What if we happened to pick a particularly good set of training tweets? The first analysis held the runs fixed. Here we also resampled runs independently for each model, then evaluated them on the same resampled tweets. Against Qwen, the interval stays above zero, from 0.025 to 0.062. Against Gemma it goes from minus 0.028 to plus 0.010. This distinction matters because we can draw thousands of new samples of tweets, but we still have only three prompt runs per language model.]

== BERTurk scored higher than multilingual XLM-R
#label[Ablation A · Vesile Han, research lead · development macro-F1]
#compare(metric([0.670],[Multilingual XLM-R-base],[Ten runs · SD 0.025]),
metric([0.767],[Turkish BERTurk],[Ten runs · SD 0.014],red:true))
#summary[BERTurk scored *0.097* higher than XLM-R. The paired 95% interval was +0.080 to +0.116.]
#source[We kept the ten 750-label subsets, training schedule and cutoff of 0.5 the same.]
#speaker-note[Let’s switch back to development data for the next two comparisons. I wanted to know how much the choice of encoder mattered. I held the cutoff at 0.5 for both models, even though we used cross-validation for BERTurk in the main experiment. BERTurk came out ahead by almost ten points. The checkpoints also differ in vocabulary and pretraining data, so I can’t attribute the entire gain to Turkish pretraining alone. I changed the checkpoint and kept the ten subsets and training schedule the same. Even the lower end of the paired interval put BERTurk eight points ahead. Gürkan will show what happened when we changed the prompt instead.]

== Did changing the instructions to English help Gemma?
#label[Ablation B · Gürkan Göztepeli, research lead · Gemma-2-9B on development]
#compare(metric([0.7764],[Turkish instructions],[Three runs · SD 0.0043]),
metric([0.7775],[English instructions],[Three runs · SD 0.0073],red:true))
#summary[Switching to English corrected 98 errors and introduced 80 across 5,268 predictions. The mean gain of *0.0011* was too small to tell which language worked better.]
#source[English minus Turkish · paired 95% interval −0.0074 to +0.0097. We translated only the instruction and examples heading. Both versions used the same Turkish examples in the same order, the same calibration procedure and one L4 GPU.]
#speaker-note[I wanted to know whether the instruction had to be in Turkish when the tweets were already in Turkish. Our first comparison also changed the GPU, so I repeated both versions on the same L4, with BF16 and a batch size of eight. I kept the tweets and the answer cue in Turkish, scored the first answer token, and calibrated each version separately on the same 742 labels. Across three runs we saw 178 predictions change. The interval for the score difference includes zero. I can’t claim either language is better, or that they’re equivalent. This was one translation on one model. The English version corrected 98 mistakes and made 80 new ones. Those changes almost cancelled out.]

== Calibration helped Gemma-2-9B the most
#label[Gürkan Göztepeli · threshold ablation · post-hoc check on the frozen test set · three runs per model]
#evidence(([Model],[Cutoff of 0],[Calibrated],[Change],[Paired 95% interval]),(
([*Gemma-2-9B*],[0.706],[0.771],[*+0.0642*],[+0.0537 to +0.0748]),
([Qwen3-8B],[0.699],[0.718],[+0.0187],[+0.0123 to +0.0251]),
([Qwen3-14B],[0.765],[0.764],[−0.0013],[−0.0085 to +0.0056]),
([Gemma-4-12B],[0.785],[0.793],[+0.0080],[+0.0024 to +0.0138]),
([Gemma-4-26B-A4B],[0.820],[0.819],[−0.0016],[−0.0061 to +0.0029])),widths:(1.35fr,.85fr,.9fr,.8fr,1.45fr),size:15pt)
#summary[Setting the cutoff with 742 labels moved Gemma-2-9B from below BERTurk’s *0.761* to slightly above it. The other models changed less.]
#source[Same eight examples and saved scores per run. Changes use unrounded macro-F1. We resampled test tweets 10,000 times, holding the runs fixed. No test labels informed the cutoffs.]
#speaker-note[For this follow-up, we’re back on the frozen test set. Look at the first row. I kept the model, prompt and scores fixed. With a cutoff of zero, we flag a tweet when A is more likely than B. Then I applied the cutoff we had already chosen on the 742 calibration tweets. Gemma-2 gained about six points on average. The gain ranged from 0.007 to 0.111 across the three runs. The larger Qwen model barely moved. This helps explain why we couldn’t call BERTurk the winner against both models. The intervals describe tweet sampling for these runs, and this follow-up doesn’t change our original test. Mert will take us back to the individual tweets behind the scores.]

== BERTurk fixed 207 baseline errors and made 92 new ones
#label[Development run 1 · same 750 labels · 1,756 tweets]
#evidence(([Error type],[TF-IDF],[BERTurk],[Both wrong]),(
([False alarms],[133],[104],[37]),
([Missed offenses],[217],[131],[106]),
([*Total*],[*350*],[*235*],[*143*])))
#summary[BERTurk missed *86 fewer* offensive tweets and raised *29 fewer* false alarms than TF-IDF.]
#source[We sampled 36 of BERTurk’s 235 errors at random (seed 42). An AI assistant proposed one category per tweet (see A6).]
#speaker-note[In the first development run, errors fell from 350 to 235. Both systems were wrong on 143 tweets. BERTurk caught 111 offenses the baseline missed and avoided 96 false alarms. It also missed 25 offenses the baseline caught and raised 67 new false alarms. Most of the net improvement came from catching offenses. We randomly sampled 36 BERTurk errors. Utku will show a few of them.]

== Which tweets did BERTurk get wrong?
#label[36 development errors · 20 false alarms and 16 missed offenses]
#evidence(([Error and category],[Count],[Turkish example],[English meaning]),(
([False alarm · politics or religion],[12],[“ne büyük rantlar dönmüşse”],[What huge profits…]),
([False alarm · criticism],[5],[“cezalarını versin”],[Let them pay for it]),
([False alarm · emotion or death],[3],[“sil göz yaşlarını”],[Wipe away your tears]),
([Miss · personal dig],[7],[“yargılamadan önce”],[Before judging]),
([Miss · politics or identity],[5],[Bir atamaya şaşkınlık],[Surprise at an appointment]),
([Miss · explicit or masked abuse],[3],[Hakaret içeren uyarı],[A warning with an insult]),
([Miss · ambiguous story],[1],[“güneş göZlüğüm”],[My sunglasses])),widths:(1.4fr,.38fr,1.28fr,1.1fr),size:15pt)
#source[TF-IDF shared 12 of 16 misses and 7 of 20 false alarms. Turkish examples without quotation marks are summaries.]
#speaker-note[Remember the sunglasses? The writer wondered whether the minibus driver was wearing them. The dataset marks the tweet as offensive. BERTurk missed it, but even after reading the full tweet, we found the label hard to interpret. The opposite happened with “wipe away your tears”. The writer was comforting someone, and BERTurk flagged it. Seven of the sixteen misses were personal digs. Twelve of the twenty false alarms involved politics or religion. These categories reflect one reading of each tweet.]

== What would we do with 750 labels?
#summary[*BERTurk didn’t beat both language models.* It beat TF-IDF and Qwen3-8B. The gap with Gemma-2-9B was too small to call.]
#entry[Practical choice][With 750 labels, we’d try both fine-tuning and a calibrated prompt. Using the default cutoff alone would have put Gemma behind BERTurk.]
#entry[Limits][We used one Turkish benchmark, one example order and three runs per LLM. We sampled errors from one BERTurk run.]
#entry[Next experiment][We’d vary the example order and training subsets, repeat the test on recent tweets and ask two reviewers to check disputed labels.]
#source[Questions?]
#speaker-note[So how would we spend the labels? We’d try both a fine-tuned encoder and a calibrated prompt on the same examples. We found a clear advantage over Qwen, but we didn’t beat both models. We also can’t say that Gemma and BERTurk are equivalent. The cutoff alone changed which model came out ahead. We tested one Turkish benchmark with one example order and just three runs per language model. Next we’d vary the order and the training subsets, try recent tweets and have two reviewers check disputed labels. Thank you. We have three minutes for questions.]

== Appendix A1 · Abstract
#label[Graded appendix · outside the 15-minute talk]

We asked whether fine-tuning BERTurk on 750 labelled Turkish tweets would beat both Qwen3-8B and Gemma-2-9B. Each language model used eight tweets as examples and the remaining 742 to set its decision threshold.

On the frozen OffensEval-TR test set, BERTurk averaged 0.761 macro-F1. TF-IDF with logistic regression scored 0.620, Qwen3-8B scored 0.718 and Gemma-2-9B scored 0.771. We required a gain of at least 0.020 and a positive one-sided 95% bootstrap lower bound against each language model.

BERTurk met both criteria against Qwen alone. Calibrating Gemma raised its score from 0.706 to 0.771, enough to reverse the ranking. The gap between calibrated Gemma and BERTurk remained inconclusive.
#speaker-note[The primary question concerns the two calibrated language models. The default cutoff comparison explains how sensitive the ranking was to that choice.]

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
#speaker-note[With the full training pool, logistic regression needed 40 times the labels to score about as well as BERTurk at 750. For a fair comparison at our chosen budget, we used the ten 750-label fits.]

== A2 · Fine-tuned encoders
#label[Macro-F1 ± run SD · fixed-cutoff BERTurk test scores are post-hoc checks]
#evidence(([Encoder],[Labels],[Cutoff],[Runs],[Development],[Test]),(
([BERTurk],[250],[0.5],[10],[0.680 ± 0.052],[0.685 ± 0.054]),
([BERTurk],[750],[0.5],[10],[0.767 ± 0.014],[0.762 ± 0.004]),
([BERTurk],[750],[5-fold CV],[10],[0.767 ± 0.015],[0.761 ± 0.012]),
([BERTurk],[2,000],[0.5],[10],[0.793 ± 0.006],[0.782 ± 0.006]),
([BERTurk],[6,000],[0.5],[3],[0.806 ± 0.004],[0.794 ± 0.002]),
([BERTurk],[30,000],[0.5],[3],[0.832 ± 0.003],[0.812 ± 0.003]),
([XLM-R-base],[750],[0.5],[10],[0.670 ± 0.025],[0.675 ± 0.018])),widths:(1fr,.65fr,.8fr,.5fr,1.22fr,1.22fr))
#source[NVIDIA L4 · 128 tokens · batch 16 · AdamW, learning rate 0.00002, weight decay 0.01 · linear schedule, 10% warm-up · class-weighted cross-entropy · four epochs or 400 updates, whichever is longer. Training time: about 35 s per model at 750 labels (plus five CV fold models per run), about 11 min per run at 30,000; 2.4 L4-hours for all 46 final encoder models.]
#speaker-note[Both 750-label BERTurk rows use the same ten trained models. We changed only the cutoff. Cross-validation set the cutoff for the main comparison. We later checked what a fixed cutoff of 0.5 would have done.]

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
#speaker-note[We recomputed the option logits in FP32 and calibrated each scorer separately. Both versions gave the same answer to our research question. The matched Gemma runs let us check the effect of searching for an answer while keeping the hardware fixed.]

== A2 · Earlier scores and default thresholds
#label[Macro-F1 · one zero-shot run, three eight-shot runs per model · mean ± run SD]
#evidence(([Model],[v1 dev zero-shot],[v1 dev calibrated],[v2 dev cutoff 0],[v2 test cutoff 0]),(
([Gemma-2-9B],[0.412],[0.500 ± 0.048],[0.704 ± 0.067],[0.706 ± 0.055]),
([Qwen3-8B],[0.162],[0.628 ± 0.034],[0.699 ± 0.033],[0.699 ± 0.021]),
([Qwen3-14B],[0.171],[0.773 ± 0.009],[0.774 ± 0.005],[0.765 ± 0.006]),
([Gemma-4-12B],[0.763],[0.790 ± 0.007],[0.761 ± 0.022],[0.785 ± 0.019]),
([Gemma-4-26B-A4B],[0.783],[none],[0.827 ± 0.009],[0.820 ± 0.007])),widths:(1.35fr,1fr,1fr,1fr,1fr),size:14pt)
#detail[In v1, we ended the user message with “Cevap:” and scored only the bare letters. For the v2 check, we kept the eight examples and applied a cutoff of zero to the saved scores.]
#source[Test v1 and zero-shot run SD: none. We chose and evaluated a cutoff on the same zero-shot development data. Scores were 0.677 for Qwen3-14B, 0.765 for Gemma-4-12B and 0.795 for Gemma-4-26B-A4B. These are in-sample diagnostics.]
#speaker-note[The older zero-shot runs used a different scorer. To measure what calibration contributed, we kept the v2 model scores fixed and changed only the cutoff. The last two columns show the default cutoff.]

== A2 · Calibration with smaller samples
#label[Development macro-F1 ± average within-run SD · eight examples plus the labels below]
#evidence(([Model],[10],[25],[50],[100],[250]),(
([Gemma-2-9B],[.737 ± .049],[.751 ± .034],[.758 ± .025],[.765 ± .018],[.773 ± .008]),
([Qwen3-8B],[.692 ± .054],[.706 ± .035],[.713 ± .025],[.720 ± .015],[.725 ± .007]),
([Qwen3-14B],[.744 ± .051],[.753 ± .034],[.760 ± .025],[.767 ± .016],[.773 ± .010]),
([Gemma-4-12B],[.731 ± .054],[.744 ± .043],[.755 ± .032],[.766 ± .019],[.773 ± .008]),
([Gemma-4-26B-A4B],[.801 ± .042],[.807 ± .028],[.813 ± .020],[.818 ± .014],[.823 ± .006])),widths:(1.55fr,1fr,1fr,1fr,1fr,1fr),size:15pt)
#detail[For each size and run, we drew 500 stratified samples. We chose a cutoff on each sample and scored it on development. The full v2 results use all 742 labels and report SD across runs.]
#source[Test results for reduced budgets: none. The simulation assumes known class proportions.]
#speaker-note[With ten labels the cutoff depends heavily on which examples we happen to draw. By 100 labels the scores vary less. These estimates assume we know the class proportions, which a new moderation team may have to estimate.]

== A2 · What we held fixed in the language comparison
#label[Gemma-2-9B · development macro-F1 ± SD over three runs · test: none]
#evidence(([Instruction],[Original v2],[Matched first token],[Matched search]),(
([Turkish],[0.7773 ± 0.0050],[0.7764 ± 0.0043],[0.7761 ± 0.0047]),
([English],[0.7771 ± 0.0081],[0.7775 ± 0.0073],[0.7772 ± 0.0065])),size:15pt)
#detail[The original English runs used an A100 with BF16 and batch 8. We reran both languages on one L4 with BF16 and batch 8. English scored 0.0011 higher on the first token (95% interval −0.0074 to +0.0097).]
#source[Calibration and dev · v2 used 7.70 T4-hours (FP16, batches 4 for 8B/9B and 2 for 12B/14B) plus 0.55 L4-hours for 26B. The v3 runs took 3.12 L4-hours (batch 4, or 16 for 26B). Both used 4-bit NF4. The 26B used batch 16 and 64-value expert blocks. GPU logs for v1 and test are incomplete.]
#source[Zero-shot v2 · up to eight greedy tokens. All five models gave a readable A or B on the first 100 test tweets. Correct answers out of 100: Gemma-2 65, Qwen 8B 74, Qwen 14B 77, Gemma-4 12B and 26B 85 each. One run, SD and dev: none.]
#speaker-note[Only the instruction and the heading above the examples changed language. The examples, their order and the answer cue stayed the same. In a separate check, we asked whether the models could give a readable answer without examples. A readable answer tells us little about whether a model had seen a tweet during pretraining.]

== A2 · BERTurk first met both criteria at 6,000 labels
#label[Development macro-F1 · Qwen3-14B and Gemma-4-12B each use 750 labels]
#align(center)[#image("assets/learning.svg",width:92%)]
#source[The horizontal axis uses a log scale. At 2,000 labels the gaps were +0.015 and +0.016. At 6,000 they reached +0.028 and +0.029, with positive lower bounds. Against the exploratory Gemma-4-26B-A4B (0.825), BERTurk never met the rule, even with 30,000 labels (gap +0.007).]
#speaker-note[BERTurk’s average was already higher at 2,000 labels. We first saw a gap of at least 0.02 and a positive lower bound against both models at 6,000. We did not test any intermediate budgets. The exploratory 26B model stayed out of reach: even with 30,000 labels BERTurk led it by only 0.007. Larger encoder runs used a fixed 0.5 threshold, while the 750-label encoder used cross-validation.]

== A3 · Changes since the mid-project
#entry[Question and data][We kept the original question, 750-label budget, data splits and two primary LLMs. We chose the methods before evaluating them on test.]
#entry[Scoring][We moved the answer cue into the model’s reply, removed a duplicate start token and scored letters with and without a leading space. Gemma-2-9B rose from 0.500 to 0.777 on development.]
#entry[Plan][We ran the frozen test, added the 26B model and repeated the language comparison on one GPU. We also checked the saved encoder scores at a fixed cutoff.]
#entry[Feedback][The proposal feedback asked for a test baseline. We reported TF-IDF with all 30,000 labels and with the same 750 labels as BERTurk. Further mid-project feedback on record: none.]
#speaker-note[We made several scoring changes together, so we can’t say how much each contributed to Gemma’s improvement. The additional models were exploratory throughout.]

== A4 · References
#entry[Dataset][Ç. Çöltekin (2020). A Corpus of Turkish Offensive Language on Social Media. #link("https://aclanthology.org/2020.lrec-1.758/")[LREC 2020, pp. 6174–6184].]
#entry[Label budgets][B. Pecher, I. Srba and M. Bielikova (2025). Comparing Specialised Small and General Large Language Models on Text Classification: 100 Labelled Samples to Achieve Break-Even Performance. #link("https://aclanthology.org/2025.emnlp-main.9/")[EMNLP 2025].]
#entry[Turkish hate speech][H. K. Şeker, G. Uludoğan, P. Önal and A. Özgür (2025). HATECAT-TR: A Hate Speech Span Detection and Categorization Dataset for Turkish. #link("https://aclanthology.org/2025.findings-emnlp.1393/")[Findings of EMNLP 2025].]
#entry[Encoder][S. Schweter (2020). BERTurk – BERT models for Turkish. #link("https://doi.org/10.5281/zenodo.3770924")[Zenodo, 10.5281/zenodo.3770924].]
#entry[Compared models][#text(size:15pt)[A. Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). #link("https://aclanthology.org/2020.acl-main.747/")[ACL 2020]. · Qwen Team (2025). Qwen3 Technical Report. #link("https://arxiv.org/abs/2505.09388")[arXiv:2505.09388]. · Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size. #link("https://arxiv.org/abs/2408.00118")[arXiv:2408.00118]. · Gemma Team (2026). Gemma 4 Technical Report. #link("https://arxiv.org/abs/2607.02770")[arXiv:2607.02770].]]
#speaker-note[Çöltekin describes the corpus and Schweter released BERTurk. Pecher and colleagues motivated the label-budget comparison. Şeker and colleagues studied how to locate hate speech within Turkish tweets. The last entry lists the reports for XLM-R and the Qwen3, Gemma 2 and Gemma 4 models we compared.]

== A5 · Reproducing the main table
#label[#link("https://github.com/paysis/offenseval-tr-midproject")[github.com/paysis/offenseval-tr-midproject]]
#example[`uv run python presentation/check_results.py`]
#detail[Run from the repository root with the official ZIP and saved scores. The script refits TF-IDF on CPU and checks macro-F1, SD and paired bounds. \ For slides 10–11, run `uv run python presentation/check_ablations.py`.]
#entry[Seeds][#detail[We used 42 for the split, audit and bootstrap. Run k uses 42 + k, starting at k = 1. Prompt examples use 42 + 100k for offensive tweets and 43 + 100k for the other class.]]
#entry[Versions][#detail[Python 3.14.8 locally, 3.13.16 on Colab, 3.13.18 matched. scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6 (archive) and 3.1.1 (recheck). PyTorch / Transformers 2.14.1 / 5.22.1, 2.15.0 / 5.22.2 for CV and 2.14.1 / 5.24.1 for 26B. Matched runs used bitsandbytes 0.51.0.]]
#speaker-note[The main check uses saved neural scores. Run uv run python presentation/check_ablations.py to check the language comparison and the five threshold differences. For fresh training and scoring, scripts/reproduce.sh gpu requires GPU access and model permissions.]

== A6 · Contributions and AI use
#entry[Vesile Han][Led the fine-tuning experiments, measured BERTurk’s learning curve and compared it with XLM-R-base (Ablation A).]
#entry[Gürkan Göztepeli][Led the prompting experiments, tested threshold calibration and instruction language (Ablation B), and checked for possible data contamination.]
#entry[Mert Uğur and Utku Gökçek][Both undergraduates contributed to every stage except the ablations, which the graduate students conducted.]
#hairline-divider()
#detail[*AI use.* We used Claude Opus 5.5 and DeepSeek V4.1 Flash for coding and analysis. We ran DeepSeek through the OpenCode harness. GPT 6.3 Astra in OpenAI Codex helped check predictions, compute paired intervals and categorize 36 BERTurk errors. We used SeaSlides to edit and build the slides.]
#speaker-note[Mert and Utku, our undergraduate teammates, helped at every stage except the ablations. Vesile and Gürkan, our graduate students, conducted the ablations. The team’s original audit covered 60 TF-IDF errors. The 36 BERTurk errors in this talk are a separate, AI-assisted analysis.]
