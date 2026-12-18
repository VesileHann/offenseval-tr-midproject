#import "@preview/touying:0.7.4": *
#import "template.typ": *
#show: data-ink-theme.with(
  aspect-ratio: "16-9", footer: [OffensEval-TR   /   Team 10],
  config-common(breakable:false),
  config-info(title: [Detecting offensive Turkish tweets with #accent[750 labels]],
    subtitle: [Fine-tuning BERTurk or prompting an open language model?],
    author: [Vesile Han · Gürkan Göztepeli · Mert Uğur · Utku Gökçek \ Gebze Technical University · CSE 484 / CSE 654 · Fall 2026], date:none))
#set text(font:"Libertinus Serif",size:18pt)
#title-slide()
#speaker-note[Imagine having the budget to label just 750 Turkish tweets. Would you use them to train a classifier, or to show a large language model the task and tune its decision boundary? We tested both approaches on the same benchmark.]

== One in five test tweets is offensive
#label[Official OffensEval-TR 2020 test set · 3,528 tweets]
#splitbar()
#grid(columns:(1fr,auto), [*2,812* non-offensive], [#accent[716 offensive]])
#summary[Always predicting “non-offensive” gives 79.7% accuracy but misses every offensive tweet. Its macro-F1 is only *0.444*.]
#source[Macro-F1 gives the two classes equal weight by averaging their F1 scores.]
#speaker-note[The task is binary classification. F1 balances precision and recall. Averaging the two class scores makes it harder to hide poor performance on the minority class. We split the 31,756 official training tweets into a pool of 30,000 and a development set of 1,756. We used the separate official test set for the primary comparison.]

== Two ways to spend the same label budget
#compare(
metric([750],[Fine-tune BERTurk],[Train on all 750 tweets. Use five-fold cross-validation to choose the cutoff for predicting offensive.]),
metric([8 + 742],[Prompt an open LLM],[Show four examples per class. Use the other 742 labels to choose the cutoff for the model’s A/B score.],red:true))
#summary[The first three training subsets are shared. BERTurk has seven additional runs, for ten in total.]
#speaker-note[The label budget is per run. Each model sees exactly the same evaluation tweets. BERTurk learns weights from training tweets. We use out-of-fold predictions to select its threshold. The language model weights stay fixed. We subtract the log probability of B, non-offensive, from that of A, offensive. Calibration picks the threshold that maximizes macro-F1 on the remaining labels.]

== Correcting token scoring changed Gemma’s result
#compare(metric([0.500],[Gemma-2-9B before correction],[“Cevap:” ended the user message. We scored only A and B without leading spaces.]),
metric([0.777],[Gemma-2-9B after correction],[We started the assistant answer with “Cevap:” and counted both bare and space-prefixed letters.],red:true))
#example[“Cevap:” means “Answer:”   #h(1fr) A = offensive   #h(24pt) B = non-offensive]
#source[We also removed duplicate start tokens and recomputed option logits in 32-bit precision.]
#source[Development macro-F1 · Paper, Section VI-D]
#speaker-note[The first score suggested that Gemma had failed. On the first ten calibration prompts, just 1.65% of the probability went to the bare letters. We changed several parts of the scorer together, so we cannot identify a single cause. For Qwen we also used a Turkish system message to discourage Markdown formatting. Development scores informed these fixes, which is why the test comparison matters.]

== What would count as a BERTurk win?
#criterion([01],[≥ 0.020],[The mean test macro-F1 gap must reach 0.020 in BERTurk’s favor.])
#hairline-divider()
#criterion([02],[> 0],[The one-sided 95% lower bound on the gap must be positive.])
#source[We resampled the same test tweets for both systems 10,000 times to estimate the lower bound.]
#summary[BERTurk had to meet both conditions against each model we selected in advance, *Qwen3-8B and Gemma-2-9B*.]
#speaker-note[We specified the two models and the decision rule in advance. A positive gap favors BERTurk. One condition sets a minimum useful difference, while the other asks whether a positive gap survives tweet sampling variation. The formal bootstrap holds the observed runs fixed.]

== BERTurk beat Qwen3-8B. The Gemma result was inconclusive.
#label[Official test macro-F1 · gap = BERTurk minus LLM]
#compare(metric([0.718],[Qwen3-8B],[Gap +0.044 \ Lower bound +0.031]),
metric([0.761],[BERTurk],[10 runs \ SD 0.012],red:true),
metric([0.771],[Gemma-2-9B],[Gap −0.009 \ Lower bound −0.022]))
#summary[The two-sided 95% interval for the Gemma gap spans zero (−0.024 to +0.005).]
#source[Table V · Gaps use unrounded means. Lower bounds are one-sided at 95%. Each LLM has three runs.]
#speaker-note[The formal answer is no. BERTurk clears both requirements against Qwen3-8B. Gemma has a slightly higher point estimate, but the two-sided tweet bootstrap interval for the difference runs from minus 0.024 to plus 0.005. That leaves open which model is better.]

== Resampling runs and tweets gives the same answer
#label[BERTurk minus LLM · 95% intervals from resampling runs and tweets]
#align(center)[#image("assets/intervals.svg",width:91%)]
#summary[On just the three shared training subsets, BERTurk averaged *0.764*. The ranking stayed the same.]
#speaker-note[The two-level bootstrap resamples runs independently within each system and evaluates them on common resampled tweets. The Qwen interval is positive, from 0.025 to 0.062. The Gemma interval crosses zero, from minus 0.028 to plus 0.010. This is a sensitivity check. With only three LLM runs, seed uncertainty is still difficult to estimate.]

== Gemma-4-26B-A4B led the exploratory comparisons
#label[Test macro-F1 · 750 labels per run · bars start at zero]
#stack(spacing:13pt,
barrow([Gemma-4-26B-A4B],.819,[0.819],red:true),
barrow([Gemma-4-12B],.793,[0.793]),
barrow([Qwen3-14B],.764,[0.764]),
barrow([BERTurk],.761,[0.761]))
#summary[We packed the 26B model’s expert weights into 4-bit blocks to fit it on a single L4 GPU.]
#source[Table V · These three LLMs were outside the original decision rule.]
#speaker-note[We added these models after the initial experiments. The largest model uses a mixture of experts. Its custom expert tensors escaped the standard quantization path, so we packed them separately using NF4. The model peaked at about 20 GB. These are descriptive comparisons and do not change the original research question.]

== At 6,000 labels, BERTurk cleared the 12B and 14B targets
#label[Development macro-F1 · Qwen3-14B and Gemma-4-12B each use 750 labels]
#align(center)[#image("assets/learning.svg",width:92%)]
#source[Tables VI–VII · Log scale. At 6,000 labels the gaps were +0.028 vs. Qwen3-14B and +0.029 vs. Gemma-4-12B.]
#speaker-note[At 2,000 labels BERTurk was ahead of both reference models, but neither gap reached the required 0.02. At 6,000 labels both gaps exceeded 0.02 and both lower bounds were positive. We did not test any intermediate budgets. Larger encoder runs used a fixed 0.5 threshold, while the 750-label encoder used cross-validation.]

== How many labels does calibration need?
#label[Development macro-F1 · eight examples per run plus the calibration labels below]
#data-table(([Model],[10 labels],[100 labels],[742 labels]),(
([Gemma-2-9B],[0.737],[0.765],[0.777]),
([Qwen3-8B],[0.692],[0.720],[0.724]),
([Qwen3-14B],[0.744],[0.767],[0.778]),
([Gemma-4-12B],[0.731],[0.766],[0.777]),
([Gemma-4-26B-A4B],[0.801],[0.818],[0.825])))
#summary[With 100 calibration labels, three models came within 0.002 of BERTurk’s 750-label development score of 0.767.]
#speaker-note[For each smaller budget we drew 500 stratified samples per run from the saved calibration scores and chose a new threshold each time. The 100-label column uses 108 labels including the examples. Small samples produce more variable thresholds. This simulation assumes known class proportions and cannot show equivalence on new data. See Table X.]

== English and Turkish instructions scored similarly
#label[Gemma-2-9B · six matched development runs on one L4, batch 8, BF16]
#compare(metric([0.7764],[Turkish instructions],[Three runs with the original Turkish examples and answer cue.]),
metric([0.7775],[English instructions],[We translated the task instruction and examples heading only.],red:true))
#summary[English minus Turkish was *+0.0011*. The paired 95% interval ranged from −0.0074 to +0.0097.]
#source[Prefix search changed 1 of 5,268 predictions with Turkish instructions and 4 of 5,268 with English instructions.]
#speaker-note[The earlier comparison changed hardware and numerical precision along with instruction language. We repeated both conditions on one device. We also recorded first-position and prefix-search scores in the same pass, then calibrated each separately. The result is specific to one model and one translation. The interval includes zero, so it does not establish equivalence.]

== Which approach should a team try first?
#compare(
[*With 750 labels* \ Start with a calibrated LLM and benchmark it against BERTurk. The choice of LLM changed the answer.],
[*With thousands of labels* \ Revisit fine-tuning. At 6,000 labels BERTurk beat Gemma-4-12B and Qwen3-14B on development.])
#summary[For high-volume use, measure inference cost. BERTurk processed about *1,484 tweets/s* on an L4. The four original LLMs processed *0.66–1.72 tweets/s* on T4 GPUs.]
#source[Hardware differed across systems.   ·   #link("https://github.com/paysis/offenseval-tr-midproject")[github.com/paysis/offenseval-tr-midproject]]
#speaker-note[The headline result is that fine-tuning did not beat both pre-specified models at 750 labels. Model choice, the decision threshold and the way we score tokens all matter. The speed figures reflect the actual setups, not a controlled hardware comparison. A deployment team should check both accuracy and latency on its own data and infrastructure. Questions are welcome.]
