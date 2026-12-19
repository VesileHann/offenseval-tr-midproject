#import "@preview/charged-ieee:0.1.4": ieee
#import "generated.typ": *

#show: ieee.with(
  title: [Same Labels, Different Uses: Fine-Tuning and Calibrated Prompting for Turkish Offensive Language Identification],
  abstract: [When only a few hundred labelled examples are available, a text classifier can be built by fine-tuning a pretrained encoder or by prompting a large language model (LLM). We compare the two for Turkish offensive language identification (OffensEval-TR 2020) with a budget of 750 labels per run: BERTurk is fine-tuned on all of them, whereas each LLM uses 8 as prompt examples and the other 742 to set a decision threshold on the log-probability difference between two answer options. Our main question, specified in the project proposal with its decision rule and fixed before the test set was used, compares BERTurk with Qwen3-8B and Gemma-2-9B. A diagnostic of the answer-token scoring reveals that the initial Gemma-2-9B result was an artefact; after correcting the scoring before the test run, BERTurk (0.767 dev macro-F1) is above Qwen3-8B (0.724) but below Gemma-2-9B (0.777). On the frozen test set, BERTurk scores 0.761, Qwen3-8B 0.718 and Gemma-2-9B 0.771: the pre-specified rule passes against Qwen3-8B (gap +0.044, one-sided lower bound +0.031) but fails against Gemma-2-9B (gap −0.009, lower −0.022), so the formal answer is no. Two LLMs added after the first results, Qwen3-14B (dev 0.778, test 0.764) and Gemma-4-12B (dev 0.777, test 0.793), also score above BERTurk. On the development set, BERTurk overtakes both newer LLMs between 2,000 and 6,000 labels. An exploratory Gemma-4-26B-A4B run, made to fit on an L4 by NF4 block-packing its MoE expert tensors, scores 0.825 dev and 0.819 test; on our grid BERTurk does not meet the decision rule against it even with 30,000 labels. Restricting the comparison to the three shared training subsets preserves the ranking. The formal decisions also hold under a secondary scoring configuration. In a separate matched Gemma-2-9B experiment, the English and Turkish instructions differed by 0.0011 development macro-F1, with a 95% interval spanning zero.],
  authors: (
    (name: "Vesile Han", organization: [Gebze Technical University], location: [Kocaeli, Türkiye], email: "v.han2026@gtu.edu.tr"),
    (name: "Gürkan Göztepeli", organization: [Gebze Technical University], location: [Kocaeli, Türkiye], email: "g.goztepeli2026@gtu.edu.tr"),
    (name: "Mert Uğur", organization: [Gebze Technical University], location: [Kocaeli, Türkiye], email: "m.ugur2021@gtu.edu.tr"),
    (name: "Utku Gökçek", organization: [Gebze Technical University], location: [Kocaeli, Türkiye], email: "u.gokcek2021@gtu.edu.tr"),
  ),
  index-terms: ("offensive language identification", "Turkish", "large language models", "in-context learning", "calibration", "fine-tuning", "break-even point", "low-resource classification", "BERTurk"),
  paper-size: "a4",
)

#show figure.where(kind: table): set text(size: 7.5pt)
#show table.cell: set par(justify: false)

= Introduction

#text("Social media platforms need to find offensive posts quickly, and automatic classifiers help human moderators to do this. Offensive language identification has therefore become a standard task in natural language processing (NLP), supported by shared tasks such as OffensEval [1, 2]. In these tasks, a system reads a post and decides whether it is offensive or not.")

#text("For Turkish, the usual approach is to take a pretrained encoder such as BERTurk [3] and fine-tune it on several thousand labelled tweets [4]. This works well, but it requires many labels. Labelling offensive language is slow and expensive: annotators must read every post carefully, they often disagree, and judgements depend on culture and context. In many real projects, for example when a new platform, topic or type of abuse appears, only a few hundred labelled examples are available.")

#text("Large language models (LLMs) offer a different approach. An instruction-tuned LLM can classify a text after reading a short task description and a few labelled examples in its prompt, without any training [5]. This is called in-context learning. It seems ideal when labels are scarce. However, most studies still find that fine-tuned encoders are more accurate than prompted LLMs, both for English text classification [6, 7] and for offensive or hateful language in several languages [8, 9], including Turkish [10, 11]. Pecher et al. [12] varied the number of labels and found that fine-tuning on binary tasks can need thousands of labels before it becomes better than prompting.")

#text("We believe that two features of the usual experimental setup make the comparison unfair to the LLM. First, the two approaches rarely use the same number of labels. The encoder is trained on hundreds or thousands of examples, but the LLM sees only the few examples that fit into its prompt; all other labels are simply not used. Second, the LLM’s prediction is usually taken directly from its output. Prompted LLMs are known to prefer some answers over others because of the wording of the prompt, the chosen examples and the label words [13, 14, 15]. On an imbalanced binary task, this preference can make the model predict the wrong class for many inputs, even when it ranks the inputs well.")

#text("In this paper we compare the two approaches with a budget of 750 labels per run. BERTurk is fine-tuned on all of them. Each LLM uses 8 labels as examples in its prompt and the remaining 742 labels to choose a decision threshold. This threshold corrects the LLM’s preference for one answer, and choosing it requires no training. We address the following research questions:")

#text("RQ1: With 750 labels per run, does fine-tuned BERTurk outperform calibrated Qwen3-8B and Gemma-2-9B?")

#text("RQ2: Do newer open LLMs (Qwen3-14B and Gemma-4-12B) match BERTurk, and how many labels does BERTurk need to outperform them?")

#text("RQ3: How does threshold calibration change the predictions of each LLM?")

#text("RQ4: Do the fine-tuned encoder and the calibrated LLMs make the same errors?")

#text("RQ1 is the main comparison of this study. We specified it in our project proposal, together with its decision rule (Section V-C), before computing any result of our methods, and we answer it on the test set. RQ2–RQ4 are additional analyses that help to explain the answer to RQ1. They are carried out mainly on the development set; the test scores of the RQ2 models are reported for completeness but are not part of the decision.")

#text("Our contributions are the following. (i) We present a comparison of fine-tuning and prompting for Turkish offensive language identification in which both approaches use equal per-run label budgets, with a decision rule that was fixed before the test set was used and that requires both a minimum difference and a statistical test. (ii) We show that the default decision rule of prompted LLMs is biased in model-specific directions, that calibration with held-out labels changes the predictions, and that a token-level diagnostic can reveal a scoring artefact; correcting that artefact changes the pre-specified Gemma-2-9B result from 0.500 to 0.777 on development. (iii) For two newer LLMs, which we added after the first development results and report as additional analysis, we bracket the break-even point on a development-set grid from 250 to 30,000 labels: BERTurk overtakes both between 2,000 and 6,000 labels, but not the exploratory Gemma-4-26B-A4B on this grid. (iv) We analyse to what extent the two kinds of model make the same errors. (v) We test instruction-language sensitivity and run an output-format diagnostic. We release our code, data splits, label subsets and the archived v2 predictions and scores at https://github.com/paysis/offenseval-tr-midproject.")

#text("The rest of the paper is organised as follows. Section II reviews related work. Section III describes the task and data, Section IV the three classifiers, and Section V the evaluation. Section VI presents the results, Section VII the error analysis, and Section VIII discusses what the results mean in practice. Section IX concludes.")

= Related Work

== Offensive language identification

#text("The OLID dataset introduced a three-level annotation scheme for offensive language [1]. The first level, which we use, distinguishes offensive (OFF) from not offensive (NOT) posts; the other levels describe whether and whom the offence targets. The OffensEval shared tasks at SemEval-2019 and SemEval-2020 used this scheme for English and, in 2020, also for Arabic, Danish, Greek and Turkish [2]. Zampieri et al. [9] later tested six LLMs with zero-shot prompting on the OffensEval data. Some models, such as Flan-T5, were competitive, but in general the LLMs performed below the best shared-task systems.")

== Turkish offensive and hateful language

#text("The Turkish OffensEval data is the corpus of Çöltekin [4], annotated with the OLID scheme. For Turkish classification tasks, a widely used encoder is BERTurk [3], a BERT model [16] pretrained on Turkish text. TurkishBERTweet [10] was pretrained on 894 million Turkish tweets. It performs within about one F1 point of BERTurk and is faster at inference. The same study also tested zero-shot LLMs, including Llama-3, GPT-4o and several Turkish LLMs; they performed far below the fine-tuned encoders and failed on the two hate speech datasets. A version of TurkishBERTweet fine-tuned with LoRA ranked third in the HSD-2Lang 2024 shared task on Turkish hate speech [17]. On HATECAT-TR, a Turkish dataset with hate speech annotated at the level of text spans [11], fine-tuned BERTurk outperforms TurkishBERTweet, and both outperform multilingual Llama and Gemma models with zero-shot prompting, few-shot prompting and fine-tuning.")

== LLMs for offensive and hateful content

#text("Ghorbanpour et al. [8] tested zero- and few-shot prompting for hate speech detection in eight languages other than English, including Turkish. Prompting performed below fine-tuned encoders on most real-world test sets but generalised better to functional tests, which check specific types of hateful and non-hateful statements. The best prompting strategy also differed between languages. Pérez et al. [18] prompted ChatGPT-3.5, Mixtral and Aya with chain-of-thought reasoning for hate speech in Rioplatense Spanish. The LLMs had lower precision than a fine-tuned BERT classifier but detected some highly nuanced cases. Zhang et al. [19] showed that LLMs are over-sensitive when they detect implicit hate speech: they often label harmless statements about sensitive groups as hateful, and their confidence scores are poorly calibrated. These findings suggest that an LLM’s raw output may be biased towards the offensive label.")

== Fine-tuning versus prompting with few labels

#text("Edwards and Camacho-Collados [6] compared zero- and one-shot prompting of generative LLMs with fine-tuning on 16 text classification datasets and found that smaller fine-tuned models usually perform better. Bucher and Martini [7] reached a similar conclusion for zero-shot prompting of commercial models. These studies mainly compare prompting with encoders trained on the full training set. Pecher et al. [12] instead varied the number of labels and measured the break-even point, i.e., the number of labels at which a fine-tuned model starts to outperform an LLM. On multi-class tasks this point was about 100–200 labels. On binary tasks it was much higher: up to about 4,000 labels against zero-shot prompting and up to about 9,000 against in-context learning. When run-to-run variation was taken into account, these numbers increased by 100–200% on average. Their experiments used English data and mapped the generated answers to labels without calibration.")

== Calibration of prompted classifiers

#text("In-context learning is sensitive to the prompt format and to the choice and order of the examples [13, 20]. Zhao et al. [13] explained part of this sensitivity by three biases: the model prefers the label that is most frequent among the examples, the label of the last example, and label words that are common in its training data. They proposed contextual calibration, which measures the model’s bias with a content-free input such as “N/A” and divides it out. Holtzman et al. [21] showed that different surface forms of the same answer compete for probability, so the most probable string is not always the intended answer. Fei et al. [14] measure the bias with random words from the task domain, and Batch Calibration [15] measures it from the batch of test inputs; a variant of Batch Calibration also learns one parameter from labelled data. As we show in Section IV-C, for a binary task with two answer options each of these corrections is equivalent to choosing a threshold on the log-probability difference between the two options. Our method chooses this threshold directly from labelled data.")

== How our work differs

#text("Like Pecher et al. [12], we compare fine-tuning and prompting at different label budgets. To account for run-to-run variation, we also report a two-level bootstrap that resamples both runs and tweets. Our work differs from earlier comparisons in four ways: (i) both approaches use equal per-run label budgets; (ii) the LLM uses the labels that are not needed as prompt examples to correct its bias; (iii) the decision rule and the compared models were fixed before the test set was used; and (iv) we study a binary, non-English and socially sensitive task, for which earlier work reports a clear advantage of fine-tuned encoders [10, 11].")

= Task and Data

== Task

#text("We address OffensEval subtask A. Given a tweet x, a system must predict a label y ∈ {OFF, NOT}. Following the OLID guidelines [1], a tweet is offensive if it contains unacceptable language or a targeted offence, such as an insult, a threat or profanity. The offence can be explicit or veiled.")

== Dataset and splits

#text("We use the official Turkish OffensEval 2020 release [2, 4]. Our scripts download the data and check it with a SHA-256 hash; we do not redistribute the full corpus. The official training set contains 31,756 tweets. We split it into 30,000 training tweets and 1,756 development tweets, stratified by label (random seed 42). The official test set contains 3,528 tweets and is kept separate until the end (Section V-D). Table I shows the size and class distribution of each split. The 30,000 training rows include nine repeated texts and no exact matches to test texts. One test text also occurs in development. We kept all rows as released.")

#figure(
  block(width: 100%)[
  #table(
    columns: (1.4fr, 1fr, 1fr, 1fr),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Split")], [#text("Tweets")], [#text("OFF")], [#text("OFF (%)")]),
    [#text("Train")], [#text("30,000")], [#text("5,792")], [#text("19.3")],
    [#text("Development")], [#text("1,756")], [#text("339")], [#text("19.3")],
    [#text("Test (official)")], [#text("3,528")], [#text("716")], [#text("20.3")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. OFF = offensive. Train and development are our stratified split of the official training set.")
  ],
  caption: text("Class Distribution of the OffensEval-TR 2020 Splits"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("The data is imbalanced: only about one tweet in five is offensive. A trivial classifier that always predicts NOT therefore reaches 81% accuracy, but it never finds an offensive tweet. For this reason we use macro-F1 as our metric (Section V-B). The always-NOT classifier obtains a macro-F1 of 0.447 on the development set and 0.444 on the test set, which is a lower reference.")

== Label budgets

#text("To simulate a project with few labels, we draw stratified random subsets of 250, 750, 2,000 and 6,000 tweets from the training split. Subset k of size n is drawn with random seed 42 + k. We use 10 subsets each for 250, 750 and 2,000 labels and 3 subsets for 6,000 labels; the smaller number of runs at larger budgets is due to our compute budget (Section V-A). For the 30,000-label condition we use the complete training split; BERTurk is trained with 3 different seeds, so these three runs see the same data and differ only in initialisation and data order. All runs are evaluated on the same tweets.")

#text("The 750-label budget is the main condition of our study. LLM run k (k = 1, 2, 3) uses 750-label subset k, which BERTurk run k also uses. Within this subset, we randomly select 4 offensive and 4 non-offensive tweets as prompt examples, using a seed that depends on the run. The other 742 tweets form the calibration set of that run. The first three subsets are shared. BERTurk also uses seven additional subsets in its ten-run mean.")

== Preprocessing

#text("In the official release, user mentions and links are already replaced by the placeholders @USER and URL. We apply no further preprocessing for the neural models and do not remove any tweet. For the TF-IDF baseline only, the text is lower-cased with Turkish rules (I → ı and İ → i), because standard lower-casing handles the Turkish dotted and dotless i incorrectly.")

= Methods

#text("We compare three types of classifier: a TF-IDF baseline, a fine-tuned encoder and a prompted LLM with a calibrated threshold. This section describes each of them.")

== TF-IDF baseline

#text("The baseline uses TF-IDF features of word unigrams and bigrams and of character 2- to 5-grams within word boundaries. Character n-grams help with the rich morphology of Turkish, where one word can have many suffixes. We use sublinear term frequency and ignore n-grams that occur in fewer than two tweets. A logistic regression classifier (regularisation strength C = 1) is trained on these features, with class weights that are inversely proportional to class frequency. This baseline uses no pretrained knowledge and shows what can be achieved with the labels alone.")

== Fine-tuned encoder: BERTurk

#text("We fine-tune BERTurk (dbmdz/bert-base-turkish-cased) [3] with a classification layer on top, using the Transformers library [22]. Tweets are cut to at most 128 subword tokens. Because only 19% of the tweets are offensive, an unweighted model would learn to favour the NOT class. We therefore weight the cross-entropy loss by class:")

$ w_c = N/(2 N_c), quad L(theta) = -1/abs(cal(B)) sum_(i in cal(B)) w_(y_i) log p_theta (y_i | x_i) $ <eq:1>

#text("Here N is the number of training tweets, ")$N_c$#text(" is the number of tweets in class c, ℬ is a mini-batch, and ")$p_theta (y | x)$#text(" is the probability that the model with parameters θ assigns to label y. With this weight, both classes contribute equally to the loss on average; for example, with 750 labels the offensive class receives about four times the weight of the non-offensive class.")

#text("We use the AdamW optimiser with a learning rate of 2 × 10⁻⁵ and a weight decay of 0.01, a batch size of 16, and a learning rate that increases linearly during the first 10% of the updates and then decreases linearly to zero. Each run trains for 4 epochs or 400 updates, whichever is larger. With small budgets, 4 epochs would mean very few updates, so the minimum of 400 updates makes sure that the model is trained long enough. We do not use early stopping, so the development set is never used to choose a model. For the 750-label condition, the decision threshold is selected by 5-fold cross-validation inside the 750 training tweets: five models are trained on four folds each and score the held-out fold, and the threshold that maximises macro-F1 on these out-of-fold scores is used. The final model is then trained on all 750 tweets, so the threshold is chosen without the development or test labels. For the other budgets, where the threshold was not part of the pre-specified comparison, a tweet is predicted as OFF when P(OFF) ≥ 0.5. Run k uses subset k and seed 42 + k. None of the runs collapsed to predicting only one class.")

#text("To compare two encoder checkpoints, we also fine-tune the multilingual XLM-R-base model [23] with exactly the same subsets, seeds and settings (Ablation A).")

== Prompted LLM with a calibrated threshold

#text("Models. The comparison that we specified before the experiments uses Qwen3-8B [24] and Gemma-2-9B-it [25], the two LLMs named in our project proposal. After the first development results, we added two newer models, Qwen3-14B [24] and Gemma-4-12B-it [26], to see whether newer or larger models change the result. They are evaluated with the same protocol, but they are not part of the comparison that answers RQ1. To reduce GPU memory use, we load the weights in 4-bit NF4 format with double quantisation [27]. The larger Gemma-4-26B-A4B does not fit with the stock loader because its MoE expert parameters are not quantized by bitsandbytes; we added an NF4 block-packing hook for those parameters (Section V-A), which lets the model fit on an L4, and report it as an additional exploratory model.")

#text("Prompt. Each input is formatted with the model's own chat template; for Qwen3, the “thinking” mode is switched off. All models receive the same user message. For Qwen3-8B and Qwen3-14B, a Turkish system message is added that states the task and gives a short definition of each label; the Gemma models receive no system message and therefore no label definitions. The user message contains a one-sentence instruction to label tweets as offensive (A, saldırgan) or not offensive (B, saldırgan değil), then the 8 examples in the form “Tweet: ⟨text⟩ / Cevap: ⟨A or B⟩” in a fixed order (the four offensive examples first, then the four non-offensive ones), and finally the tweet to classify. The assistant turn is prefilled with “Cevap:” (“Answer:”), so the next token is the answer. Appendix A gives the full template.")

#text("Scoring. We do not let the model generate text. Instead, we run the model once on the prompt and look at the probabilities it assigns to the next token. Define the score of tweet x as")

$ s(x) = log P(A | p, x) - log P(B | p, x) $ <eq:2>

#text("where p is the instruction with the examples. A positive score means that the model considers answer A (offensive) more likely than answer B. The model is run once on the prompt, and we read the logits at the first answer position. We sum the probability mass of the bare and space-prefixed surface forms of each letter (A and ▁A, B and ▁B) with a log-sum-exp, and compute the option logits in 32-bit floating point from the final hidden state. Special tokens are not added twice: the chat template's beginning-of-sequence token is kept, and one is added only when the template omits it. The normalising constant of the softmax cancels in the difference. Using two answer options has three advantages: no answer has to be parsed, the model cannot refuse to answer, and every tweet receives a continuous score that we can threshold. We also record the total option mass P(A)+P(B) for every tweet as a diagnostic. In robustness check C (multi-token answer search), if the A/B mass at this first position is below 0.5 and the top token is not A/B, we append the model's greedy token and repeat, up to eight tokens, and score the first position that reaches the mass threshold or whose top token is A/B.")

#text("Decision rule. Given a threshold τ, the predicted label is")

$ hat(y)_tau (x) = cases("OFF" & "if" s(x) > tau, "NOT" & "otherwise.") $ <eq:3>

#text("The default choice is τ = 0, which simply selects the more likely answer. Reading the answer that an LLM generates corresponds, approximately, to this default rule. If the model is biased towards one answer, however, τ = 0 is not the best boundary.")

#text("Calibration. We choose the threshold that gives the highest macro-F1 on the 742 calibration tweets of the same run:")

$ tau^* = op("arg max", limits: #true)_(tau in cal(T)) op("MacroF1") ({(y_i, hat(y)_tau (x_i)) : i in cal(D)_"cal"}) $ <eq:4>

#text("The set of candidate thresholds 𝒯 contains the midpoints between consecutive sorted calibration scores, plus one value below the smallest and one above the largest score. Because macro-F1 can only change when the threshold passes a score, this search finds the best threshold exactly. The threshold is fixed before the development or test set is scored.")

#text("Relation to earlier calibration methods. Contextual calibration [13] and similar methods divide each answer probability by an estimate ")$pi_c$#text(" of the model’s prior preference for answer c, and then renormalise. For two answers this gives")

$ q_c (x) prop (p_c (x))/pi_c, \ q_A (x) > q_B (x) <=> s(x) > log pi_A/pi_B $ <eq:5>

#text("In other words, for a binary task these methods also apply a threshold to s(x); they only estimate it differently, without labels. The same holds for methods that subtract a prior estimate instead of dividing by it, such as Batch Calibration [15]: with probabilities renormalised over the two options, both sides of the comparison are monotone functions of s(x). Our method estimates the threshold directly from labelled data and with the evaluation metric as the objective.")

#text("Runs. Each model is evaluated in three few-shot runs (k = 1, 2, 3). The initial zero-shot runs were scored with the original v1 procedure and are archived as diagnostics; they are not used in the final comparison. We report the mean and the sample standard deviation (SD) over the three few-shot runs. As for the larger fine-tuning budgets, the number of LLM runs was limited by compute (Section V-A). Note that two few-shot runs differ in three ways at the same time: their label subset, their prompt examples and therefore their threshold.")

= Evaluation

== Implementation and cost

#text("The 12 primary v2 calibration and development runs used Tesla T4 GPUs, with 4-bit NF4 weights and FP16 compute. The 26B runs used an L4. The loader selects BF16 on the L4 and A100. Option logits are recomputed in FP32. The archived encoder training runs used an L4, and the TF-IDF baseline used a CPU. Table II reports measured speeds under these configurations. Several test logs lack GPU identifiers, so we restrict the throughput comparison to development.")

#text("Gemma-4-26B-A4B needs a dedicated quantization step. Its 30 MoE layers each contain 128 experts stored in two custom 3-D parameters (gate_up_proj and down_proj, about 45.7 GB in bf16), which bitsandbytes leaves unquantized; the stock 4-bit load therefore needs roughly 48 GB of GPU memory. Our loader hook packs every expert tensor per 64-value block into NF4 indices with fp32 block absmax, using the same 16 NF4 levels, block size and nibble order as bitsandbytes' quantize_4bit (we checked byte-for-byte agreement), while every nn.Linear keeps the standard nf4/double-quant path. At inference each routed expert is dequantized through the bitsandbytes CUDA kernel. With this hook the 26B model loads on an L4 in about 140 s and peaks at about 20 GB of VRAM at batch 16. The 26B runs used PyTorch 2.14.1 and Transformers 5.24.1.")

#text("The 12 T4 passes took a combined 7.70 GPU-hours for calibration and development alone. Each scored 742 calibration and 1,756 development tweets. The exploratory 26B passes added 0.55 L4-hours. These totals exclude loading, zero-shot runs, test scoring, secondary configurations and the 500 short diagnostic generations. Six matched Gemma-2-9B passes used a further 1.07 L4-hours for calibration and development. We trained 36 final BERTurk and 10 XLM-R models plus 50 BERTurk cross-validation models. Compute costs limited each LLM and the larger encoder budgets to three runs.")

#figure(
  block(width: 100%)[
  #table(
    columns: (1.5fr, 1.5fr, 1fr),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("System")], [#text("Training or calibration")], [#text("Scoring speed")]),
    [#text("TF-IDF + LR (CPU)")], [#text("1.0 s (750 labels); 14.6 s (30,000)")], [#text("0.33 s per 1,000 tweets")],
    [#text("BERTurk")], [#text("35 s per model (750); 5-fold CV adds 5 × 35 s; 29 min for 3 concurrent 30,000-label runs (≈11 min each)ᵃ")], [#text("0.67 s per 1,000 tweetsᵇ")],
    ..speed-rows.at(0),
    ..speed-rows.at(1),
    ..speed-rows.at(2),
    ..speed-rows.at(3),
    ..speed-rows.at(4),
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. LLM ranges cover three v2 development passes each. The first four LLMs ran on T4 GPUs and the 26B model on an L4. Hardware and batches differ. ᵃ Single-run time is estimated from update speed. ᵇ L4 inference only, FP16, batch 16, 128 tokens. Three passes over the 1,756 development tweets took 1.195, 1.177 and 1.177 seconds.")
  ],
  caption: text("Training and Scoring Time of Each System"),
  kind: table,
  placement: top,
  scope: "parent",
)

== Metric

#text("Our main metric is macro-F1. For each class c, the F1 score combines precision and recall; macro-F1 is the unweighted average of the two class scores:")

$ op("F1")_c = (2 op("TP")_c)/(2 op("TP")_c + op("FP")_c + op("FN")_c), \ quad op("MacroF1") = 1/2 (op("F1")_"OFF" + op("F1")_"NOT") $ <eq:6>

#text("Here ")$"TP"_c$#text(", ")$"FP"_c$#text(" and ")$"FN"_c$#text(" are the numbers of true positives, false positives and false negatives for class c. Because both classes have the same weight, a classifier cannot obtain a high macro-F1 by ignoring the small OFF class. In addition to macro-F1, we report the F1 score of each class.")

== Statistical comparison and decision rule

#text("Each system has several runs, and the evaluation set is a finite sample of tweets, so an observed difference between two systems could be due to chance. We therefore compare systems with a paired bootstrap test [28, 29]. For systems 1 and 2 with R₁ and R₂ runs, the observed gap is the difference between their average macro-F1 scores:")

#text(size: 8pt, $ Delta = 1/R_1 sum_(r=1)^(R_1) op("MacroF1")(hat(y)_r^((1))) - 1/R_2 sum_(r=1)^(R_2) op("MacroF1")(hat(y)_r^((2))) $) <eq:7>

#text("We then draw B = 10,000 bootstrap samples. Each sample contains as many tweets as the evaluation set, drawn with replacement. On each sample we recompute the gap Δ⁽ᵇ⁾, scoring all runs of both systems on the same tweets. From these values we report a two-sided 95% interval (the 2.5th and 97.5th percentiles) and the proportion of samples in which system 1 wins.")

#text("Resampling tweets captures the uncertainty that comes from the finite evaluation set, but not the variation between runs, which is large for some systems (e.g., SD 0.012 for Gemma-4-12B and 0.052 for BERTurk with 250 labels). We therefore also report a two-level bootstrap: in each sample, we first independently draw R₁ runs of system 1 and R₂ runs of system 2 with replacement, and then score them on the same resampled tweets. The pre-specified rule for RQ1 below uses the one-level version, as fixed in advance; the two-level version is a robustness check. With only three runs per LLM, its run-level resampling is coarse and ignores dependence from the three shared training subsets.")

#text("For RQ1, we fixed a decision rule before computing any result of our methods. BERTurk (10 runs) is judged better than an LLM (3 runs) only if the gap is large enough and unlikely to be due to chance:")

$ "BERTurk better" <=> Delta >= 0.02 and op("LB")_95 > 0, \ op("LB")_95 = Q_0.05 (Delta^((1)), ..., Delta^((B))) $ <eq:8>

#text("where Q₀.₀₅ is the 5th percentile of the bootstrap gaps, i.e., the one-sided 95% lower bound. The first condition ensures that the difference is large enough to matter in practice; the second ensures that it is not explained by the particular test tweets. On 11 November 2026, before the test set was used, we decided that this rule applies only to Qwen3-8B and Gemma-2-9B. We also use the same rule on the development set to define the break-even point, i.e., the smallest number of labels with which BERTurk outperforms a given LLM:")

$ n^* = min {n : Delta_n >= 0.02 and op("LB")_(95,n) > 0} $ <eq:9>

#text("Here Δₙ is the gap between BERTurk trained on n labels and the LLM with its 750 labels.")

== Use of the test set

#text("We did not tune any hyperparameter, prompt example or threshold to maximise development scores. The development set was, however, used for diagnostics: the v2 scoring correction (Section VI-D) and the Qwen3 system message (Section IV-C) were adopted after inspecting development and calibration outputs. The development results are therefore not fully independent of these choices, and RQ1 is decided on the test set. The order of events was: the project proposal named RQ1, the two LLMs and the decision rule; the first (v1) development runs were made on 11 November 2026, when we also restricted the rule to Qwen3-8B and Gemma-2-9B; the v2 scoring correction (first implemented on 7 December 2026) and the Qwen3 system message were adopted after development diagnostics and before the method freeze on 8 December 2026; and the test set was scored once after the freeze. Before the methods were frozen, only the TF-IDF baseline was evaluated on the test set, as required by the course milestone. Each method is evaluated on the test set once, after the freeze. Sections VI-A and VI-C–VI-H use the development set; Section VI-B reports the frozen test results; Section VI-I is a post-hoc robustness check of the scoring, evaluated on development and the frozen test scores with thresholds separately recalibrated on the original calibration sets and no changes to the primary analysis; and Section VI-J uses the first 100 test tweets only for the output-format diagnostic.")

= Results

== Development results with 750 labels

#text("The development results for all systems with 750 labels are in Table III, and the paired bootstrap comparisons between BERTurk and each LLM are in Table IV.")

#figure(
  block(width: 100%)[
  #table(
    columns: (20em, 4em, 6em, 6em, 11em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("System")], [#text("Runs")], [#text("OFF F1")], [#text("NOT F1")], [#text("Macro-F1 (mean ± SD)")]),
    [#text("Always NOT")], [#text("—")], [#text("0.000")], [#text("0.893")], [#text("0.447")],
    [#text("TF-IDF + LR")], [#text("10")], [#text("—")], [#text("—")], [#text("0.613 ± 0.015")],
    [#text("XLM-R-base (Ablation A)")], [#text("10")], [#text("0.458")], [#text("0.882")], [#text("0.670 ± 0.025")],
    [#text("BERTurk")], [#text("10")], [#text("0.625")], [#text("0.908")], [#text("0.767 ± 0.015")],
    table.cell(colspan: 5, align: left)[#text("Pre-specified LLMs (RQ1)")],
    ..dev-rows.at(0),
    ..dev-rows.at(1),
    table.cell(colspan: 5, align: left)[#text("Additional LLMs")],
    ..dev-rows.at(2),
    ..dev-rows.at(3),
    ..dev-rows.at(4),
    [#text("Gemma-2-9B, English (archived)")], [#text("3")], [#text("0.640")], [#text("0.914")], [#text("0.777 ± 0.008")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. All values are means over runs; macro-F1 is mean ± SD. BERTurk-750 uses the 5-fold CV threshold; XLM-R-base and non-750 BERTurk budgets use 0.5. Each LLM run uses 8 of the 750 labels as prompt examples and the other 742 for calibration. Per-class F1 was not stored for the TF-IDF runs. XLM-R-base is Ablation A; the final row is the original English configuration; all other LLM rows use the Turkish instruction. Gemma-4-26B-A4B is exploratory and uses NF4 packing for its MoE expert tensors.")
  ],
  caption: text("Development Results With 750 Labels"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk versus the two pre-specified LLMs. After the v2 correction, the two pre-specified LLMs behave differently. BERTurk's dev macro-F1 is 0.767 (SD 0.015), 0.042 above Qwen3-8B (0.724, SD 0.007) but 0.011 below Gemma-2-9B (0.777, SD 0.005). Table IV shows that the paired gap is +0.042 for Qwen3-8B (one-sided lower bound +0.024; BERTurk wins in 100.0% of tweet-bootstrap samples) and −0.011 for Gemma-2-9B (lower bound −0.029; wins 17.4%). Of the two primary contrasts, only the Qwen3-8B two-level interval excludes zero. The corrected Gemma-2-9B is no longer the collapsed classifier of the v1 run: its OFF F1 is 0.643 and its NOT F1 is 0.912 (Table III). Qwen3-8B has OFF F1 0.562, below BERTurk's 0.625. On the development set, therefore, BERTurk is clearly above Qwen3-8B but not above Gemma-2-9B; the pre-specified test comparison decides RQ1.")

#figure(
  block(width: 100%)[
  #table(
    columns: (16em, 4em, 9em, 10em, 5em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("BERTurk (750) vs.")], [#text("Gap Δ")], [#text("95% interval (tweets)")], [#text("95% interval (runs + tweets)")], [#text("BERTurk wins")]),
    table.cell(colspan: 5, align: left)[#text("Pre-specified LLMs (RQ1)")],
    ..interval-rows.at(0),
    ..interval-rows.at(1),
    table.cell(colspan: 5, align: left)[#text("Additional LLMs")],
    ..interval-rows.at(2),
    ..interval-rows.at(3),
    ..interval-rows.at(4),
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. BERTurk uses 750 labels and 10 runs; each calibrated LLM uses 750 labels per run and 3 runs. 10,000 bootstrap samples. Gap Δ = BERTurk minus LLM, so a positive gap means that BERTurk is better. The first interval resamples tweets only; the second also resamples runs (Section V-C). “BERTurk wins” is the share of one-level bootstrap samples in which BERTurk has the higher macro-F1.")
  ],
  caption: text("Paired Bootstrap Comparison of BERTurk With Each LLM (Development Set)"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk versus the newer LLMs. Qwen3-14B (0.778, SD 0.006) is 0.012 above BERTurk on the development set, and Gemma-4-12B (0.777, SD 0.012) is 0.010 above it (Table III). The one-level gaps are −0.012 and −0.010, with intervals [−0.034, +0.011] and [−0.032, +0.012]; the two-level intervals are [−0.037, +0.014] and [−0.037, +0.017]. All include zero, so neither newer LLM is clearly better than BERTurk on dev, although both point estimates are above it. Calibrated Gemma-4-12B (0.777) is above the TF-IDF baseline trained on all 30,000 labels (0.763). The exploratory 26B model, whose MoE experts are NF4-packed, is higher still at 0.825 (SD 0.008): the BERTurk gap is −0.059, with one-level interval [−0.079, −0.038] and two-level interval [−0.083, −0.034].")

#text("Archived zero-shot runs. The zero-shot runs were collected with the v1 procedure and were not rescored under v2. In the archived v1 scores, Gemma-4-12B reached 0.763 macro-F1 at the default threshold τ = 0, so without any labels; because this number is not comparable to the v2 results, we exclude it from the comparison and from the decision.")

#text("Is the comparison fair to BERTurk? The LLMs use a threshold tuned on 742 labels, whereas BERTurk-750 uses a threshold chosen by 5-fold cross-validation inside its 750 training labels. Both thresholds are selected without development or test labels, so the 750-label comparison is threshold-matched. The mean CV threshold was 0.16 (median 0.09), and the out-of-fold macro-F1 used to choose it was 0.758. The final BERTurk model is still trained on all 750 labels; the CV folds only choose the decision boundary. For BERTurk with 2,000 or more labels we keep the original fixed 0.5 rule, so the learning curve does not tune its threshold. With the fixed 0.5 threshold, BERTurk-750 reaches a development macro-F1 of 0.7671, against 0.7666 with the CV threshold, so the CV threshold does not change the comparison on average. This is not because the threshold has no effect: although most CV thresholds are far below 0.5, they move on average 69 development tweets per run to OFF, and the per-run differences range from −0.019 to +0.016 macro-F1 but almost cancel in the ten-run mean.")

== Test results

#figure(
  block(width: 100%)[
  #table(
    columns: (12em, 4em, 12em, 18em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("System")], [#text("Labels")], [#text("Test macro-F1")], [#text("Gap to BERTurk (750); [one-sided 95% LB]; rule")]),
    [#text("Always NOT")], [#text("—")], [#text("0.444")], [#text("—")],
    [#text("TF-IDF + LR")], [#text("750")], [#text("0.620 ± 0.012")], [#text("—")],
    [#text("TF-IDF + LR")], [#text("30,000")], [#text("0.763 [0.745, 0.779]")], [#text("—")],
    [#text("BERTurk")], [#text("750")], [#text("0.761 ± 0.012")], [#text("—")],
    table.cell(colspan: 4, align: left)[#text("Pre-specified LLMs (RQ1)")],
    ..test-rows.at(1),
    ..test-rows.at(0),
    table.cell(colspan: 4, align: left)[#text("Additional LLMs")],
    ..test-rows.at(2),
    ..test-rows.at(3),
    ..test-rows.at(4),
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Gap = BERTurk − LLM. The one-sided 95% lower bound uses 10,000 paired tweet-bootstrap samples. The rule of Equation (8) applies only to the two pre-specified LLMs; the additional LLMs are exploratory. TF-IDF with 750 labels: mean ± SD over 10 subsets; with 30,000 labels: 95% bootstrap interval.")
  ],
  caption: text("Results on the Official Test Set"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("On test, BERTurk exceeds Qwen3-8B by 0.044 and meets both conditions in Equation (8). Its gap against Gemma-2-9B is −0.009 with a one-sided lower bound of −0.022, so the rule is not met; the two-sided tweet-bootstrap interval [−0.024, +0.005] includes zero, so neither model has established superiority in that comparison. The answer to RQ1 is no. Among the additional models, Qwen3-14B (0.764) and Gemma-4-12B (0.793) are also above BERTurk on test (gaps −0.003 and −0.032; Table V), and the exploratory Gemma-4-26B-A4B has the highest mean (0.819).")

#text("Two secondary checks support this interpretation. Restricting BERTurk to the three shared training subsets gives 0.764, with gaps of +0.046 against Qwen3-8B and −0.007 against Gemma-2-9B. Using all runs, the two-level 95% intervals are [+0.025, +0.062] and [−0.028, +0.010], respectively. Table V retains the pre-specified tweet-only bootstrap.")

== Learning curve and break-even point

#text("To answer RQ2, we trained BERTurk with more labels and compared it with the LLMs, which keep using 750 labels. The learning curves are in Figure 1 and Table VI; Table VII applies the decision rule of Equation (8) at each budget.")

#figure(
  image("fig1.svg", width: 100%),
  caption: text("Learning curves of BERTurk and TF-IDF on the development set: macro-F1 (mean ± SD over runs) against the number of labelled training tweets (logarithmic scale). Horizontal lines show the calibrated v2 LLMs, which always use 750 labels; Gemma-2-9B, Qwen3-14B and Gemma-4-12B are grouped because their scores differ by less than 0.002. The solid grey line is the exploratory Gemma-4-26B-A4B; the dash-dot line is always-NOT."),
  placement: top,
) <fig:1>

#figure(
  block(width: 100%)[
  #table(
    columns: (12em, 7em, 7em, 7em, 7em, 7em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Labels")], [#text("250")], [#text("750")], [#text("2,000")], [#text("6,000")], [#text("30,000")]),
    [#text("Runs")], [#text("10")], [#text("10")], [#text("10")], [#text("3")], [#text("3ᵃ")],
    [#text("TF-IDF + LR")], [#text("0.557 ± 0.020")], [#text("0.613 ± 0.015")], [#text("0.673 ± 0.009")], [#text("0.727 ± 0.005")], [#text("0.763ᵇ")],
    [#text("BERTurk")], [#text("0.680 ± 0.052")], [#text("0.767 ± 0.015")], [#text("0.793 ± 0.006")], [#text("0.806 ± 0.004")], [#text("0.832 ± 0.003ᵃ")],
    [#text("BERTurk OFF F1")], [#text("0.457")], [#text("0.625")], [#text("0.664")], [#text("0.680")], [#text("0.725")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Macro-F1 is mean ± SD over runs; the last row gives BERTurk's mean F1 for the offensive class. BERTurk-750 uses the CV threshold; the other budgets use 0.5. ᵃ Same data with different seeds, so the SD only reflects training randomness. ᵇ One deterministic run (0.7634; its test score is 0.7626).")
  ],
  caption: text("Development Results of TF-IDF and BERTurk by Label Budget"),
  kind: table,
  placement: top,
  scope: "parent",
)

#figure(
  block(width: 100%)[
  #table(
    columns: (7em, 15em, 15em, 15em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("BERTurk labels")], [#text("vs. Qwen3-14B")], [#text("vs. Gemma-4-12B")], [#text("vs. Gemma-4-26B-A4B")]),
    ..budget-rows.at(0),
    ..budget-rows.at(1),
    ..budget-rows.at(2),
    ..budget-rows.at(3),
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Each cell gives the macro-F1 gap between BERTurk trained on the given number of labels and the calibrated LLM with 750 labels, with the two-sided 95% bootstrap interval in brackets. A positive gap means that BERTurk is better. † The gap meets both conditions of Equation (8), which uses the one-sided lower bound. The two-level intervals give the same decisions: at 2,000 labels neither Qwen3-14B nor Gemma-4-12B is overtaken, at 6,000 labels both are, and Gemma-4-26B-A4B is not overtaken at any budget. The 750 row uses the CV threshold; larger budgets use 0.5.")
  ],
  caption: text("Break-Even Analysis on the Development Set"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk improves with every increase in the number of labels, from 0.680 macro-F1 with 250 labels to 0.832 with 30,000. It also becomes more stable: in Table VI, its SD falls from 0.052 at 250 labels to 0.006 at 2,000 labels. Most of the improvement comes from the offensive class, whose F1 (last row of Table VI) rises from 0.457 to 0.725. BERTurk is always clearly better than TF-IDF; with only 750 labels it already matches TF-IDF trained on 30,000 labels (0.767 vs. 0.763).")

#text("Table VII shows when BERTurk becomes better than the newer LLMs. Against Qwen3-14B, the rule is not met at 2,000 labels (gap +0.015, interval [−0.008, +0.038]) and is met at 6,000 labels (gap +0.028, interval [+0.004, +0.052]). Against Gemma-4-12B, it is also not met at 2,000 (+0.016, [−0.006, +0.039]) and is met at 6,000 (+0.029, [+0.007, +0.052]). The two-level intervals agree. The break-even point n* is therefore between 2,000 and 6,000 labels for both models, and the grid cannot locate it more precisely. At 30,000 labels the gaps are +0.054 and +0.055. Against the exploratory Gemma-4-26B-A4B, BERTurk does not meet the rule at any budget: the gap is −0.019 at 6,000 labels and +0.007 at 30,000 labels, below the 0.02 minimum, so on our grid BERTurk never overtakes this model. The comparisons are not corrected for multiple testing. The newer LLMs were added after the first development results, so this analysis is exploratory, and it uses the development set only: we have no test scores for BERTurk with more than 750 labels.")

== Effect of the scoring correction

#text("To answer RQ3 and to document the scoring correction, Table VIII compares the archived v1 scores with the final v2 scores. The v1 columns show the macro-F1 obtained by the original bare-token scoring; the v2 columns show the final calibrated result. Table IX reports the v1 score diagnostics that motivated the correction. In v1, the threshold was chosen on the 742 calibration tweets exactly as in v2; the calibration procedure is therefore unchanged. The two versions differ in how the answer is read: v2 moves “Cevap:” from the end of the user turn to the start of the assistant turn and changes the scored tokens. For the Qwen3 models, v2 also adds the Turkish system message, which was adopted together with the v2 scoring (the v1 runs had no system message); their v1→v2 changes therefore combine the scoring fix with this prompt change and cannot be attributed to the scoring alone. Because the v2 calibration and development scores are now archived, the calibration-set AUC and the τ = 0 comparison can also be computed for v2. The v2 calibration-set AUC is 0.867, 0.832, 0.874 and 0.882 for Gemma-2-9B, Qwen3-8B, Qwen3-14B and Gemma-4-12B, respectively. On development, τ = 0 gives 0.704 vs. 0.777, 0.699 vs. 0.724, 0.774 vs. 0.778 and 0.761 vs. 0.777 (τ = 0 vs. calibrated), so the v1 conclusion carries over to v2 with a smaller gap.")

$ op("AUC") = P(s(x^+) > s(x^-)), \ quad x^+ in "OFF", x^- in "NOT" $ <eq:10>

#text("An AUC of 1 means that every offensive tweet receives a higher score than every non-offensive tweet; an AUC of 0.5 means that the scores are no better than chance.")

#figure(
  block(width: 100%)[
  #table(
    columns: (12em, 4.5em, 4.5em, 6em, 5.5em, 8em, 4.5em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Model")], [#text("v1 macro-F1")], [#text("v2 macro-F1")], [#text("Δ (v2 − v1)")], [#text("Mean τ* (v2)")], [#text("τ* range (v2)")], [#text("Option mass (v2)")]),
    [#text("Gemma-2-9B")], [#text("0.500")], [#text("0.777")], [#text("+0.277")], [#text("+2.85")], [#text("[0.55, 4.38]")], [#text("0.80")],
    [#text("Qwen3-8B")], [#text("0.628")], [#text("0.724")], [#text("+0.096")], [#text("+2.50")], [#text("[−0.96, 6.06]")], [#text("1.00")],
    [#text("Qwen3-14B")], [#text("0.773")], [#text("0.778")], [#text("+0.005")], [#text("+4.71")], [#text("[3.06, 7.13]")], [#text("1.00")],
    [#text("Gemma-4-12B")], [#text("0.790")], [#text("0.777")], [#text("−0.013")], [#text("−0.66")], [#text("[−3.97, 5.20]")], [#text("0.98")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. v1 is the archived bare-token scoring; v2 is the final assistant-turn, multi-form, fp32 scoring. Macro-F1 means are over three runs. τ* is the calibrated threshold; thresholds use model-specific score scales and should not be compared across rows. Option mass is the mean over runs of the median P(A)+P(B) recorded on the development set, exponentiated from log-units.")
  ],
  caption: text("Effect of the Scoring Correction (v1 vs. v2) on the Development Set"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("The correction matters most for Gemma-2-9B. In v1 its calibrated macro-F1 was 0.500; after the correction it is 0.777, an increase of 0.277 (Table VIII). Qwen3-8B rises from 0.628 to 0.724 (+0.096), Qwen3-14B from 0.773 to 0.778 (+0.005), and Gemma-4-12B changes from 0.790 to 0.777 (−0.013). The v1 failure of Gemma-2-9B was therefore a measurement artefact, not a property of the model. The corrected scores also record the option mass: it is about 1.00 for the Qwen models and 0.98 for Gemma-4-12B, but 0.80 for Gemma-2-9B, so some probability remains outside the two scored surface forms for Gemma-2-9B even after the correction.")

#text("Models are biased in different directions. The v1 threshold analysis (Table IX) showed that the default boundary was wrong in different directions: Qwen3-8B labelled 97% of the tweets as offensive at τ = 0, while Gemma-4-12B labelled 10%. After the v2 correction, the calibrated thresholds in Table VIII are not directly comparable across models because the score scales differ, but their signs show the same qualitative issue: the Qwen models need positive thresholds in most runs, whereas Gemma-4-12B's three thresholds include both signs. We therefore do not claim a single bias direction for all models; the practical lesson is that the threshold must be selected on held-out labels for each model and run.")

#figure(
  image("fig2.svg", width: 100%),
  scope: "parent",
  caption: text("Distribution of the final v2 8-shot score s(x) for offensive (red) and non-offensive (blue) tweets on the 742 calibration tweets of run 1, for Gemma-2-9B, Qwen3-14B and Gemma-4-12B. Dotted line: default threshold (τ = 0); dashed line: calibrated threshold (τ*). The score scales differ between models."),
  placement: top,
) <fig:2>

#text("Fig. 2 shows the v2 calibration scores of run 1 for Gemma-2-9B, Qwen3-14B and Gemma-4-12B. In all three, the offensive tweets are shifted to the right of the non-offensive ones, but the calibrated threshold is far from τ = 0 for Qwen3-14B and Gemma-4-12B and in opposite directions. Gemma-2-9B retains an option mass of 0.80; we report this as a diagnostic and do not claim that it limits its accuracy.")

#text("A threshold cannot fix a poor ranking. Calibration only moves the boundary; it does not change the order of the scores. In v1, the AUC of Gemma-2-9B was below 0.5, so no threshold could recover the offensive class; the best threshold on the calibration set labelled only a few tweets as offensive. The v2 correction changes the answer tokens and restores the model: Gemma-2-9B reaches 0.777, with OFF F1 0.643. A threshold can correct a bias, but it cannot repair a score that ranks the classes in the wrong order.")

#text("Is the Gemma-2-9B result an artefact? We ran three post-hoc checks on the v1 stored scores (Table IX). First, the inverted ranking is not specific to the development set: the AUC is also below 0.5 on the calibration tweets of both stored runs (0.46 and 0.29). Second, the scores of Gemma-2-9B hardly depend on the input: on the development set their SD is 0.26–0.29 log-units, compared with 4.11–5.96 for Qwen3-14B and Gemma-4-12B, and they take only 33–36 distinct values over 1,756 tweets, compared with 170–203 for these two models. Third, the strength of the inversion differs strongly between the two runs (AUC 0.45 vs. 0.26), which use different prompt examples. A nearly constant score is what one would expect if the answer letters receive almost no probability, so that the difference between two tiny probabilities reflects the prompt more than the tweet.")

#text("An inspection of our scoring code identified four reasons for this behaviour. (1) The answer prefix “Cevap:” ended the user turn, and the chat template then opened the model's turn, so the first token that the model wanted to produce could be a formatting token, the word “Cevap” or a space-prefixed letter (“▁A”), not the bare letter “A” that we scored. (2) Only the bare letters were scored. (3) The tokenizer added its special tokens to a prompt that the chat template had already started with a beginning-of-sequence token, so Gemma models received this token twice. (4) The logits were produced in reduced precision, which limited the resolution of the score. The v2 procedure addresses all four: “Cevap:” is written at the start of the model's turn, both bare and space-prefixed letters are scored, special tokens are not added twice, and the option logits are computed in 32-bit precision. The total option mass is recorded. The resulting changes are those in Table VIII. The corrected procedure was fixed before the test set was used.")


#figure(
  block(width: 100%)[
  #table(
    columns: (14em, 4em, 7em, 7em, 5em, 5em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Model")], [#text("Run")], [#text("AUC (calibration)")], [#text("AUC (development)")], [#text("SD of s(x)")], [#text("Distinct values of s(x)")]),
    [#text("Gemma-2-9B")], [#text("2")], [#text("0.46")], [#text("0.45")], [#text("0.26")], [#text("36")],
    [#text("Gemma-2-9B")], [#text("3")], [#text("0.29")], [#text("0.26")], [#text("0.29")], [#text("33")],
    [#text("Qwen3-8B")], [#text("1–3")], [#text("0.63–0.75")], [#text("0.64–0.76")], [#text("0.87–1.33")], [#text("55–74")],
    [#text("Qwen3-14B")], [#text("1–3")], [#text("0.79–0.86")], [#text("0.85–0.86")], [#text("4.90–5.96")], [#text("170–188")],
    [#text("Gemma-4-12B")], [#text("1–3")], [#text("0.87–0.92")], [#text("0.88–0.90")], [#text("4.11–5.65")], [#text("179–203")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. 8-shot scores s(x). These are the archived v1 scores; they motivated the correction and are not used in the final comparison. SD and distinct values are computed on the development set. For Qwen3 and Gemma-4, the range over runs 1–3 is shown. Scores of Gemma-2-9B run 1 were not stored.")
  ],
  caption: text("Diagnostics of the v1 LLM Scores"),
  kind: table,
  placement: top,
  scope: "parent",
)

== How many calibration labels are needed?

#text("We repeated the calibration-size analysis with the final v2 scores. For each run and size below 742, we made 500 stratified draws; tweets within a draw are sampled without replacement, and the number of OFF tweets is the proportional count rounded to the nearest integer. We used seed 42 + k and the same subset draws across models. Each subset determined its own threshold by Equation (4). We then scored the unchanged development set. This post-hoc simulation assumes access to class strata and holds the eight prompt examples fixed.")

#figure(
  block(width: 100%)[
  #table(
    columns: (1.4fr, 1fr, 1fr, 1fr, 1fr, 1fr, 0.65fr),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Calibration labels")], [#text("10")], [#text("25")], [#text("50")], [#text("100")], [#text("250")], [#text("742")]),
    ..calibration-rows.flatten(),


    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Development macro-F1 averaged across three runs. After ± we report the mean within-run sample SD across draws. At 742 we use each full calibration set once. Total label use includes eight additional prompt examples.")
  ],
  caption: text("Effect of the Number of Calibration Labels (v2 Scores)"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("With 100 calibration labels plus eight examples, Gemma-2-9B, Qwen3-14B and Gemma-4-12B reach 0.765, 0.767 and 0.766 respectively. These means are close to BERTurk with 750 labels (0.767). At 250 calibration labels all five models are within 0.006 of their full-calibration means. Small budgets show greater variability across draws. These development results do not establish equivalence on unseen data.")

== Variation across runs

#text("Over the three few-shot runs, the SD of macro-F1 is 0.007 for Qwen3-8B, 0.005 for Gemma-2-9B, 0.006 for Qwen3-14B and 0.012 for Gemma-4-12B. The newer models are not uniformly more stable: Qwen3-14B and Gemma-2-9B have the smallest SDs, while Gemma-4-12B varies most. Because each run changes the label subset, the prompt examples and the threshold at the same time, we cannot say which of these causes the variation. We also checked whether the number of tokens per tweet could explain the differences between models. On 500 development tweets, the Qwen3 tokenizer produces 37.9 tokens per tweet, the Gemma-2 tokenizer 32.5 and the Gemma-4 tokenizer 32.3. Qwen3's longer tokenization, together with its additional system message, makes its prompts longer and scoring slower; this may also contribute to Qwen3-8B's lower macro-F1, but we do not isolate either effect.")

== Ablation A: encoder checkpoints

#text("With the same 10 subsets, BERTurk outperforms the multilingual XLM-R-base by 0.097 macro-F1 (0.7671 vs. 0.6699, both with the fixed 0.5 threshold; Table III lists the CV-threshold BERTurk score, 0.7666; paired bootstrap, 95% interval [+0.080, +0.116], BERTurk wins in 100% of samples). For this ablation both encoders use the fixed 0.5 threshold, so the comparison is threshold-matched; the main BERTurk-750 result uses the CV threshold. Most of the difference comes from the offensive class (BERTurk OFF F1 0.617 with fixed 0.5 vs. XLM-R 0.458; with CV BERTurk's OFF F1 is 0.625). The checkpoints also differ in vocabulary, architecture and training data. This comparison cannot identify the contribution of pretraining language alone.")

== Ablation B: instruction language

#text("In the archived comparison (Table III), Gemma-2-9B averaged 0.7771 with English instructions and 0.7773 with Turkish instructions. Execution also differed (A100, BF16, batch 8 versus T4, FP16, batch 4). We therefore repeated all three runs in both languages on one L4 using BF16, batch 8 and the same model revision. Only the task instruction and the examples header were translated. The eight Turkish examples, order, answer cue and 742 calibration tweets were matched within each pair.")

#text("We saved the first-position and prefix-search scores from each forward pass and calibrated each separately. Using the first position, mean development macro-F1 was 0.7775 (SD 0.0073) in English and 0.7764 (SD 0.0043) in Turkish. The English minus Turkish gap was +0.0011 (paired tweet-bootstrap 95% interval [−0.0074, +0.0097]). Predictions differed on 178 of 5,268 run–tweet pairs. We find no clear advantage for either wording. The interval is conditional on three runs and does not establish equivalence.")

== Robustness check C: multi-token answer search

#text("The v2 scorer reads the answer at the first token position after the prefilled “Cevap:”. To test whether formatting tokens before the answer can hide it, we reran the same three few-shot runs with v3, which follows the model's greedy prefix for up to eight tokens and scores the first position whose A/B option mass is at least 0.5 or whose top token is already A/B. The threshold is recalibrated on the same 742 tweets for each run, and the frozen test set is scored with that saved threshold. On Qwen3-8B, Qwen3-14B, Gemma-4-12B and the exploratory Gemma-4-26B-A4B, all 1,756 development tweets in all runs are answered at position 0; Gemma-2-9B needs a later position on only a few tweets (at most 24 of 1,756 in run 3). For Gemma-4-26B-A4B the v3 scores and predictions are identical to v2.")

#figure(
  block(width: 100%)[
  #table(
    columns: (12em, 7em, 7em, 7em, 7em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("System")], [#text("v2 dev")], [#text("v3 dev")], [#text("v2 test")], [#text("v3 test")]),
    ..scoring-rows.at(0),
    ..scoring-rows.at(1),
    ..scoring-rows.at(2),
    ..scoring-rows.at(3),
    ..scoring-rows.at(4),
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Macro-F1 is mean ± SD over three runs. v2 is the primary single-position scorer; v3 is the multi-token robustness check (Section VI-I). The threshold is calibrated separately for each run under the scoring version used.")
  ],
  caption: text("Archived Single-Position (v2) and Multi-Token (v3) Configurations"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("The scores differ from v2 by at most 0.004 on test. Under v3, BERTurk passes the decision rule only against Qwen3-8B (gap +0.043, one-sided lower bound +0.030) and fails against Gemma-2-9B (−0.008, lower bound −0.021), Qwen3-14B (−0.003, lower bound −0.016) and Gemma-4-12B (−0.035, lower bound −0.047). The formal decisions are stable across configurations. For the four original models, v2 calibration and development ran on T4 and v3 on L4. Precision changed and some batch sizes changed. Neither Qwen model nor Gemma-4-12B used a later answer position on any calibration, development or test row. Yet their test predictions changed on 121, 54 and 110 of 10,584 run–tweet pairs respectively (8B, 14B, 12B). These differences cannot be attributed to prefix search alone.")

#text("The matched Gemma-2-9B runs isolate prefix search within each forward pass. Of 5,268 development predictions per language, search selected a later position 42 times in Turkish and 11 in English. After recalibration, one Turkish prediction and four English predictions changed. Mean development macro-F1 shifted by −0.0002 and −0.0003, respectively. This follow-up used no test predictions and leaves Table V unchanged.")

== Zero-shot generation and output format

#text("For each model we requested a label for the first 100 test tweets with no examples and generated up to eight tokens greedily. All 500 completions began with A or B after optional Markdown emphasis. Some continued with an explanation. Agreement with the gold label was 65%, 74%, 77%, 85% and 85% for Gemma-2-9B, Qwen3-8B, Qwen3-14B, Gemma-4-12B and Gemma-4-26B-A4B, respectively (macro-F1 0.627, 0.684, 0.712, 0.778 and 0.785). For comparison, 79 of these 100 tweets are NOT, so always predicting NOT gives 79% agreement but a macro-F1 of only 0.441; by accuracy, the first three models are below this trivial baseline because they label 34–54 tweets as offensive. We also checked whether any completion reproduced the input tweet, which would hint at memorisation of the test set: none did. Because the prompt requests only a label, this provides little evidence about pretraining exposure.")

= Error Analysis

== What makes the task difficult?

#text("To understand which tweets are hard to classify, we analysed the errors of the TF-IDF baseline trained on all 30,000 labels. This model makes 275 errors on the development set: 166 false positives (non-offensive tweets labelled OFF) and 109 false negatives (offensive tweets labelled NOT). We randomly selected 30 errors of each type (seed 42) and assigned each to a category. Table XII shows the result. TF-IDF is not one of the systems compared in RQ1; we audit it as a lexical baseline whose errors show which tweets are hard to classify from surface features, and the categories may differ for BERTurk and the LLMs.")

#figure(
  block(width: 100%)[
  #table(
    columns: (1fr, 1fr, 3em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Error type")], [#text("Category")], [#text("n")]),
    [#text("False positive")], [#text("Political or religious criticism")], [#text("10")],
    [#text("False positive")], [#text("No insult; misleading word or character pattern")], [#text("9")],
    [#text("False positive")], [#text("Sports criticism or banter")], [#text("5")],
    [#text("False positive")], [#text("Personal criticism not labelled offensive")], [#text("3")],
    [#text("False positive")], [#text("Label noise or ambiguous")], [#text("2")],
    [#text("False positive")], [#text("Sarcasm or irony")], [#text("1")],
    [#text("False negative")], [#text("Implicit insult without profanity")], [#text("8")],
    [#text("False negative")], [#text("Label noise or not offensive")], [#text("7")],
    [#text("False negative")], [#text("Masked or abbreviated profanity")], [#text("5")],
    [#text("False negative")], [#text("Political or religious insult")], [#text("4")],
    [#text("False negative")], [#text("Veiled threat or violence")], [#text("3")],
    [#text("False negative")], [#text("Criticism of institutions or sports clubs")], [#text("3")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Development errors of TF-IDF + LR trained on 30,000 labels. A random sample of 30 false positives (NOT predicted as OFF) and 30 false negatives (OFF predicted as NOT); n = number of errors in each category.")
  ],
  caption: text("Categories of Audited TF-IDF Errors"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("Half of the audited false positives (15 of 30) are heated but not insulting statements about politics or religion (10) and sport (5). The baseline seems to react to conflict vocabulary and character patterns rather than to whether a person or group is insulted. Among the false negatives, the largest groups are insults without profanity (8 of 30), for example calling a group a “parasite species”, and swear words that are masked or abbreviated (5), which the n-gram features do not recognise. Finally, 9 of the 60 errors (15%) are wrong or genuinely ambiguous labels: 2 false positives and 7 false negatives. This suggests that the highest macro-F1 that can be reached on this data is clearly below 1.0. The analysis was carried out by a single annotator, so the counts should be seen as indicative.")

== Do BERTurk and the LLMs make the same errors?

#text("To answer RQ4, we compared the development errors of each of the 10 BERTurk runs (750 labels, CV threshold) with those of each run of Qwen3-14B and Gemma-4-12B. On average, a BERTurk run makes 259 errors: 123 false negatives and 136 false positives. A Qwen3-14B run makes 234 errors, and a Gemma-4-12B run makes 232.")

#text("A BERTurk run and a Gemma-4-12B run have on average 112 errors in common, which is on average 44% of the BERTurk run's errors (mean of the per-pair ratios over the 30 run pairs); for Qwen3-14B the number is 114 (44%). To judge whether this overlap is large or small, we compare it with the overlap expected if the two systems made independent errors on the same number of tweets:")

$ EE[abs(E_1 inter E_2)] = N dot abs(E_1)/N dot abs(E_2)/N = (abs(E_1) abs(E_2))/N $ <eq:11>

#text("With N = 1,756, |E₁| = 259 and |E₂| = 232, the expected overlap is about 34 tweets (35 for Qwen3-14B). The observed overlap is more than three times larger, so the two kinds of model tend to fail on the same difficult tweets. At the same time, more than half of each system's errors are not made by the other system. This suggests that combining a fine-tuned encoder with a calibrated LLM could reduce the number of errors. A short qualitative comparison of the errors made by only one of the two systems is left for future work.")

= Discussion

== Why the threshold matters

#text("For a binary task, the scores of an LLM do two things: they rank the tweets from least to most likely offensive, and, together with the default threshold, they decide which tweets are labelled offensive. Our v1 analysis showed that these two parts can behave very differently: Qwen3-14B ranked the tweets well (AUC 0.86), but with the default threshold it labelled far too many tweets as offensive, and its v1 macro-F1 at τ = 0 was 0.669 instead of 0.773; for Qwen3-8B, 0.194 instead of 0.628. That analysis motivated the v2 correction, after which Gemma-2-9B's calibrated dev macro-F1 rose from 0.500 to 0.777. The final test comparison uses v2. In a post-hoc check of the saved v2 test scores (script tau0_test_check.py in our repository), we also applied the default threshold τ = 0. Calibration raises test macro-F1 from 0.706 to 0.771 for Gemma-2-9B, from 0.699 to 0.718 for Qwen3-8B and from 0.785 to 0.793 for Gemma-4-12B, and leaves Qwen3-14B (0.765 vs. 0.764) and the exploratory Gemma-4-26B-A4B (0.820 vs. 0.819) unchanged. With the default threshold, Gemma-2-9B (0.706) would fall clearly below BERTurk (0.761), so the answer to RQ1 depends on calibration. The size of the effect is model-specific, and for Qwen3-14B and Gemma-4-26B-A4B the default boundary is already adequate. We therefore recommend that studies comparing fine-tuned and prompted classifiers either calibrate the prompted model with labelled data or at least report a measure that does not depend on the threshold, such as ROC-AUC. In our study, the development ROC-AUC is 0.852 for BERTurk-750 and 0.876, 0.816, 0.873, 0.858 and 0.934 for the v2 scores of Gemma-2-9B, Qwen3-8B, Qwen3-14B, Gemma-4-12B and Gemma-4-26B-A4B (means over runs), which gives the same ordering as macro-F1 except that Gemma-2-9B ranks slightly above Qwen3-14B.")

== What this means in practice

#text("For a team with few labels, an eight-example prompt and a calibrated threshold are worth evaluating alongside a fine-tuned encoder. Model choice matters. Test macro-F1 ranges from 0.718 to 0.819 across the five LLMs. On development, BERTurk with 6,000 labels overtakes Qwen3-14B and Gemma-4-12B, but even 30,000 labels do not give it a clear lead over Gemma-4-26B-A4B. For high-volume inference, BERTurk processed about 1,484 tweets/s on an L4, compared with 0.66–1.72 tweets/s for the four original LLMs on T4 GPUs. These are deployment measurements under different hardware conditions.")

== Relation to earlier work on Turkish

#text("Earlier studies found that fine-tuned encoders are clearly better than LLMs for Turkish offensive and hateful language [10, 11]. Our results agree with this for Qwen3-8B, which is clearly below BERTurk at 750 labels, and for large label budgets. They do not support a general advantage of the encoder, however. At 750 labels the other LLMs have higher point estimates than BERTurk on both development and test, but only the exploratory Gemma-4-26B-A4B is clearly better on test; for Gemma-2-9B, Qwen3-14B and Gemma-4-12B the development intervals include zero, and on test the gaps of Gemma-2-9B and Qwen3-14B are small (0.009 and 0.003). Our break-even bracket of 2,000–6,000 labels for the newer 12–14B models is lower than the up to about 9,000 labels that Pecher et al. [12] report against in-context learning on binary English tasks, which is consistent with the effect of calibrating the threshold, although the settings differ in language, models and protocol. The answer to the question “fine-tuning or prompting?” therefore depends on the number of labels, on the model generation and on whether the LLM is calibrated.")

= Conclusion

#text("We compared fine-tuning and prompting for Turkish offensive language identification with a budget of 750 labels per run. Fine-tuned BERTurk used all labels for training; each LLM used 8 labels as prompt examples and the other 742 to calibrate a decision threshold. On the development set, BERTurk (0.767) is above Qwen3-8B (0.724) but below Gemma-2-9B (0.777); Qwen3-14B (0.778) and Gemma-4-12B (0.777) are also above BERTurk. On the test set, BERTurk (0.761) passes the pre-specified rule against Qwen3-8B (+0.044, one-sided lower bound +0.031) but fails against Gemma-2-9B (−0.009, lower bound −0.022), so the formal answer to RQ1 is no. Qwen3-14B (0.764) and Gemma-4-12B (0.793) also score above BERTurk on test, and the exploratory Gemma-4-26B-A4B, made to fit an L4 by NF4 packing of its MoE experts, reaches 0.825 dev and 0.819 test. On the development set, BERTurk overtakes both newer LLMs between 2,000 and 6,000 labels, but on our grid it never meets the rule against Gemma-4-26B-A4B. Calibration matters, but by a model-specific amount: on test it adds 0.065 macro-F1 for Gemma-2-9B, and without it BERTurk would be clearly above Gemma-2-9B, whereas it makes no difference for Qwen3-14B or Gemma-4-26B-A4B. With matched hardware, the English and Turkish configurations differed by 0.0011 on development, with no clear advantage for either. Pretraining exposure remains unknown. In future work, we plan to test other prompts and instruction languages, other quantisation schemes and larger models, other Turkish and multi-class tasks, and combinations of the two approaches, for example averaging their scores or using a calibrated LLM to pre-label data for fine-tuning.")

#heading(level: 1, numbering: none)[Limitations]

- #text("One task and one dataset. We study a single binary task in Turkish. Break-even points are lower for multi-class tasks [12] and may differ for other languages and domains.")

- #text("Most analyses use the development set. Section VI-B reports the frozen test results; Section VI-I reports the post-hoc multi-token robustness check on development and frozen test scores; Section VI-J uses the first 100 test tweets for the output-format diagnostic. The remaining analyses, including the learning curve, the break-even points, the calibration analysis and the error analysis, use the 1,756-tweet development set. The break-even analysis involves several tests without correction for multiple comparisons. The zero-shot runs were collected only under v1 and are not part of the final comparison.")

- #text("Few runs for some systems. Because of our compute budget (Section V-A), each LLM and BERTurk with 6,000 or 30,000 labels has only three runs, and each LLM run changes the label subset, the prompt examples and the threshold at the same time. The reported SDs for these systems are therefore imprecise, and the run-level part of the two-level bootstrap is coarse.")

- #text("Model size and quantisation. Except for the exploratory Gemma-4-26B-A4B, all LLMs fit on a 16 GB T4 GPU with standard bitsandbytes 4-bit loading (peak memory at most 11.1 GB). The 26B model required a custom NF4 packing hook for its MoE expert tensors. Larger models, other quantisation schemes or commercial models may perform differently.")

- #text("One prompt in a fixed order. We used a single Turkish prompt, with the four offensive examples always placed before the four non-offensive ones. The wording, the language of the instruction and the order of the examples can strongly affect prompted models [8, 12, 13]. The matched language experiment controls hardware and precision but tests only one translation and one model.")

- #text("Score resolution. The v2 scores compute the option logits in 32-bit precision and sum the bare and space-prefixed surface forms, which removes the extreme collapse of v1 (Table IX). The score compares only the two scored answer forms: the softmax normalising constant cancels, but probability given to other tokens is ignored. Gemma-2-9B retains an option mass of 0.80, so about a fifth of its next-token probability falls outside A and B. We report the option mass as a diagnostic but do not model it.")

- #text("Threshold selection. BERTurk-750 uses a 5-fold CV threshold inside its 750 labels; XLM-R-base and every BERTurk budget except 750 use a fixed 0.5 threshold. The LLMs use a threshold on 742 labels. The 750-label comparison is therefore threshold-matched; the learning-curve comparison at larger budgets is not, and a CV threshold there could change the exact break-even point.")

- #text("Prompt scaffolding differs between model families. All models receive the same user message, but the Qwen3 runs also receive a Turkish system message with the task and short label definitions (Appendix A), because without it Qwen3 begins its answer with Markdown emphasis and almost no probability reaches the answer letters. The Gemma runs have no system message and never see the label definitions. This choice was fixed before the test set was used, but the two families are not compared under an identical prompt, and the extra definitions may help or hurt Qwen3.")

- #text("Threshold transfer. The threshold is chosen on 742 tweets from the training data. It may not work as well on data with a different share of offensive tweets.")

- #text("Pretraining exposure. The output-format diagnostic cannot determine whether the models saw OffensEval-TR during pretraining.")

- #text("Subjective labels. Whether a tweet is offensive is partly a matter of opinion. In our error analysis, 15% of the errors were wrong or ambiguous labels, and the analysis was done by a single annotator.")

#heading(level: 1, numbering: none)[Ethics Statement]

#text("OffensEval-TR contains offensive language directed at individuals and groups. We do not redistribute the full corpus, and we keep quoted examples short. Automatic detection of offensive language makes two kinds of errors with real consequences. False positives can remove legitimate speech; in our audit of the TF-IDF baseline's errors, political criticism was the most frequent type of false positive. False negatives leave harmful content online. Systems like ours should therefore support human moderators rather than replace them, and they should be checked for bias before they are used. We used all LLMs under their licences: Qwen3 and Gemma 4 are released under the Apache 2.0 licence, and Gemma 2 under its own terms with gated access.")

#heading(level: 1, numbering: none)[Reproducibility Statement]

#text("The code and archived predictions are at https://github.com/paysis/offenseval-tr-midproject. We provide dataset hashes, split and subset IDs, calibration scores, out-of-fold scores, run metadata and scripts to recompute the frozen comparisons, two-level intervals, matched contrasts, figures and calibration-size table. Some historical diagnostics and editorial tables are maintained separately. Hardware and software differences can affect fresh inference.")

#heading(level: 1, numbering: none)[References]

#[
#set text(size: 8pt)
#set par(hanging-indent: 14pt, justify: false)
#text("[1] M. Zampieri, S. Malmasi, P. Nakov, S. Rosenthal, N. Farra and R. Kumar, “Predicting the Type and Target of Offensive Posts in Social Media,” in Proc. NAACL-HLT, 2019.")

#text("[2] M. Zampieri et al., “SemEval-2020 Task 12: Multilingual Offensive Language Identification in Social Media (OffensEval 2020),” in Proc. 14th Workshop on Semantic Evaluation (SemEval), 2020.")

#text("[3] S. Schweter, “BERTurk – BERT models for Turkish,” Zenodo, 2020.")

#text("[4] Ç. Çöltekin, “A Corpus of Turkish Offensive Language on Social Media,” in Proc. 12th Language Resources and Evaluation Conference (LREC), 2020.")

#text("[5] T. Brown et al., “Language Models are Few-Shot Learners,” in Advances in Neural Information Processing Systems (NeurIPS), 2020.")

#text("[6] A. Edwards and J. Camacho-Collados, “Language Models for Text Classification: Is In-Context Learning Enough?,” in Proc. LREC-COLING, 2024.")

#text("[7] M. J. J. Bucher and M. Martini, “Fine-Tuned ‘Small’ LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification,” arXiv:2406.08660, 2024.")

#text("[8] F. Ghorbanpour, D. Dementieva and A. Fraser, “Can Prompting LLMs Unlock Hate Speech Detection across Languages? A Zero-shot and Few-shot Study,” in Proc. 9th Workshop on Online Abuse and Harms (WOAH), 2025.")

#text("[9] M. Zampieri, S. Rosenthal, P. Nakov, A. Dmonte and T. Ranasinghe, “OffensEval 2023: Offensive Language Identification in the Age of Large Language Models,” Natural Language Engineering, vol. 29, no. 6, pp. 1416–1435, 2023.")

#text("[10] A. Najafi and O. Varol, “TurkishBERTweet: Fast and Reliable Large Language Model for Social Media Analysis,” Expert Systems with Applications, vol. 255, art. 124737, 2024.")

#text("[11] H. K. Şeker, G. Uludoğan, P. Önal and A. Özgür, “HATECAT-TR: A Hate Speech Span Detection and Categorization Dataset for Turkish,” in Findings of EMNLP, 2025.")

#text("[12] B. Pecher, I. Srba and M. Bielikova, “Comparing Specialised Small and General Large Language Models on Text Classification: 100 Labelled Samples to Achieve Break-Even Performance,” in Proc. EMNLP, 2025.")

#text("[13] Z. Zhao, E. Wallace, S. Feng, D. Klein and S. Singh, “Calibrate Before Use: Improving Few-Shot Performance of Language Models,” in Proc. ICML, 2021.")

#text("[14] Y. Fei, Y. Hou, Z. Chen and A. Bosselut, “Mitigating Label Biases for In-context Learning,” in Proc. ACL, 2023.")

#text("[15] H. Zhou et al., “Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering,” in Proc. ICLR, 2024.")

#text("[16] J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” in Proc. NAACL-HLT, 2019.")

#text("[17] A. Najafi and O. Varol, “VRLLab at HSD-2Lang 2024: Turkish Hate Speech Detection Online with TurkishBERTweet,” in Proc. 7th Workshop on Challenges and Applications of Automated Extraction of Socio-political Events from Text (CASE), 2024.")

#text("[18] J. M. Pérez, P. Miguel and V. Cotik, “Exploring Large Language Models for Hate Speech Detection in Rioplatense Spanish,” in Findings of NAACL, 2025.")

#text("[19] M. Zhang, J. He, T. Ji and C.-T. Lu, “Don’t Go To Extremes: Revealing the Excessive Sensitivity and Calibration Limitations of LLMs in Implicit Hate Speech Detection,” in Proc. ACL, 2024.")

#text("[20] S. Min et al., “Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?,” in Proc. EMNLP, 2022.")

#text("[21] A. Holtzman, P. West, V. Shwartz, Y. Choi and L. Zettlemoyer, “Surface Form Competition: Why the Highest Probability Answer Isn’t Always Right,” in Proc. EMNLP, 2021.")

#text("[22] T. Wolf et al., “Transformers: State-of-the-Art Natural Language Processing,” in Proc. EMNLP: System Demonstrations, 2020.")

#text("[23] A. Conneau et al., “Unsupervised Cross-lingual Representation Learning at Scale,” in Proc. ACL, 2020.")

#text("[24] Qwen Team, “Qwen3 Technical Report,” arXiv:2505.09388, 2025.")

#text("[25] Gemma Team, “Gemma 2: Improving Open Language Models at a Practical Size,” arXiv:2408.00118, 2024.")

#text("[26] Gemma Team, “Gemma 4 Technical Report,” arXiv:2607.02770, 2026.")

#text("[27] T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs,” in Advances in Neural Information Processing Systems (NeurIPS), 2023.")

#text("[28] P. Koehn, “Statistical Significance Tests for Machine Translation Evaluation,” in Proc. EMNLP, 2004.")

#text("[29] R. Dror, G. Baumer, S. Shlomov and R. Reichart, “The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing,” in Proc. ACL, 2018.")

]

#heading(level: 1, numbering: none)[Appendix A: Prompt]

#text("Each prompt is formatted with the model's chat template. For Qwen3-8B and Qwen3-14B, the system message is: “Sen bir Türkçe tweet sınıflandırıcısısın. Her tweet için iki seçenekten birini seç: A) saldırgan, B) saldırgan değil. Saldırgan: bir kişiye, gruba veya kuruma yönelik hakaret, aşağılama, tehdit veya nefret içeren ifade. Saldırgan değil: kimseye yönelmeyen, sadece bir duruma tepki gösteren veya bir sözü alıntılayan ifade. Yalnızca A veya B yaz.” The user message then contains the instruction, examples and tweet. The assistant turn is prefilled with “Cevap:” so the next token is the answer. The Turkish user text (spelling as passed to the model) is:")

#text("Aşağıdaki tweetleri saldırgan (A) veya saldırgan değil (B) olarak sınıflandır.")

#text("Örnekler:")

#text("Tweet: <example 1>")

#text("Cevap: A")

#text("… (8 examples: 4 labelled A, 4 labelled B)")

#text("Tweet: <tweet to classify>")

#text("Cevap:")

#text("English translation of the instruction: “Classify the following tweets as offensive (A) or not offensive (B). Examples:”. Cevap means “Answer”. The archived zero-shot prompt contains no examples. In v2, the score sums the probability of the bare and space-prefixed forms of A and B at the first answer position after the prefilled “Cevap:”; option logits are computed in 32-bit precision. The v1 score used only the bare letters at the end of the user turn (Section VI-D).")

#page(columns: 1)[

#heading(level: 1, numbering: none)[Appendix B: Hyperparameters]

#figure(
  block(width: 100%)[
  #table(
    columns: (1.2fr, 1.6fr, 1.6fr),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Setting")], [#text("BERTurk / XLM-R-base")], [#text("LLMs")]),
    [#text("Checkpoint")], [#text("dbmdz/bert-base-turkish-cased; xlm-roberta-base")], [#text("Qwen/Qwen3-8B, Qwen/Qwen3-14B, google/gemma-2-9b-it, google/gemma-4-12B-it, google/gemma-4-26B-A4B-it")],
    [#text("Maximum input length")], [#text("128 tokens")], [#text("2,048 tokens")],
    [#text("Optimiser")], [#text("AdamW, learning rate 2 × 10⁻⁵, weight decay 0.01")], [#text("—")],
    [#text("Learning-rate schedule")], [#text("Linear, 10% warm-up")], [#text("—")],
    [#text("Batch size")], [#text("16")], [#text("4–8 (scoring; model-dependent); 16 for 26B")],
    [#text("Training length")], [#text("max(4 epochs, 400 updates); no early stopping")], [#text("—")],
    [#text("Loss")], [#text("Weighted cross-entropy, Equation (1)")], [#text("—")],
    [#text("Decision")], [#text("5-fold CV threshold (BERTurk-750); P(OFF) ≥ 0.5 (XLM-R-base and other budgets)")], [#text("s(x) > τ*, Equations (3)–(4)")],
    [#text("Runs")], [#text("10 (250–2,000); 3 (6,000, 30,000)")], [#text("3 few-shot; zero-shot v1 archived")],
    [#text("Seeds")], [#text("Subset and run k: 42 + k")], [#text("Subset k; examples: 42 + 100k + j")],
    [#text("Quantisation")], [#text("None")], [#text("4-bit NF4, double quantisation; 26B MoE experts: 64-value NF4 blocks, fp32 absmax")],
    [#text("Prompt examples")], [#text("—")], [#text("8 (4 OFF, 4 NOT)")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Fine-tuned encoders and LLMs. In the seed for the prompt examples, j = 0 for the offensive and j = 1 for the non-offensive examples.")
  ],
  caption: text("Hyperparameters"),
  kind: table,
  placement: none,
)

]
