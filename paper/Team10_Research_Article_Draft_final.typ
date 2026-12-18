#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Same Labels, Different Uses: Fine-Tuning and Calibrated Prompting for Turkish Offensive Language Identification],
  abstract: [When only a few hundred labelled examples are available, a text classifier can be built by fine-tuning a pretrained encoder or by prompting a large language model (LLM). We compare the two for Turkish offensive language identification (OffensEval-TR 2020) with exactly the same 750 labels: BERTurk is fine-tuned on all of them, whereas each LLM uses 8 as prompt examples and the other 742 to set a decision threshold on the log-probability difference between two answer options. Our pre-specified question compares BERTurk with Qwen3-8B and Gemma-2-9B. A diagnostic of the answer-token scoring reveals that the initial Gemma-2-9B result was an artefact; after correcting the scoring before the test run, BERTurk (0.767 dev macro-F1) is above Qwen3-8B (0.724) but below Gemma-2-9B (0.777). On the frozen test set, BERTurk scores 0.761, Qwen3-8B 0.718 and Gemma-2-9B 0.771: the pre-specified rule passes against Qwen3-8B (gap +0.044, one-sided lower bound +0.031) but fails against Gemma-2-9B (gap −0.009, lower −0.022), so the formal answer is no. Two LLMs added after the first results, Qwen3-14B (dev 0.778, test 0.764) and Gemma-4-12B (dev 0.777, test 0.793), also score above BERTurk. On our label grid, BERTurk overtakes both newer LLMs at 6,000 labels. An exploratory Gemma-4-26B-A4B run, made to fit on an L4 by NF4 block-packing its MoE expert tensors, scores 0.825 dev and 0.819 test. An instruction-language ablation, a multi-token answer-search scoring ablation and a generation-based contamination check are reported in Sections VI-H–VI-J; the scoring ablation changes test macro-F1 by at most 0.004 and leaves all decisions unchanged.],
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

#text("In this paper we compare the two approaches with exactly the same 750 labels. BERTurk is fine-tuned on all of them. Each LLM uses 8 labels as examples in its prompt and the remaining 742 labels to choose a decision threshold. This threshold corrects the LLM’s preference for one answer, and choosing it requires no training. We address the following research questions:")

#text("RQ1: With the same 750 labels, does fine-tuned BERTurk outperform calibrated Qwen3-8B and Gemma-2-9B?")

#text("RQ2: Do newer open LLMs (Qwen3-14B and Gemma-4-12B) match BERTurk, and how many labels does BERTurk need to outperform them?")

#text("RQ3: How does threshold calibration change the predictions of each LLM?")

#text("RQ4: Do the fine-tuned encoder and the calibrated LLMs make the same errors?")

#text("RQ1 is the main comparison of this study. We specified it in our project proposal, together with its decision rule (Section V-C), before computing any result of our methods, and we answer it on the test set. RQ2–RQ4 are additional analyses on the development set that help to explain the answer to RQ1.")

#text("Our contributions are the following. (i) We present a comparison of fine-tuning and prompting for Turkish offensive language identification in which both approaches use exactly the same labels, with a decision rule that was fixed before the test set was used and that requires both a minimum difference and a statistical test. (ii) We show that the default decision rule of prompted LLMs is biased in model-specific directions, that calibration with held-out labels changes the predictions, and that a token-level diagnostic can reveal a scoring artefact; correcting that artefact changes the pre-specified Gemma-2-9B result from 0.500 to 0.777 on development. (iii) For two newer LLMs, which we added after the first development results and report as additional analysis, we locate the break-even point on a grid from 250 to 30,000 labels; BERTurk overtakes both at 6,000 labels. (iv) We analyse to what extent the two kinds of model make the same errors. (v) We test instruction-language sensitivity and run a generation-based contamination check. We release our code, data splits, label subsets and the archived v2 predictions and scores at https://github.com/paysis/offenseval-tr-midproject.")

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

#text("Like Pecher et al. [12], we compare fine-tuning and prompting at different label budgets. To account for run-to-run variation, we also report a two-level bootstrap that resamples both runs and tweets. Our work differs from earlier comparisons in four ways: (i) both approaches use exactly the same labels; (ii) the LLM uses the labels that are not needed as prompt examples to correct its bias; (iii) the decision rule and the compared models were fixed before the test set was used; and (iv) we study a binary, non-English and socially sensitive task, for which earlier work reports a clear advantage of fine-tuned encoders [10, 11].")

= Task and Data

== Task

#text("We address OffensEval subtask A. Given a tweet x, a system must predict a label y ∈ {OFF, NOT}. Following the OLID guidelines [1], a tweet is offensive if it contains unacceptable language or a targeted offence, such as an insult, a threat or profanity. The offence can be explicit or veiled.")

== Dataset and splits

#text("We use the official Turkish OffensEval 2020 release [2, 4]. Our scripts download the data and check it with a SHA-256 hash; we do not redistribute the full corpus. The official training set contains 31,756 tweets. We split it into 30,000 training tweets and 1,756 development tweets, stratified by label (random seed 42). The official test set contains 3,528 tweets and is kept separate until the end (Section V-D). Table I shows the size and class distribution of each split. The training split contains 9 duplicate texts, and one test tweet also occurs in the training data; we keep all tweets as released.")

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

#text("To simulate a project with few labels, we draw stratified random subsets of 250, 750, 2,000 and 6,000 tweets from the training split. Subset k of size n is drawn with random seed 42 + k. We use 10 subsets each for 250, 750 and 2,000 labels and 3 subsets for 6,000 labels; the smaller number of runs at larger budgets is due to our compute budget (Section V-A). For the 30,000-label condition we use the complete training split; BERTurk is trained with 3 different seeds, so these three runs see the same data and differ only in initialisation and data order. All systems use the same saved subsets, which makes the comparisons paired.")

#text("The 750-label budget is the main condition of our study. LLM run k (k = 1, 2, 3) uses 750-label subset k, which BERTurk run k also uses. Within this subset, we randomly select 4 offensive and 4 non-offensive tweets as prompt examples, using a seed that depends on the run. The other 742 tweets form the calibration set of that run. In this way both approaches use exactly the same 750 labelled tweets; they only use them differently.")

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

#text("To check whether BERTurk’s Turkish-specific pretraining matters, we also fine-tune the multilingual XLM-R-base model [23] with exactly the same subsets, seeds and settings (Ablation A).")

== Prompted LLM with a calibrated threshold

#text("Models. The comparison that we specified before the experiments uses Qwen3-8B [24] and Gemma-2-9B-it [25], the two LLMs named in our project proposal. After the first development results, we added two newer models, Qwen3-14B [24] and Gemma-4-12B-it [26], to see whether newer or larger models change the result. They are evaluated with the same protocol, but they are not part of the comparison that answers RQ1. To fit each model on one GPU with 24 GB of memory, we load the weights in 4-bit NF4 format with double quantisation [27]. The larger Gemma-4-26B-A4B does not fit with the stock loader because its MoE expert parameters are not quantized by bitsandbytes; we added an NF4 block-packing hook for those parameters (Section V-A), which lets the model fit on an L4, and report it as an additional exploratory model.")

#text("Prompt. Each input is formatted with the model's own chat template; for Qwen3, the “thinking” mode is switched off. All models receive the same user message. For Qwen3-8B and Qwen3-14B, a Turkish system message is added that states the task and gives a short definition of each label; the Gemma models receive no system message and therefore no label definitions. The user message contains a one-sentence instruction to label tweets as offensive (A, saldırgan) or not offensive (B, saldırgan değil), then the 8 examples in the form “Tweet: ⟨text⟩ / Cevap: ⟨A or B⟩” in a fixed order (the four offensive examples first, then the four non-offensive ones), and finally the tweet to classify. The assistant turn is prefilled with “Cevap:” (“Answer:”), so the next token is the answer. Appendix A gives the full template.")

#text("Scoring. We do not let the model generate text. Instead, we run the model once on the prompt and look at the probabilities it assigns to the next token. Define the score of tweet x as")

$ s(x) = log P(A | p, x) - log P(B | p, x) $ <eq:2>

#text("where p is the instruction with the examples. A positive score means that the model considers answer A (offensive) more likely than answer B. The model is run once on the prompt, and we read the logits at the first answer position. We sum the probability mass of the bare and space-prefixed surface forms of each letter (A and ▁A, B and ▁B) with a log-sum-exp, and compute the option logits in 32-bit floating point from the final hidden state. Special tokens are not added twice: the chat template's beginning-of-sequence token is kept, and one is added only when the template omits it. The normalising constant of the softmax cancels in the difference. Using two answer options has three advantages: no answer has to be parsed, the model cannot refuse to answer, and every tweet receives a continuous score that we can threshold. We also record the total option mass P(A)+P(B) for every tweet as a diagnostic. In Ablation C (multi-token answer search), if the A/B mass at this first position is below 0.5 and the top token is not A/B, we append the model's greedy token and repeat, up to eight tokens, and score the first position that reaches the mass threshold or whose top token is A/B.")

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

#text("The main neural experiments run on one NVIDIA L4 GPU with 24 GB of memory, using Python 3.13, PyTorch 2.14 and Transformers 5.22. Ablation B ran on an A100 (40 GB), and the contamination check ran on a separate L4; the model, 4-bit weights and scoring code were unchanged. The TF-IDF baseline runs on a CPU. Table II lists the measured run times. The fine-tuned encoder is cheap to train with 750 labels (35 seconds per model; with 5-fold CV, six models per 750-label run) and fast at inference: a fp16 BERTurk pass over the 1,756 development tweets takes 1.18 seconds (about 1,484 tweets/s; batch 16, 128 tokens). The LLMs need no training but are slow at inference: they score only about 2.7 to 5.0 tweets per second, partly because every prompt contains about 600 tokens of examples.")

#text("Gemma-4-26B-A4B needs a dedicated quantization step. Its 30 MoE layers each contain 128 experts stored in two custom 3-D parameters (gate_up_proj and down_proj, about 45.7 GB in bf16), which bitsandbytes leaves unquantized; the stock 4-bit load therefore needs roughly 48 GB of GPU memory. Our loader hook packs every expert tensor per 64-value block into NF4 indices with fp32 block absmax, using the same 16 NF4 levels, block size and nibble order as bitsandbytes' quantize_4bit (we checked byte-for-byte agreement), while every nn.Linear keeps the standard nf4/double-quant path. At inference each routed expert is dequantized through the bitsandbytes CUDA kernel. With this hook the 26B model loads on an L4 in about 140 s and peaks at about 20 GB of VRAM at batch 16. The 26B runs used PyTorch 2.14.1 and Transformers 5.24.1.")

#text("Compute budget and number of runs. The GPU experiments ran in a paid Google Colab Pro environment. The 16 main LLM passes (4 models × 3 few-shot runs and 1 zero-shot run) used about 2.5 GPU-hours; Ablation B adds three 8-shot Gemma-2-9B passes and the contamination check 400 short generations, neither included in that figure. The 46 final fine-tuning models (36 BERTurk, 10 XLM-R-base) took 2.4 hours of measured training time in total (sum of the recorded run times; the three 30,000-label runs shared one GPU, which inflates their times); the 10 BERTurk-750 runs also trained 50 cross-validation fold models (about 0.5 hours), which are not counted in the 46. One 8-shot LLM run, which scores the 742 calibration tweets and the 1,756 development tweets, takes 8–15 minutes, and one BERTurk run with 30,000 labels takes about 11 minutes, compared with 35 seconds per model at 750 labels (six models per run with CV). We therefore used 10 runs where runs are cheap (BERTurk and XLM-R-base with up to 2,000 labels) and 3 runs for the LLMs and for BERTurk with 6,000 and 30,000 labels. This choice was made for compute reasons, and the decision rule in Section V-C takes the different numbers of runs into account by averaging over the runs of each system.")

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
    [#text("Qwen3-8B")], [#text("Scoring the 742 calibration tweets")], [#text("4.2–5.0 tweets/s")],
    [#text("Gemma-2-9B")], [#text("Scoring the 742 calibration tweets")], [#text("3.5–4.3 tweets/s")],
    [#text("Qwen3-14B")], [#text("Scoring the 742 calibration tweets")], [#text("2.7 tweets/s")],
    [#text("Gemma-4-12B")], [#text("Scoring the 742 calibration tweets")], [#text("2.7–3.3 tweets/s")],
    [#text("Gemma-4-26B-A4B")], [#text("Scoring the 742 calibration tweets (NF4 MoE-expert packing)")], [#text("3.6–4.1 tweets/s")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. TF-IDF runs on a CPU; the main neural systems run on one NVIDIA L4 GPU; Ablation B ran on an A100. LLM scoring speed applies to 8-shot inference; BERTurk speed is inference-only over the 1,756 development tweets (batch 16, 128 tokens, fp16, mean of three passes, about 1,484 tweets/s). BERTurk training time is in the middle column. Zero-shot LLM scoring is 3–4 times faster than 8-shot scoring. Gemma-4-26B-A4B runs used batch 16 and peaked at about 20.6 GB VRAM. ᵃ Three runs shared the GPU; a single run is estimated at 11 minutes. ᵇ Mean of three measured passes; the measured seconds were 1.195, 1.177 and 1.177 for 1,756 tweets (0.674 s per 1,000).")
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

#text("Resampling tweets captures the uncertainty that comes from the finite evaluation set, but not the variation between runs, which is large for some systems (e.g., SD 0.012 for Gemma-4-12B and 0.052 for BERTurk with 250 labels). We therefore also report a two-level bootstrap: in each sample, we first draw R₁ runs of system 1 and R₂ runs of system 2 with replacement, and then score them on the same resampled tweets. The pre-specified rule for RQ1 below uses the one-level version, as fixed in advance; the two-level version is a robustness check. With only three runs per LLM, its run-level resampling is coarse.")

#text("For RQ1, we fixed a decision rule before computing any result of our methods. BERTurk (10 runs) is judged better than an LLM (3 runs) only if the gap is large enough and unlikely to be due to chance:")

$ "BERTurk better" <=> Delta >= 0.02 and op("LB")_95 > 0, \ op("LB")_95 = Q_0.05 (Delta^((1)), ..., Delta^((B))) $ <eq:8>

#text("where Q₀.₀₅ is the 5th percentile of the bootstrap gaps, i.e., the one-sided 95% lower bound. The first condition ensures that the difference is large enough to matter in practice; the second ensures that it is not explained by the particular test tweets. On 11 November 2026, before the test set was used, we decided that this rule applies only to Qwen3-8B and Gemma-2-9B. We also use the same rule on the development set to define the break-even point, i.e., the smallest number of labels with which BERTurk outperforms a given LLM:")

$ n^* = min {n : Delta_n >= 0.02 and op("LB")_(95,n) > 0} $ <eq:9>

#text("Here Δₙ is the gap between BERTurk trained on n labels and the LLM with its 750 labels.")

== Use of the test set

#text("We did not tune any hyperparameter, prompt example or threshold to maximise development scores. The development set was, however, used for diagnostics: the v2 scoring correction (Section VI-D) and the Qwen3 system message (Section IV-C) were adopted after inspecting development and calibration outputs. The development results are therefore not fully independent of these choices, and RQ1 is decided on the test set. Before the methods were frozen, only the TF-IDF baseline was evaluated on the test set, as required by the course milestone. Each method is evaluated on the test set once, after the freeze. Sections VI-A and VI-C–VI-H use the development set; Section VI-B reports the frozen test results; Section VI-I is a post-hoc scoring ablation evaluated on development and the frozen test scores without changing any threshold or model choice; and Section VI-J uses the first 100 test tweets only for the contamination check.")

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
    [#text("Gemma-2-9B, calibrated")], [#text("3")], [#text("0.643")], [#text("0.912")], [#text("0.777 ± 0.005")],
    [#text("Qwen3-8B, calibrated")], [#text("3")], [#text("0.562")], [#text("0.887")], [#text("0.724 ± 0.007")],
    table.cell(colspan: 5, align: left)[#text("Additional LLMs")],
    [#text("Qwen3-14B, calibrated")], [#text("3")], [#text("0.639")], [#text("0.918")], [#text("0.778 ± 0.006")],
    [#text("Gemma-4-12B, calibrated")], [#text("3")], [#text("0.635")], [#text("0.919")], [#text("0.777 ± 0.012")],
    [#text("Gemma-4-26B-A4B, calibrated, NF4 experts")], [#text("3")], [#text("0.720")], [#text("0.931")], [#text("0.825 ± 0.008")],
    [#text("Gemma-2-9B, English (Ablation B)")], [#text("3")], [#text("0.640")], [#text("0.914")], [#text("0.777 ± 0.008")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. All values are means over runs; macro-F1 is mean ± SD. BERTurk-750 uses the 5-fold CV threshold; XLM-R-base and non-750 BERTurk budgets use 0.5. Each LLM run uses 8 of the 750 labels as prompt examples and the other 742 for calibration. Per-class F1 was not stored for the TF-IDF runs. XLM-R-base is Ablation A; the final row is Ablation B; all other LLM rows use the Turkish instruction. Gemma-4-26B-A4B is exploratory and uses NF4 packing for its MoE expert tensors.")
  ],
  caption: text("Development Results With 750 Labels"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk versus the two pre-specified LLMs. After the v2 correction, the two pre-specified LLMs behave differently. BERTurk's dev macro-F1 is 0.767 (SD 0.015), 0.042 above Qwen3-8B (0.724, SD 0.007) but 0.011 below Gemma-2-9B (0.777, SD 0.005). Table IV shows that the paired gap is +0.042 for Qwen3-8B (one-sided lower bound +0.024; BERTurk wins in 100.0% of tweet-bootstrap samples) and −0.011 for Gemma-2-9B (lower bound −0.029; wins 17.4%). The two-level intervals also exclude zero only for Qwen3-8B. The corrected Gemma-2-9B is no longer the collapsed classifier of the v1 run: its OFF F1 is 0.643 and its NOT F1 is 0.912 (Table III). Qwen3-8B has OFF F1 0.562, below BERTurk's 0.625. On the development set, therefore, BERTurk is clearly above Qwen3-8B but not above Gemma-2-9B; the pre-specified test comparison decides RQ1.")

#figure(
  block(width: 100%)[
  #table(
    columns: (16em, 4em, 9em, 10em, 5em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("BERTurk (750) vs.")], [#text("Gap Δ")], [#text("95% interval (tweets)")], [#text("95% interval (runs + tweets)")], [#text("BERTurk wins")]),
    table.cell(colspan: 5, align: left)[#text("Pre-specified LLMs (RQ1)")],
    [#text("Gemma-2-9B, calibrated")], [#text("−0.011")], [#text("[−0.033, +0.011]")], [#text("[−0.036, +0.016]")], [#text("17.4%")],
    [#text("Qwen3-8B, calibrated")], [#text("+0.042")], [#text("[+0.021, +0.064]")], [#text("[+0.016, +0.068]")], [#text("100.0%")],
    table.cell(colspan: 5, align: left)[#text("Additional LLMs")],
    [#text("Qwen3-14B, calibrated")], [#text("−0.012")], [#text("[−0.034, +0.011]")], [#text("[−0.037, +0.015]")], [#text("15.6%")],
    [#text("Gemma-4-12B, calibrated")], [#text("−0.010")], [#text("[−0.032, +0.012]")], [#text("[−0.038, +0.018]")], [#text("17.0%")],
    [#text("Gemma-4-26B-A4B, calibrated, NF4 experts")], [#text("−0.059")], [#text("[−0.079, −0.038]")], [#text("[−0.083, −0.033]")], [#text("0.0%")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. BERTurk uses 750 labels and 10 runs; each calibrated LLM uses the same 750 labels and 3 runs. 10,000 bootstrap samples. Gap Δ = BERTurk minus LLM, so a positive gap means that BERTurk is better. The first interval resamples tweets only; the second also resamples runs (Section V-C). “BERTurk wins” is the share of one-level bootstrap samples in which BERTurk has the higher macro-F1.")
  ],
  caption: text("Paired Bootstrap Comparison of BERTurk With Each LLM (Development Set)"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk versus the newer LLMs. Qwen3-14B (0.778, SD 0.006) is 0.012 above BERTurk on the development set, and Gemma-4-12B (0.777, SD 0.012) is 0.010 above it (Table III). The one-level gaps are −0.012 and −0.010, with intervals [−0.034, +0.011] and [−0.032, +0.012]; the two-level intervals are [−0.037, +0.015] and [−0.038, +0.018]. All include zero, so neither newer LLM is clearly better than BERTurk on dev, although both point estimates are above it. Calibrated Gemma-4-12B (0.777) is above the TF-IDF baseline trained on all 30,000 labels (0.763). The exploratory 26B model, whose MoE experts are NF4-packed, is higher still at 0.825 (SD 0.008): the BERTurk gap is −0.059, with one-level interval [−0.079, −0.038] and two-level interval [−0.083, −0.033].")

#text("Archived zero-shot runs. The zero-shot runs were collected with the v1 procedure and were not rescored under v2. In the archived v1 scores, Gemma-4-12B reached 0.763 macro-F1 without labels; because this number is not comparable to the v2 results, we exclude it from the comparison and from the decision.")

#text("Is the comparison fair to BERTurk? The LLMs use a threshold tuned on 742 labels, whereas BERTurk-750 uses a threshold chosen by 5-fold cross-validation inside its 750 training labels. Both thresholds are selected without development or test labels, so the 750-label comparison is threshold-matched. The mean CV threshold was 0.16 (median 0.09), and the out-of-fold macro-F1 used to choose it was 0.758. The final BERTurk model is still trained on all 750 labels; the CV folds only choose the decision boundary. For BERTurk with 2,000 or more labels we keep the original fixed 0.5 rule, so the learning curve does not tune its threshold. With the fixed 0.5 threshold, BERTurk-750 reaches almost the same development macro-F1 (0.767), so the CV threshold does not change the comparison.")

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
    [#text("Qwen3-8B, calibrated")], [#text("750")], [#text("0.718 ± 0.006")], [#text("+0.044 [+0.031]; passes")],
    [#text("Gemma-2-9B, calibrated")], [#text("750")], [#text("0.771 ± 0.007")], [#text("−0.009 [−0.022]; fails")],
    table.cell(colspan: 4, align: left)[#text("Additional LLMs")],
    [#text("Qwen3-14B, calibrated")], [#text("750")], [#text("0.764 ± 0.007")], [#text("−0.003 [−0.016]; fails")],
    [#text("Gemma-4-12B, calibrated")], [#text("750")], [#text("0.793 ± 0.017")], [#text("−0.032 [−0.044]; fails")],
    [#text("Gemma-4-26B-A4B, calibrated, NF4 experts")], [#text("750")], [#text("0.819 ± 0.009")], [#text("−0.058 [−0.069]; fails")],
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

#text("On the frozen test set, BERTurk scores 0.761 (SD 0.012), Gemma-2-9B 0.771 (SD 0.007), Qwen3-8B 0.718 (SD 0.006), Qwen3-14B 0.764 (SD 0.007) and Gemma-4-12B 0.793 (SD 0.017) (Table V). For RQ1, BERTurk is 0.044 above Qwen3-8B (one-sided lower bound +0.031) and therefore passes the decision rule, but it is 0.009 below Gemma-2-9B (lower bound −0.022) and fails. The formal answer is no: BERTurk does not beat both pre-specified LLMs. The newer LLMs keep their development-set direction: both Qwen3-14B (−0.003, lower −0.016) and Gemma-4-12B (−0.032, lower −0.044) are above BERTurk on test, and Gemma-4-12B is the strongest of these four additional models (0.793). The exploratory Gemma-4-26B-A4B, with NF4-packed MoE experts, reaches 0.819 (SD 0.009; BERTurk gap −0.058, lower −0.069), above all four. These extra comparisons are exploratory.")

== Learning curve and break-even point

#text("To answer RQ2, we trained BERTurk with more labels and compared it with the LLMs, which keep using 750 labels. The learning curves are in Figure 1 and Table VI; Table VII applies the decision rule of Equation (8) at each budget.")

#figure(
  image("fig1.png", width: 100%),
  caption: text("Learning curves of BERTurk and TF-IDF on the development set: macro-F1 (mean ± SD over runs) against the number of labelled training tweets (logarithmic scale). Horizontal lines show the calibrated v2 LLMs, which always use 750 labels; Gemma-2-9B, Qwen3-14B and Gemma-4-12B are grouped because their scores differ by less than 0.002. The dash-dot line is always-NOT."),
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
    columns: (8em, 18em, 18em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("BERTurk labels")], [#text("vs. Qwen3-14B")], [#text("vs. Gemma-4-12B")]),
    [#text("750")], [#text("−0.012 [−0.034, +0.011]")], [#text("−0.010 [−0.032, +0.012]")],
    [#text("2,000")], [#text("+0.015 [−0.008, +0.038]")], [#text("+0.016 [−0.006, +0.039]")],
    [#text("6,000")], [#text("+0.028 [+0.004, +0.052] †")], [#text("+0.029 [+0.007, +0.052] †")],
    [#text("30,000")], [#text("+0.054 [+0.029, +0.079] †")], [#text("+0.055 [+0.031, +0.079] †")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Each cell gives the macro-F1 gap between BERTurk trained on the given number of labels and the calibrated LLM with 750 labels, with the two-sided 95% bootstrap interval in brackets. A positive gap means that BERTurk is better. † The gap meets both conditions of Equation (8), which uses the one-sided lower bound. The two-level intervals give the same decisions: at 2,000 labels neither model meets the 0.02 minimum, and at 6,000 labels both do. The 750 row uses the CV threshold; larger budgets use 0.5.")
  ],
  caption: text("Break-Even Analysis on the Development Set"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("BERTurk improves with every increase in the number of labels, from 0.680 macro-F1 with 250 labels to 0.832 with 30,000. It also becomes more stable: in Table VI, its SD falls from 0.052 at 250 labels to 0.006 at 2,000 labels. Most of the improvement comes from the offensive class, whose F1 (last row of Table VI) rises from 0.457 to 0.725. BERTurk is always clearly better than TF-IDF; with only 750 labels it already matches TF-IDF trained on 30,000 labels (0.767 vs. 0.763).")

#text("Table VII shows when BERTurk becomes better than the newer LLMs. Against Qwen3-14B, the rule is not met at 2,000 labels (gap +0.015, interval [−0.008, +0.038]) and is met at 6,000 labels (gap +0.028, interval [+0.004, +0.052]). Against Gemma-4-12B, it is also not met at 2,000 (+0.016, [−0.006, +0.039]) and is met at 6,000 (+0.029, [+0.007, +0.052]). The two-level intervals agree. The break-even point n* is therefore between 2,000 and 6,000 labels for both models, and the grid cannot locate it more precisely. At 30,000 labels the gaps are +0.054 and +0.055. The comparisons are not corrected for multiple testing. Both newer LLMs were added after the first development results, so this analysis is exploratory.")

== Effect of the scoring correction

#text("To answer RQ3 and to document the scoring correction, Table VIII compares the archived v1 scores with the final v2 scores. The v1 columns show the macro-F1 obtained by the original bare-token scoring; the v2 columns show the final calibrated result. Table IX reports the v1 score diagnostics that motivated the correction. In v1, the threshold was chosen on the 742 calibration tweets exactly as in v2; the difference between the two versions is therefore the scoring of the answer tokens, not the calibration procedure. Because the v2 calibration and development scores are now archived, the calibration-set AUC and the τ = 0 comparison can also be computed for v2. The v2 calibration-set AUC is 0.867, 0.832, 0.874 and 0.882 for Gemma-2-9B, Qwen3-8B, Qwen3-14B and Gemma-4-12B, respectively. On development, τ = 0 gives 0.704 vs. 0.777, 0.699 vs. 0.724, 0.774 vs. 0.778 and 0.761 vs. 0.777 (τ = 0 vs. calibrated), so the v1 conclusion carries over to v2 with a smaller gap.")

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
  image("fig2.png", width: 100%),
  caption: text("Distribution of the v1 8-shot score s(x) for offensive (red) and non-offensive (blue) tweets on the 742 calibration tweets of run 1, for Qwen3-14B (left) and Gemma-4-12B (right), in the archived v1 scoring. Dotted line: default threshold (τ = 0); dashed line: calibrated threshold (τ*). This figure documents the pre-correction behaviour."),
  placement: top,
) <fig:2>

#text("Gemma-2-9B retains an option mass of only 0.80, which may partly explain why its score distribution is less clean than that of the other models.")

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

#text("The LLMs use 742 labels to set a single number, the threshold. Because all v1 scores were stored, we can test how many of these labels are needed in that scoring. For each LLM run, we drew 500 stratified random subsets of the calibration set with 10 to 250 tweets, chose the threshold on each subset with Equation (4), and evaluated it on the development set. The results are in Table X. This analysis was not rerun after the v2 correction and is therefore exploratory.")

#figure(
  block(width: 100%)[
  #table(
    columns: (8em, 6.5em, 6.5em, 6.5em, 6.5em, 6.5em, 6.5em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("Calibration labels")], [#text("10")], [#text("25")], [#text("50")], [#text("100")], [#text("250")], [#text("742")]),
    [#text("Qwen3-8B")], [#text("0.587 ± 0.055")], [#text("0.606 ± 0.034")], [#text("0.613 ± 0.025")], [#text("0.620 ± 0.015")], [#text("0.625 ± 0.008")], [#text("0.628")],
    [#text("Qwen3-14B")], [#text("0.732 ± 0.064")], [#text("0.747 ± 0.041")], [#text("0.758 ± 0.026")], [#text("0.765 ± 0.016")], [#text("0.771 ± 0.007")], [#text("0.773")],
    [#text("Gemma-4-12B")], [#text("0.749 ± 0.048")], [#text("0.763 ± 0.033")], [#text("0.774 ± 0.022")], [#text("0.779 ± 0.015")], [#text("0.786 ± 0.009")], [#text("0.790")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Development macro-F1 of the calibrated LLMs. Each cell gives the mean over the three runs and 500 random stratified subsets of the calibration set, ± the SD over subsets (averaged over runs). The 8 prompt examples are used in addition, so the total number of labels is 8 more than shown. Gemma-2-9B is omitted because of the v1 scoring problem. These values use the v1 scores and are not part of the final v2 comparison.")
  ],
  caption: text("Effect of the Number of Calibration Labels (v1 Scores)"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("In the v1 analysis, most of the benefit of calibration was reached with very few labels. With 50 calibration labels (58 labels in total), Gemma-4-12B reached 0.774 macro-F1, which was already above BERTurk with 750 labels (0.767), and with 100 calibration labels it reached 0.779. Qwen3-14B reached 0.765 with 100 calibration labels. Beyond 250 labels, the gain was at most 0.004. With 10 labels the threshold was unstable (SD about 0.05–0.06), so a few dozen labels were needed for a reliable threshold. These results are computed on the development set and from subsets of a single calibration set per run; because they use the pre-correction scores, we treat them as exploratory and do not use them in the final comparison.")

== Variation across runs

#text("Over the three few-shot runs, the SD of macro-F1 is 0.007 for Qwen3-8B, 0.005 for Gemma-2-9B, 0.006 for Qwen3-14B and 0.012 for Gemma-4-12B. The newer models are not uniformly more stable: Qwen3-14B and Gemma-2-9B have the smallest SDs, while Gemma-4-12B varies most. Because each run changes the label subset, the prompt examples and the threshold at the same time, we cannot say which of these causes the variation. We also checked whether the number of tokens per tweet could explain the differences between models. On 500 development tweets, the Qwen3 tokenizer produces 37.9 tokens per tweet, the Gemma-2 tokenizer 32.5 and the Gemma-4 tokenizer 32.3. Qwen3's longer tokenization makes scoring slower and may contribute to Qwen3-8B's lower macro-F1, but we do not isolate this effect. Ablation B is reported in Section VI-H.")

== Ablation A: Turkish pretraining

#text("With the same 10 subsets, BERTurk outperforms the multilingual XLM-R-base by 0.097 macro-F1 (Table III: 0.767 vs. 0.670; paired bootstrap, 95% interval [+0.080, +0.116], BERTurk wins in 100% of samples). For this ablation both encoders use the fixed 0.5 threshold, so the comparison is threshold-matched; the main BERTurk-750 result uses the CV threshold. Most of the difference comes from the offensive class (BERTurk OFF F1 0.617 with fixed 0.5 vs. XLM-R 0.458; with CV BERTurk's OFF F1 is 0.625). Pretraining on Turkish text therefore helps considerably when labels are few.")

== Ablation B: instruction language

#text("We repeated the Gemma-2-9B 8+742 run with the task instruction and its “Examples:” header in English. The eight Turkish tweets, their order, the “Cevap:” answer cue, the 742 calibration labels, the threshold method and the v2 scoring were unchanged. The three English-instruction runs score 0.777 ± 0.008 macro-F1 (OFF F1 0.640, NOT F1 0.914), compared with 0.777 ± 0.005 for the Turkish instruction (Table III). The paired difference is −0.0002 [−0.0089, +0.0083] (English minus Turkish); the point estimate is 0.0002 lower. The interval includes zero. Because only the instruction was translated, this ablation isolates instruction language from the language of the answer cue, the examples and the threshold method.")

== Ablation C: multi-token answer search

#text("The v2 scorer reads the answer at the first token position after the prefilled “Cevap:”. To test whether formatting tokens before the answer can hide it, we reran the same three few-shot runs with v3, which follows the model's greedy prefix for up to eight tokens and scores the first position whose A/B option mass is at least 0.5 or whose top token is already A/B. The threshold is recalibrated on the same 742 tweets for each run, and the frozen test set is scored with that saved threshold. On Qwen3-8B, Qwen3-14B, Gemma-4-12B and the exploratory Gemma-4-26B-A4B, all 1,756 development tweets in all runs are answered at position 0; Gemma-2-9B needs a later position on only a few tweets (at most 24 of 1,756 in run 3). For Gemma-4-26B-A4B the v3 scores and predictions are identical to v2.")

#figure(
  block(width: 100%)[
  #table(
    columns: (12em, 7em, 7em, 7em, 7em),
    inset: 2pt,
    align: left,
    stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },
    table.header([#text("System")], [#text("v2 dev")], [#text("v3 dev")], [#text("v2 test")], [#text("v3 test")]),
    [#text("Gemma-2-9B")], [#text("0.777 ± 0.005")], [#text("0.776 ± 0.004")], [#text("0.771 ± 0.007")], [#text("0.770 ± 0.005")],
    [#text("Qwen3-8B")], [#text("0.724 ± 0.007")], [#text("0.725 ± 0.007")], [#text("0.718 ± 0.006")], [#text("0.719 ± 0.005")],
    [#text("Qwen3-14B")], [#text("0.778 ± 0.006")], [#text("0.778 ± 0.008")], [#text("0.764 ± 0.007")], [#text("0.764 ± 0.006")],
    [#text("Gemma-4-12B")], [#text("0.777 ± 0.012")], [#text("0.774 ± 0.014")], [#text("0.793 ± 0.017")], [#text("0.796 ± 0.018")],
    [#text("Gemma-4-26B-A4B (exploratory)")], [#text("0.825 ± 0.008")], [#text("0.825 ± 0.008")], [#text("0.819 ± 0.009")], [#text("0.819 ± 0.009")],
    table.hline(stroke: 0.8pt),
  )
  #v(2pt)
  #text(size: 7pt, "Note. Macro-F1 is mean ± SD over three runs. v2 is the primary single-position scorer; v3 is the multi-token ablation. The threshold is calibrated separately for each run under the scoring version used.")
  ],
  caption: text("Ablation C: Single-Position (v2) and Multi-Token (v3) Scoring"),
  kind: table,
  placement: top,
  scope: "parent",
)

#text("The scores differ from v2 by at most 0.004 on test. Under v3, BERTurk passes the decision rule only against Qwen3-8B (gap +0.043, one-sided lower bound +0.030) and fails against Gemma-2-9B (−0.008, lower bound −0.021), Qwen3-14B (−0.003, lower bound −0.016) and Gemma-4-12B (−0.035, lower bound −0.047). The scoring-version ablation therefore does not change any conclusion of the paper.")

== Contamination check

#text("As a minimal contamination check, we gave each LLM the first 100 test tweets in a zero-shot prompt (v2 chat format, no labels and no examples) and generated eight tokens greedily. We recorded the exact completion for each tweet. Gemma-2-9B returned an exact A/B answer for 100/100 tweets; 65/100 of those agreed with the gold label. Qwen3-8B returned 100/100 exact A/B answers; 74/100 agreed. Qwen3-14B returned 100/100 exact A/B answers; 77/100 agreed; Gemma-4-12B returned 100/100 exact A/B answers, with 85/100 agreeing, and the exploratory Gemma-4-26B-A4B also returned 100/100 exact A/B answers with 85/100 agreeing. All five models returned an A/B label at the start of every completion, after optional Markdown emphasis; some completions continued with a short explanation. No completion contained the full input tweet. Because the prompt asks only for a label, this result is expected and the check is weak: it can show that the models do not reproduce the test inputs verbatim in this setting, but it cannot prove that they did not see OffensEval-TR during pretraining.")

= Error Analysis

== What makes the task difficult?

#text("To understand which tweets are hard to classify, we analysed the errors of the TF-IDF baseline trained on all 30,000 labels. This model makes 275 errors on the development set: 166 false positives (non-offensive tweets labelled OFF) and 109 false negatives (offensive tweets labelled NOT). We randomly selected 30 errors of each type (seed 42) and assigned each to a category. Table XII shows the result.")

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

#text("A BERTurk run and a Gemma-4-12B run have on average 112 errors in common, which is 44% of BERTurk's errors; for Qwen3-14B the number is 114 (44%). To judge whether this overlap is large or small, we compare it with the overlap expected if the two systems made independent errors on the same number of tweets:")

$ EE[abs(E_1 inter E_2)] = N dot abs(E_1)/N dot abs(E_2)/N = (abs(E_1) abs(E_2))/N $ <eq:11>

#text("With N = 1,756, |E₁| = 259 and |E₂| = 232, the expected overlap is about 34 tweets (35 for Qwen3-14B). The observed overlap is more than three times larger, so the two kinds of model tend to fail on the same difficult tweets. At the same time, more than half of each system's errors are not made by the other system. This suggests that combining a fine-tuned encoder with a calibrated LLM could reduce the number of errors. A short qualitative comparison of the errors made by only one of the two systems is left for future work.")

= Discussion

== Why the threshold matters

#text("For a binary task, the scores of an LLM do two things: they rank the tweets from least to most likely offensive, and, together with the default threshold, they decide which tweets are labelled offensive. Our v1 analysis showed that these two parts can behave very differently: Qwen3-14B ranked the tweets well (AUC 0.86), but with the default threshold it labelled far too many tweets as offensive, and its v1 macro-F1 at τ = 0 was 0.669 instead of 0.773; for Qwen3-8B, 0.194 instead of 0.628. That analysis motivated the v2 correction, after which Gemma-2-9B's calibrated dev macro-F1 rose from 0.500 to 0.777. The final test comparison uses v2. In a post-hoc check of the saved v2 test scores (script tau0_test_check.py in our repository), we also applied the default threshold τ = 0. Calibration raises test macro-F1 from 0.706 to 0.771 for Gemma-2-9B, from 0.699 to 0.718 for Qwen3-8B and from 0.785 to 0.793 for Gemma-4-12B, and leaves Qwen3-14B unchanged (0.765 vs. 0.764). With the default threshold, Gemma-2-9B (0.706) would fall clearly below BERTurk (0.761), so the answer to RQ1 depends on calibration. The size of the effect is model-specific, and for Qwen3-14B the default boundary is already adequate. We therefore recommend that studies comparing fine-tuned and prompted classifiers either calibrate the prompted model with labelled data or at least report a measure that does not depend on the threshold, such as ROC-AUC.")

== What this means in practice

#text("Our results suggest the following advice for a team with few labels. First, try a recent open LLM with 8 prompt examples and a threshold calibrated on held-out labels; no training is needed for this. In our study this was enough for Qwen3-14B and Gemma-4-12B to match or exceed BERTurk trained on 750 labels. However, weaker LLMs such as Qwen3-8B can be clearly worse than the encoder, and the difference between models is large (test macro-F1 from 0.718 to 0.819). A team should therefore always test a candidate LLM on held-out labels before using it. When several thousand labels are available, fine-tuning becomes the better choice: on the development set, BERTurk with 6,000 labels overtakes both newer LLMs, and with 30,000 labels it outperforms all LLMs we tested. Fine-tuning is also much cheaper to run: the 4-bit LLMs score only 2.7 to 5.0 tweets per second on our GPU, whereas BERTurk can be trained on 750 labels in 35 seconds (plus five CV folds for the threshold). On the other hand, an LLM is easier to adapt: a change in the task definition only requires a new prompt and a new threshold, not a new training run.")

== Relation to earlier work on Turkish

#text("Earlier studies found that fine-tuned encoders are clearly better than LLMs for Turkish offensive and hateful language [10, 11]. Our results agree with this for Qwen3-8B and for large label budgets. At 750 labels, however, Qwen3-8B is below BERTurk, while Gemma-2-9B, the newer 12–14B models and the exploratory 26B model are at least as good as BERTurk on development, and the test confirms this direction for Gemma-2-9B, the two newer models and the 26B model. The answer to the question “fine-tuning or prompting?” therefore depends on the number of labels, on the model generation and on whether the LLM is calibrated.")

= Conclusion

#text("We compared fine-tuning and prompting for Turkish offensive language identification with exactly the same 750 labels. Fine-tuned BERTurk used all labels for training; each LLM used 8 labels as prompt examples and the other 742 to calibrate a decision threshold. On the development set, BERTurk (0.767) is above Qwen3-8B (0.724) but below Gemma-2-9B (0.777); Qwen3-14B (0.778) and Gemma-4-12B (0.777) are also above BERTurk. On the test set, BERTurk (0.761) passes the pre-specified rule against Qwen3-8B (+0.044, one-sided lower bound +0.031) but fails against Gemma-2-9B (−0.009, lower bound −0.022), so the formal answer to RQ1 is no. Qwen3-14B (0.764) and Gemma-4-12B (0.793) also score above BERTurk on test, and the exploratory Gemma-4-26B-A4B, made to fit an L4 by NF4 packing of its MoE experts, reaches 0.825 dev and 0.819 test. On our label grid, BERTurk overtakes both newer LLMs at 6,000 labels. Calibration matters, but by a model-specific amount: on test it adds 0.065 macro-F1 for Gemma-2-9B, and without it BERTurk would be clearly above Gemma-2-9B, whereas it makes no difference for Qwen3-14B. Translating only the instruction into English left Gemma-2-9B at 0.777 (difference −0.0002, interval [−0.0089, +0.0083]); the contamination check found no verbatim test tweets but cannot rule out pretraining exposure. In future work, we plan to test other prompts and instruction languages, other quantisation schemes and larger models, other Turkish and multi-class tasks, and combinations of the two approaches, for example averaging their scores or using a calibrated LLM to pre-label data for fine-tuning.")

#heading(level: 1, numbering: none)[Limitations]

- #text("One task and one dataset. We study a single binary task in Turkish. Break-even points are lower for multi-class tasks [12] and may differ for other languages and domains.")

- #text("Most analyses use the development set. Section VI-B reports the frozen test results; Section VI-I reports the post-hoc multi-token scoring ablation on development and frozen test scores; Section VI-J uses the first 100 test tweets for the contamination check. The remaining analyses, including the learning curve, the break-even points, the calibration analysis and the error analysis, use the 1,756-tweet development set. The break-even analysis involves several tests without correction for multiple comparisons. The zero-shot runs were collected only under v1 and are not part of the final comparison.")

- #text("Few runs for some systems. Because of our compute budget (Section V-A), each LLM and BERTurk with 6,000 or 30,000 labels has only three runs, and each LLM run changes the label subset, the prompt examples and the threshold at the same time. The reported SDs for these systems are therefore imprecise, and the run-level part of the two-level bootstrap is coarse.")

- #text("Model size and quantisation. Except for the exploratory Gemma-4-26B-A4B, all LLMs fit into 24 GB of GPU memory with standard bitsandbytes 4-bit loading. The 26B model required a custom NF4 packing hook for its MoE expert tensors. Larger models, other quantisation schemes or commercial models may perform differently.")

- #text("One prompt in a fixed order. We used a single Turkish prompt, with the four offensive examples always placed before the four non-offensive ones. The wording, the language of the instruction and the order of the examples can strongly affect prompted models [8, 12, 13]. Ablation B tests instruction language but not example order.")

- #text("Score resolution. The v2 scores compute the option logits in 32-bit precision and sum the bare and space-prefixed surface forms, which removes the extreme collapse of v1 (Table IX). The normalising constant still comes from the model's output logits, and Gemma-2-9B retains an option mass of 0.80, so some probability remains outside the two scored forms. We report the option mass as a diagnostic.")

- #text("Threshold selection. BERTurk-750 uses a 5-fold CV threshold inside its 750 labels; XLM-R-base and every BERTurk budget except 750 use a fixed 0.5 threshold. The LLMs use a threshold on 742 labels. The 750-label comparison is therefore threshold-matched; the learning-curve comparison at larger budgets is not, and a CV threshold there could change the exact break-even point.")

- #text("Prompt scaffolding differs between model families. All models receive the same user message, but the Qwen3 runs also receive a Turkish system message with the task and short label definitions (Appendix A), because without it Qwen3 begins its answer with Markdown emphasis and almost no probability reaches the answer letters. The Gemma runs have no system message and never see the label definitions. This choice was fixed before the test set was used, but the two families are not compared under an identical prompt, and the extra definitions may help or hurt Qwen3.")

- #text("Threshold transfer. The threshold is chosen on 742 tweets from the training data. It may not work as well on data with a different share of offensive tweets.")

- #text("Possible data contamination. We ran a generation-based check on the first 100 test tweets (Section VI-J). It found no verbatim test tweets, but it cannot prove that the models did not see OffensEval-TR during pretraining.")

- #text("Subjective labels. Whether a tweet is offensive is partly a matter of opinion. In our error analysis, 15% of the errors were wrong or ambiguous labels, and the analysis was done by a single annotator.")

#heading(level: 1, numbering: none)[Ethics Statement]

#text("OffensEval-TR contains offensive language directed at individuals and groups. We do not redistribute the full corpus, and we keep quoted examples short. Automatic detection of offensive language makes two kinds of errors with real consequences. False positives can remove legitimate speech; in our analysis, political criticism was the most frequent type of false positive. False negatives leave harmful content online. Systems like ours should therefore support human moderators rather than replace them, and they should be checked for bias before they are used. We used all LLMs under their licences: Qwen3 and Gemma 4 are released under the Apache 2.0 licence, and Gemma 2 under its own terms with gated access.")

#heading(level: 1, numbering: none)[Reproducibility Statement]

#text("We release our code, the data split, the data hash, the label subsets, the archived v2 calibration, development and frozen-test scores and predictions, the v3 scoring-ablation run files, and the run metadata (threshold, calibration and development F1, option mass), together with scripts that run the main experiments and regenerate the summary tables from the saved predictions, at https://github.com/paysis/offenseval-tr-midproject. Appendix B lists all hyperparameters. Section V-A reports the compute used and explains the number of runs per system (10 for fine-tuning with up to 2,000 labels, 3 otherwise), which was limited by our compute budget; with more compute, the same scripts can be run with more seeds.")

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
