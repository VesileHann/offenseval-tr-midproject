# Citation review · 1 January 2027

The numbers follow the rebuilt IEEE Access PDF. I checked the 23 original records and added the corpus release page as reference 16. The links below identify the publication record or author copy used to check each claim. The review covers the relevant passages and abstracts, not a replication of the cited studies.

| Ref. | Source | What the source supports |
|---|---|---|
| 1 | [Zampieri et al., 2019](https://aclanthology.org/N19-1144/) | OLID and its offensive language annotation scheme. |
| 2 | [Zampieri et al., 2020](https://aclanthology.org/2020.semeval-1.188/) | The Turkish track uses the OLID scheme. The shared task reports 31,756 training and 3,528 test tweets. The project created its own development split. |
| 3 | [Çöltekin, 2020](https://aclanthology.org/2020.lrec-1.758/) | Corpus collection, annotation and prevalence. The paper does not establish a standard BERTurk training budget. |
| 4 | [Schweter, 2020](https://doi.org/10.5281/zenodo.3770924) | Original BERTurk release. The project uses the [cased checkpoint](https://huggingface.co/dbmdz/bert-base-turkish-cased). |
| 5 | [Edwards and Camacho-Collados, 2024](https://aclanthology.org/2024.lrec-main.879/) | Comparison of fine-tuning with zero- and few-shot prompting on 16 datasets. |
| 6 | [Bucher and Martini, 2024](https://arxiv.org/abs/2406.08660) | Comparison with zero-shot generative models. The present paper uses calibrated few-shot models. |
| 7 | [Ghorbanpour et al., 2025](https://aclanthology.org/2025.woah-1.39/) | Results differ between real-world hate speech datasets and functional tests. |
| 8 | [Zhao et al., 2021](https://proceedings.mlr.press/v139/zhao21c.html) | Majority-label and recency effects, and contextual calibration. |
| 9 | [Fei et al., 2023](https://aclanthology.org/2023.acl-long.783/) | Domain-label bias and domain-context calibration. |
| 10 | [Zhou et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/003e438cf04e3caf0a5c908495e484fe-Abstract-Conference.html) | Batch calibration has a zero-shot form and a labelled extension. The paper now specifies the former. |
| 11 | [Zampieri et al., 2023](https://doi.org/10.1017/S1351324923000517) | Table 8 compares zero-shot models with leading systems on the English OffensEval 2020 test set. |
| 12 | [Najafi and Varol, 2024](https://doi.org/10.1016/j.eswa.2024.124737) | The [author manuscript](https://arxiv.org/abs/2311.18063) covers sentiment and hate speech classification. The published record gives volume 255, article 124737. |
| 13 | [Şeker et al., 2025](https://aclanthology.org/2025.findings-emnlp.1393/) | BERTurk led the tested models on Turkish span detection. The paper distinguishes that task from tweet classification. |
| 14 | [Pecher et al., 2025](https://aclanthology.org/2025.emnlp-main.9/) | The number of labels needed for comparable performance depends on task and dataset. |
| 15 | [Zhang et al., 2024](https://aclanthology.org/2024.acl-long.652/) | Excessive sensitivity in implicit hate speech detection. |
| 16 | [Turkish Offensive Tweet Corpus](https://coltekin.github.io/offensive-turkish/) | The release page links the shared-task archive and applies CC BY 2.0 to annotations. |
| 17 | [Wolf et al., 2020](https://aclanthology.org/2020.emnlp-demos.6/) | Transformers software. Hyperparameters belong to the present study. |
| 18 | [Qwen Team, 2025](https://arxiv.org/abs/2505.09388) | Qwen3 family, including [8B](https://huggingface.co/Qwen/Qwen3-8B) and [14B](https://huggingface.co/Qwen/Qwen3-14B). The PDF credits Qwen Team. |
| 19 | [Gemma Team, 2024](https://arxiv.org/abs/2408.00118) | Gemma 2 family and [9B instruction-tuned checkpoint](https://huggingface.co/google/gemma-2-9b-it). |
| 20 | [Gemma Team, 2026](https://arxiv.org/abs/2607.02770) | Gemma 4 includes the [12B](https://huggingface.co/google/gemma-4-12B-it) and [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) variants. |
| 21 | [Dettmers et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html) | NF4 and double quantisation. The project uses them for inference. |
| 22 | [Koehn, 2004](https://aclanthology.org/W04-3250/) | Section 6 describes paired bootstrap resampling. |
| 23 | [Dror et al., 2018](https://aclanthology.org/P18-1128/) | Significance testing in NLP, including paired bootstrap. The project chose its own 0.020 margin, seed and resample count. |
| 24 | [Conneau et al., 2020](https://aclanthology.org/2020.acl-main.747/) | Multilingual XLM-R and the [base checkpoint](https://huggingface.co/FacebookAI/xlm-roberta-base). |

## Public reproducibility

The [public test summary](https://github.com/paysis/offenseval-tr-midproject/blob/main/results/test_summary.json) matched the local file byte for byte. The public [evaluation script](https://github.com/paysis/offenseval-tr-midproject/blob/main/scripts/evaluate_test.py) covers the neural systems. At review time, the public main branch lacked the local script that also refits TF-IDF and prints the entire table. The availability statement now describes the public script's scope.
