# Error analysis

TF-IDF + logistic regression trained on 30,000 tweets makes **275 dev errors**:
166 false “offensive” alarms and 109 missed offensive tweets. We audited 30
errors per direction (seed 42, 60 total); counts below are counts in that audit.
The full 275 errors are in `results/errors/dev_errors.tsv`, the audit in
`results/errors/audit.json`.

## False alarms (166 total; 30 audited)

| Category | n | Tweet ID |
|---|---:|---|
| No insult / spurious cue | 9 | 12420 |
| Political or religious criticism | 10 | 35124 |
| Sports criticism or banter | 5 | 13105 |
| Personal criticism not judged offensive | 3 | 22409 |
| Sarcasm or irony | 1 | 28737 |
| Label noise or genuinely ambiguous | 2 | 33218 |

## Misses (109 total; 30 audited)

| Category | n | Tweet ID |
|---|---:|---|
| Implicit insult, no profanity | 8 | 43325 |
| Masked or abbreviated profanity | 5 | 15069 |
| Veiled threat or violence | 3 | 35789 |
| Political or religious insult | 4 | 25929 |
| Institutional or sports criticism | 3 | 20333 |
| Label noise or not offensive | 7 | 10001 |

The reviewer questioned 9 of the 60 labels. This sample cannot establish an
upper bound on classification accuracy. Implicit insults were the most common
miss, followed by questionable labels and masked profanity.

## Separate BERTurk sample in the presentation

Slides 12 and 13 use the first matched 750-label run. BERTurk made 235
development errors and TF-IDF made 350. They shared 143. The slides group
36 randomly sampled BERTurk errors (20 false alarms and 16 misses).

We sampled the errors with seed 42. An AI assistant proposed one category
per tweet (see [the disclosure](TEAM.md#ai-disclosure)). These categories
reflect one interpretation of each tweet.

| Category | n |
|---|---:|
| False alarm · politics or religion | 12 |
| False alarm · criticism | 5 |
| False alarm · emotion or death | 3 |
| Miss · personal remark | 7 |
| Miss · politics or identity | 5 |
| Miss · explicit or masked abuse | 3 |
| Miss · ambiguous story | 1 |

The IDs, gold labels, BERTurk scores and categories are in
`results/errors/berturk750_run1_sample36.csv`. `presentation/check_results.py`
redraws the sample from the official data and checks it against that file.
On the same run, TF-IDF trained on the same 750 tweets also missed 12 of the
16 missed offenses and raised 7 of the 20 false alarms.
