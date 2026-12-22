# Error analysis

TF-IDF + logistic regression trained on 30,000 tweets makes **275 dev errors**:
166 false positives and 109 false negatives. We audited 30
errors per direction (seed 42, 60 total); counts below are counts in that audit.
The full 275 errors are in `results/errors/dev_errors.tsv`, the audit in
`results/errors/audit.json`.

## False positives (30 of 166 audited)

| Category | n | Tweet ID |
|---|---:|---|
| No insult / spurious cue | 9 | 12420 |
| Political or religious criticism | 10 | 35124 |
| Sports criticism or banter | 5 | 13105 |
| Personal criticism not judged offensive | 3 | 22409 |
| Sarcasm or irony | 1 | 28737 |
| Label noise or genuinely ambiguous | 2 | 33218 |

## False negatives (30 of 109 audited)

| Category | n | Tweet ID |
|---|---:|---|
| Implicit insult, no profanity | 8 | 43325 |
| Masked or abbreviated profanity | 5 | 15069 |
| Veiled threat or violence | 3 | 35789 |
| Political or religious insult | 4 | 25929 |
| Institutional or sports criticism | 3 | 20333 |
| Label noise or not offensive | 7 | 10001 |

The reviewer questioned 9 of the 60 labels. This sample cannot establish an
upper bound on classification accuracy. Among false negatives, implicit insults
were most common, followed by questionable labels and masked profanity.

## Separate BERTurk sample in the presentation

Slides 12 and 13 use the first matched 750-label run. BERTurk made 235
development errors and TF-IDF made 350. They shared 143. The slides group
36 randomly sampled BERTurk errors (20 false positives and 16 false negatives).

We sampled the errors with seed 42. An AI assistant proposed one category
per tweet (see [the disclosure](TEAM.md#ai-disclosure)). These categories
reflect one interpretation of each tweet.

| Category | n |
|---|---:|
| False positive · politics or religion | 12 |
| False positive · criticism | 5 |
| False positive · emotion or death | 3 |
| False negative · personal remark | 7 |
| False negative · politics or identity | 5 |
| False negative · explicit or masked abuse | 3 |
| False negative · ambiguous story | 1 |

The IDs, gold labels, BERTurk scores and categories are in
`results/errors/berturk750_run1_sample36.csv`. `presentation/check_results.py`
redraws the sample from the official data and checks it against that file.
In this sample, TF-IDF shared 12 of BERTurk’s 16 false negatives and 7 of
its 20 false positives.
