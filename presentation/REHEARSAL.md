# Team 10 rehearsal

Present from [Team10_Final.pdf](output/Team10_Final.pdf). Start the clock on slide 1, stop on slide 14 and keep the appendix closed during the talk. The 15-minute hard stop is followed by three minutes for questions. Use the cues below to rehearse in your own words.

## Suggested speaking order

The times below come from the slowest synthetic run, before the examples on slides 3 and 13 were revised. Vesile presents the encoder comparison and Gürkan presents both prompting comparisons. The other assignments are suggestions. If you swap speakers, agree on the handoffs on slides 3, 6, 9, 11 and 12.

| Start | Slide | Speaker | Cue |
|---|---|---|---|
| 0:00 | 1 | Mert | Ask the question and give the negative result. |
| 0:49 | 2 | Mert | Explain why accuracy can hide every missed offense. |
| 1:38 | 3 | Mert | Show the sunglasses example and explain the frozen split. |
| 3:10 | 4 | Utku | Compare classifiers trained on identical subsets. |
| 3:55 | 5 | Utku | Account for all 750 labels on both sides. |
| 4:42 | 6 | Utku | Explain how we defined an improvement. |
| 5:36 | 7 | Vesile | Show the baseline gain and why BERTurk met the rule only against Qwen. |
| 6:34 | 8 | Vesile | Explain what changes when runs are resampled. |
| 7:30 | 9 | Vesile | Compare checkpoints with the threshold fixed. |
| 8:41 | 10 | Gürkan | Explain why 178 changed predictions made little net difference. |
| 9:54 | 11 | Gürkan | Show the effect of calibration on Gemma. |
| 11:10 | 12 | Mert | Compare the errors BERTurk corrected with those it introduced. |
| 12:06 | 13 | Utku | Return to the sunglasses example and discuss a false positive. |
| 13:00 | 14 | Utku | Answer “No” and explain the limits and next experiment. |
| 13:55 | End | All | Invite questions. Leave slide 14 visible. |

## If the clock runs late

- If slide 8 starts after 7:15, save the interval endpoints for questions. Say “When we also resampled runs, the advantage over Qwen held. The Gemma comparison stayed inconclusive. We only had three prompt runs per model.”
- If slide 12 starts after 12:00, give the totals. “BERTurk corrected 207 baseline errors and introduced 92 others. Most of the gain came from identifying more offensive tweets. We sampled 36 mistakes at random. Utku will show two examples.” On slide 13, contrast the sunglasses and tears examples and skip the category totals.
- At 14:00, move to slide 14. “No. BERTurk outperformed the baseline and Qwen. The Gemma comparison was inconclusive. Calibration changed which model led. We tested one benchmark and only three prompt runs per model. Next we’d vary example order and subsets, test recent tweets and ask two reviewers to check disputed labels. Thank you. We welcome your questions.”

## Timing method

On 21 December 2026, eSpeak NG read the English notes for slides 1–14. The audio included eight seconds at each of five speaker changes and three seconds at eight other transitions, 64 seconds total. Measured durations at the 105, 115 and 125 words-per-minute settings were 13:55, 12:48 and 11:50. Numbers and abbreviations affect spoken length. These are synthetic timings. Run the talk together once to check names, pronunciation, handoffs and time spent pointing at tables.

## Questions any member should be ready to answer

- **Why count 750 labels for an eight-example prompt?** The other 742 labels set the threshold. The test set supplied no calibration labels.
- **Does the Gemma result show a tie?** The interval includes zero. We cannot establish a winner or claim equivalence.
- **Why inspect development errors?** We could examine examples without using test errors to tune the system. The 36 examples come from one run and may not represent other runs.
- **Did the threshold comparison change the main result?** It reused saved scores after evaluation. The original calibrated predictions and decision rule stayed fixed.
