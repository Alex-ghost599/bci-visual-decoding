# Speaker notes: EEG_Visual_Decoding_Main_v2.pdf

The deck was exported from Impress, so these notes are kept here, ready to paste into the presenter notes.

## Slide 10: Single-trial accuracy was 1.49% on a consumer headset

**If asked: "How many training people would it take to reach 75% or 90%?"**

Short answer: more training people alone will not get us there. The route to high accuracy is more viewings
per decision, which is what this slide shows.

- Our forecast uses the measured points for 2 to 9 training people: validation Top-1, one viewing, 300 labels.
  - If the trend continues, it adds about 2 points per doubling. Then 20% needs about 220 people
    (2,100 lab hours) and 30% needs about 7,400 people. 75% would need about 5 × 10^10 people, more than
    exist.
  - If it levels off, it tops out near 11.7% and never reaches either target.
- The bars on this slide show where the accuracy comes from: averaging viewings.
  - A new user with 80 viewings reaches 50.67%, against 9.51% with one viewing.
  - A known user with 80 viewings reaches 60.70%.
  - Even the known user stays below 75% when each query is scored on its own. Offline scoring of all
    200 queries together gives 75.30% (Q&A 2), but a live system cannot do that.
- Other routes: fewer candidates than 200, or a cleaner signal. The lab cap gives 9.51% and the consumer
  headset 1.49%, with the same 300 labels.

One sentence if time is short: "Far more people than exist, if we only add training data. Averaging more
viewings is what raises accuracy, from 9.5% with one viewing to about 50% with 80."
