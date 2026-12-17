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

## Slide 12: Next, we would predict and refine each person's adapter

**What to say (about 1 minute)**

- So far the hypernetwork only sets how strongly to correct: 11 numbers. The next step is to let it
  predict the correction itself. The paradigm is the same in both variants: a hypernetwork trained
  across people reads a new person's unlabeled data, predicts their adapter, and a few test-time steps
  on the calibration trials refine it. The hypernetwork is trained through those steps.
- Variant A refines the adapter's weights.
  - The adapter is structured: an electrode part and a time part (a Kronecker product), and a
    per-feature scale on the similarity side (a Hadamard product).
  - Weight space has symmetries: many weight settings give the same similarities, for example rotating
    the EEG and image embeddings together, or rescaling one low-rank factor against the other. We
    handle these by hand: a canonical form for the adapter and an optimizer that ignores them.
  - It can reach any adapter of that form, but noisy data move thousands of values.
- Variant B refines a short code of 16 to 64 numbers that a generator decodes into the adapter.
  - The generator is learned across people, so it absorbs those symmetries; we do not design for them.
  - Steps stay among adapters seen across people, which protects against noise. A Lipschitz generator
    (bounded sensitivity to the code, e.g. spectral normalization) keeps those steps stable.
  - The generator itself needs many people to learn from.
- So: with few people, A is the safer start. With thousands of users, B should adapt with fewer and
  more stable steps. That is also why we would first develop it in fields with many users.

**If asked why this should beat what we have:** our hypernetwork's person-specific part added only
0.17 points with nine people. A predicted adapter gives it more to say about each person. The first
EEG test is cheap: fit a structured adapter with full labels on our ten people. If even that gains
nothing, the idea has no room here.

**If asked where to start:** personalization is the same problem in better-studied fields with far more
users: per-user adapters for image generation, personalized language models, and cold-start users in
recommender systems. We would show the method works there first, then bring it to EEG.
