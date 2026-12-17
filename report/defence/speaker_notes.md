# Speaker notes: EEG_Visual_Decoding_Defence.pdf

One file: slides 1–10 for the talk (about 7 minutes, roughly 40 seconds each), slide 11 "Thank you! Any
questions?", then a clickable Q&A index and Q&A 1–22. Q&A 21 and 22 are the timing slide and the headset slide
that used to be in the talk. These notes are ready to paste into the presenter notes.

## Slide 8: Averaging trials raised accuracy but slowed decisions

**If asked: "How many training people would it take to reach 75% or 90%?"**

Short answer: more training people alone will not get us there. The route to high accuracy is averaging
more trials per decision, which is what this slide shows.

- Our forecast uses the measured points for 2 to 9 training people: validation Top-1, one trial, 300 labels.
  - If the trend continues, it adds about 2 points per doubling. Then 20% needs about 220 people
    (2,100 lab hours) and 30% needs about 7,400 people. 75% would need about 5 × 10^10 people, more than
    exist.
  - If it levels off, it tops out near 11.7% and never reaches either target.
- The accuracy comes from averaging trials (this slide; bars by condition in Q&A 22).
  - A new user with 80 trials averaged reaches 50.67%, against 9.51% with one trial.
  - A known user with 80 trials reaches 60.70%.
  - On the consumer headset, 80 trials give 10.15% (one trial: 1.49%).
  - Even the known user stays below 75% when each query is scored on its own. Offline scoring of all
    200 queries together gives 75.30% (Q&A 2), but a live system cannot do that.
- Other routes: fewer candidates than 200, or a cleaner signal. The lab cap gives 9.51% and the consumer
  headset 1.49%, with the same 300 labels.

One sentence if time is short: "Far more people than exist, if we only add training data. Averaging more
trials is what raises accuracy, from 9.5% with one trial to about 50% with 80."

## Slide 10: Next, we would predict and refine each person's adapter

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

**If asked where more training data would come from:** labels need not be recorded by hand. Whenever the
visual input is recorded (a screen capture, or a scene camera with eye tracking), image features and a
vision-language model's labels can be computed offline for what the person looked at. That turns
naturalistic recordings, such as movie watching or everyday viewing, into training data. The open
problems are timing (when each fixation starts) and eye-movement artifacts in the EEG.

## Details moved off the slides (for questions)

- **Slide 2:** EEG was recorded at 1,000 Hz, filtered at 0.1–100 Hz by the recording system and
  resampled to 250 Hz. We used 0–996 ms after image onset: 63 channels × 250 samples. Each test image is
  a different concept, and a Top-1 hit means the correct image ranks first among 200.
- **Slide 3:** the training recipe also used each image once per batch and a cosine learning-rate
  schedule. Joint training ran up to 20 epochs, then each person's copy was fine-tuned for up to 8.
- **Slide 4:** block −4 gives one vector per image: we averaged the 1,280-dimensional patch vectors and
  normalized the result.
- **Slide 6:** the hypernetwork is trained across people, so a new person needs no manual tuning. Data
  counts alone explain 76% of its gain over one shared setting; the person's EEG statistics add 0.17
  points. Each training person is embedded by an encoder that never saw them.
- **Slide 7:** with the same trained model, the per-person ridge correction alone raised Top-1 from 8.96%
  to 9.51% and
  helped nine of ten users. Both settings use 4,000 unlabeled trials; the second adds 300 labeled trials.
- **Slide 8:** at five images per second with no breaks, the bit rate is 84 bits per minute with one
  trial, 75 with five and 11 with 80. This assumes no pauses or processing delay, so treat it as an upper
  bound.
- **Q&A 22 (headset):** with 300 labels, lab EEG gives 9.51% (one trial) and 50.67% (80 trials); the consumer
  headset gives 1.49% and 10.15%. Without any alignment the headset reached 0.77% and 3.02%.
- **Slide 9:** the main test used 4,000 unlabeled and 300 labeled trials. On shared H100 GPUs, training
  took about 13 minutes per fold for the baseline and 32 minutes for our final model. Lab time excludes cap
  setup.
- **Slide 10:** the evidence for the proposal:
  - 93.5% of the variation in a person's average EEG embedding is between people, 0.05% between days;
  - predicting 11 settings worked with nine people, while a full 63×63 adapter lost 2.2–2.8 points;
  - label-free corrections already helped (recentering +0.41 for new users, the hub correction +11.75 for
    known users);
  - Top-1 rose about 2 points per doubling of training people.
- **Slide 4:** the block −4 run also dropped the text loss, so the 6.45 points combine both changes.

## Two corrections with different names

- **Hub correction (known users, slides 3 and 5, +11.75):** some images sit close to almost every EEG
  embedding and win too often. Before testing, each gallery image gets a hub score: its mean similarity to
  its 50 nearest training EEG embeddings. At test time that score is subtracted from the image's
  similarity to the query. It uses no test labels and ranks each query on its own. Scoring all 200 test
  queries together (offline only) reaches 75.30% (Q&A 2).
- **Per-person ridge correction (new users, slides 6 and 7, 8.96% → 9.51%):** a closed-form ridge map
  corrects the person's EEG embedding toward each of the five targets, and its weighted scores are added to
  the input adapter's score. It corrects the embedding per person, not per image.
- **If asked whether new users get the hub correction:** not in the final model. Earlier new-user models
  used it, estimated from the person's unlabelled trials, and it added about 0.3 points. Recentering the
  person's embeddings replaced it (+0.41 with 50 unlabelled trials). Whether it still adds on top of
  recentering is untested.
