# Word decoding from Auto-AVSR phone heads, 2026-11-02

Phase 3 of the [training plan](../FUTURE_TRAINING_PLAN.md): does the phoneme
route (visual phones → LLM decoder) beat word-first decoding once the phones
come from the [Auto-AVSR phone head](../VisualPhoneme/AUTOAVSR_PHONE_HEAD.md)?
No training; the existing decoders were run unchanged.

## Setup

- Clips: the 661-clip `test-report` half of the official LRS3 test set (4,867
  words), never used for selection.
- Phones: five-best from the two-layer transformer head (27.99% beam PER).
- Decoder: clean EOS Llama-3.2-3B adapter (`checkpoints/vallr-eos-20261010/adapter`),
  the plan's robustness baseline, with the existing fixed probability ranking.
- Comparison: Auto-AVSR joint decoding (no LM) on the same clips.
- Artifacts: `checkpoints/phase3-autoavsr-phones-20261102/`.

## Results

| System on the same 661 clips | WER |
| --- | ---: |
| Auto-AVSR words, joint CTC/attention, no LM | **25.54%** |
| Auto-AVSR words, greedy CTC | 31.70% |
| Phones → decoder, top-ranked phone candidate | 54.74% |
| Phones → decoder, fixed probability ranking | 49.83% |
| Phones → decoder, oracle of five (not deployable) | 44.61% |
| Reference phones → decoder (ceiling) | 15.33% |
| Previous VALLRITE pipeline (1,140-clip dev set) | 93.29% |

Per clip, the phoneme route beats Auto-AVSR on 47 clips, ties on 140 and
loses on 474. The top-ranked output's errors are 1,799 substitutions, 490
deletions and 375 insertions. Outputs keep WikiText-style split contractions
("I 'm"); rejoining them changes top-1 WER only from 54.74% to 53.67%.

## Interpretation

1. **The phone upgrade carries through to words:** 93% → 50% WER.
2. **The decoder is not the ceiling.** On correct phones it reaches 15.33%,
   better than Auto-AVSR's 25.54%. The phoneme route has headroom if its input
   improves or the decoder learns to handle realistic errors.
3. **The decoder amplifies phone errors.** About 28% phone error becomes
   about 50% word error. It was trained on clean phones (and earlier adapters on
   ~70%-error phones), never on errors at this level. Its outputs are fluent but
   follow wrong phones ("early" → "hearty", "mosque" → "boss").

## Next levers that keep phones central

In expected order of payoff:

1. Adapt the decoder to realistic ~28%-error phones. Training-side phone
   predictions from Auto-AVSR features are too clean (17% PER on encoder-seen
   clips), so use cross-fitting on encoder-unseen data or synthetic noise
   matched to the measured confusion profile.
2. Pass phone probabilities or a lattice rather than five fixed sequences
   (timed-input adapter groundwork exists).
3. Improve phones: longer context-head training, encoder-unseen training data
   (pretrain needs a face detector), Auto-AVSR word CTC as an auxiliary loss, or
   word-derived phone pseudo-labels (18.80% PER).

## Matched-noise decoder adaptation, 2026-11-02

`matched_phone_noise.py` measures the transformer phone head's errors on the
**test-select** half (rank-one beam output, 28.51% PER): per-phone keep,
delete and substitution distributions, insertion counts and identities, and
the per-clip error-rate spread (sampled per sentence so errors stay bursty).
It applies them to LRS3 trainval transcripts with test transcripts excluded:
9,000 noisy rows (realized 28.79% PER) and 3,000 clean rows, plus 600
validation rows. Targets are normalized lowercase words.

`train_vallr_clean.py --prepared-rows` continued the clean EOS adapter for one
epoch (3,000 updates, batch 4, learning rate 2e-5, bf16). Final validation loss
0.789. Artifacts: `checkpoints/decoder-matched-noise-20261102/`,
`datasets/decoder-training/matched-noise-20261102/`.

| Decoder, same phones | Split | Top-1 WER | Ranked WER | Oracle@5 | Reference phones |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean EOS (unchanged) | test-select | 54.62% | 50.24% | 45.58% | — |
| Matched noise | test-select | 44.06% | 40.85% | — | — |
| Clean EOS (unchanged) | test-report | 54.74% | 49.83% | 44.61% | 15.33% |
| **Matched noise (selected)** | **test-report** | **42.61%** | **40.13%** | 35.44% | **2.88%** |
| Auto-AVSR words, joint, no LM | test-report | — | 25.54% | — | — |

Selection used only test-select; test-report was evaluated once afterwards.

Caveats:

- **Domain and format are confounded with noise.** The old adapter learned
  WikiText formatting (digits, split contractions: 78 of its reference-phone
  outputs contain digits; rejoining contractions alone moves 15.33% to 13.77%).
  The new training text is LRS3-style lowercase words. A clean-only LRS3
  continuation (the plan's domain control) is needed to attribute the gain.
- Training text overlap with test-report is negligible: 3 of 380 test-report
  sentences with at least six words share any 6-gram with the training targets.
- One seed; no uncertainty interval yet.

Operational note: launched directly from a background shell, the trainer
stopped at every thermal pause, because the shell saw the guard's SIGSTOP
(exit 147) and its cleanup ended the trainer. Wrapping the command in
`timeout`, as the repository scripts do, keeps the pause transparent.

## Using phone probabilities, 2026-11-05

The decoder above sees only hard phone strings. These steps use the phone
head's frame posteriors directly; the phone interface is unchanged.

1. **Posterior rescoring** (`posterior_rescoring.py`). Each candidate sentence
   is converted to CMUdict phones (the same lookup as the training labels) and
   scored by its CTC log-likelihood under the posteriors, log P(phones(W) |
   video). Score = CTC + weights × (existing ranker score, word count, unknown
   words), fitted by grid search on test-select.
2. **Wider pool.** `export_autoavsr_phone_nbest.py --top-n 20` exports 20 phone
   paths (the first five are identical to the earlier export); paths 6–20 are
   decoded in blocks of five with the matched-noise adapter.
3. **Posterior-fused decoding** (`posterior_fused_decoding.py`). Beam search
   (beam 8, top-8 tokens) of the matched-noise decoder prompted with the top
   phone path, where each completed word updates a CTC prefix score of the
   sentence's pronunciation: score = log P_LLM + w · log P_CTC (exact sequence
   probability at end of sentence). It can produce sentences no phone path
   spelled out. Key/value cached; about 4 clips per second.
4. **Combination** (`combine_posterior_systems.py`). Per clip, pick the fused
   top sentence or the rescored 20-best winner by CTC + word and unknown-word
   terms with a margin, fitted on test-select.

Weight sweep for fused decoding (first 200 test-select clips; on the same clips
the top path scores 43.12%, the existing ranker 39.48% and 20-best rescoring
37.88%):

| CTC weight w | 0 (plain beam) | 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WER | 40.96% | **37.94%** | 38.31% | 39.54% | 42.07% | 45.53% |

Higher weights shorten outputs (1,574 → 1,447 hypothesis words against 1,621
reference words); a per-word bonus did not recover them. w = 0.1 was selected.

| System (matched-noise decoder) | test-select | test-report |
| --- | ---: | ---: |
| Existing ranker, 5 candidates (previous selected) | 40.85% | 40.13% |
| Posterior rescoring, 5 candidates | 40.03% | 38.79% |
| Posterior rescoring, 20 candidates | 38.45% | 37.46% |
| Posterior-fused decoding, w = 0.1 (one decode) | 39.45% | 38.09% |
| **Combined** | 38.01% | **36.78%** |
| Oracle of 20 candidates (not deployable) | 32.55% | 30.78% |
| Auto-AVSR words, joint, no LM | — | 25.54% |

Test-report was evaluated once with every weight frozen from test-select. The
gain over the previous selected system is 3.35 points (163 word errors); a
10,000-resample paired clip bootstrap gives a 95% interval of 2.4–4.3 points
with no resample showing no gain. Clips, not speakers, are resampled; single
seed of the decoder and phone head. Artifacts:
`checkpoints/posterior-rescoring-20261105/`, `checkpoints/posterior-fused-20261105/`.

Fused decoding prompts the decoder with only the top phone path; the remaining
gap to the oracle suggests the next steps are a decoder trained to read
posteriors (soft or multi-path input) and better phones.

## Head C through the posterior pipeline, 2026-11-06

The same pipeline (20 paths decoded with the matched-noise adapter, posterior
rescoring, fused decoding at the previously selected w = 0.1, combination) was
rerun with the masked phone head C (26.43% beam PER, against 27.99%). All
weights were refitted on test-select. Artifacts: `checkpoints/posterior-headC-20261106/`.

| System | Old head, select | Old head, report | Head C, select | Head C, report |
| --- | ---: | ---: | ---: | ---: |
| Existing ranker, 5 candidates | 40.85% | 40.13% | 38.51% | 38.46% |
| Posterior rescoring, 20 candidates | 38.45% | 37.46% | 36.81% | 36.63% |
| Fused decoding, w = 0.1 | 39.45% | 38.09% | 36.99% | 37.00% |
| Combined | 38.01% | **36.78%** | **36.47%** | 36.88% |
| Oracle of 20 candidates | 32.55% | 30.78% | 30.50% | 29.16% |

Head C improves every component and wins on test-select, so by the selection
rule it is the selected pipeline. On test-report its combined result is a tie
with the old head's: 36.88% vs 36.78%, 152 clips better, 155 worse, paired
bootstrap 95% interval for the difference −1.3 to +1.0 points. The combination
rule fitted on test-select did not transfer for head C (20-candidate rescoring
alone gives 36.63%). The decoder was adapted to the old head's error profile
(28.5% PER); it was not re-adapted to head C.

## General language model as a rescoring feature, 2026-11-26

`lm_sentence_scores.py` scores every distinct candidate sentence of the head C
20-path pipeline (`posterior-headC-20261106`) with Qwen3.5-9B-Base (bf16,
summed token log probability after a newline; 85 s on the 5090).
`posterior_rescoring.py --lm-scores` adds it as an `lm` feature (grid 0-1.0)
next to the CTC fit, ranker, word count and unknown-word terms; weights are
refitted on test-select and applied once to test-report.
`checkpoints/lm-rescoring-20261126/`. A memorization probe found no sign
that the model recalls LRS3 test sentences ([MEMORIZATION_PROBE.md](MEMORIZATION_PROBE.md)).

| 20-candidate rescoring | test-select | test-report |
| --- | ---: | ---: |
| Without LM (previous best) | 36.81% | 36.63% |
| **With Qwen3.5-9B-Base score** | **35.41%** | **35.24%** |
| Oracle of the 20 candidates | 30.50% | 29.16% |

Fitted weights: ctc 1, ranker 0.75, words -1, unknown -5, lm 1.0. Test-report
paired difference -1.40 points, 95% CI -1.95 to -0.86 (76 clips better, 22
worse): the first change since 2026-11-06 to clear noise. The LM weight sits
at the top of its grid; a wider grid fitted on test-select is untested and
would need a fresh report evaluation to confirm. Auto-AVSR words remain at
25.54% on the same clips.

## Anchored LLM corrector and wider LM grid, 2026-11-26

`llm_corrector.py generate`: Qwen3.6-35B-A3B (GGUF Q4_K_M via LM Studio,
thinking disabled, greedy) sees each clip's top five candidates, ranked by
the select-fitted rescoring, and writes one sentence. `evaluate`: the
correction replaces the chosen sentence only when its evidence score (CTC
fit + LM + word/unknown terms, same weights; no ranker score since the
decoder never produced it) beats the chosen one by a margin fitted on
test-select; "never" was allowed. The LM grid was widened to 5.0 in the same
evaluation. `checkpoints/llm-corrector-20261126/`.

| System | test-select | test-report |
| --- | ---: | ---: |
| 20-candidate rescoring + Qwen3.5-9B score (previous) | 35.41% | 35.24% |
| Same, LM grid widened to 5.0 | 35.41% | 35.24% |
| **+ anchored corrector (margin 0)** | **35.13%** | **35.01%** |

The wider grid re-selects the same weights (lm 1.0). The corrector replaced
33 select / 28 report clips; test-report -0.23 points, 95% CI -0.49 to 0.00
(13 clips better, 5 worse): consistent direction, not clearly beyond noise.
Qwen3.6 kept the top candidate on 529 clips and picked another shown
candidate on 521; 271 outputs were new sentences, mostly small repairs
("how i know we great to ideas" -> "how do we get great ideas"). The prompt
asked for no punctuation, which stripped apostrophes in 22 outputs ("dont"),
making them unknown words that the evidence score penalizes.

## Qwen3.5-9B-Base decoder, 2026-11-26

`train_vallr_clean.py --model Qwen/Qwen3.5-9B-Base` trains a fresh LoRA (rank
16, attention, linear-attention and MLP projections) in one stage: the 3B's
three-stage recipe (WikiText, EOS, matched noise) would take over 10 hours at
9B. Rows: `matched_phone_noise.py` with **head C's** test-select error profile
(26.7% PER; the 3B decoder was adapted to the older head's 28.5%), 18,000
noisy + 6,000 clean trainval transcripts, test transcripts excluded
(`datasets/decoder-training/matched-noise-headC-20261126`). One epoch, lr
2e-4, batch 4, bf16: 6,000 steps in 3 h 13 min (frequent thermal pauses),
mean training loss 0.95. The evaluators now read the base model from the
adapter's config. Same 20 head C paths, same ranker, Qwen3.5-9B-Base
sentence score, rescoring refitted on test-select, test-report once.
`checkpoints/decoder-qwen9b-headC-20261126{,-pipeline}/`.

| WER | 3B decoder, select | 3B, report | **9B decoder, select** | **9B, report** |
| --- | ---: | ---: | ---: | ---: |
| Top phone path, decoded | 40.47% | 41.13% | 38.35% | 38.32% |
| Existing ranker, 20 candidates | 37.55% | 38.01% | 35.73% | 35.67% |
| Rescoring + LM score | 35.41% | 35.24% | **33.79%** | **33.66%** |
| Oracle of 20 candidates | 30.50% | 29.16% | 28.44% | 27.14% |

Test-report vs the 3B + LM system: -1.58 points, 95% CI -2.45 to -0.72
(116 clips better, 71 worse). Every stage improves by ~2 points, including
the oracle, so the 9B writes better candidates, not only better-ranked ones.
No generation hit the token cap. Two things changed at once (model size and
head C-matched noise); retraining the 3B on the new rows would separate them.
Auto-AVSR words: 25.54% on the same clips.

## Second 9B epoch, 2026-11-27

Continued the 9B adapter for one more epoch on freshly noised rows (head C
matched noise, seed 2, `...-seed2-20261127`), lr 1e-4, 6,000 steps in 3 h 18
min; training loss stayed in epoch 1's range (~0.85). Same pipeline.
`checkpoints/decoder-qwen9b-headC-ep2-20261127{,-pipeline}/`.

| WER | Epoch 1, select | Epoch 1, report | Epoch 2, select | Epoch 2, report |
| --- | ---: | ---: | ---: | ---: |
| Top phone path, decoded | 38.35% | 38.32% | 38.19% | 38.03% |
| Existing ranker, 20 candidates | 35.73% | 35.67% | 35.75% | 35.38% |
| Rescoring + LM score | 33.79% | 33.66% | 34.27% | 33.63% |
| Oracle of 20 candidates | 28.44% | 27.14% | 28.30% | 27.10% |

Test-report vs epoch 1: -0.02 points, 95% CI -0.64 to +0.60 (59 clips
better, 65 worse); test-select is 0.48 worse. A tie: more decoder epochs on
the same kind of noise don't help. Epoch 1 stays the reference system.

## How many phone paths, 2026-11-28

Oracle phone error rate (best of the first N beam paths against the
reference phones), head C, test-select, from `VisualPhoneme/phone_path_curve.py`.
The exports use beam width 64 with the top 12 phones per frame.

| Paths | 1 | 5 | 10 | 20 | 30 | 40 | 50 | 64 | 100 | 128 | 200 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Beam 64 | 26.72 | 24.37 | 23.39 | 22.64 | 22.15 | 21.78 | 21.57 | 21.37 | | | | |
| Beam 256 | 26.71 | 24.38 | 23.39 | 22.62 | 22.08 | 21.75 | 21.48 | 21.28 | 20.81 | 20.53 | 20.14 | 19.96 |

Widening the beam barely changes the first 64 paths. The gain per path decays
roughly logarithmically: 5 -> 20 paths is -1.73 PER (worth ~1.8 WER after
rescoring), 20 -> 50 is -1.1, 50 -> 256 another -1.5. No knee; the useful
count is set by decoder cost (~1.2 min per 5 paths per half on the 9B) and by
whether rescoring can pick the extra candidates. `tools/run-paths50-lm35b`
measures that for 20/30/40/50 paths.

## 50 phone paths and a 35B sentence scorer, 2026-11-28

`tools/run-paths50-lm35b`: 50 head C paths per clip (paths 1-20 identical to
the old export, so their 9B epoch-1 decodes were reused; paths 21-50 decoded
in 45 min). Every sentence (25,266) was scored by Qwen3.5-9B-Base and by
LM Studio's Qwen3.6-35B-A3B Q4_K_M GGUF through the bundled llama-server
(token-ID grammar forcing, 48 min). Rescoring was fitted on test-select for
each path count and scorer; only the winner was scored on test-report.
`checkpoints/paths50-lm35b-20261128/`.

| Test-select WER | 20 paths | 30 | 40 | 50 |
| --- | ---: | ---: | ---: | ---: |
| Rescoring + 9B score | 33.79% | 33.47% | 33.45% | 33.37% |
| Rescoring + 35B score | 33.91% | 33.55% | 33.35% | **33.33%** |
| Oracle of the candidates | 28.44% | 27.30% | 26.68% | 26.14% |

Selected: 50 paths + 35B score. Test-report **33.12%** against 33.66% for
20 paths + 9B: -0.53 points, 95% CI -1.13 to +0.06 (68 clips better, 50
worse), not significant. Each 10 extra paths lowers the oracle by ~0.6-1.1
points but the chosen WER by only ~0.1-0.3; the two scorers differ by
<= 0.1 point. Every fit put the LM weight at the grid's top (1.0); the
corrector work found a wider LM grid didn't help at 20 paths.

## Learned reranker, 2026-11-29

`CompetitiveWordDecoder/learned_reranker.py` on the 50-path candidates (19.0
distinct sentences per clip): softmax over a clip's candidates, linear or
16-unit MLP, 19 features (hand-grid evidence, both LM scores, per-word and
per-phone terms, path count, best path/decoder scores, phone-count gap and
consensus with the other candidates), trained to minimise expected word
errors. 10-fold cross-validation on test-select; the hand grid was refitted
on the same folds. CPU only, 5 min. `checkpoints/learned-reranker-20261128/`.

| CV test-select WER | L2 1e-4 | 1e-3 | 1e-2 | 1e-1 |
| --- | ---: | ---: | ---: | ---: |
| Linear | 33.57% | 33.59% | 34.55% | 35.23% |
| MLP | 38.49% | **33.43%** | 34.45% | 35.31% |
| Hand grid (5 weights) | 33.47% | | | |

Chosen: MLP, L2 1e-3, refitted on all of test-select. Test-report 33.02%:
-0.10 points vs the 50-path hand grid (CI -0.76 to +0.55, 73 better, 73
worse), -0.64 vs 20 paths + 9B (CI -1.27 to 0.00). A tie with the hand grid:
with 660 tuning clips, the extra features carry no selection signal the five
hand weights miss. The 7-point oracle gap is not reachable from these scores.

## Size or data? 3B on the 9B's training rows, 2026-11-29

The 9B decoder changed two things at once: a bigger model and new head C matched-noise rows
(`datasets/decoder-training/matched-noise-headC-20261126`, 24k rows). To separate them, Llama-3.2-3B was
continued from the VALLR end-of-answer adapter on those same rows (1 epoch, lr 2e-5, 61 min), then run through
the same 20-path pipeline with the Qwen3.5-9B sentence score (`tools/run-decoder-20paths`,
`checkpoints/decoder-3b-headC-20261129{,-pipeline}`). It also differs from the old 3B in training on 24k rows
instead of 12k.

| test-report WER | top path | decoder ranker | rescored | oracle@20 |
|---|---|---|---|---|
| old 3B + LM score | 41.13% | 38.01% | 35.24% | 29.16% |
| 3B on head C rows + LM score | 40.09% | 37.68% | **35.09%** | 28.91% |
| 9B on head C rows + LM score | 38.32% | 35.67% | 33.66% | 27.14% |

Against the old 3B the new rows give -0.14 pts (95% CI -0.70 to +0.43; better 56 clips, worse 46): about 1 pt
better before rescoring, but the LM rescoring already recovered most of it. Against the 9B the new 3B is
+1.44 pts (CI +0.58 to +2.30; better 72, worse 112). The 9B's gain came from model size, not the matched rows.
