# Phone heads on the frozen Auto-AVSR encoder, 2026-11-02

Phase 2 of the [training plan](../FUTURE_TRAINING_PLAN.md), following the
[Auto-AVSR reproduction](AUTOAVSR_REPRODUCTION.md). Approved budget: 2 GPU
hours; about 25 minutes used, including all evaluation.

## Data and crops

`autoavsr_crops.py` reproduces the authors' `video_process.py` crop (landmark
interpolation, 12-frame smoothing, similarity alignment to the 20-words mean
face on eight stable points, 96×96 mouth patch). The mean face is vendored at
`assets/autoavsr_20words_mean_face.npy` (Apache 2.0, mpc001/auto_avsr). The
repository's landmark loader reorders points, so the crop module reads the
original order directly.

- Trainval: 31,957 of 31,982 clips cropped in 87 s (25 have no detected
  landmarks in the supplied files). Manifests: `datasets/lrs3/manifests/autoavsr/`.
- Pretrain (975k chunks) has no supplied landmarks and is not cropped yet.
- Crop check: Auto-AVSR on the 1,200 validation clips (which it trained on)
  reaches 8.99% WER (joint) / 16.57% (greedy), as expected for correct crops.
- The geometry matches the reference face (eyes just above the crop, mouth
  45 px wide). The stored third-party **test** crops look ~15% more zoomed in
  and shifted down, so test inputs differ slightly from training inputs.

## Protocol

Encoder features are cached once (`cache_autoavsr_features.py`, float16,
2.6M training frames, 2 minutes). Heads are trained on 30,757 trainval clips
with CTC over 39 phones + blank, two learned emissions per frame.

Auto-AVSR trained on all of trainval, so the official test set is split in
manifest order: the first 660 clips select checkpoints, the last 661 report
once. Validation is the old 1,140-clip development subset (44,586 phones,
identical to earlier results) but the encoder has seen it, so it is optimistic.

## Results

| System | Test-report greedy PER | Test-report beam PER | Oracle PER@5 | Dev 1,140 beam PER* |
| --- | ---: | ---: | ---: | ---: |
| Previous best visual model (context head, no phone LM) | — | — | — | 70.82% |
| Linear head, lr 1e-3, step 10k | 44.73% | 41.56% | 38.50% | 35.55% |
| Linear head, lr 3e-3, step 9k | 43.46% | 40.34% | 37.45% | 33.95% |
| 2-layer transformer head, lr 1e-3, step 10k | 28.48% | **27.99%** | 25.49% | 17.31% |
| Auto-AVSR words (joint, no LM) → CMUdict phones | — | **18.80%** | — | — |
| Auto-AVSR words (greedy CTC) → CMUdict phones | — | 24.66% | — | — |

\* Seen by the encoder during its training; not a held-out number.
Beam: width 64, token top-k 12, no phone LM. Single seed per configuration.

Artifacts: `checkpoints/autoavsr-phone-head-lr{1e-3,3e-3}-20261102/`,
`checkpoints/autoavsr-phone-context2-20261102/` (config, curves, best/last
heads, N-best phone hypotheses in the word-decoder format).

## Findings

1. **The encoder is the fix the plan predicted.** Even a linear head cuts phone
   error roughly in half relative to every visual model trained in this
   repository.
2. **Context matters for phones.** Two transformer layers on frozen features
   reduce held-out beam PER from 40.3% to 28.0%, and the curve was still
   improving at 10k steps.
3. **Word-first decoding gives better phones than phone-first decoding.**
   Converting Auto-AVSR's own word output to phones gives 18.8% PER on the same
   clips, nine points better than the best phone head. The phoneme bottleneck
   that VALLRITE is built around currently costs accuracy rather than adding it.
4. **Heads trained on encoder-seen clips generalize worse.** The transformer
   head's dev/test gap (17.3% vs 28.0%) is far larger than the linear head's.
   Training features come from clips the encoder memorized, so they are cleaner
   than test features; the head learns to rely on that. Data the encoder never
   saw (for example cropped pretrain clips, or other corpora) would be better
   training material.

## Decision needed before more training

The remaining budget should go to whichever direction the project wants:

- **Keep the phone interface** (VPA thesis): train the context head longer and
  on encoder-unseen data, then rerun the word decoder on its N-best phones.
- **Use Auto-AVSR's word hypotheses directly**, and apply the Llama/Qwen work as
  an N-best reranker or language model over them. This starts at 26.35% WER.
- **Combine**: feed both word hypotheses and phone posteriors to the decoder.

## Larger and masked heads, 2026-11-06

The phone interface was kept. Same cached frozen features, selection on
test-select greedy PER, test-report evaluated once per run. New trainer options:
`--hidden`, `--input-dropout`, and `--time-masks` / `--time-mask-width`, which
zero random spans of encoder frames during training (each span at most a fifth
of the clip), aimed at finding 4 (training features are cleaner than test ones).

| Head | Steps (selected) | test-select greedy | test-report greedy | test-report beam | Oracle@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous: 2 layers × 256 | 10,000 | 29.02% | 28.48% | 27.99% | 25.49% |
| A: same, longer | 18,000 / 20,000 | 28.74% | 28.41% | 28.14% | 25.65% |
| B: 4 layers × 512 | 16,000 / 20,000 | 27.80% | 27.38% | 27.38% | 24.74% |
| **C: B + 2 masks ≤ 10 frames, input dropout 0.3** | 18,000 / 20,000 | **26.90%** | **26.58%** | **26.43%** | **24.03%** |
| D: B + 4 masks ≤ 15 frames, input dropout 0.4, 30k planned | 8,000 (stopped at 9,437) | 29.88% | — | — | — |

Longer training alone does not help; width helps a little and masking most
(−1.56 beam PER points over the previous head). D was behind C's curve and was
stopped early to stay within the session budget; it is incomplete, not a
negative result. C is the selected head
(`checkpoints/autoavsr-phone-C-masked-20261106/best.pt`). Single seed.

End-to-end, C's phones did not lower held-out WER; see "Head C through the
posterior pipeline" in the [decoding record](../CompetitiveWordDecoder/AUTOAVSR_PHONE_DECODING.md).

## Stress-marked vowels, 2026-11-26

`train_autoavsr_phone_head.py --stress` splits each vowel by CMUdict lexical
stress (0/1/2): 24 consonants + 15 × 3 vowels = 69 phones. Collapsed, the
stressed labels equal the cached phone labels on every clip. Head C's exact
recipe (4 × 512, masks, input dropout 0.3, 20k steps, seed 20261102);
`checkpoints/autoavsr-phone-C-stress-20261126/`. (English has no lexical
tone, and pitch is not visible, so only stress was tested.)

| Head | test-select greedy PER, stress ignored | test-report greedy, stress ignored | test-report beam (own classes) |
| --- | ---: | ---: | ---: |
| C (39 phones) | **26.90%** | **26.58%** | **26.43%** |
| C + stress (69 phones) | 27.01% | 26.74% | 27.11% (with stress) |

On test-select vowels whose identity was recognised (5,139), stress is right
98.1% of the time, against 79.5% for each vowel's most common stress. But a
text-only lookup on ±2 neighbouring phones (no video) already gets 93.9%:
stress is mostly implied by the phone sequence (the word), not seen on the
lips. Extra classes cost ~0.1-0.2 PER points and give the decoder little it
cannot infer from the phones themselves, so the decoder was not retrained.

## Phone pieces (word-piece method on phones), 2026-11-26

`--phone-pieces N` learns N byte-pair merges over each word's phones (pieces
never cross words) and trains CTC on the resulting units; outputs expand back
to phones for scoring. 500 merges give 539 units, about 2.2 phones per unit
(`AH_N`, `DH_AH`, `IH_NG`, ... `B_EH_T_ER`); expanded targets equal the cached
phones on every clip. Head C's recipe, 20k steps, 17 min.
`checkpoints/autoavsr-phone-C-pieces500-20261126/` (hypotheses are in piece
units).

| Head | test-select greedy phone PER | test-report greedy phone PER |
| --- | ---: | ---: |
| C (39 phones) | **26.90%** | **26.58%** |
| C, 500 phone pieces | 28.52% | 27.50% |

Pieces are 1-1.6 points worse at every evaluation (step 12k: 29.56% vs
27.47%). Each piece has far fewer training examples than a phone, and the
blank rate rises to 90% (fewer, longer units per clip). Word pieces help
Auto-AVSR through its autoregressive decoder and lexicon, not through a
bigger CTC inventory; a CTC head over pieces does not get that benefit.

## Blank penalty for head C, 2026-11-26

Head C deletes ~3.7 phones per insertion, so `blank_penalty_sweep.py`
subtracts `b` from the blank log probability at decode time (no training).
`checkpoints/blank-penalty-headC-20261126/`.

| b (test-select) | Greedy PER | Substitutions | Deletions | Insertions |
| ---: | ---: | ---: | ---: | ---: |
| -0.50 | 26.96% | 2,468 | 1,868 | 302 |
| 0 | **26.90%** | 2,648 | 1,557 | 423 |
| +0.25 | 27.00% | 2,757 | 1,406 | 483 |
| +1.00 | 27.54% | 2,942 | 1,041 | 756 |
| +2.00 | 30.03% | 3,165 | 624 | 1,378 |

Beam (width 64) on test-select: 26.72% at b=0, 26.80% at 0.25, 26.96% at 0.5,
so b=0 is selected and test-report is unchanged (26.43% beam). PER is flat
within ±0.1 point for b in [-0.25, +0.25]: the head is already at its best
balance. Phones recovered from deletions arrive mostly as substitutions or
insertions, i.e. the skipped phones are ones the head cannot identify, not
ones it is suppressing.

## All-layers head, 2026-11-26

`cache_autoavsr_features.py --layers 3 6 9 12` caches four conformer blocks
([frames, 4, 768], 16 GB for train; layer 12 equals the usual features
exactly). The head learns a softmax mix over them (`feature_layers`), then
follows head C's recipe. `checkpoints/autoavsr-phone-C-layers-20261126/`.

| Head | test-select greedy | test-report greedy | test-report beam |
| --- | ---: | ---: | ---: |
| C (block 12) | 26.90% | **26.58%** | **26.43%** |
| C on blocks 3/6/9/12 | **26.60%** | 26.86% | 26.60% |

A tie. The learned weights are 0.018 / 0.018 / 0.023 / **0.941**: the head
chooses the final block, so earlier blocks do not hold phone detail the final
one loses.

## Phone attention decoder, 2026-11-30

`VisualPhoneme/train_phone_attention.py`: head C's context transformer (initialised from its checkpoint) plus a
4-layer, width-512 transformer decoder that writes phones left to right while attending to every frame; 0.3 CTC +
0.7 attention loss (label smoothing 0.1), head C's time masks, 20,000 steps (~55 min, best = last step). Decoding
is a joint CTC/attention beam search (weight 0.3 CTC, beam 20, CTC prefix scoring) that writes 20-best
`phone-hypotheses.jsonl` (`checkpoints/phone-attention-20261130/{select,report}`), ~1 min per half.

| PER | top path | oracle@5 | oracle@20 |
|---|---|---|---|
| head C, test-select | 26.72% | 24.37% | 22.64% |
| attention, test-select | 26.04% | 23.00% | 21.26% |
| head C, test-report | 26.43% | 24.03% | 22.10% |
| attention, test-report | 25.75% | 22.43% | 20.38% |

Greedy attention alone (26.96% select) only matches head C greedy (26.90%); the gain comes from joint decoding,
and is larger deeper in the list (oracle@20 -1.4 to -1.7) than at the top (-0.7). Word-level effect untested.

Continuing from the 20,000-step checkpoint (`--resume`, fresh warmup + cosine at lr 2.5e-4, `--patience 5`;
`checkpoints/phone-attention-20261130-continued`) did not help: test-select attention greedy PER wandered between
27.3% and 28.2% while training loss kept falling, stopped at step 16,000, and the selected step 6,000 decodes worse
(joint beam 26.35% select / 25.99% report, oracle@20 21.38% / 20.89%). The first run, which ended with the
learning rate decayed to zero, is the plateau; more steps overfit the encoder-seen training features.

Word level (`SOURCE=checkpoints/phone-attention-20261130 PIPELINE=checkpoints/phone-attention-20261130-pipeline9b
tools/run-decoder-20paths checkpoints/decoder-qwen9b-headC-20261126 ...`): the attention decoder's 20 paths through
the unchanged 9B decoder, Qwen3.5-9B sentence score and rescoring fitted on test-select.

| test-report WER | top path | decoder ranker | rescored | oracle@20 |
|---|---|---|---|---|
| head C paths | 38.32% | 35.67% | 33.66% | 27.14% |
| attention paths | 37.70% | 36.61% | 33.76% | 26.83% |

+0.10 pts vs head C paths (95% CI -0.82 to +1.03; better 110 clips, worse 120): a tie. The phone gains show up
at the top path and slightly in the oracle, but rescoring recovers as much from head C's paths.

Pooling both path sets (head C's 20 + the attention decoder's 20, already decoded and ranked by the 9B; LM score
files concatenated; same rescoring, refit on test-select; `checkpoints/phone-attention-20261130-union`) is a
real gain. Head C's frame-level fit stays the `ctc` feature.

| test-report WER | rescored | oracle |
|---|---|---|
| head C, 20 paths | 33.66% | 27.14% |
| head C, 40 paths (`paths50-lm35b-20261128/rescored-n40-9b`) | 33.31% | 25.37% |
| head C, 50 paths | 33.12% | 24.80% |
| **head C 20 + attention 20** | **32.44%** | **24.10%** |

-1.21 pts vs head C 20 (95% CI -1.79 to -0.68; better 60, worse 26) and -0.86 vs the same number of head C paths
(CI -1.52 to -0.23; better 71, worse 49). The attention decoder's paths are worth more as different candidates
than as better ones. Test-select: 33.09%.

Second attention decoder (same recipe, `--seed 20261131`; `checkpoints/phone-attention-seed2-20261130`): joint beam
26.51% select / 26.04% report PER, oracle@20 21.49% / 20.61%; alone through the 9B pipeline 33.98% report.
Pooled (rescoring refit on test-select each time; test-report WER / oracle):

| pool | select | report | oracle |
|---|---|---|---|
| head C 20 + seed 1 20 | 33.09% | **32.44%** | 24.10% |
| head C 20 + seed 2 20 | 33.23% | 32.67% | 24.06% |
| seed 1 20 + seed 2 20 | 32.47% | 33.00% | 24.29% |
| all 60 | 32.81% | **32.44%** | 22.75% |

Seed 2 replicates the pooling gain with head C (32.67% vs 33.31% for 40 head C paths), but a third set adds
nothing: all 60 ties the 40-path pool (+0.00 pts, CI -0.68 to +0.70). The oracle keeps falling (22.75%) while the
choice doesn't follow; picking from the pool, not finding candidates, is now the limit.

Source-aware rescoring and a 35B test on the 60-path pool (`CompetitiveWordDecoder/pooled_rescoring.py`,
`checkpoints/pooled-rescoring-20261201`). New features: `sources` (how many of the three phone decoders produced
the sentence) and `decoder` (9B decoder log probability over the sentence's paths, without the phone path scores,
which come from different models). Four feature sets x two sentence scorers, fitted on test-select:

| test-select WER | 9B scorer | 35B scorer |
|---|---|---|
| base (ctc, ranker, words, unknown, lm) | 32.81% | 32.77% |
| + sources | 32.71% | 32.59% |
| ranker -> decoder | 32.31% | 32.19% |
| decoder + sources | **32.27%** | **32.17%** |

Test-report, decoder + sources (oracle 22.75%): **9B 31.85%** (-0.60 vs the 32.44% pool, CI -1.19 to 0.00; better
55, worse 36); 35B 31.97% (-0.47, CI -1.17 to +0.21). The 35B scorer adds nothing over the 9B here, so the system
stays all-9B. Most of the gain is from dropping the cross-model phone path scores (`decoder` instead of `ranker`).
Several fitted weights sit on grid edges (decoder 5.0, sources 4.0, words -2.0, lm 1.0); a wider grid is untested.

Wider grid (`pooled_rescoring.py --wide`; `checkpoints/pooled-rescoring-wide-20261201`, 9B only): test-select
improves a lot (best 31.69%, `decoder` 7.5, `lm` 2.0, `sources` 0) but test-report only to 31.60%, -0.25 pts vs
31.85% (CI -0.74 to +0.23): a tie. More weight freedom mostly fits the 660 test-select clips; the hand-weighted
chooser is near its limit (oracle 22.75%).

Consensus (MBR) choice (`CompetitiveWordDecoder/mbr_rescoring.py`, `checkpoints/mbr-rescoring-20261204`): the
decoder+sources weights turn scores into a posterior, softmax(score / T), and the candidate with the lowest
expected word edit distance is chosen. Test-select: 32.27% at T = 0 to 0.5 (identical to top-1), worse above
(32.65% at T = 16), so T = 0 is chosen and test-report stays 31.85%. Score gaps between candidates are many nats
wide, and agreement is already in the `sources` and summed `decoder` features; consensus adds nothing.

Multi-path 9B decoder, option A (`CompetitiveWordDecoder/multipath_decoder.py`, `tools/run-multipath`,
`checkpoints/decoder-qwen9b-multipath-20261204{,-eval}`): a fresh Qwen3.5-9B-Base LoRA sees five numbered phone
paths per prompt and writes one sentence. Training rows are synthetic (8k noisy + 2k clean, LRS3 train
transcripts): a centre path with head C's measured error profile (27.2% PER) plus four variants at the 13% spread
seen between real shown paths. One epoch, validation loss 0.609. At test time the five paths are the real head C /
attention 1 / attention 2 paths, interleaved by rank. Standalone (greedy): 36.75% test-select, **38.32%
test-report**, much worse than the single-path 9B on head C's top path (33.66%), so synthetic paths do not teach it
to combine real ones. Added to the 60-path pool as a candidate with a `multipath` flag (new sentences: 203 select /
220 report, given the clip's lowest decoder/ranker score): fitted weight 0.5, test-report 31.79% vs 31.85%
(-0.06 pts, CI -0.23 to +0.10; better 4, worse 2), a tie. Option B (real paths from degraded training features)
is the remaining test of the idea.

Multi-path 9B decoder, option B (real paths; `VisualPhoneme/export_degraded_paths.py`,
`multipath_decoder.py real`, `checkpoints/multipath-real-paths-20261204`,
`checkpoints/decoder-qwen9b-multipath-real-20261204{,-eval}`): head C and both attention decoders decode 10,600
training clips (distinct multi-word transcripts, none in test) from cached features plus one seeded Gaussian noise
pattern, scaled per decoder so each lands near its test PER. The decoders memorised the training clips to
different degrees: at one scale (sigma 0.52) head C is at 27% greedy PER but the attention decoders at 12%, so
head C uses 0.52 and attention 1 / 2 use 0.65 / 0.66 (beam PER 26.3 / 25.5 / 26.1%, test 26.7 / 26.0 / 25.8%).
Each shown path is about 26% PER, as on test, but the paths disagree more: 24% PER between the first shown path
and the others, against 13% on test-select. 10,300 train + 300 validation rows, same LoRA settings as option A.
Standalone: 36.93% test-select, **36.53% test-report** (option A 38.32%, single-path 9B 33.66%). In the pool
(`multipath` weight 4.0, `sources` dropped to 0): test-report 31.56% vs 31.85%, -0.29 pts (CI -0.78 to +0.18;
better 38, worse 25), a tie. Real paths beat synthetic ones, but reading five paths at once is still worse than
the single-path decoder plus pooled rescoring.

Cross-fitted comparison (`CompetitiveWordDecoder/crossfit_rescoring.py`, `checkpoints/crossfit-rescoring-20261205`):
weights fitted on each test half and applied to the other, so all 1,321 clips are scored by weights that never
saw them; paired bootstrap over all clips. WER over the full test set: base 60-path pool 32.72%, decoder+sources
32.18%, + multi-path A 32.04%, + multi-path B 32.00%, decoder+sources with the wide grid 31.84%.

| comparison | difference | 95% CI | better / worse clips |
|---|---|---|---|
| decoder+sources vs base pool | -0.54 | -0.90 to -0.18 | 90 / 56 |
| + multi-path A vs decoder+sources | -0.14 | -0.29 to 0.00 | 19 / 10 |
| + multi-path B vs decoder+sources | -0.18 | -0.50 to +0.14 | 72 / 55 |
| wide grid vs decoder+sources | -0.34 | -0.69 to +0.01 | 79 / 53 |

Only decoder+sources is a clear gain. The wide grid and both multi-path sentences lean the right way but stay
inside the noise even on the full set; the fitted weights also differ a lot between halves (wide `decoder` 7.5 vs
3.0, multi-path B `multipath` 4.0 vs 8.0, an edge), so the rescoring is near what 660 fitting clips can support.

## Is data the constraint? Seamless as phone-head training data, 2026-12-05

Head C greedy PER by what has seen the clips: LRS3 train (encoder and head) 7.1%, LRS3 validation (encoder only)
15.6%, LRS3 test-select (neither) 26.9%. About 11 points of the test PER come from the Auto-AVSR encoder having
been trained on every other LRS3 clip, so only encoder-unseen video can add realistic training data.

`train_autoavsr_phone_head.py --extra-train` adds cached-feature splits to the training rows (`--extra-fraction`:
share of each batch; ~300 clips of whole extra speakers held out). Head C's configuration plus the two prepared
Seamless Interaction batches (9.9k utterances, 6.3 h, automatic transcripts; `tools/run-head-seamless`):

| Head | Seamless share of batches | Test-select greedy PER | Seamless held-out PER |
|---|---|---|---|
| head C (LRS3 only) | 0 | 26.90% | ~38% (batch PER, `SEAMLESS_DATA.md`) |
| `autoavsr-phone-C-seamless-concat-20261205` | ~24% (all rows uniform) | 27.00% | 29.48% |
| `autoavsr-phone-C-seamless-half-20261205` | 50% | 28.27% | 29.89% |

Seamless clips get much easier for the head (38% to 29.5%) but LRS3 test does not move (27.00% vs 26.90%), and
more Seamless per batch hurts it. Encoder-unseen data from another domain (conversation, different cameras) does
not transfer to LRS3 at this size; the stopping rule (>= 0.5 pt test-select gain) was not met, so no word-level run.
(The trainer also scores test-report at the end: beam PER 26.67% / 27.37% vs head C 26.43%; not used to decide.)

## LRS3 pretrain as extra phone-head data (FAN landmarks), 2026-12-06

LRS3 pretrain has no supplied mouth landmarks, so `fan_landmarks.py` runs face-alignment's S3FD detector (every
25th frame, boxes interpolated) and 2DFAN4 68-point landmarks; `lrs3_pretrain_crops.py` then reuses
`autoavsr_crops.crop_mouths`. Drop-in check on LRS3 validation (1,199 clips, head C): supplied landmarks 15.61%
greedy PER, FAN landmarks 15.87%, so the crops are interchangeable.

`lrs3_pretrain_crops.py segments` cuts pretrain transcripts at pauses > 0.5 s and at 6 s, keeping segments of 3+
words all in CMUdict (274,035 segments, 265.7 h; no test ids). `tools/run-pretrain-head` crops a seeded 30k of
them (29,998 cached, 2.61M frames, ~29 h; a few skipped for off-centre mouths) and trains head C's configuration
with `--extra-train` (rows mixed uniformly, so ~half of each batch is pretrain).

| Head | Test-select greedy PER | LRS3 validation greedy PER |
|---|---|---|
| head C (LRS3 trainval) | 26.90% | 14.99% |
| `autoavsr-phone-C-pretrain-20261206` (+30k pretrain) | 26.10% | 14.12% |

-0.80 points on test-select, above the 0.5 stopping rule, and still falling at the last step (20k steps; head C
peaked at 18k). The encoder has seen pretrain too, so this is the head's own overfitting being reduced, not the
encoder gap. (Trainer's end-of-run test-report: beam 25.60% vs 26.43%, oracle@5 22.81% vs 24.03%; not used to
decide.) Training for 40k steps instead (`autoavsr-phone-C-pretrain-40k-20261206`) plateaus from 22k at
26.1-26.4% (best 26.12% at 34k), so the 20k head is the one carried to words.

### Carried to words (`tools/run-pretrain-head-20paths`)

The pretrain head's 20 paths (test-select beam PER 25.92% vs 26.72%) through head C's 9B LoRA decoder, 9B LM
scores and rescoring (`checkpoints/decoder-qwen9b-headC-pretrain-20261206-pipeline`):

- Alone, fitted on test-select: test-report 33.24% WER, -0.41 vs head C's pipeline (95% CI -1.48 to +0.66).
- Pooled, decoder+sources, cross-fitted over all 1,321 clips (`crossfit_rescoring.py --pretrain-pipeline`,
  `checkpoints/crossfit-pretrain-head-20261206`):

| Pool | Cross-fitted WER | Oracle | vs pool | 95% CI | better / worse |
|---|---|---|---|---|---|
| head C + 2 attention decoders (60 paths) | 32.19% | 23.10% | | | |
| swap: pretrain head instead of head C | 31.77% | 21.86% | -0.43 | -1.02 to +0.17 | 206 / 182 |
| add: pretrain head as a 4th source (80 paths) | 31.73% | 21.32% | -0.46 | -1.02 to +0.13 | 207 / 169 |

The phone gain carries through to words at about the same size (-0.4 to -0.5 WER, oracle -1.2 to -1.8) but stays
just inside the noise. The attention decoders were trained on head C-era data; retraining them with the pretrain
segments is the obvious next step, as is using more of the 274k segments (disk permitting).

### 100k pretrain segments (`tools/run-pretrain-more`), 2026-12-07

70k more segments (same seeded order, 69,984 cropped; features 9.4 GB) on top of the 30k. Head C's configuration
on trainval + all 100k (`autoavsr-phone-C-pretrain100k-20261207`): test-select greedy PER **25.58%** (30k head
26.10%, head C 26.90%), still falling at 20k steps; LRS3 validation 13.58%. `append_extra` now fills one
preallocated device tensor (17.4 GB of fp16 features; `torch.cat` ran out of GPU memory).

Its 20 paths (test-select beam PER 25.38%) through the same 9B pipeline:

- Alone: test-report 32.16% WER, -1.50 vs head C's pipeline (95% CI -2.61 to -0.35).
- Pooled, decoder+sources, cross-fitted over all 1,321 clips (`checkpoints/crossfit-pretrain100k-head-20261207`):

| Pool | Cross-fitted WER | Oracle | vs pool | 95% CI | better / worse |
|---|---|---|---|---|---|
| head C + 2 attention decoders | 32.19% | 23.10% | | | |
| swap: 100k head instead of head C | 31.12% | 21.57% | -1.07 | -1.72 to -0.43 | 238 / 179 |
| add: 100k head as a 4th source | **31.03%** | 21.11% | -1.17 | -1.74 to -0.59 | 205 / 136 |

The first significant gain since decoder+sources. More pretrain data keeps helping the head (30k: -0.8 PER;
100k: -1.3), so the head's own overfitting on 30k trainval clips was a real limit even though the encoder has
seen these clips. 174k more eligible segments remain.

### Attention decoders on the 100k head (`tools/run-attention-pretrain`), 2026-12-07

Both phone attention decoders retrained (`train_phone_attention.py --extra-train`, initialised from the 100k head,
trainval + all 100k pretrain segments; seeds as before), each through the same 9B pipeline:

| Decoder | Test-select beam PER (old) | Alone, test-report WER | vs old decoder's pipeline (95% CI) |
|---|---|---|---|
| `phone-attention-pretrain100k-20261207` | 24.94% (26.04%) | 30.88% | -2.88 (-4.01 to -1.73) |
| `phone-attention-pretrain100k-seed2-20261207` | 24.29% | 31.15% | -2.84 (-4.01 to -1.66) |

Pooled, decoder+sources, cross-fitted over all 1,321 clips (`checkpoints/crossfit-pretrain100k-all-20261207`):

| Pool | Cross-fitted WER | Oracle | vs pool | 95% CI | better / worse |
|---|---|---|---|---|---|
| head C + 2 attention decoders | 32.18% | 23.10% | | | |
| swap: all three sources from the 100k head | 30.97% | 20.06% | -1.21 | -1.94 to -0.48 | 301 / 244 |
| add: old three + new three (120 paths) | **30.57%** | 18.64% | -1.61 | -2.30 to -0.92 | 269 / 180 |

New best: 30.57%. The swapped pool barely beats the 100k head added alone (31.03%) even though each new attention
decoder alone is ~1 point better than any old pool, so the rescorer (weights fitted on 660 clips; `decoder` hits
the grid edge at 5.0) is again the bottleneck: the oracle fell 4.5 points, WER 1.6.

### All 274k pretrain segments (`tools/run-pretrain-all`), 2026-12-08

The remaining 174k eligible segments (173,993 cropped, 42 failed; features 22 GB, memory-mapped during training)
on top of the 100k; head and both attention decoders retrained on trainval + all 274k, 30k steps instead of 20k.

| Source | Test-select PER (100k version) | Alone, test-report WER | vs 100k version (95% CI) |
|---|---|---|---|
| head (`autoavsr-phone-C-pretrainall-20261207`) | 25.71% greedy (25.58%) | 31.50% | -0.66 (-1.66 to +0.37) |
| attention 1 | 24.25% beam (24.94%) | 30.08% | -0.80 (-1.68 to +0.06) |
| attention 2 | 24.36% beam (24.29%) | 30.33% | -0.82 (-1.77 to +0.10) |

Pooled, decoder+sources, cross-fitted over all 1,321 clips (`checkpoints/crossfit-pretrainall-20261207`):

| Pool | Cross-fitted WER | Oracle | vs pool | 95% CI | better / worse |
|---|---|---|---|---|---|
| old three + 100k three (previous best) | 30.59% | 18.64% | | | |
| swap: old three + all-274k three | **30.11%** | 18.21% | -0.48 | -1.02 to +0.07 | 165 / 137 |
| add: all nine | 30.15% | 17.24% | -0.44 | -0.95 to +0.07 | 145 / 124 |

(The previous best reads 30.59% here vs 30.57% before: the LM-score union now includes the new sentences.)
Diminishing returns: 2.7x the pretrain data moves every source about -0.7 to -0.8 WER on its own but only -0.5 in
the pool, inside the noise. Pretrain data is now used up; the pool's oracle (17-18%) vs WER (30%) gap says the
rescorer, fitted on 660 clips, is the limit.

### Seamless clips as rescorer fitting data (`tools/run-seamless-fit`), 2026-12-09

The first 2,000 Seamless Interaction clips (batch0000; encoder-unseen, WhisperX transcripts) through all six sources
of the 30.11% pool (20 paths each, same 9B LoRA and Qwen3.5-9B LM). Phone beam PER on them is 31.4-35.0%
(LRS3 test about 24-27%), so the paths are about as noisy as test's, unlike LRS3 validation. Seamless pool oracle
26.30%, in-sample fitted WER 41.38%. Decoder+sources on the swap pool, cross-fitted over all 1,321 test clips
(`checkpoints/crossfit-seamless-20261209`):

| Weights fitted on | Cross-fitted WER | vs half | 95% CI | better / worse |
|---|---|---|---|---|
| the other test half (660 clips; = previous best) | 30.11% | | | |
| Seamless only (one weight set, never fitted on test) | **29.71%** | -0.41 | -0.72 to -0.09 | 78 / 51 |
| Seamless + the other test half | 29.90% | -0.21 | -0.50 to +0.07 | 56 / 44 |

Seamless-fitted weights: ctc 1, decoder 3, words 2, unknown -5, lm 1, sources 0.5 (the test halves gave decoder
0.75 / 2.0 and unknown -20). New best, and the first rescorer gain that clears the noise; it is also a clean
number, since no test clip touched the weights. Fitting data was a limit: more encoder-unseen clips (the rest of
Seamless, LRS-VoxMM dev) are the next step. The CPU reached 96.5 C during the 9B ranking (thermal stop after
4.4 h; resumed).

All 9,916 prepared Seamless clips (2026-12-11, `checkpoints/crossfit-seamless-20261209-seamless-b1b`; sets added
in order, each row cumulative; PER on the later sets 36-39%):

| Seamless fitting clips | Seamless only | vs half (95% CI) | Seamless + half |
|---|---|---|---|
| 2,000 | 29.71% | -0.41 (-0.72 to -0.09) | 29.90% |
| 4,846 | 29.67% | -0.44 (-0.80 to -0.06) | 29.73% |
| 7,381 | 29.78% | -0.32 (-0.67 to +0.03) | 29.80% |
| 9,916 | **29.66%** | -0.45 (-0.76 to -0.13) | 29.75% |

Flat from 2,000 clips on: the gain comes from fitting off test, not from fitting data size, so the six-weight
rescorer is saturated. Final weights: ctc 1, decoder 3, words 1.5, unknown -5, lm 1, sources 0.5 (decoder is back
inside the grid, so no wider grid is needed). More fitting clips, LRS-VoxMM included, won't move this rescorer.

### Text-only fitting clips by unit selection (`VisualPhoneme/synthetic_features.py`), 2026-12-10: not usable yet

Goal: turn transcripts without video into rescorer fitting clips. Seamless clips are CTC force-aligned to their
transcripts (all-pretrain head), cut into per-phone (context-keyed) and whole-word segments, and new text is rendered
by concatenating random real segments; the output is an ordinary cached split. Phone error rate of the all-pretrain
head (real Seamless clips: about 33%):

| Rendering (300 clips) | Text | Greedy PER |
|---|---|---|
| feature phones, cut at CTC spikes | LRS3 pretrain | 78.3% (insertions: neighbours re-emitted) |
| feature phones, cut midway between spikes | LRS3 pretrain | 59.1% |
| + whole-word segments when the bank has the word | LRS3 pretrain | 49.8% |
| same, bank batch0000 only | Seamless batch0001 transcripts | 53.4% |
| mouth crops spliced (`--video`), re-encoded | Seamless batch0001 transcripts | 76.3% (deletions) |

Joins cost about 20 PER points whatever the text: Auto-AVSR features carry context well beyond a phone or word, and
spliced crops jump in speaker, pose and lighting (902 speakers, median 10 clips each, so single-speaker splicing
cannot cover sentences). Paths 50% wrong are far from test's 24-27%, so they were not run through the 9B pipeline.

### Learned reranker trained on Seamless (`CompetitiveWordDecoder/seamless_reranker.py`), 2026-12-14

The grid rescorer saturated (above) while the test pool oracle is 18.21%, so the chooser, not its data, is the
limit. Each candidate sentence gets 35 features (the grid's six, its grid score and rank, CTC per phone, LM per
word, length vs the head's expected phone count, consensus with the grid's top 30, and per source of the six:
present, best decoder log prob, best phone path score). A softmax over the clip's candidates is trained to minimise
expected word errors on all 9,916 Seamless clips; model and L2 chosen by 5-fold CV on Seamless, then scored once on
all 1,321 test clips (no test clip in any fit). The grid baseline reproduces 29.66%.

| Chooser | Seamless 5-fold CV | Test (1,321 clips) | vs grid (95% CI) | better / worse |
|---|---|---|---|---|
| six-weight grid (Seamless fit) | 44.59% (in-sample) | 29.66% | | |
| linear, 35 features | 44.31% | | | |
| MLP 16 hidden, L2 1e-4 (chosen) | 44.08% | **29.33%** | -0.32 (-0.59 to -0.07) | 44 / 28 |
| MLP 64 hidden | 44.40% | | | |

New best and clean, but small: richer score features close 0.3 of the 11-point gap to the oracle. The remaining gap
needs evidence these scores don't carry (the 9B reading the candidates side by side), not more score features.
(`checkpoints/seamless-reranker-20261214`; CPU, about 40 min.)

### 9B listwise chooser (`CompetitiveWordDecoder/train_listwise_chooser.py`), 2026-12-15

Fresh Qwen3.5-9B-Base LoRA (r 16, 1 epoch, 9,516 Seamless lists; about 75 min) reads the pretrain-all head's top 3
phone paths and the reranker's top 10 sentences (lettered A-J in reranker order, Seamless order from out-of-fold
reranker scores) and is trained to put probability on the lowest-error letter(s). Top-10 oracle on test: 21.01%.

| | 400 held-out Seamless | Test (1,321) | vs reranker (95% CI) | better / worse |
|---|---|---|---|---|
| learned reranker (candidate A) | 44.24% | 29.33% | | |
| 9B chooser | 42.71% | 28.96% | -0.38 (-0.98 to +0.24) | 212 / 209 |

A tie on test: it changes 421 choices with near-equal wins and losses (combining with the reranker score picks the
chooser alone on the held-out clips). Plain listwise training; the GER literature's fixes (curated example pools,
shuffled candidate order, permutation averaging) are untried. `checkpoints/listwise-chooser-20261215`.

### Masked-LM (both-sides) sentence score in the learned reranker (`CompetitiveWordDecoder/mlm_sentence_scores.py`), 2026-12-15

RoBERTa-large pseudo-log-likelihood (each token masked in turn, scored from both sides) of all 651,591 distinct
candidate sentences (GPU, about 15 min of compute; resumed once after a thermal kill caused by other CPU jobs). Two
features added to the reranker (PLL minus the clip's best; PLL per token), same protocol: 5-fold CV on Seamless
picks the model, scored once on all 1,321 test clips.

| Reranker | Seamless 5-fold CV | Test | vs previous reranker (95% CI) | better / worse |
|---|---|---|---|---|
| 35 features (2026-12-14) | 44.08% | 29.33% | | |
| + masked-LM PLL (37 features; linear chosen) | 43.99% | **28.92%** | -0.42 (-0.72 to -0.12) | 61 / 33 |

New best, and the first gain from a new kind of evidence rather than a new combiner: against the six-weight grid it
is -0.74 (CI -1.06 to -0.45). A left-to-right 35B score did not help (2026-12-01); a 355M model that reads both
sides does. `checkpoints/seamless-reranker-pll-20261215`.

Chooser combined with the PLL reranker (2026-12-15, `checkpoints/listwise-chooser-pll-20261215`): the same chooser
adapter (no retraining) scores the PLL reranker's top-10 lists; one weight (reranker score + w x chooser log prob)
is fitted on the same 400 held-out Seamless clips (verified identical, never trained on): w = 5, holdout 44.13% ->
42.01%. Test: chooser alone 29.50% (+0.59, worse: it was trained on the old list order); **combined 28.50%**, -0.42
vs 28.92% (CI -0.88 to +0.04; 115 / 102). Points the right way but the interval includes zero: not a confirmed gain.

### Second masked LM + position-debiased chooser, 2026-12-15

BERT-large uncased (whole-word masking) PLL added as a second both-sides score (reranker now 39 features; CV picks
MLP 16, L2 1e-4; Seamless CV 43.84% vs 43.99% with RoBERTa only). Test 28.73%, -0.18 vs 28.92% (CI -0.49 to
+0.10): small, not confirmed alone. Its lists (chosen by Seamless CV, not test) feed a retrained chooser:
candidates shuffled in training (no position information), all-tie lists skipped (9,007 of 9,516 kept), and test
scores averaged over 4 candidate orders (`--shuffle --permutations 4`; `checkpoints/listwise-chooser-shuffle-20261215`).
Mixing weight fitted on the same 400 held-out Seamless clips: w = 3 (holdout 43.61% -> 42.01%).

| Test (1,321 clips) | WER | vs | difference (95% CI) | better / worse |
|---|---|---|---|---|
| RoBERTa+BERT reranker | 28.73% | 28.92% | -0.18 (-0.49 to +0.10) | 51 / 39 |
| shuffled chooser alone | 30.44% | 28.73% | +1.70 (worse) | 199 / 335 |
| reranker + 3 x shuffled chooser | **28.23%** | 28.73% | -0.51 (-0.95 to -0.05) | 117 / 99 |
| | | 28.92% | -0.69 (-1.17 to -0.22) | 138 / 103 |
| | | 29.33% | -1.11 (-1.63 to -0.59) | 169 / 113 |

New best, confirmed against every earlier system. Without position cues the chooser alone is weak, but its
log-probs carry evidence the score features lack, and the combination is significant where the unshuffled
chooser's (28.50%) was not. The day took the clean test number from 29.66% to 28.23%, with no weights fitted on test.

### Second chooser seed + sentence-writing chooser, 2026-12-16

Two more 9B LoRAs on the same lists and the same 400-clip holdout: a second seed of the shuffled letter chooser
(`checkpoints/listwise-chooser-shuffle-seed2-20261216`) and a generative chooser (`--generate`,
`checkpoints/listwise-generator-20261216`) that writes the transcript from the same prompt; each candidate is scored
by minus its mean word distance to the sentences generated over 3 candidate orders. Mixes use `--combine`
(weights fitted on the holdout only). All compared with the 28.23% system.

| Test (1,321 clips) | weight(s) | holdout | WER | vs 28.23% (95% CI) | better / worse |
|---|---|---|---|---|---|
| reranker + seed-2 chooser | 3 | 42.01% | 28.37% | | |
| reranker + mean of both seeds | 3 | 41.94% | 28.40% | +0.17 (-0.05 to +0.42) | 21 / 23 |
| generator, free text (no list) | | 42.60% | 31.76% | | |
| generator's pick alone | | 42.12% | 29.81% | | |
| reranker + generator | 3 | 41.28% | 28.31% | | |
| reranker + seed 1 + generator | 10, 5 | 41.25% | 28.96% | +0.73 (+0.25 to +1.21) | 94 / 150 |
| reranker + both seeds + generator (pre-declared) | 10, 5 | 41.01% | 28.88% | +0.65 (+0.17 to +1.13) | 97 / 148 |

Nothing beats 28.23%. Seed averaging is a tie (the two seeds mostly agree; 44 clips change). The generator is the
better single chooser (29.81% vs 30.44% / 30.23% alone) and matches the letter chooser when mixed on its own (28.31%),
but the two-weight mixes pick large weights (10, 5) on the 400-clip holdout, improve the holdout (42.01% -> 41.01%)
and get significantly worse on test: the holdout is too small (and Seamless too unlike LRS3) to fit two chooser
weights. 28.23% stays the best clean number; the chooser family looks saturated at about 28.2-28.4%.

**Correction, 2026-12-16 (adversarial review).** "Confirmed" above overstates 28.23%. It was the first chooser run and
its comparison was pre-declared, but it is also the test-best of six chooser variants scored on test, and its
significance did not replicate: seed 2 -0.37 (CI -0.76 to +0.04), two-seed average -0.33 (-0.73 to +0.06),
generator -0.43 (-0.93 to +0.07), all vs the reranker's 28.73%. Choosing among the six by holdout WER alone would pick
both seeds + generator (holdout 41.01%, test 28.88%). Fair statement: one chooser adds about 0.3-0.5 points over the
reranker, same direction in three independent runs; the clean, unselected number is the reranker's 28.73%. All
reported numbers were recomputed independently from the saved files by three reviewers and match exactly; no route
for test data into any fitted value was found.

### Diagnosis of the selection gap + richer chooser prompt, 2026-12-16

Gap between the 28.23% pick and the top-10 best (20.79%), 7.4 points: 6.1 from picks only 1-2 words worse than the
best candidate; references of <= 10 words carry 6.0; 633 clips have a perfect top-10 candidate, 472 are picked.
Three independent analyses of the saved lists agree the phone evidence prefers the wrong candidate in more than
half of the near-miss clips, and 20 of the 28 error points are on 435 clips with no top-10 candidate even 75% right.

`--rich` chooser (each candidate line shows its dictionary phones and "N of 6 sources"; same lists, holdout,
`--shuffle --permutations 4`; `checkpoints/listwise-chooser-rich-20261216`), pre-declared comparison vs 28.23%:

| Test (1,321 clips) | weight | holdout | WER | vs reranker 28.73% (95% CI) | vs 28.23% (95% CI) |
|---|---|---|---|---|---|
| rich chooser alone | | 42.95% | 29.88% | +1.15 (worse) | |
| reranker + rich chooser | 5 | 42.15% | 28.43% | -0.30 (-0.84 to +0.23); 138 / 138 | +0.20 (-0.14 to +0.56) |
| reranker + mean(letter, rich) | 3 | 41.94% | 28.28% | -0.46 (-0.90 to -0.03) | +0.05 (-0.13 to +0.24) |

A tie, as a cheap pre-check predicted (teacher-forced attention-decoder scores of the candidates' phones added to
the 28.23% system: 28.23% cross-fitted). Fourth chooser variant at 28.3-28.4%: selection over this pool is closed;
remaining error is upstream (phone decoder: best top-path PER 23.7% vs 19.6% for Auto-AVSR words mapped to phones on
the same features). Trainer fixes from the review: `--combine` refuses runs not scored on the given lists, the last
partial accumulation step is applied, a save interrupted between renames is recovered, eval-only reruns keep the
trained/planned counts.

### Phone decoder warm-started from Auto-AVSR's 6x768 decoder, 2026-12-16

`train_phone_attention.py --init-autoavsr`: Auto-AVSR's own attention decoder (self-/cross-attention and
feed-forward weights kept; new phone embedding and output layer), attending to the cached encoder output it was
trained on; head C (pretrain-all) frozen, supplying only CTC scores for the joint beam. Same training data as the
current decoders (trainval + 274k pretrain), 20,000 steps (38 min). Checkpoints selected on 500 held-out Seamless
clips (`--select-split`), not test-select. Transferred-layer rate chosen on 300 Seamless clips in 2,000-step runs:
greedy PER 55% at 0.1x, 47% at 0.3x, 41% at 1x -> 1x. `checkpoints/phone-attention-warm-autoavsr-20261216`.

Pre-declared gate: joint-beam PER on Seamless b1a (2,535 clips) at least 1.0 point below the pretrain-all 4x512
decoder's 35.98%.

| Joint beam | Seamless b1a PER | oracle@5 | oracle@20 | test-select PER | test-report PER |
|---|---|---|---|---|---|
| 4x512 from scratch (pretrain-all) | 35.98% | 30.12% | 25.96% | 24.25% | 23.05% |
| 6x768 warm-started | 35.45% | 29.65% | 25.62% | 24.22% | 23.47% |

Gate missed (-0.53, needed -1.0); no 9B work follows. The test columns were read once afterwards as a diagnostic
and agree: a tie on LRS3. Selection PER plateaued from step 6,000 (37.9% -> 37.0-38.0%) while training loss kept
falling, the same memorisation pattern as the small decoders. The gap to Auto-AVSR words mapped to phones (19.6% PER)
is therefore not decoder size or initialisation; what remains different is the target (word pieces from 3,400 h of
training vs phones from 266 h + pseudo-labels) and the training data.

### Auto-AVSR word N-best as phone-agreement features in the reranker, 2026-12-16

Owner approved using Auto-AVSR's word decoder as evidence, as long as only phones cross over. Merged-plan item 2.

- `VisualPhoneme/export_autoavsr_word_nbest.py`: joint CTC/attention beam (beam 40, CTC weight 0.1, no LM) on the
  cached encoder output, 5-best words mapped to CMUdict phones, for test and all 9,916 Seamless clips
  (`checkpoints/autoavsr-word-nbest-20261216/nbest.jsonl`, 9 minutes). Check: 1,320 of 1,321 test 1-bests equal
  `autoavsr-joint-test-20261102`; 1-best WER 26.36% (was 26.35%).
- `seamless_reranker.py --agreement`: three features per candidate, from the phone edit distance between the
  candidate's dictionary phones and the N-best phone strings (divided by the longer string): distance to the
  1-best minus the clip's least; least over the 5; N-best-posterior-weighted mean. Auto-AVSR's words are never
  candidates and never reach the 9B.
- Gate declared before the run: best Seamless 5-fold CV at least 0.2 below 43.84%.

| Reranker | Features | Best Seamless CV | Test WER (1,321 clips) |
|---|---|---|---|
| PLL reranker (previous best) | 39 | 43.84% | 28.73% |
| + agreement features | 42 | 42.04% | 27.25% |

Gate passed (-1.80 on Seamless). Test difference -1.48 (95% CI -2.08 to -0.87; 200 clips better, 121 worse).
Configuration chosen by CV as before (hidden 16, L2 1e-4; all nine configurations improved). Nothing fitted or
selected on test. Output `checkpoints/seamless-reranker-agree-20261216` (with top-10 `lists.jsonl`).

Context: Auto-AVSR's own 1-best is 26.36% on test, so the phone route is still 0.9 behind the model whose guesses
it now consults. On Seamless its 1-best is about 41% WER (rough normalisation), below the reranker's CV there too.
Not done: the 9B chooser has not been rescored on the new lists.

Chooser on the agreement reranker's lists (2026-12-16, `checkpoints/listwise-chooser-agree-20261216`): the shuffled
chooser adapter, not retrained, 4 orders, weight fitted on the same 400 holdout clips (w = 5, holdout 42.08% ->
41.49%). Test: chooser alone 29.38%; combined 27.68%, +0.43 vs the reranker's 27.25% (CI -0.03 to +0.88; 105 better,
140 worse). No gain: the reranker alone (27.25%) stays the system. The chooser cannot see the agreement evidence.

### Auto-AVSR word-derived phones as a seventh pool source, 2026-12-17

Merged-plan item 3 (`tools/run-autoavsr-source`). Auto-AVSR's 60-best word hypotheses per clip, mapped to CMUdict
phones; the 20 best distinct phone strings (no clip needed padding) go through the unchanged 9B phones->words LoRA
and ranker, for both test halves and all 9,916 Seamless clips (`checkpoints/autoavsr-word-source-20261216-pipeline9b`).
Only phones reach the 9B. The 9B on the top path alone: 27.76% / 26.07% on the test halves (our own top paths give
about 36%). Reranker: `--extra-source autoavsr=...` adds the source's three features (45 in all), agreement features
kept; masked-LM scores extended to the 210k new sentences.

| Reranker | Candidates / clip | Pool oracle (test) | Best Seamless CV | Test WER |
|---|---|---|---|---|
| 6 sources + agreement | 61.4 | 18.21% | 42.04% | 27.25% |
| 7 sources + agreement | 75.5 | 12.70% | 39.67% | **24.38%** |

Gate (Seamless CV below 42.04%) passed by 2.37. Test -2.87 vs 27.25% (95% CI -3.59 to -2.19; 211 better, 92 worse).
Configuration by CV (hidden 16, L2 1e-4), nothing fitted or selected on test. Output
`checkpoints/seamless-reranker-7src-20261217` (top-10 lists dumped). The comparison with Auto-AVSR's own 1-best
(26.36%): -1.98 (95% CI -2.58 to -1.42; 216 better, 112 worse). Not done: chooser on these lists; ablation without the
agreement features.

Where the seven-source picks come from (test, CPU breakdown, 2026-12-17):

| Pick was produced by | Clips | Our WER | Auto-AVSR words | 6-source pick |
|---|---|---|---|---|
| both the Auto-AVSR source and ours | 898 | 15.7% | 17.0% | 16.1% |
| the Auto-AVSR source only | 382 | 38.2% | 41.5% | 46.0% |
| our six sources only | 41 | 41.9% | 43.3% | 40.7% |

834 of 1,321 picks are word-for-word Auto-AVSR's 1-best; on the other 487 we score 32.6% against its 37.2% (216
better, 112 worse). Pool oracle: all seven 12.70%, our six 18.21%, the Auto-AVSR source alone 14.31%; its best
candidate beats ours on 342 clips, ours beats it on 123, 856 tie. So 97% of picks are sentences the Auto-AVSR
source proposed; the gain over Auto-AVSR comes from choosing among its 20 paths (and 41 clips from ours).

Chooser retrained on the seven-source lists (2026-12-17, `checkpoints/listwise-chooser-7src-20261217`): same recipe
as the shuffled chooser (9,127 lists, full epoch, 4 orders at test, same 400 holdout clips). Holdout: reranker
39.86%, chooser 38.58%, combined 37.40% (w = 10). Test: chooser alone 25.85%; combined 24.53%, +0.14 vs the
reranker's 24.38% (CI -0.45 to +0.74; 155 better, 154 worse). A tie: the 2.5-point holdout gain on Seamless does not
carry to LRS3. The reranker alone (24.38%) stays the system. The chooser's phone evidence is still head C's top-3
paths, not Auto-AVSR's.

### Test-crop jitter and a stabiliser (`VisualPhoneme/stabilise_crops.py`), 2026-12-18

Literature check (subagent, URLs in the session notes): with the authors' preprocessing this model family scores
20.3-20.6% on LRS3 test without a language model (auto_avsr model zoo, eval default `lm_weight=0`; LRS-VoxMM report),
and the published LM is worth about 0.5-1.4 points. Our 26.36% therefore points at the third-party test crops
(`mattymchen/lrs3-test`, undocumented pipeline), not at the missing LM as AUTOAVSR_REPRODUCTION.md concluded. No
legitimate source of raw LRS3 test video was found.

Measured here (phase correlation between neighbouring frames, high-frequency part of the trajectory, rms px;
quartiles p50 / p75 / p90): third-party test crops 1.90 / 4.35 / 8.38; our own LRS3 trainval crops 1.52 / 2.54 / 3.93.

Sensitivity on non-test clips (greedy word-CTC WER of the frozen Auto-AVSR model; Gaussian per-frame shifts):

| Clips | clean | jitter 1 px | 2 px | 4 px | 4 px, stabilised |
|---|---|---|---|---|---|
| 600 own LRS3 trainval crops (encoder-seen) | 16.36% | 16.73% | 20.68% | 35.19% | 17.52% |
| 600 Seamless crops (unseen) | 44.75% | 48.30% | 53.41% | 66.53% | 46.62% |

Stabiliser: shift each frame onto the moving average of its phase-correlation trajectory. Window chosen on non-test
clips (5 / 8 / 12 / 25 frames: clean LRS3 17.58 / 17.64 / 17.92 / 18.52% against 17.01% unstabilised; clean Seamless
43.99 / 44.08 / 43.83 / 44.07% against 44.89%; half-jittered mixes recovered to within 1 point): window 8.
It costs about 0.6 on clean own LRS3 crops and gains about 0.8 on Seamless crops.

One pre-declared test read (window 8; gate for a full pipeline rerun: Auto-AVSR joint WER 25.3% or lower):

| Auto-AVSR on LRS3 test | third-party crops | stabilised | difference (95% CI) |
|---|---|---|---|
| greedy word-CTC | 31.72% | 30.54% | -1.19 (-1.90 to -0.47) |
| joint beam, no LM | 26.35% | 25.59% | -0.76 (-1.65 to +0.14) |

Gate missed (25.59%): translation jitter is real but explains about 1 point of the ~6-point gap. The rest must be
per-clip geometry (scale, rotation, position), image quality, or the port. No pipeline rerun on stabilisation alone.

### Port check on WildVSR and a crop-geometry search, 2026-12-18

Port check (`VisualPhoneme/prepare_wildvsr.py`, `checkpoints/autoavsr-joint-wildvsr-20261218`): WildVSR ships the
authors' own 96x96 mouth crops (2,854 clips, 4.80 hours). Our Auto-AVSR port, joint beam, no LM, scores **38.45%**
there (47,886 words) against the published 38.6%. So the port is right, and the 26.36% on LRS3 test against
20.3-20.6% with the authors' preprocessing is the third-party test crops, about 6 points that every system built on
these crops inherits. WildVSR is the one set here with trustworthy crops and a published baseline.

Crop-geometry search on non-test clips (scratch script; 25 variants per clip = zoom 0.86 / 0.93 / 1 / 1.08 / 1.16 x
shift 0 or 4 px in four directions; pick the variant with the highest mean frame confidence of the frozen word CTC,
no labels; greedy word-CTC WER):

| Clips | as is | confidence pick | per-clip oracle | best single variant |
|---|---|---|---|---|
| 600 own LRS3 trainval crops (encoder-seen) | 16.13% | 15.48% | 11.39% | 15.89% |
| same + random per-clip zoom/shift | 16.58% | 16.30% | 11.57% | 16.58% |
| 800 Seamless crops (unseen), stabilised | 43.64% | 42.48% | 32.99% | 43.46% |
| same + random per-clip zoom/shift | 45.26% | 43.59% | 33.98% | 45.02% |

The pick moves 96-97% of clips and gains 0.3-1.7 points; no single global correction helps. The per-clip oracle is
4.7-11 points lower: crop variants disagree a lot, and confidence finds little of it.

Gate declared before the one test read of this search (stabilised test crops, greedy 30.54% as is): the confidence
pick must reach 29.5% or lower; only then decode the picked variants with the joint beam, and rerun the pipeline only
if that reaches the earlier gate of 25.3%. The per-clip oracle and best single variant on test are labelled
diagnostics and select nothing.

Averaging instead of picking (non-test clips, same samples; mean encoder output over the variants, then greedy word
CTC): worse everywhere. Own LRS3 crops 16.11% as is, 16.27% with a horizontal flip, 16.07% over 5 shifts, 16.67%
over 5 zooms, 16.68% over all 25, 16.61% over all 25 with flips; Seamless 43.63 / 44.43 / 44.61 / 45.40 / 45.53 /
45.51%. Frame-level averaging blurs the CTC spikes, whose timing differs between variants. Dropped; variants can
only be combined at the hypothesis level.

Test read of the pick (stabilised test crops, greedy): 30.53% as is, **28.57%** picked (98% of clips moved); first
gate met. Labelled diagnostics: per-clip oracle 20.92%, best single variant (0.93, 0, -4) 30.49%. 433 of 1,321 picks
are the smallest zoom (0.86, the grid edge).

Joint beam on the picked crops (`checkpoints/autoavsr-joint-test-stab8-geo-20261218`): **25.29%** (raw crops 26.35%,
stabilised only 25.59%); the 25.3% gate is met by 0.01. Rerun declared before reading: the Auto-AVSR phone source
alone through the 9B (the lean system below, reranker fitted on the unchanged Seamless sets) on the picked test
crops, against the same system on the raw crops. One read.

### Architecture review by three subagents, 2026-12-18

Cost and ablation audit (`checkpoints/arch-audit-ladder/ladder.txt`; 63 rungs, 5-fold Seamless CV at hidden=16
l2=1e-4, test on all 1,321 clips as a labelled diagnostic; its harness reproduces 43.84 / 28.71% and 39.67 / 24.38%):

- Cost per test clip (2.3 s of video): 10.5 GPU-seconds for seven sources, 8.9 for six. The 9B is 93%: decoding the
  phone paths 57%, the ranker pass 32%. Encoder, recognisers and masked LMs together are under 1 second.
- In the seven-source system the six own recognisers add nothing measurable: the Auto-AVSR phone source alone,
  without agreement features, gives CV 39.56% and test 24.50% (+0.11, CI -0.33 to +0.55) at 1.5 GPU-seconds. Head C's
  CTC evidence is the one own-model feature that still counts there (0.1-0.4).
- The ranker pass has no measurable effect (six sources +0.15, CI -0.22 to +0.53; seven -0.03). BERT and consensus
  neither. RoBERTa and the 9B LM each count (about +0.4 without either); no LM at all costs 2.1-2.2.
- Own sources are redundant: the new generation alone 29.00% against 28.71%; best single source 29.54%; 10 paths per
  source +0.28.
- Plain Seamless CV is noisy: 39 of the 9B's generations ran to the 256-token cap; picking one adds about 250 errors
  on one clip (+0.36 CV). Reranker seeds 0/1/2 give 39.67 / 40.03 / 39.98% on seven sources; the BERT gain logged
  on 2026-12-15 (43.99 -> 43.84%) disappears with errors capped at the clip length. Dropping capped generations
  needs no reference: 43.74 / 28.62% and 39.73 / 24.18%. New reranker options: `--drop-capped`, `--only NAME...`.

Recogniser study (`checkpoints/arch-recogniser-diag`; PER = phone error rate; test reads are diagnostics):

- Top-path PER on test / Seamless b1a: our attention decoder 23.66 / 35.98%, head C 25.08 / 36.22%, Auto-AVSR words
  mapped to phones 19.63 / 31.38%.
- The cap is the frozen encoder on unseen clips: on encoder-seen LRS3 validation our decoder scores 11.81% and
  Auto-AVSR's own CTC 12.49%; both double on test (23.66%, 25.00%). The head does not overfit (11.32% on its own
  training clips). Every LRS3 clip available to train a head is encoder-seen.
- Auto-AVSR's attention decoder buys 5.4 points over its CTC on test; ours buys 1.4.
- Not search (the reference never outscores our top path under our model), not lexical consistency (91.7% of top
  paths already parse into known words; phone 5-gram and lexicon rescoring move test by at most 0.3).
- One decoder at beam 60 has a better oracle PER than the three new recognisers' union at the same 60 paths (14.77
  against 15.30%; all six 14.57%). Word error through the 9B not measured.
- Two trained variants missed the declared gate (b1a PER 34.98% or lower; baseline 35.98%): phone-piece output units
  35.52%, Gaussian feature noise 35.98%.

Who proposes the picks (CPU, test, labelled diagnostic): 1,244 of the 1,321 seven-source picks are sentences in
Auto-AVSR's own word 60-best (1,145 in its 5-best); of the 487 picks that differ from its 1-best, 410 are. Its word
N-best oracle is 18.36% (5), 13.92% (20), 11.87% (60); the 9B's decodes of its 20 phone paths have 14.31%.
Reference baseline declared before reading: the same 20 hypotheses per clip as candidates directly, without the
phones -> 9B round trip (`checkpoints/autoavsr-word-direct-20261218`), same features and reranker, against the lean
system. It measures what the round trip adds beyond language-model rescoring.

Lexicon decoder study (`checkpoints/arch-decoder-lexicon`, gates in its `GATES.txt`): one-pass CTC prefix beam search
over head C's posteriors through a CMUdict trie (124,101 words) with a Kneser-Ney trigram from LRS3 pretrain +
trainval text (3.75M words; 0 of 488 long test sentences occur in it). CPU only, 0.076 s per clip on one core,
against 1.18 GPU-seconds for the 9B's generate + rank of the same head's 20 paths. Tuned on seamless-b1b rows 0-399.

| Same head C posteriors | b1a top-1 | b1a oracle@20 | test top-1 | test oracle@20 |
|---|---|---|---|---|
| 9B route | 52.38% | 40.43% | 36.76% | 25.74% |
| lexicon + trigram | 49.22% | 36.13% | 34.13% | 23.32% |

Paired on b1a: top-1 -3.16 (CI -3.83 to -2.50), oracle@20 -4.31 (CI -4.83 to -3.80). In the reranker (fixed
hidden=16 l2=1e-4; CV / test): six sources + lexicon top-20 43.61 / 28.72% (-0.01 vs 28.73%, CI -0.42 to +0.40; the
pool oracle falls 18.21 -> 17.26% but the gain is not picked); four attention sources + lexicon, both head C 9B
sources removed, 44.27 / 28.54%; lexicon alone with the neural sentence scorers 46.12 / 31.49%; lexicon alone with
the trigram only, no GPU at all, 47.57 / 33.50%; the 9B head C source alone 48.16 / 31.89%. For a CTC recogniser the
lexicon decoder is a better and far cheaper phones-to-words step than 9B generation; it does not lift the full
system. In 75% of b1a clips the reference scores below the whole 100-best: the remaining error is in the evidence.

### Lean system and the picked test crops, 2026-12-18

Lean system with our own code (`checkpoints/seamless-reranker-lean-20261218`; `--extra-source autoavsr=... --only
autoavsr`, both masked LMs, no agreement features; 19.3 candidates and 24 features per clip): CV picks hidden=64
l2=1e-4 at 39.48% (hidden=16 l2=1e-4: 39.56%, the audit's figure). Test **24.52%**, +0.13 against the seven-source
24.38% (CI -0.32 to +0.58; 87 better, 101 worse). The audit's claim holds: one source, 1.5 GPU-seconds per clip
instead of 10.5.

The same system on the stabilised + geometry-picked test crops (the declared read; features
`checkpoints/autoavsr-features-stab8geo-20261218`, source `autoavsr-word-source-stab8geo-20261218-pipeline9b`,
`checkpoints/seamless-reranker-lean-stab8geo-20261218`; reranker fitted on the unchanged Seamless sets, same
configuration): **23.77%**.

| Against | its WER | difference (95% CI) | better / worse |
|---|---|---|---|
| lean system, raw crops | 24.52% | -0.75 (-1.71 to +0.23) | 222 / 187 |
| seven sources, raw crops | 24.38% | -0.62 (-1.63 to +0.41) | 231 / 200 |
| Auto-AVSR joint beam on the same picked crops | 25.29% | -1.52 (-2.12 to -0.94) | 162 / 90 |

The crop repair moves both Auto-AVSR (26.35 -> 25.29%) and the lean system (24.52 -> 23.77%) by about a point in
the point estimate; neither interval excludes zero. The gain of the phone route over Auto-AVSR's own 1-best holds on
the repaired crops (-1.52). Pool oracle 14.46% (14.31% on raw crops).

### What the phones -> 9B round trip adds: a direct baseline, 2026-12-18

The declared reference baseline: Auto-AVSR's own word hypotheses as the candidates (the best word hypothesis behind
each of the 20 distinct phone strings, so the same 20 per clip the 9B decoded), no phones -> 9B generation and no
ranker pass; same reranker and features (9B LM, both masked LMs, head C's CTC evidence of the candidate's dictionary
phones, Auto-AVSR's beam score as the path score). 43,017 sentences needed new LM scores.

| Candidates (CV picks the configuration) | per clip | Seamless CV | test | vs lean (95% CI) | pool oracle |
|---|---|---|---|---|---|
| lean: Auto-AVSR phones through the 9B | 19.3 | 39.48% | 24.52% | | 14.31% |
| direct: its word hypotheses, no round trip | 20.0 | 38.85% | 24.25% | -0.26 (-0.76 to +0.22) | 13.92% |
| both | 23.3 | 39.09% | 24.12% | -0.40 (-0.80 to -0.01) | 13.74% |

The round trip adds nothing measurable: the direct list is at least as good on Seamless (-0.63 CV, and it has no
runaway generations) and ties on test. The whole gain over Auto-AVSR's 1-best (26.36%) is the rescoring: sentence
language models plus head C's phone evidence. In this system the 9B earns its place as a sentence LM (7.5 ms per
sentence), not as a phone decoder (65 ms per path with the ranker). Cost per clip, from the audit's unit timings:
about 0.25 GPU-seconds (beam 0.05, 9B LM over 20 sentences 0.15, masked LMs 0.02, head) against 1.5 for the lean
system and 10.5 for seven sources.

Phone verifier, declared before running: add the phone attention decoder's teacher-forced score of each candidate's
dictionary phones (`--attention checkpoints/phone-attention-pretrainall-20261207`, two features) to the direct
candidates. Gate: Seamless CV 38.65% or lower (direct alone 38.85%; this pool has no runaway generations, so plain
CV is usable). The test number counts as a comparison with direct (24.25%) only if the gate is met.

Result (`checkpoints/seamless-reranker-direct-attention-20261218`): CV 38.87% against 38.85%; gate missed. Test
diagnostic 24.25%, the same as without the feature (30 clips better, 29 worse). The attention decoder's score of a
candidate carries nothing that head C's CTC evidence and Auto-AVSR's own beam score do not: all three read the same
frozen encoder output.

### Chooser retrained with Auto-AVSR's phone paths as evidence, 2026-12-18

`checkpoints/listwise-chooser-7src-evidence-20261218`: same recipe and lists as the 2026-12-17 retrain (9,127
seven-source top-10 lists, full epoch, 4 orders, same 400 holdout clips); the prompt's phone evidence is now the
top-3 paths of the Auto-AVSR source followed by head C's top-3 (`--evidence`). Holdout: reranker 39.86%, chooser
38.89%, combined 37.81% at w = 3. Test: chooser alone 26.05% (+1.66 vs the reranker, CI +0.93 to +2.39); combined
**23.93%**, -0.46 vs the reranker's 24.38% (CI -0.89 to -0.03; 94 better, 73 worse). With head C's evidence only,
the same retrain gave 24.53% (+0.14). A small gain whose interval just clears zero; it is one of several test
comparisons made this week, so it is not yet a settled improvement.

### The direct system on WildVSR, declared before running, 2026-12-18

WildVSR has trustworthy crops and a published baseline, and no clip of it has been used to fit or choose anything
here. One read: the direct system (`CompetitiveWordDecoder/direct_source.py` candidates from Auto-AVSR's 60-best, 9B
LM, both masked LMs, head C's phone evidence; reranker fitted on the Seamless sets only, configuration hidden=64
l2=1e-4 as CV chose for the direct pool) on all 2,854 clips, against Auto-AVSR's own joint-beam 1-best there (38.45%).
Reranker option `--test-hypotheses` points it at another test set; the feature cache derives dictionary phones when a
manifest has none.

Result (`checkpoints/seamless-reranker-direct-wildvsr-20261218`; 57,013 new sentences scored): **36.58%** on all
2,854 WildVSR clips against Auto-AVSR's 1-best 38.45% (published 38.6%): -1.87 (CI -2.16 to -1.59; 892 clips
better, 435 worse). Pool oracle of the 20 candidates 29.62%. The rescoring gain carries to a set never touched
before, with the authors' crops, at about 0.25 GPU-seconds per clip.

### Where this leaves the architecture, 2026-12-18

| System (LRS3 test, 1,321 clips) | GPU s / clip | WER |
|---|---|---|
| Auto-AVSR joint beam, 1-best | 0.05 | 26.36% |
| six own phone sources through the 9B | 8.9 | 28.73% |
| seven sources through the 9B | 10.5 | 24.38% |
| + chooser with Auto-AVSR phone evidence | 10.5 + chooser | 23.93% |
| lean: Auto-AVSR phones through the 9B | 1.5 | 24.52% |
| direct: Auto-AVSR word hypotheses, rescored | about 0.25 | 24.25% |
| lean on stabilised + geometry-picked crops | 1.5 + 25 encoder passes | 23.77% |

Measured this week: (1) the 9B as a phone decoder is replaceable everywhere: by nothing for Auto-AVSR's hypotheses,
by a CPU lexicon + trigram search for a CTC head; (2) six recognisers are five too many: one decoder
at a wider beam matches their union on oracle phone error, and none is needed beside the Auto-AVSR source; (3) what
our phone models contribute to the best system is head C's phone evidence for each candidate (0.1-0.4 points), and a
second phone model adds nothing to it; (4) the accuracy cap is the frozen encoder on clips it has not seen (phone
error doubles from seen to unseen clips for every head and for Auto-AVSR's own CTC) and, on LRS3 test, about six
points of third-party crop damage of which stabilising and a per-clip geometry pick recover about one.

### Checks of the open items, declared before running, 2026-12-18

The items the summary above left unchecked. Test reads below are declared here, each read once; everything else is
measured on Seamless or is a labelled diagnostic.

1. Crop repair as a repository tool: `VisualPhoneme/pick_crop_geometry.py` (stabilise, then the confidence pick over
   the same 25 variants). On the stabilised test crops it reproduces all 1,321 earlier picks and writes identical
   crops (no label read).
2. Crop repair on the fitting data (`tools/run-direct-picked`): all 9,916 Seamless clips stabilised and picked, then
   features, Auto-AVSR 60-best, direct candidates and their scores. Measured without test: the distribution of picks
   (does it lean to the smallest zoom as on test?), Auto-AVSR's joint 1-best on raw against picked Seamless crops,
   and the direct system's 5-fold CV on picked crops against 38.85% on raw crops.
3. Stack, test reads: (a) the direct system with picked crops on both sides (test and fitting clips), configuration
   by CV on the picked Seamless clips, against the direct system on raw crops (24.25%) and the lean system on picked
   test crops (23.77%); (b) diagnostic, same picked test candidates with the reranker fitted on raw Seamless crops
   (hidden=64 l2=1e-4): does the fitting-side repair matter; (c) the listwise chooser retrained on (a)'s top-10 lists
   (recipe of the evidence chooser; evidence = Auto-AVSR's top-3 phone strings and head C's top-3 paths, both on
   picked crops; mixing weight on the same 400 held-out Seamless clips), against (a) and against 23.93%.
4. What each scorer earns in the direct system (feature groups removed one at a time; Seamless CV is the measure,
   LRS3 test and WildVSR are labelled diagnostics): 9B LM, masked LMs, head C's phone evidence, Auto-AVSR's beam score.
5. Wide beam through the 9B: one new attention decoder at beam 60 (its 60 paths, as three bands of 20) against the
   three new recognisers' 60 paths, same 9B decode and ranker pass, same features. To keep the 9B cost at a few
   hours the reranker of both arms is fitted on seamless-b1a only (2,535 clips, 5-fold CV there). One test read of
   both arms; they count as equal if the paired test difference's interval includes zero and b1a CV differs by less
   than 0.5.
6. The subagents' main figures rerun with the repository's own tools (reranker options, PER and WER recomputed
   from the saved outputs), and the direct system's GPU cost taken from the stage logs of full runs.

### Results of the checks, 2026-12-18

**1. Tool.** `pick_crop_geometry.py --window 0` on the stabilised test manifest: 1,321 of 1,321 picks equal, crops
byte-identical to the earlier scratch run, 64 s on the GPU.

**2. Crop repair on the fitting data (no test read).** The repair does nothing on our own crops:

| Seamless, 9,916 clips | raw crops | stabilised + picked | difference |
|---|---|---|---|
| Auto-AVSR joint 1-best WER | 40.95% | 40.79% | -0.16 (CI -0.53 to +0.22; 2,138 better / 2,139 worse) |
| Auto-AVSR 60-best oracle WER | 20.91% | 21.48% | +0.57 (CI +0.27 to +0.84) |
| direct system, 5-fold CV | 38.85% | 38.88% | |

Picks by zoom (0.86 / 0.93 / 1 / 1.08 / 1.16): Seamless 24.8 / 20.8 / 20.4 / 15.2 / 18.7%, unchanged crop 3.0%;
LRS3 test 33 / 21 / 17 / 13 / 17%, unchanged 1.9%. So the pick has a mild general lean to the smallest zoom and a
stronger one on the third-party test crops; a zoom range below 0.86 was not tried (and may not be tuned on test).
The gain on LRS3 test is a repair of those crops, not a general improvement.

**3. Stack (declared test reads).**

| LRS3 test, 1,321 clips | WER | against |
|---|---|---|
| (a) direct system, picked crops on both sides (CV 38.88%, hidden=16 l2=1e-4) | 23.33% | direct on raw crops 24.25%: -0.92 (CI -1.87 to +0.06; 227 better / 182 worse) |
| | | lean on picked test crops 23.77%: -0.44 (CI -0.84 to -0.03; 88 / 62) |
| | | seven sources 24.38%: -1.05 (CI -2.03 to -0.06; 250 / 206) |
| (c) + chooser retrained on (a)'s lists | 22.96% | (a): -0.37 (CI -0.89 to +0.15; 143 / 128) |
| | | seven sources + evidence chooser 23.93%: -0.96 (CI -2.00 to +0.09; 260 / 222) |
| | | direct on raw crops 24.25%: -1.29 (CI -2.30 to -0.23; 275 / 221) |

(a): grid 26.03%, pool oracle 14.09%. (c): 9,113 training lists, mixing weight 10 on the 400 held-out Seamless clips
(reranker 39.90%, chooser alone 37.50%, mixed 37.19%); on test the chooser alone is worse than the reranker (24.49%,
+1.16, CI +0.48 to +1.84) and the mix is 22.96%; oracle of the top-10 lists 15.17%. The three small gains do add up
in point estimates (24.25 -> 23.33 -> 22.96); only the sum is outside noise, each step alone is not.
`checkpoints/seamless-reranker-direct-stab8geo-20261218`, `checkpoints/listwise-chooser-direct-stab8geo-20261218`.

(b), diagnostic: the same picked test candidates with the reranker fitted on raw Seamless crops give 23.44%, against
(a) +0.11 (CI -0.19 to +0.44; 41 better / 45 worse). The repair is needed on the test side only; the fitting clips
can stay as they are (which also follows from item 2).

**4. What each scorer earns in the direct system** (raw crops; `--drop`, each run refitted with full CV; WildVSR
with the configuration CV chose; test columns are diagnostics):

| removed | Seamless CV | LRS3 test | WildVSR |
|---|---|---|---|
| nothing | 38.85% | 24.25% | 36.58% |
| head C's phone evidence | 39.17% (+0.32) | 24.26% (+0.01, CI -0.37 to +0.39) | 36.81% (+0.23, CI +0.09 to +0.36) |
| 9B LM | 39.04% (+0.19) | 24.37% (+0.12, CI -0.20 to +0.46) | 36.97% (+0.39, CI +0.24 to +0.55) |
| both masked LMs | 39.48% (+0.63) | 24.76% (+0.51, CI +0.05 to +0.97) | 36.62% (+0.04, CI -0.14 to +0.22) |
| masked LMs and phone evidence | 39.63% (+0.78) | 25.12% (+0.87, CI +0.41 to +1.36) | 36.89% (+0.31, CI +0.10 to +0.51) |
| Auto-AVSR beam score | 40.53% (+1.68) | 26.00% (+1.74, CI +1.08 to +2.40) | 36.89% (+0.31, CI +0.11 to +0.51) |
| 9B LM and masked LMs | 40.91% (+2.06) | 26.35% (+2.10, CI +1.48 to +2.74) | 38.46% (+1.89, CI +1.60 to +2.17) |
| all three (beam score only) | 40.70% (+1.85) | 26.58% (+2.33, CI +1.70 to +2.99) | 38.45% (+1.88, CI +1.59 to +2.16) |

The language-model evidence as a whole is the gain (without it the system is Auto-AVSR's 1-best: 26.36% / 38.45%);
the 9B LM and the two masked LMs largely replace each other (either alone keeps most of it). An all-9B scorer set
(no masked LMs) costs 0.6 on Seamless; a set without the 9B (masked LMs only, about 0.1 GPU-s per clip) costs 0.2.
Head C's phone evidence is worth 0.3 on Seamless and 0.2 on WildVSR and nothing measurable on LRS3 test, and only
beside a language model: without one it does not help (40.91% with it, 40.70% without).

**5. Wide beam through the 9B (declared test read).** Both arms: 60 phone paths per clip through the same 9B decode
and ranker pass, reranker fitted on seamless-b1a only (2,535 clips).

| | candidates per clip | b1a 5-fold CV | LRS3 test | pool oracle |
|---|---|---|---|---|
| three new recognisers, 20 paths each | 32.1 | 44.82% (hidden=0 l2=1e-4) | 29.42% | 19.69% |
| one attention decoder, beam 60, 60 paths | 44.8 | 44.97% (hidden=16 l2=1e-3) | 29.33% | 19.10% |

Paired test difference -0.09 (CI -0.59 to +0.42; 124 better / 121 worse), CV apart by 0.15: equal by the declared
rule. The exported paths reproduce the PER figures of item 6 (test top 23.61%, oracle@60 14.77%; b1a 35.89 / 23.19%).
What this saves is models, not GPU time: the beam-60 decode costs 0.18 s per clip against 0.08 for each beam-20
decoder, and the 9B cost (60 paths) is the same. `tools/run-wide-beam`, `checkpoints/wide-beam-20261218`.

**6. Subagent figures recomputed from the saved outputs** (PER and WER with the repository's own functions):

| figure | reported | recomputed |
|---|---|---|
| top-path PER test / b1a: head C | 25.08 / 36.22% | same |
| attention 1, attention 2 | 23.66 / 35.98%, 23.83 / 36.21% | same |
| Auto-AVSR words -> phones | 19.63 / 31.38% | 19.62 / 31.31% |
| one decoder at beam 60: top, oracle@20, oracle@60 | 23.61 / 16.39 / 14.77% | same |
| three new recognisers' union (60 paths, 45.4 distinct) oracle | 15.30% | same |
| lexicon decoder b1a top-1 / oracle@20 (9B route 52.38 / 40.43%) | 49.22 / 36.13% | same |
| lexicon decoder test top-1 / oracle@20 (9B route 36.76 / 25.74%) | 34.13 / 23.32% | 34.19 / 23.46% (9B route 36.80 / 25.83%) |

Lexicon decoder LM text: none of the 491 test sentences of eight or more words occurs in it; 56 short generic test
sentences occur as whole lines ("thank you very much"). Its tuning used seamless-b1b rows :400 only. The decoder
itself was not rerun.

The audit's reranker rungs rerun with `seamless_reranker.py` (`--drop`, `--drop-capped`, `--only`). CV at the
audit's fixed configuration (hidden=16 l2=1e-4), then what full CV chooses here:

| rung | audit CV / test | rerun CV, same configuration | rerun, configuration by CV: CV / test |
|---|---|---|---|
| six sources, capped generations dropped | 43.74 / 28.62% | 43.74% | 43.53 / 28.66% |
| seven sources, capped dropped | 39.73 / 24.18% | 39.73% | 39.69 / 24.28% |
| three new recognisers only | 44.84 / 29.00% | 44.84% | 44.68 / 28.97% |
| six sources without the 9B ranker pass | 44.55 / 28.87% | 44.51% | 44.26 / 29.40% |
| six, no 9B LM and no masked LMs | 45.32 / 30.89% | not run | test at the audit's configuration 30.89% |
| seven, no 9B LM and no masked LMs | 41.10 / 26.49% | not run | test at the audit's configuration 26.42% |

One figure moves: without the ranker pass (36% of the 9B's time) the test cost here is +0.67 against the six-source
28.73% (CI +0.26 to +1.08; 74 better / 119 worse), not the audit's +0.25; CV says +0.7 in both.

GPU cost of the direct system from the stage logs of full runs: LRS3 test (1,321 clips) encoder 0.002 + 60-best
beam 0.069 + 9B LM 20 x 8.2 ms + RoBERTa 0.020 + BERT 0.019 = 0.27 s per clip; Seamless 0.25; WildVSR (6 s clips,
thermal pauses included) 0.60. The geometry pick adds about 0.05 s per clip. Per 20-path source through the 9B on
test: generate 0.79-0.85 + rank 0.45-0.49 = 1.25-1.34 s per clip. Model loading and CPU stages excluded.

**What the checks change.**

| System (LRS3 test, 1,321 clips) | GPU s / clip | WER |
|---|---|---|
| Auto-AVSR joint beam, 1-best | 0.05 | 26.36% |
| seven sources through the 9B + evidence chooser | 10.5 + chooser | 23.93% |
| direct, raw crops | 0.27 | 24.25% |
| direct, repaired test crops | 0.32 | 23.33% (23.44% with the reranker fitted on raw crops) |
| + chooser (4 passes of the 9B over the top 10, about 0.4 s by file times) | about 0.7 | 22.96% |

Held: the lean and direct systems, the recogniser and lexicon-decoder tables, the audit's CV figures, the direct
system's cost, "one decoder at a wide beam equals three recognisers" (now through the 9B, not only as oracle phone
error). Changed: (1) the three small gains stack to 22.96%, the best figure so far, at about 0.7 GPU-s per clip;
(2) the crop repair is specific to the LRS3 test crops: no gain on our own Seamless crops, a worse 60-best oracle
there, and no need to repair the fitting clips; (3) dropping the 9B ranker pass costs more on test here (+0.67)
than the audit reported; (4) in the direct system the 9B LM and the masked LMs are substitutes: an all-9B scorer
set costs 0.6 on Seamless, a set without the 9B costs 0.2.
Not checked: the lexicon decoder itself and the seen/unseen PER doubling were not rerun (figures recomputed from
saved outputs only); a zoom range below 0.86; the stacked system on WildVSR (no repair or chooser run there).

### Wider zoom range, all options pooled, the stack on WildVSR: declared before running, 2026-12-20

1. **Zoom below 0.86.** The picks lean to the smallest zoom (33% of LRS3 test, 25% of Seamless; label-free counts).
   The grid gets two more steps down, 0.74 and 0.80 (35 variants, `pick_crop_geometry.py --zooms`); nothing else
   changes. One test read: the direct system on the 35-variant picks (reranker fitted on raw Seamless, hidden=64
   l2=1e-4) against the same on the 25-variant picks (23.44%). Rule: the runs below use the 35-variant crops only if
   the 95% interval of this paired difference excludes zero in their favour, otherwise the existing 25-variant
   crops. This is one choice made on the test set, taken only on a clear difference.
2. **All options pooled.** One candidate pool from all eight sources: the six own phone sources through the 9B,
   Auto-AVSR's phones through the 9B, Auto-AVSR's word hypotheses (direct). All scorers: 9B ranker pass, 9B LM,
   both masked LMs, head C's phone evidence, agreement with Auto-AVSR's 5-best, path scores; capped generations
   dropped. (a) Raw crops, existing outputs: 5-fold Seamless CV against the direct system's 38.85% measures whether
   pooling helps; test read against direct (24.25%) and seven sources (24.38%). (b) Repaired test crops: the six own
   sources rerun on the picked test crops through the 9B (the other two exist), reranker fitted on the raw Seamless
   clips with the configuration (a)'s CV chose, test read against the direct system on the same crops (23.44%).
   (c) The listwise chooser retrained on (b)'s top-10 lists (same recipe and 400 holdout clips), against (b) and
   against the current best stack (22.96%). (b) and (c) run whatever (a) shows; (a)'s CV says whether to expect a gain.
3. **Stack on WildVSR.** The 22.96% stack as it stands, nothing refitted: crop repair, direct candidates, reranker
   fitted on the picked Seamless clips (hidden=16 l2=1e-4), the chooser trained 2026-12-18 (weight from the same 400
   holdout clips). All 2,854 clips, against the direct system on the authors' crops (36.58%); the chooser's share
   against the reranker on the same repaired crops.

Not in the pool: the lexicon decoder and the wide-beam recogniser (each replaces a part at equal accuracy and has no
outputs on the full fitting sets).

### Results, 2026-12-20

**1. Zoom below 0.86: no gain.** With 35 variants the picks spread out (zoom 0.74 / 0.80 / 0.86 / 0.93 / 1 / 1.08 /
1.16: 13.6 / 10.5 / 19.5 / 17.7 / 13.9 / 10.6 / 14.1% of the 1,321 test clips); the pile-up at 0.86 was partly an
edge effect, and 24% of clips take one of the two new zooms. The direct system on these picks reads 23.60% against
23.44% on the 25-variant picks: +0.16 (CI -0.32 to +0.62; 40 better / 56 worse), pool oracle 14.19% against 14.09%.
By the declared rule the runs below stay on the 25-variant crops. `tools/run-combined zoom`,
`checkpoints/seamless-reranker-direct-stab8geo35-rawfit-20261220`.

**2 (a). All eight sources pooled, raw crops** (`checkpoints/combined-raw-20261220`; 79.4 candidates and 48 features
per clip, capped generations dropped):

| | Seamless CV | LRS3 test | pool oracle |
|---|---|---|---|
| direct alone | 38.85% | 24.25% | 13.92% |
| seven sources through the 9B | 39.73% | 24.38% | 12.70% |
| all eight pooled (hidden=16 l2=1e-4) | 39.16% | 23.88% | 12.31% |

Test: against direct -0.38 (CI -0.84 to +0.08; 97 better / 78 worse), against seven sources -0.51 (CI -0.85 to
-0.16; 71 / 48). On Seamless the pool is 0.3 worse than the direct candidates alone, on LRS3 test 0.4 better with an
interval that includes zero: the measure says no gain from adding the 9B phone decodes to the direct candidates;
the test point estimate leans the other way, as it did for seven sources against the lean system.

**2 (b). All eight sources pooled, repaired test crops: no gain over the direct candidates alone**
(`checkpoints/combined-stab8geo-20261218`; the six own sources rerun on the picked crops through the 9B, 20 paths
each; the same reranker as (a), fitted on the raw Seamless clips; `tools/run-combined sources`, then `rerank`):

| | LRS3 test | pool oracle | top-10 oracle |
|---|---|---|---|
| direct alone, reranker fitted on raw Seamless | 23.44% | 14.09% | |
| direct alone, reranker fitted on picked Seamless | 23.33% | 14.09% | 15.17% |
| all eight pooled, raw crops (a) | 23.88% | 12.31% | |
| all eight pooled, repaired crops | 23.45% | 12.47% | 15.44% |

Declared read, against direct on the same crops: +0.01 (CI -0.34 to +0.38; 63 better / 56 worse). Diagnostics:
against direct fitted on picked Seamless +0.12 (CI -0.28 to +0.55; 76 / 74); against the pool on raw crops -0.43 (CI
-1.39 to +0.55; 218 / 190). The 60 extra candidates per clip lower the pool oracle from 14.09% to 12.47%, but the
ten the reranker ranks first are no better than the direct system's ten (15.44% against 15.17%): the added correct
sentences stay out of reach. The 0.4 that pooling showed on raw crops in (a) is gone once the crops are repaired,
which agrees with the Seamless CV: the 9B phone decodes add nothing to Auto-AVSR's own hypotheses once those are
candidates.

**2 (c). Chooser retrained on (b)'s top-10 lists: 23.04%, equal to the direct stack's 22.96%**
(`checkpoints/combined-stab8geo-20261218/chooser`; same recipe, 9,141 training lists, the same 400 holdout clips;
`tools/run-combined chooser`):

| | LRS3 test | against |
|---|---|---|
| (b), reranker on all eight sources | 23.45% | |
| chooser alone | 24.44% | (b): +0.99 (CI +0.32 to +1.65; 169 better / 266 worse) |
| reranker + chooser (weight 10) | 23.04% | (b): -0.42 (CI -0.98 to +0.13; 151 / 147) |
| | | direct stack, 22.96%: +0.07 (CI -0.46 to +0.60; 119 / 121) |

Holdout 39.83% reranker / 38.16% chooser / 37.47% mixed at weight 10 (direct lists: 39.90 / 37.50 / 37.19). Every
major option in one system (eight sources, three language models, agreement features, crop repair, chooser) lands
where the direct stack already was. The six phone sources cost 32 to 34 minutes each on the 1,321 clips, about
1.5 s a clip each with thermal pauses, against 0.27 s for the direct system and 0.4 s for the chooser; they buy nothing on Seamless CV,
on raw LRS3 crops within noise, or on repaired crops with or without the chooser. The best system stays direct
candidates + crop repair + chooser, 22.96%.

**3. The stack on WildVSR: no gain over the plain direct system** (2,854 clips; `tools/run-combined wildvsr*`):

| | WER | against |
|---|---|---|
| Auto-AVSR 1-best, authors' crops / repaired crops | 38.40% / 38.52% | +0.11 (CI -0.30 to +0.52; 803 better / 820 worse) |
| direct system, authors' crops | 36.58% | |
| direct system, repaired crops (reranker fitted on picked Seamless) | 36.92% | direct on authors' crops: +0.34 (CI -0.08 to +0.74; 764 / 813) |
| + chooser (weight 10; holdout figures identical to the LRS3 run) | 36.76% | the row above: -0.16 (CI -0.37 to +0.07; 516 / 476) |
| | | direct on authors' crops: +0.18 (CI -0.24 to +0.61; 870 / 896) |

Picks by zoom 26.6 / 23.5 / 21.9 / 12.4 / 15.6%, unchanged crop 2.8%; pool oracle 30.22% (29.62% on the authors'
crops). The chooser alone is worse than the reranker (37.18%, +0.27, CI +0.02 to +0.53). On crops made the standard
way the repair does nothing, as on Seamless, and the chooser's share is 0.2 with an interval that includes zero.
What carries to WildVSR is the rescoring of Auto-AVSR's hypotheses (38.45 -> 36.58%); the two additions that brought
LRS3 test from 24.25% to 22.96% are an LRS3-crop repair and a small chooser effect.

### Crop views that vote, and a second lip-reading model: pilot on Seamless, 2026-12-24

Two upstream changes, piloted on the first 800 clips of seamless batch0001 (5,843 words; no LRS3 or WildVSR clip read).

**Views vote** (`VisualPhoneme/multiview_nbest.py`). Every clip is decoded as it is, stabilised, mirrored, and in its
most confident zoom/shift/mirror variants; each hypothesis of the pool is then scored under every view (0.9 attention +
0.1 CTC, the beam's own score) and the scores are averaged.

| Auto-AVSR, joint beam, no LM | 1-best | best of top 20 | best of pool | vs raw crop (95% CI) |
|---|---|---|---|---|
| raw crop | 41.78% | 25.40% | 25.40% | |
| stabilised | 39.86% | 24.01% | 24.01% | -1.92 (-3.13 to -0.68) |
| most confident variant (the 2026-12-18 repair) | 40.92% | 25.33% | 25.33% | -0.86 (-2.26 to +0.65) |
| 7 views vote | 38.92% | 22.93% | 17.68% | -2.86 (-4.02 to -1.64) |
| 11 views vote | 38.95% | 23.21% | 16.91% | -2.82 (-3.99 to -1.64) |

**A second model** (`VisualPhoneme/raven_encoder.py`): BRAVEn Large with self-training (MIT code, public weights,
published 20.9% on LRS3 test), trained independently of Auto-AVSR. Our port loads its weights strictly; it was not
compared with the authors' code. Alone it is weaker here: 45.58% raw, 43.57% with 11 views. Each model then scores the
other's sentences (`VisualPhoneme/multiview_cross.py`); 1-best by the weighted mean of the two scores:

| weight of BRAVEn | 0 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| 1-best, pooled hypotheses | 38.94% | 37.41% | 37.74% | 37.91% | 38.35% |

At 0.2: -1.54 against Auto-AVSR's voting views (CI -2.46 to -0.68), best of top 20 21.84%, of the pool 14.53%.
The weight is read on the same clips; the reranker will fit its own.

### Voting views in the direct system: declared before running, 2026-12-24

- Views: Auto-AVSR 7 per clip, BRAVEn 4 (43.35% in the pilot with 4, 43.57% with 11), for all 9,916 Seamless clips, LRS3
  test and WildVSR, always starting from the raw crops. Each model scores the other's sentences.
- Candidates: the best 20 distinct phone strings of the pool. (a) Auto-AVSR's voting views alone; (b) both models, the
  order given by 0.8 Auto-AVSR + 0.2 BRAVEn (the pilot's weight; Seamless). Reranker features as in the direct system,
  plus the second model's own score. 9B LM, both masked LMs and head C's phone evidence unchanged (head C on the
  picked crops of both sides).
- Gate: 5-fold Seamless CV below the direct system's 38.85%. (a) and (b) are each read once on LRS3 test (against the
  direct system on picked crops, 23.33%, and on raw crops, 24.25%) and on WildVSR (against 36.58%), whichever passes.
- Then the listwise chooser retrained on the better of the two by Seamless CV, against the 22.96% stack.
- If the larger model of the second family (USR 2.0 Huge, published 17.6%; its download is over quota today) arrives,
  it replaces BRAVEn only if it is better on the same 800 Seamless pilot clips.

### FLARE replaces BRAVEn as the second model: Seamless pilot and declaration, 2026-12-24

FLARE Large (arXiv 2610.19559, code and weights MIT; published 15.9% LRS3 with face and lip video, 36.9% WildVSR lip-only)
ported in `VisualPhoneme/flare_encoder.py`: lip stream only, face features zero, attention decoder only (no CTC head).
Checks: strict weight load, beam score equals recomputed score, 23.8% on 12 LRS3 validation clips (seen in its training;
a wiring check). Not compared with the authors' code. Its views are raw, stabilised, mirrored (no confidence to pick more).

Same 800 Seamless clips as the BRAVEn pilot (5,843 words, no LM):

| | 1-best | oracle@20 | pool oracle | against Auto-AVSR's 7 views (95% CI) |
|---|---|---|---|---|
| Auto-AVSR, 7 views | 38.92% | 22.93% | 17.68% | |
| FLARE raw / stabilised / 3 views | 41.13 / 39.24 / 39.04% | 23.21% (3 views) | 20.62% | |
| + BRAVEn, weight 0.2 (its best) | 37.41% | 21.84% | 14.53% | -1.54 (-2.46 to -0.68) |
| + FLARE, weight 0.2 | 35.55% | 20.52% | 13.86% | -3.37 (-4.31 to -2.43) |
| + FLARE, weight 0.5 | **34.49%** | 19.36% | 13.86% | -4.43 (-5.75 to -3.17) |

Weights 0.3 to 0.6 give 34.90 to 34.37%. Dividing FLARE's score by length makes it worse (39.04 -> 41.21%). FLARE and
BRAVEn were not compared clip by clip (BRAVEn's cross scores were not kept).

Changes to the declaration above, made before any LRS3 or WildVSR read of either mix: (b) is Auto-AVSR + FLARE at weight
0.5 (fixed here) instead of + BRAVEn at 0.2, and BRAVEn is not decoded on the other sets. Gate, baselines, one read per
passing system and the chooser step are unchanged. USR 2.0 Huge would have to beat 34.49% on these clips. Caveats: the
weight was picked on 800 clips that are also in the Seamless CV; the authors removed LRS3 test IDs from AVSpeech, but
nothing is said about WildVSR's videos in their AVSpeech and AVYT data, so a WildVSR gain is weaker evidence.

### Result (a), Auto-AVSR's voting views alone: gate passed, 22.05% LRS3, 35.72% WildVSR, 2026-12-24

| | Direct system before | 7 voting views | difference (95% CI) |
|---|---|---|---|
| Seamless, 5-fold CV (gate) | 38.85% | **37.17%** | |
| LRS3 test, 1,321 clips | 23.33% (picked crops) | **22.05%** | -1.28 (-1.98 to -0.61) |
| WildVSR, 2,854 clips | 36.58% | **35.72%** | -0.86 (-1.22 to -0.49) |

CV chose hidden 16, l2 1e-4. Oracle of the 20 candidates: 11.88% LRS3, 28.28% WildVSR. The LRS3 result starts from raw
crops (24.25% before on raw crops) and needs no per-clip crop picking. Without any chooser it is below the 22.96% stack
(not compared clip by clip). One declared read of each test set; `tools/run-multiview score solo`, `rerank solo`.

### Result (b), Auto-AVSR + FLARE: gate passed, 17.90% LRS3, 32.42% WildVSR, 2026-12-24

| | Direct system before | (a) Auto-AVSR 7 views | (b) + FLARE 0.5 | (b) against before (95% CI) | (b) against (a) |
|---|---|---|---|---|---|
| Seamless, 5-fold CV (gate) | 38.85% | 37.17% | **32.43%** | | |
| LRS3 test | 23.33% | 22.05% | **17.90%** | -5.43 (-6.50 to -4.41) | -4.16 (-5.06 to -3.26) |
| WildVSR | 36.58% | 35.72% | **32.42%** | -4.15 (-4.70 to -3.59) | -3.30 (-3.82 to -2.75) |

CV chose hidden 64, l2 1e-4. Oracle of the 20 candidates: 8.59% LRS3, 23.61% WildVSR.

Where it comes from (diagnostic on the test sets, from the saved files; nothing chosen from it):

| 1-best | LRS3 | WildVSR |
|---|---|---|
| Auto-AVSR, 7 views, no LM | 24.28% | 37.52% |
| FLARE, 3 views, no LM | 22.24% | 37.30% |
| mixed 0.5, no LM | 19.63% | 33.57% |
| mixed, LMs and reranker (b) | 17.90% | 32.42% |

- (b) beats FLARE alone by 4.35 points (3.40 to 5.34) on LRS3 and 4.87 (4.23 to 5.54) on WildVSR.
- FLARE alone is 6 points worse than its published 15.9% on LRS3: these are the third-party crops that cost Auto-AVSR
  the same, and no face stream. On WildVSR it is near its published lip-only 36.9%. No sign that it has seen LRS3 test.
- The gain is of the same size on Seamless (4.7), LRS3 (4.2) and WildVSR (3.3). WildVSR overlap with FLARE's
  AVSpeech/AVYT training data is still unknown.

Next, as declared: the 9B listwise chooser retrained on (b)'s Seamless lists (better CV than (a)), `tools/run-multiview
chooser flare`. Read once on LRS3 test, against (b)'s 17.90% and the 22.96% stack, and once on WildVSR against 32.42%.
The reported number is the combined one (weight fitted on the 400 held-out Seamless clips), whatever the outcome.

### Chooser on (b): 17.55% LRS3 (tie with the reranker), 31.93% WildVSR, 2026-12-24

Trained on all 9,295 Seamless lists; weight 10 fitted on the 400 held-out Seamless clips (32.95 -> 30.87% there).

| | Reranker (b) | Chooser alone | Combined (declared) | combined against (b) (95% CI) | against the best before today |
|---|---|---|---|---|---|
| LRS3 test | 17.90% | 19.10% | **17.55%** | -0.34 (-0.92 to +0.22), a tie | 22.96%: -5.41 (-6.47 to -4.38) |
| WildVSR | 32.42% | 32.61% | **31.93%** | -0.49 (-0.86 to -0.15) | 36.58%: -4.65 (-5.17 to -4.12) |

53.8% of LRS3 clips are fully correct. As on 2026-12-18 the chooser is worth about 0.3 to 0.5 points; on LRS3 that is
within noise, so (b) without it is nearly as good and needs no trained 9B. Oracle of its 10 candidates: 9.54% LRS3.

### Realigned LRS3 test crops: where they are broken, a repair, declaration, 2026-12-25

**Original video: closed.** The official page (mm.kaist.ac.kr/datasets/lip_reading) says downloads are no longer available; the
raw mirror found on Hugging Face is disabled (DMCA), and its test split was the same `mattymchen/lrs3-test` crops.

**What is on disk.** `LRS3_landmarks/test` holds original-frame landmarks for all 1,321 test clips under their video names.
The crops keep that archive's folder order (whole videos, clips shuffled inside), so crops and landmark files can be
matched from clip lengths plus mouth/nose shape over time, without transcripts (shape alone: 331 of 339 validation clips
right among 339 rivals). 1,239 matches are certain; the other 82 clips stay untouched.

**The damage** (FAN points in the crop against the matched landmarks): the mean zoom is right (0.99; 0.98 on correct
validation crops), position is not: wobble p90 12.6 px against 3.4 px. In the worst clips the crop jumps to a cheek or ear
or loses the mouth. Diagnostic on test labels, chosen from nothing: the 17.90% system makes 13.7% errors on the fifth of
clips with the smallest offset and 27.8% on the largest (harder poses are part of that; rank correlation with yaw 0.24).

**The repair** (`VisualPhoneme/realign_test_crops.py`): frames more than 6 px off are shifted to the standard place.
Chosen on LRS3 validation clips with synthetic damage (greedy word CTC of Auto-AVSR, always followed by the stabiliser):

| | set A, 240 clips | severe part | set B, 300 fresh clips | severe part |
|---|---|---|---|---|
| correct crops | 16.88% | 16.0% | 17.34% | 13.5% |
| damaged, stabilised (what we do now) | 21.61% | 32.6% | 24.39% | 33.7% |
| shift frames > 6 px off | 20.88% | 25.5% | 23.76% | 28.3% |
| difference (95% CI) | -0.73 (-1.75 to +0.21) | | -0.63 (-1.52 to +0.24) | |

Set A chose the method among about 25 variants, set B confirms it. Worse than the stabiliser alone: correcting every frame
(FAN is 2-3 px off), centring the mouth without the landmarks (+2.3 / +3.8), filling lost pixels from other frames.

**Declared before any score on repaired test crops** (`tools/run-realigned`): 10,039 of 75,626 frames shifted in 737 clips.
Those clips are decoded again by both models; nothing is refitted (reranker configuration and Seamless lists, chooser
adapter as on 2026-12-24; head C's evidence keeps its crops). One read. Primary: with the chooser, against 17.55%.
Secondary: reranker only, against 17.90%. It becomes the reported LRS3 system only if the primary difference is below
zero with a 95% CI that excludes zero; otherwise it is logged as a tie. The gain expected is well under a point.

### Result: realigned test crops, no gain (17.78% against 17.55%, a tie), 2026-12-25

| LRS3 test | original crops | realigned | difference (95% CI) |
|---|---|---|---|
| with the chooser (primary) | 17.55% | 17.78% | +0.23 (-0.26 to +0.74; 64 better / 65 worse) |
| reranker only | 17.90% | 18.22% | +0.32 (-0.19 to +0.84; 45 / 63) |

By the declared rule the reported system stays on the original crops, 17.55%.

Why (diagnostic on test labels, 737 changed clips, each model's own voted 1-best, no LM): the repair helps Auto-AVSR and
hurts FLARE, and in the mix the two cancel. It was chosen on validation with Auto-AVSR only, which was an omission.

| | original | realigned | difference (95% CI) |
|---|---|---|---|
| Auto-AVSR, 7 views | 24.71% | 23.19% | -1.52 (-2.42 to -0.62) |
| FLARE, 3 views | 22.46% | 23.72% | +1.26 (+0.43 to +2.12) |

**Repair for Auto-AVSR only, FLARE on the original crops: not run on test.** The idea came from the test diagnostic above,
so it needed validation support first: 260 synthetically damaged LRS3 validation clips that the gate changes (seen in
training by both models), beam 1-best of one stabilised view, no LM.

| | correct crop | damaged | damaged, realigned | difference (95% CI) |
|---|---|---|---|---|
| Auto-AVSR | 9.42% (not stabilised) | 15.65% | 15.32% | -0.33 (-1.77 to +1.04) |
| FLARE | 18.35% (not stabilised) | 19.93% | 20.49% | +0.56 (-0.59 to +1.84) |

Same directions as on test, both within noise: no confirmation, so no second test read. FLARE loses far less than
Auto-AVSR from misplaced crops (1.6 against 6.2 points here), so crop position is unlikely to explain most of its gap
to the published 15.9%; the missing face stream is untested. `realign_test_crops.py` stays as a tool, not in the system.

### FLARE + LLM on our crops, a comparison: declared before running, 2026-12-25

Question: is FLARE-LLM (published 13.2% LRS3 with face and lip video, 34.3% WildVSR lip-only) better than our system on the
same input, or is its LRS3 lead the video? Its LLM (Qwen2.5-7B + LoRA) reads the visual features; ours picks among finished
sentences. Comparison only: the system stays all-9B, and both downloaded models are deleted afterwards.

- `VisualPhoneme/flare_llm_baseline.py`: the FLARE encoder we already use (the authors froze it), their projection and LoRA
  (huggingface.co/Anony94/FLARE-checkpoints, lipreading_exp_2_large_face_lip_s2, sha256 412a92e1...) on Qwen/Qwen2.5-7B.
  Lips only, face features zero, their prompt, beam 30, temperature 1.2. Our port, not compared with the authors' code.
- Seamless first, the 800 pilot clips: raw crop (the published recipe), stabilised crop, and a vote of our three FLARE views.
  FLARE's small decoder has 41.13 / 39.24 / 39.04% there, the mix with Auto-AVSR 34.49%.
- The recipe with the lowest Seamless WER is read once on LRS3 test (against 17.55%, and FLARE's small decoder 22.24%) and
  once on WildVSR (against 31.93% and 37.30%). The raw-crop row is reported beside it as the published recipe.
- Reading: if it beats 17.55% on LRS3 (CI below 0), feeding visual features to the LLM is worth pursuing for the 9B. If not,
  the published lead is mostly the video.

### Our own face + lip phone model, pilot: declared before running, 2026-12-25

Aim (user): one lip reader of our own, with face and lips, feeding the 9B, instead of combining published models. First
question: does the whole face help a phone model trained from scratch, with no other lip reader involved?

- Data: LRS3 trainval, about 31 h, human transcripts (`VisualPhoneme/face_lip_crops.py`): the whole frame at 96x96 and the
  mouth crop at 96x96. Dev is 5% of the talks, never trained on; the old validation set shares 889 of its 913 talks with the
  training clips, so it cannot be used here.
- Model (`VisualPhoneme/train_face_lip.py`): two ResNet-18 branches, conformer of 8 layers and width 384, phone CTC, 52M
  parameters. Each training clip is shown with both branches (50%), lips only (25%) or face only (25%), 30 passes. The last
  pass is read, not the best one. Wiring check: 32 clips are memorised to 0% PER with every input.
- Primary: dev PER with face + lips minus lips only, 95% CI from resampling talks. The face helps if the CI is below 0.
  Secondary: face only; the same difference by head turn (0-15, 15-30, over 30 degrees), where the face should help most.
- Limits: one model answers for all inputs, so "lips only" is not a model trained on lips alone; a speaker can appear in
  two talks. PER will be far above the pretrained readers'; only the difference between inputs is the result.

### FLARE + LLM result: 20.29% on our LRS3 crops, worse than our 17.55%, 2026-12-25

Port check on 60 LRS3 clips FLARE was trained on: small decoder 14.67% (3 views), LLM 10.68% (raw crop). Then:

| | Seamless, 800 clips | LRS3 test | LRS3 against ours (95% CI) |
|---|---|---|---|
| FLARE, small decoder, 3 views | 39.04% | 22.24% | +4.69 (+3.73 to +5.71) |
| **FLARE + LLM, raw crop** (declared options: lowest on Seamless; also the published recipe) | 43.81% | **20.29%** | **+2.74 (+1.71 to +3.75)** |
| FLARE + LLM, stabilised / 3-view vote | 44.57 / 44.81% | 20.70 / 19.55% | +3.15 / +2.00 (+0.98 to +3.02) |
| ours (two readers, reranker, 9B chooser) | | 17.55% | |

- By the declared reading: it does not beat 17.55% on the same input, so its published 13.2% needs the better video (face
  stream, official crops). The LLM does help FLARE on LRS3 (-1.96, CI -2.98 to -1.03) but hurts on unseen conversational
  video (+4.77, CI +2.68 to +7.02), where it writes fluent sentences unrelated to the lips. It is one model against our
  combination of two, so this does not show that our way of using an LLM is the better one.
- WildVSR: see the last section.

Scoring note: our references drop words written with digits ("35 years" -> "years"): 24 LRS3 and 152 WildVSR clips. With the
references as written our system has 17.60% (not 17.55%) on LRS3 and 31.96% (not 31.93%) on WildVSR; digits read as spoken
words 17.44 / 31.66%. All comparisons in this file use the same references for every system.

### Own face + lip pilot result: no difference, but the face branch never learned to read, 2026-12-25

Last pass (30 of 30), 1,549 dev clips from 199 unseen talks. Greedy PER:

| Clips | Face + lips | Lips only | Face only | Face + lips minus lips (95% CI, talks resampled) |
|---|---|---|---|---|
| all | 62.76% | 62.76% | 91.50% | 0.00 (-0.06 to +0.07) |
| turned 0-15 degrees | 62.03% | 62.04% | 91.66% | -0.01 (-0.08 to +0.07) |
| 15-30 | 62.85% | 62.80% | 91.61% | +0.05 (-0.06 to +0.16) |
| over 30 | 63.94% | 63.98% | 91.10% | -0.04 (-0.16 to +0.08) |

- By the declared reading: the face does not help this model, at any head angle.
- This does not answer whether a face can help. Diagnosis after the result (60 training and 60 dev clips, 60-130 frames):
  face only gives 91.2% PER on clips it was trained on, writes 0.12 phones per reference phone, and in the 4 clips printed
  wrote the same "AH IH AH AH AH". The joined model ignores the face, so face + lips is the lips-only model.
- Likely reasons, not tested: the whole 224x224 frame scaled to 96x96 leaves the mouth only a few pixels high, and the lip
  branch learns first, so little pushes the face branch to learn. The 32-clip wiring check did not catch this, because
  a model can memorise 32 clips without reading lips.
- The lip branch is also far from trained: 61.8% on training clips against 62.3% on dev clips (same 60 + 60). It underfits,
  so more video alone would not fix this pilot.
- Before any longer run, the face branch must read by itself: a tighter face crop with more pixels, and starting from the
  trained lip branch's weights or training face only first.

### FLARE + LLM on WildVSR: 37.79% against our 31.93%, 2026-12-25

All 2,854 clips, read once; raw crop is the declared row.

| | WER | against ours (95% CI) | against FLARE's small decoder, 3 views |
|---|---|---|---|
| **FLARE + LLM, raw crop** | **37.79%** | **+5.86 (+4.29 to +7.54)** | +0.49 (-1.09 to +2.20) |
| FLARE + LLM, stabilised / mirrored / 3-view vote | 37.35 / 36.67 / 40.52% | +5.42 / +4.74 / +8.59 | +0.05 / -0.62 / +3.22 |
| FLARE, small decoder, 3 views | 37.30% | +5.37 (+4.69 to +6.07) | |
| ours | 31.93% | | |

- The LLM does not help FLARE here (a tie), as opposed to LRS3 (-1.96).
- Our run is 3.5 points worse than the published lip-only 34.3%, while FLARE's small decoder is close to its published 36.9%.
  Not explained: crops, scoring rules or an error in our port are all possible, since the port was not compared with the
  authors' code. The published 34.3% is also above our 31.93%, so the ranking on WildVSR does not depend on it.
  The same doubt applies to the LRS3 figure: part of the gap from 13.2% to 20.29% could be the port, not the video.
- Outputs are in `checkpoints/flare-llm-20261225/`. The FLARE + LLM weights and Qwen2.5-7B were deleted, as agreed.

### Can the face branch read at all: declared before running, 2026-12-26

- Input: the aligned face, brows to chin, 144x144 at the mouth crop's scale (`face_lip_crops.py --aligned-faces`; the mouth
  crop is exactly a sub-window, checked on 64 clips), 132x132 after cropping. Same clips and same dev talks as the pilot.
- Model: the pilot's lip branch and conformer, last pass, given the face instead of the mouth
  (`train_face_lip.py --init`), 10 passes, otherwise the same settings. Dev PER is also reported before training.
- Reading, last pass (not best), against 91.50% for the failed face branch and 62.76% for lips only: at or below 70% the
  branch reads, and face + lips is compared again; 70-80% is partial; above 80% we stop.
- Limits: this only tests whether the branch learns. It has had 10 more passes than the lips-only model, so a lower PER than
  62.76% would not show that the face is better than the mouth; that needs the mouth crop trained for the same 10 passes.

### The face branch reads: 61.47% PER from the face alone, 2026-12-26

Last of 10 passes, 1,549 dev clips from 199 unseen talks: 61.47% (95% CI 60.42-62.54), from 88.50% before training and
91.50% for the pilot's failed face branch. It passes the declared 70%. The pilot's lips-only 62.76% is not a fair reference
(10 passes fewer).

### Mouth, face or both, same start and same training: declared before running, 2026-12-26

- Three models, one per view, all from the pilot's lip branch with the settings of the run above (10 passes, same seed and
  batches): `--view face` (done, 61.47%), `--view mouth` (the mouth cut out of the same face crop) and `--view both` (each
  branch starts as a copy of the lip branch). Checked: `mouth` equals the pilot's lips-only output exactly before training.
- Primary, last pass: dev PER of both minus mouth, 95% CI from resampling talks. The face helps if the CI is below 0.
  Secondary: face minus mouth, both minus face, and both minus mouth by head turn (0-15, 15-30, over 30 degrees).
- Limits: one seed each, so a difference under about a point could be training noise even with a CI below 0; `both` has a
  second visual branch in use; the start was trained on mouth crops, which favours the mouth.

### Mouth, face or both: no measurable difference at this level, 2026-12-26

Last of 10 passes, 1,549 dev clips, 199 unseen talks, greedy PER; 95% CI from resampling talks.

| Clips | Mouth | Face | Both | Both minus mouth (primary) | Face minus mouth |
|---|---|---|---|---|---|
| all | 61.42% | 61.47% | 61.30% | -0.12 (-0.38 to +0.14) | +0.05 (-0.21 to +0.31) |
| turned 0-15 degrees | 60.62% | 60.87% | 60.67% | +0.04 (-0.38 to +0.47) | +0.24 (-0.15 to +0.61) |
| 15-30 | 61.36% | 61.32% | 61.04% | -0.32 (-0.85 to +0.21) | -0.04 (-0.60 to +0.55) |
| over 30 | 62.89% | 62.70% | 62.72% | -0.17 (-0.65 to +0.30) | -0.19 (-0.68 to +0.34) |

- By the declared reading the face does not help. Both minus face: -0.17 (-0.42 to +0.07). The gain is not reliably larger on
  turned heads (difference -0.21, CI -0.85 to +0.43).
- The face crop (which contains the mouth) is as good as the mouth crop alone, within about 0.3 points, even though the start
  was trained on mouth crops. A second mouth stream is therefore not needed at this level.
- All three are weak readers: about 55% PER on 800 training clips and 61.5% on 800 dev clips (checked after the result). They
  mostly underfit, with a 6.6-7.1 point gap to unseen talks. The published face gain (FLARE Base 32.9 -> 25.4% WER) is for a
  much better, pretrained reader; whether ours would show it once it reads well is not answered here.

### Our face-only model on nine times the video: declared before running, 2026-12-27

- Data: the 28.6 h of trainval clips so far plus the LRS3 pretrain segments (262,819 clips once every clip of our dev talks
  is removed; no test ids), human transcripts. They have no supplied landmarks, so `face_windows.py` runs FAN and stores one
  transform per frame; `train_face_lip.py --windows` crops from the videos while training, nothing else is written.
- Landmark check, 1,549 dev clips through the face-only model: supplied landmarks 61.47% PER, FAN on every frame 61.47%,
  every 2nd frame 61.87%, every 5th 62.88%. Every 2nd is used (about 3 h instead of 5.6 h); dev keeps the supplied landmarks.
- Model: `checkpoints/face-alone-20261226` (61.47%) continued for 10 passes over all of it, same settings.
- After pass 2: go on only if dev PER is at or below 59%. Final reading: last pass, dev PER with CI from resampling talks, and
  the gap to training clips. The aim is a reader good enough to feed the 9B; for scale, head C on the pretrained Auto-AVSR
  encoder has 26.9% on LRS3 test-select, a different set of clips.

### Large face-only run stopped after pass 2: 63.22%, above the declared 59%, 2026-12-27

Dev PER 61.47% before, 64.67% after pass 1, 63.22% after pass 2, so the run was stopped as declared (`last.pt` can go on).
262,749 of 262,819 clips got landmarks.

- The check was badly chosen: it reads the model while the learning rate is near its peak (4.5e-4 of 5e-4). The three small
  10-pass runs also got worse there (67.66-67.90% after pass 2, at the same rate) and fell to 61.3-61.5% only as the rate
  went down. That was visible before this rule was declared. At the same rate the large run is about 4.5 points better, after
  ten times the steps, so this neither passes the rule nor shows that more video does not help.
- It is learning slowly: training loss 2.52 to 2.46 over the two passes. PER (greedy) on 800 trainval training clips 62.61%,
  1,500 new training clips 66.18%, dev 63.22%: no gap to its own training clips, so it underfits and more video is not what
  limits it at this stage. The new clips are harder (66.0% for the small model too).
- Possible limit, not tested: about 0.45 phones per video frame (over 0.6 in 8% of clips) leaves CTC little room at one output per frame. Our phone
  heads on the Auto-AVSR encoder use two outputs per frame.

### Fair check of the large run, and two outputs per frame: declared before running, 2026-12-27

Two runs, one pass each over the same 283 h, both from the large run's pass 2 (63.22%), same seed and batches, with the learning
rate warmed up and then brought all the way down within the pass: (A) unchanged, one output per frame; (B) `--outputs 2`, each
output starting as a copy of the old one, so it starts with the same greedy phones (checked on 8 clips).
Reading at the end of the pass, dev PER: A at or below 59% passes the fair check. B minus A with a 95% CI from resampling
talks says whether two outputs help. If neither is at or below 59%, this design is not scaled further. One seed each.

### Fair check 59.55%, two outputs per frame 60.32%: neither reaches 59%, 2026-12-28

| Last pass, 1,549 dev clips | Dev PER (95% CI) | 800 trainval training clips | 1,500 new training clips |
|---|---|---|---|
| small run (28.6 h, 10 passes) | 61.47% (60.42-62.54) | 54.84% | 65.99% (not trained on) |
| A: large run, rate brought down, one output | 59.55% (58.35-60.78) | 57.81% | 62.10% |
| B: the same with two outputs per frame | 60.32% (59.20-61.44) | 58.61% | 62.86% |

- By the declared reading this design is not scaled further. A misses 59% by 0.55 points; its interval includes 59%.
- Two outputs do not help: B minus A +0.77 (+0.50 to +1.02), a small difference from one seed each. CTC room is not the limit.
- Large minus small: -1.91 (-2.26 to -1.55), so ten times the video helped a little. A is only 1.7 points better on
  training clips than on dev: the model still underfits. Errors on 150 dev clips (A): 31% substitutions, 27% deletions, 2% insertions.

### Telling the model when each phone happens: declared before running, 2026-12-28

- Labels: `audio-teacher-full-forced`, accepted ones only: 28,241 of 30,408 training clips (an earlier count of 29,581
  included rejected ones). They mark each phone by a point of about 20 ms, not an interval, so each frame takes the nearest
  phone within 0.1 s, else silence (`frame_phones`). From audio and human transcripts, no lip reader involved.
- Check against LRS3's official word times, for the 2,923 clips of 500 talks whose sentence is also in pretrain, after removing one offset
  per clip: word centres 13 ms off at the median, 48 ms at 90%, 73 ms at 95% (a frame is 40 ms). A constant offset would not show.
- Test: the face-only run again (same start, clips, seed, 10 passes) plus frame cross entropy at weight 1 on a separate layer
  that is not used for reading (`train_face_lip.py --timing`). Before training the phone output is unchanged.
- Reading, last pass, dev PER against 61.47%, 95% CI from resampling talks: at or below 58.5% the timing clearly helps and the
  same labels are worth making for the large set (LRS3 supplies its word times). Above it, no more training from scratch this way.

### Phone timing: 60.39%, above the declared 58.5%, 2026-12-28

| Last pass, 1,549 dev clips | Dev PER (95% CI) | 800 trainval training clips |
|---|---|---|
| small run, no timing | 61.47% (60.42-62.54) | 54.84% |
| the same with timing | 60.39% (59.20-61.58) | 53.61% |

- Timing minus none: -1.08 (-1.39 to -0.76), a small real gain from one seed each. By the declared rule: no more training from
  scratch this way, and no timing labels for the large set.
- The frame layer does learn: on 362 labelled dev clips it names the phone of a voiced frame 33.1% of the time (top 3 61.0%,
  top 5 74.5%; always the commonest phone 8.5%), against 36.0% on training clips.
- Missing timing is therefore not the main limit. On 400 dev clips: 33.5% substitutions, 31.6% deletions, 1.0% insertions (without
  timing 34.0 / 31.4 / 1.1); both write about 0.7 phones per true phone. Deletions did not fall.
- Not separated: too few training passes, too small a model, or a poor starting point. All three small runs had 10 passes over 28.6 h.

### Our reader from an encoder pretrained without transcripts: declared before running, 2026-12-28

- Start: BRAVEn Large, video encoder after self-supervised pretraining only (LRS3 + VoxCeleb2 + AVSpeech video, no transcripts;
  MIT, github.com/ahaliassos/raven). Not Auto-AVSR: it was trained on the transcripts of our dev talks, and there is no labelled
  face video here that it has not seen (LRS3 test is mouth crops only). BRAVEn's encoder may have seen the dev talks' video, not their
  words, so dev is slightly easier than new video. Weights load strictly; the port was not compared with the authors' code.
- Model (`PretrainedPhones`): the mouth, cut from the aligned face, through that encoder; with `--view both` our own face branch
  (from `face-alone-20261226`) is added to the encoder's input through a layer that starts at zero; new phone CTC output.
  Everything trains, lower layers slower (factor 0.75 per layer), whole layers dropped at up to 0.2 (RAVEn's published settings).
- Pilot: mouth only, 28.6 h, 3 passes at peak rates 3e-4, 1e-3 and 2e-3; lowest dev PER picks the rate.
- Test: mouth against mouth + face, 28.6 h, 10 passes, same rate and seed. Last pass, dev PER, 95% CI from resampling talks.
- Then both on all 283 h. The model with the face is the one carried on, as the project aims at, unless its CI against mouth only
  lies wholly above zero. For scale: from scratch 60.39% (28.6 h), 59.55% (283 h). One seed each.

### Rate pilot, and a warning about our dev talks, 2026-12-28

Mouth only, 28.6 h, 3 passes, dev PER: **13.86%** at 3e-4, 15.65% at 1e-3, 100% at 2e-3 (never left blanks). 3e-4 is used.
That is far below the 25.7% of the phone head on Auto-AVSR on LRS3 test, after three passes over 28.6 h, so it is not believed:
BRAVEn was pretrained on LRS3 video together with its audio, our dev talks included, and may remember what was said. "Slightly
easier" in the declaration above was too weak. Dev PER of these models is not comparable with the from-scratch runs.

Check on clips it has not seen, declared before running (`evaluate_face_lip.py`), with `enc-mouth-20261228` (10 passes, last):
- Seamless Interaction batch 0001, aligned faces (being cut again from the public videos; automatic transcripts), beside the
  phone head on Auto-AVSR (`autoavsr-phone-C-pretrainall`), which has not seen them either. 95% CI from resampling sessions.
- LRS3 test, one read, mouth crops, same two models. BRAVEn's authors do not say that test video was in the pretraining.
- From here on mouth against mouth + face is read on Seamless; dev is only reported. The rule for carrying the face on stands,
  applied to the Seamless difference. Seamless batch 0001 is a development set, nothing is trained on it.

### Our reader from a transcript-free encoder on clips it has not seen, 2026-12-28

`enc-mouth-20261228`: mouth only, 28.6 h, 10 passes, last pass. Dev PER 13.51%, but on unseen clips:

| Greedy PER (95% CI) | phone head on Auto-AVSR | ours | ours minus Auto-AVSR's |
|---|---|---|---|
| LRS3 test, 1,321 clips (one read) | 25.23% (23.97-26.50) | **22.78%** (21.57-24.00) | -2.46 (-3.20 to -1.74) |
| Seamless, 1,463 clips cut so far, 17 sessions | 37.04% (34.14-40.25) | 39.74% (37.17-42.69) | +2.71 (+1.82 to +3.47) |

- Our dev talks are indeed remembered (13.5% there, 22.8% on LRS3 test) and are not a fair measure for these models.
- The evaluator repeats the recorded 25.71% of the Auto-AVSR head on test-select as 25.70%.
- Ours was trained with 28.6 h of transcripts; Auto-AVSR with 3,448 h (many machine-made) and its phone head with about 300 h.
- Worse on conversation: TED talks are all it was trained to read. Next, besides the large LRS3 runs: Seamless batches other
  than 0001 as training data, leaving out every participant and session of batch 0001.

### Mouth + face, first try stopped: the face drowned the mouth, 2026-12-28

`enc-both-20261228` stood at 61.48% dev PER after 7 of 10 passes (mouth only 13.77% there) and was stopped, with the large runs that would have
copied it. BRAVEn's encoder takes very small inputs (rms 0.001 after its input layer); the face layer, though started at zero,
had grown to rms 0.027, 27 times the mouth. It says nothing about the face as such.

Second try, declared before running: the face is added at scale 0.001, and both models start from the trained mouth-only reader
(`--reader checkpoints/enc-mouth-20261228`), so the face joins a model that already reads. 28.6 h, 4 more passes, peak rate 3e-4,
same seed: `enc2-mouth` and `enc2-both`. Read once on all 5,070 Seamless clips of batch 0001, difference with 95% CI
from resampling sessions. Then 10 passes over all 283 h from the same reader: the face model first, unless its CI lies wholly
above zero (then mouth only first), then the other one.

### The face helps a little once it is added at the right scale, 2026-12-28

Four more passes over 28.6 h from the trained mouth-only reader; all 5,070 Seamless clips, 18 sessions, one read:

| | Greedy PER (95% CI) | minus mouth only |
|---|---|---|
| mouth only | 39.04% (36.83-41.22) | |
| mouth + face | 38.71% (36.52-40.91) | **-0.34** (-0.58 to -0.10) |
| phone head on Auto-AVSR | 36.38% (33.97-38.64) | -2.66 (-3.19 to -2.10) |

Small, one seed, few sessions, so a wide guess at how it holds elsewhere. Dev, which these models remember, does not show it (13.75 / 13.76%).
The face model goes first on 283 h, as declared.

Declared next, to run after the two large runs:
- **Conversation as training data**: `enc2-both-large` goes on for 4 passes, peak rate 3e-4, over the 283 h plus Seamless batches 0000 and
  0002-0006 (about 19 h, listed four times so that they are about a fifth of the clips), every participant and session of batch 0001 left
  out. Read on batch 0001 against `enc2-both-large`: worth keeping if the CI lies below zero.
- **From scratch, long**: our own face-only model (`face-decay-out1-20261227`, 59.55% dev PER; no pretrained part) on 283 h for up to
  75 passes, as published from-scratch recipes use, for the rest of the free days. Read at the end on dev and on batch 0001.

### Ten times the LRS3 video: no clear gain on conversation, 2026-12-29

`enc2-mouth-large` and `enc2-both-large`: 10 more passes over 283 h from the same mouth-only reader. All 5,070 Seamless clips,
18 sessions, one read:

| | Greedy PER (95% CI) | minus the same model on 28.6 h |
|---|---|---|
| mouth only, 283 h | 38.64% (36.45-40.70) | -0.40 (-0.80 to +0.04) |
| mouth + face, 283 h | 38.57% (36.35-40.76) | -0.14 (-0.52 to +0.26) |
| phone head on Auto-AVSR | 36.38% (33.97-38.64) | |

- Mouth + face minus mouth only: -0.08 (-0.33 to +0.21). The -0.34 seen on 28.6 h did not repeat, so the face is not shown to help.
- Mouth + face minus the Auto-AVSR head: +2.19 (+1.74 to +2.66).
- The 283 h minus 28.6 h column was not declared beforehand; it comes from the saved edits of the two declared reads.
- One seed each. Dev PER, on remembered talks, ended at 14.13% (both) and 14.17% (mouth), from 13.51% at the start.
- `enc3-both-seamless-20261229` (conversation added) started at 09:30 as declared.

### Conversation video: 38.57% to 28.80% on unseen conversation, 2026-12-29

`enc3-both-seamless-20261229`: `enc2-both-large` trained 4 more passes on the 283 h plus 18.3 h of Seamless (29,185 clips, listed four times).
All 5,070 clips of batch 0001, one read as declared:

| | Greedy PER (95% CI) | minus `enc2-both-large` |
|---|---|---|
| before, `enc2-both-large` | 38.57% (36.35-40.76) | |
| after, `enc3-both-seamless` | **28.80%** (26.60-30.92) | **-9.77** (-10.45 to -9.15) |
| phone head on Auto-AVSR, no Seamless | 36.38% (33.97-38.64) | -2.19 (-2.66 to -1.74) |

- Kept. Better in all 18 sessions. No participant or session shared with the training clips.
- The 60 conversation prompts are shared, and 247 check clips (3%) have a sentence that is also in training. Clips sharing no run of 12 phones
  with training (3,079): 41.21% to 32.14%. So the gain is mostly not repeated text.
- Same dataset, same studio setup, and the same automatic transcriber as the check set. It is not shown to carry over to other conversation video.
- Part of it was four more passes; the effect of passes alone was not measured (10 passes over 283 h gave -0.14).
- Dev PER on (remembered) TED talks went from 14.13% to 14.86%.
- **Not yet a win over Auto-AVSR**: its phone head has no conversation in training, and in the 2026-12-05 test Seamless took such a
  head from about 38% to 29.5%.

Declared next, before running:
- **Fair opponent**: the pretrain-all head's recipe and data (30,000 steps) plus the same 29,185 Seamless clips listed four times, on Auto-AVSR's
  frozen encoder. Last step, not the one picked on test-select, as our model also takes its last pass. Read once on batch 0001 against
  `enc3-both-seamless`; ours is better only if the CI lies wholly on its side. Its encoder stays frozen while ours was trained, so this compares
  the two readers as we use them, not the two encoders. The trainer prints LRS3 test PER as for every earlier head; not used to decide.
- **From scratch, long**, changed before any result: the TED-only run was stopped within its first pass and starts again with the same
  Seamless clips added (75 passes, `face-scratch-long-seamless-20261229`). Read at the end on dev and on batch 0001.

### Fair opponent: ours is better on conversation, 2026-12-29

`autoavsr-phone-C-pretrainall-seamless-20261229` (same 29,185 Seamless clips, listed four times; last step), all 5,070 clips of batch 0001, one read as declared:

| | Greedy PER (95% CI) | minus ours |
|---|---|---|
| ours, `enc3-both-seamless` | **28.80%** (26.60-30.92) | |
| phone head on Auto-AVSR + Seamless | 32.34% (29.96-34.60) | +3.54 (+3.05 to +4.04) |
| phone head on Auto-AVSR, no Seamless | 36.38% (33.97-38.64) | +7.58 |

- Declared rule met; ours is better in all 18 sessions. Auto-AVSR's encoder was frozen here and ours was trained, so this does not say which
  encoder is better: fine-tuning Auto-AVSR's on the same clips was not tried.
- One seed each; check clips come from the same dataset as the added training clips; phones, not words.
- LRS3 test-select of the new head, last step: 25.87% (not used to decide).
- `face-scratch-long-seamless-20261229` started at 19:24.

### Words from both readers through the same 9B: declaration, 2026-12-29

Does the lower phone error of `enc3-both-seamless` become fewer wrong words? The five best phone paths (CTC beam 64) of our reader and of the
Auto-AVSR head trained on the same Seamless clips go through the unchanged 9B phones-to-words LoRA (`decoder-qwen9b-headC-20261126`, never
adapted to our reader) and its ranker. All 5,070 clips of batch 0001, one read, 95% CI from resampling the 18 sessions.
Measure that decides: word error rate of the ranker's choice, ours minus the head's; better only if the CI lies below zero. Also printed: the
top path alone, best of five, and Auto-AVSR's own word output (2026-12-16 beam; no conversation in its training), which is the honest word baseline.
Transcripts are automatic. Not comparable with the 17.55% of the full system on LRS3.

Result, 2026-12-29 (`checkpoints/words-conversation-20261229`; 5,070 clips, 35,648 words, 18 sessions, one read):

| Word error rate (95% CI) | ranker's choice of 5 | top path alone | best of 5 |
|---|---|---|---|
| ours + 9B | **41.21%** (38.31-43.88) | 42.68% | 36.49% |
| Auto-AVSR head with Seamless + 9B | 45.55% (42.23-48.63) | 47.84% | 40.39% |
| Auto-AVSR's own words, no Seamless | 40.90% (37.75-44.01) | | |

- Declared rule met: ours minus the head's -4.34 (-4.96 to -3.65). The phone gain carries over to words through the same 9B.
- **Tie with Auto-AVSR's own word output**: +0.31 (-0.77 to +1.32), and that one never trained on conversation while ours did.
- 4.7 points lie between the chosen and the best of our five sentences. The 9B LoRA was trained on LRS3 text and another reader's errors.
- `face-scratch-long-seamless-20261229` resumed at 21:48 after pass 1.

### 9B retrained on our reader's own mistakes: declaration, 2027-01-01

The from-scratch run pauses after pass 38 for this and resumes afterwards (owner's decision).
- **Real mistakes**: our reader has trained on the 29,185 Seamless clips, so two copies are made from `enc2-both-large` (no Seamless), each trained on one
  half (no participant or session shared), 4 passes with clips listed four times; each reads the other half (`reader_error_rows.py`).
- **9B**: `decoder-qwen9b-headC-20261126` goes on for 1 epoch, rate 1e-4, on those top paths with their transcripts plus 8,000 of its LRS3 rows.
  600+ rows of whole groups of people held out for validation loss. Sentences of 4+ words that occur in batch 0001 are left out.
- **Read once** on batch 0001 with the phone paths already saved on 2026-12-29 (reader `enc3-both-seamless`), ranker's choice of 5:
  kept if new minus old 9B (41.21%) has its 95% CI below zero. Against Auto-AVSR's own words (40.90%): better only if that CI lies below zero.
  The Auto-AVSR head's paths also go through the new 9B, to tell conversation text from fitting our reader; not used to decide.
- This is the second look at batch 0001 words with this reader. LRS3 words are not measured here.

Result, 2027-01-01 (`checkpoints/words-conversation-20270101`; 28,086 reader rows + 8,000 LRS3 rows; the two reader copies read their unseen
halves at 28.42% and 28.95% PER, close to the 28.80% of the real reader on batch 0001):

| Ranker's choice of 5, word error rate (95% CI) | old 9B | retrained 9B | retrained minus old |
|---|---|---|---|
| ours | 41.21% (38.31-43.88) | 41.13% (38.41-43.78) | -0.08 (-1.10 to +1.38) |
| Auto-AVSR head with Seamless (diagnostic) | 45.55% | 44.10% | |

- **Declared rule not met: the old 9B stays.** Against Auto-AVSR's own words (40.90%): +0.23 (-1.13 to +1.55), still a tie.
- **After the fact**: the retrained 9B can loop ("you know you know ...") until the output limit: 23 of its 25,350 sentences, 1 for the old 9B. One such
  sentence was chosen and alone costs 256 errors, 0.68 points. If a sentence that hit the limit may not be chosen (next best instead; changes
  nothing for the old 9B): 40.45%, minus old -0.76 (-1.20 to -0.35), better in 15 of 18 sessions; minus Auto-AVSR's words -0.45 (-1.65 to +0.66).
  The length rule was made after seeing these clips, so this is a reason to test again, not a result.

### Retrained 9B on fresh conversation: declaration, 2027-01-01

Seamless batches 0007 and 0008, never downloaded before; participants and sessions of batches 0000-0006 left out. Reader, both 9Bs and the ranker unchanged.
For both 9Bs a sentence that hit the output limit may not be chosen. One read, CI from resampling sessions:
- retrained 9B kept if its word error rate minus the old 9B's has a 95% CI below zero;
- better than Auto-AVSR's own words (same checkpoint and beam as 2026-12-16; never trained on conversation) only if that CI lies below zero.
The numbers without the length rule are printed as well. The from-scratch run pauses between two passes for the GPU part.

### Faster training, 2027-01-01

- Heat stops took 27% of the time. GPU fans at 80% and a 400 W limit (set by the owner) ended them: 200 steps in 52 s instead of 65 s.
- `AutoAvsrVisualFrontend` now runs its ResNet in channels-last layout: 12.7-12.9 thousand frames/s in a training-step benchmark against 6.9 and 9.7
  thousand in two runs of the old one. `torch.compile` on top gave 2-5% more and was left out.
- Same weights on dev after pass 39: 53.59% old layout, 53.58% new (rounding changes 131 of 1,549 clips). Used from pass 40 on.

Result, 2027-01-01 (`checkpoints/words-fresh-20270101`; 7,647 clips, 51,841 words, 35 sessions, one read):

| Word error rate (95% CI) | | retrained 9B minus this | sessions better |
|---|---|---|---|
| **ours + retrained 9B** | **40.62%** (37.97-43.34) | | |
| ours + old 9B | 41.52% (38.86-44.13) | -0.90 (-1.20 to -0.57) | 28 of 35 |
| Auto-AVSR's own words | 42.02% (38.99-44.94) | -1.39 (-2.36 to -0.42) | 23 of 35 |

- **Both declared rules met**: the retrained 9B is kept, and our reader + 9B is ahead of Auto-AVSR's own words on conversation.
- Limits: Auto-AVSR never trained on conversation, ours did, on clips of this same dataset. Our mouth encoder starts from BRAVEn's self-supervised weights.
  Auto-AVSR gives its own beam's best sentence, without our 9B. Transcripts are automatic. One seed.
- Without the length rule one looping sentence makes it 41.10%, minus old -0.47 (-1.51 to 0.00). The rule is now in `evaluate_probability_ranker.choose`.
- Best of five: 36.43%, 4.19 points below the chosen one: the ranker leaves that much.

### Next: declarations, 2027-01-01

- **Retrained 9B on TED**: the five top phone paths of the pretrain-all Auto-AVSR head on the 1,321 LRS3 test clips, already decoded by the old 9B (34.96%
  by the ranker), go through the new one once. It becomes the one 9B for both if the upper end of the 95% CI of new minus old (clips resampled) is below
  +0.5 points, else it is for conversation only. No choice beyond that is made on test.
- **More conversation for the reader** (`enc4`): `enc2-both-large` trained again by the recipe of `enc3-both-seamless`, with Seamless batches 0009-0013 added
  to 0000 and 0002-0006, people and sessions of 0001, 0007 and 0008 left out, after the from-scratch run ends. Read once on the 7,647 clips above, PER;
  better than `enc3` only if the 95% CI lies below zero. More clips also mean more steps, so it tests "more data, trained on", not data alone.

Retrained 9B on TED, 2027-01-01 (`checkpoints/words-ted-20270101`; 1,321 clips, 9,863 words, ranker's choice of 5): 34.61% against 34.96%,
-0.34 (-0.97 to +0.30). Upper end below +0.5, so `decoder-qwen9b-reader-20270101` is now the one 9B for TED and conversation. Not shown to be better on TED.
The 17.55% full system was not rebuilt with it.
