# Removed checkpoint weights

On 2026-12-06 the large files (> 50 MB: adapters, model copies, `.pt` resumes, feature and posterior caches) of
superseded runs were deleted to free disk (88 GB). Everything else in each `checkpoints/<run>` directory
was kept: configs/manifests (model id, revision, seed, data hashes), training logs and metrics, evaluation outputs.
To regenerate a run, rerun its trainer with the settings in those files (and the doc that describes it). Base-model
copies (`Qwen3.5-0.8B`, `Qwen3.5-2B`) are Hugging Face downloads (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`).

Kept with weights: Auto-AVSR `pretrained`, feature caches `autoavsr-features-20261102` / `-fan-20261206`, head C
(`autoavsr-phone-C-masked-20261106`), the pretrain heads, the attention decoders of the current pool, the 9B decoder
adapter `decoder-qwen9b-headC-20261126`, and all `*pipeline*` / `posterior-headC*` outputs.

| Run | GB removed | Removed files | Recipe files kept | Described in |
|---|---|---|---|---|
| `Qwen3.5-0.8B` | 1.7 | `model.safetensors-00001-of-00001.safetensors` | `config.json` | `CompetitiveWordDecoder/README.md`, `PhonemeDecoder/README.md` |
| `Qwen3.5-2B` | 4.5 | `model.safetensors-00001-of-00001.safetensors` | `config.json` | `CompetitiveWordDecoder/README.md`, `PhonemeDecoder/DESIGN.md`, `PhonemeDecoder/README.md`, `README.md`, `ai-readme.md` |
| `autoavsr-features-layers-20261126` | 17.1 | `train/features.npy`, `test/features.npy`, `validation/features.npy` | `train.log` | - |
| `autoavsr-phone-B-wide-20261106` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | - |
| `autoavsr-phone-C-fold0-20261107` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | - |
| `autoavsr-phone-C-fold1-20261107` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | - |
| `autoavsr-phone-C-layers-20261126` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-C-pieces500-20261126` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-C-pretrain-40k-20261206` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-C-seamless-concat-20261205` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-C-seamless-half-20261205` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-C-stress-20261126` | 0.1 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `autoavsr-phone-D-masked-strong-20261106` | 0.1 | `best.pt`, `last.pt` | `config.json`, `train.log` | - |
| `blank-strategies-20261028` | 0.6 | `features.pt` | `count/metrics.json`, `count/word-eval/manifest.json`, `count/word-eval/metrics.json`, `legacy/metrics.json`, `legacy/word-eval/manifest.json`, `legacy/word-eval/metrics.json` | `VisualPhoneme/BLANK_STRATEGIES.md` |
| `decoder-3b-headC-20261129` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `CompetitiveWordDecoder/AUTOAVSR_PHONE_DECODING.md` |
| `decoder-current-clean-20261027` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `reference-eval/manifest.json`, `reference-eval/metrics.json`, `train.log`, `training-metrics.json`, `visual-eval/manifest.json` | - |
| `decoder-current-mixed-20261027` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `reference-eval/manifest.json`, `reference-eval/metrics.json`, `train.log`, `training-metrics.json`, `visual-eval/manifest.json` | `FUTURE_TRAINING_PLAN.md` |
| `decoder-matched-clean-20261029` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `ranked-eval/manifest.json`, `ranked-eval/metrics.json`, `ranked-eval/train.log`, `reference-eval/manifest.json`, `reference-eval/metrics.json` | - |
| `decoder-matched-mixed-20261029` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `ranked-eval/manifest.json`, `ranked-eval/metrics.json`, `ranked-eval/train.log`, `reference-eval/manifest.json`, `reference-eval/metrics.json` | - |
| `decoder-matched-noise-20261102` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `CompetitiveWordDecoder/AUTOAVSR_PHONE_DECODING.md`, `VisualPhoneme/ENCODER_FINETUNE.md` |
| `decoder-matched-seamless-20261113` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `VisualPhoneme/SEAMLESS_DATA.md` |
| `decoder-matched-smalllr-20261029` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `CompetitiveWordDecoder/ARCHITECTURE_AUDIT.md` |
| `decoder-qwen9b-headC-ep2-20261127` | 4.2 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `CompetitiveWordDecoder/AUTOAVSR_PHONE_DECODING.md` |
| `decoder-qwen9b-multipath-20261204` | 4.2 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `decoder-qwen9b-multipath-real-20261204` | 4.2 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `trainer_state.json`, `training-metrics.json` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `encoder-finetune-R1-lrs3-20261119` | 0.6 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/ENCODER_FINETUNE.md` |
| `encoder-finetune-R2-mixed-20261119` | 0.6 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | `VisualPhoneme/ENCODER_FINETUNE.md` |
| `encoder-finetune-smoke-20261119` | 0.3 | `last.pt` | `config.json`, `metrics.json`, `train.log` | - |
| `fixed-crop-followup-20261028` | 0.7 | `features.pt` | `beam-caches/constant/manifest.json`, `beam-caches/low_cosine/manifest.json`, `beam-constant/manifest.json`, `beam-constant/metrics.json`, `beam-constant/word-eval/manifest.json`, `beam-constant/word-eval/metrics.json` | `VisualPhoneme/FIXED_CROP_FOLLOWUP.md` |
| `individual-phone-head-20261013` | 0.1 | `resume.pt` | `manifest.json`, `metrics.json`, `train.log` | `VisualPhoneme/INDIVIDUAL_PHONE_HEAD.md`, `VisualPhoneme/MULTIFRAME_CONTEXT.md` |
| `lrs3-autoavsr-20m-groups-frontalized-b32-gpu-20260915` | 0.5 | `best.pt`, `epochs/epoch-0003.pt`, `epochs/epoch-0002.pt`, `epochs/epoch-0001.pt`, `epochs/epoch-0005.pt`, `epochs/epoch-0004.pt` | `metrics.json`, `train.log` | - |
| `lrs3-autoavsr-20m-groups-full-forced-gpu-20260914` | 0.2 | `best.pt`, `epochs/epoch-0001.pt` | `metrics.json`, `train.log` | - |
| `lrs3-autoavsr-20m-groups-resumed-b32-gpu-20260914` | 0.4 | `best.pt`, `epochs/epoch-0003.pt`, `epochs/epoch-0002.pt`, `epochs/epoch-0001.pt`, `epochs/epoch-0004.pt` | `metrics.json`, `train.log` | - |
| `lrs3-autoavsr-frontalized-groups-smoke-20260915` | 0.2 | `best.pt`, `epochs/epoch-0001.pt` | `metrics.json`, `train.log` | - |
| `lrs3-autoavsr-groups-smoke-20260914` | 0.2 | `best.pt`, `epochs/epoch-0001.pt` | `metrics.json`, `train.log` | - |
| `lrs3-autoavsr-groups-smoke-unfrozen-20260914` | 0.2 | `best.pt`, `epochs/epoch-0001.pt` | `metrics.json`, `train.log` | - |
| `lrs3-large-10m-groups-long-gpu-20260918` | 0.1 | `resume.pt` | `metrics.json`, `train.log` | - |
| `lrs3-pretrain-433h-large-image-gpu-20260923-v2` | 0.1 | `resume.pt` | `metrics.json`, `train.log` | `VisualPhoneme/INDIVIDUAL_PHONE_HEAD.md`, `VisualPhoneme/METHODOLOGY.md`, `VisualPhoneme/README.md` |
| `lrs3-pretrain-large-image-smoke-20260923` | 0.1 | `resume.pt` | `metrics.json`, `train.log` | - |
| `lrs3-rest-transcript-audio-20260929` | 0.1 | `resume.pt` | `metrics.json`, `train.log` | `VisualPhoneme/AUDIO_DISTILLATION.md` |
| `original-vallr` | 0.8 | `model.pth` | - | `CompetitiveWordDecoder/SYNTHETIC_NOISE.md` |
| `phone-attention-20261130-continued` | 0.1 | `best.pt` | `config.json`, `report/metrics.json`, `select/metrics.json`, `train.log` | `VisualPhoneme/AUTOAVSR_PHONE_HEAD.md` |
| `phone-attention-decoder-pilot-20261129` | 0.5 | `best.pt`, `last.pt` | `config.json`, `metrics.json`, `train.log` | - |
| `phone-system-audit-20261028` | 0.1 | `development-logits.pt` | `metrics.json`, `mixed-baseline-greedy-words/manifest.json`, `mixed-baseline-greedy-words/metrics.json`, `mixed-greedy-words/manifest.json`, `mixed-greedy-words/metrics.json`, `train.log` | `VisualPhoneme/SYSTEM_AUDIT.md` |
| `posterior-decoder-20261107` | 2.1 | `posteriors-train/log_posteriors.npy`, `run2-encoder-only/last/adapter/adapter_model.safetensors` | `posteriors-test/metrics.json`, `posteriors-train/metrics.json`, `rescore-run2-zero-control/metrics.json`, `rescore-run2-zero-control/thermal/train.log`, `rescore-run2/metrics.json`, `rescore-run2/thermal/train.log` | `CompetitiveWordDecoder/POSTERIOR_DECODER.md` |
| `posterior-decoder-seamless-20261112` | 5.0 | `runB-mixed/last/adapter/adapter_model.safetensors`, `runA-seamless/last/adapter/adapter_model.safetensors`, `runB2-mixed-2batches/last/adapter/adapter_model.safetensors` | `rescore-runA-seamless/metrics.json`, `rescore-runA-seamless/thermal/train.log`, `rescore-runB-mixed/metrics.json`, `rescore-runB-mixed/thermal/train.log`, `rescore-runB2-mixed-2batches/metrics.json`, `rescore-runB2-mixed-2batches/thermal/train.log` | - |
| `rest-transcript-audio-smoke-v3` | 0.1 | `resume.pt` | `metrics.json`, `train.log` | - |
| `vallr-actual-errors-20261014` | 1.7 | `adapter/adapter_model.safetensors` | `eval-thermal/train.log`, `manifest.json`, `reference-eval/manifest.json`, `reference-eval/metrics.json`, `reference-thermal/train.log`, `train.log` | `CompetitiveWordDecoder/ACTUAL_VISUAL_ERRORS.md`, `EXPERIMENT_LOG.md`, `FUTURE_TRAINING_PLAN.md` |
| `vallr-alternatives-20261012` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/FAMILY_SENTENCES.md` |
| `vallr-alternatives-smoke-20261012` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-clean-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/VALLR_CLEAN.md` |
| `vallr-clean-smoke-v2-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-clean-wer-step13000-100` | 1.7 | `adapter/adapter_model.safetensors` | `adapter/trainer_state.json` | - |
| `vallr-eos-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/AUTOAVSR_PHONE_DECODING.md`, `CompetitiveWordDecoder/PROBABILITY_RANKING.md`, `CompetitiveWordDecoder/SYNTHETIC_NOISE.md`, `CompetitiveWordDecoder/VALLR_CLEAN.md`, `EXPERIMENT_LOG.md`, `FUTURE_TRAINING_PLAN.md`, `VisualPhoneme/CONTEXT_WORD_EVALUATION.md`, `VisualPhoneme/SEAMLESS_DATA.md` |
| `vallr-eos-smoke-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-families-20261011` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/FAMILY_SENTENCES.md` |
| `vallr-families-smoke-bf16-20261011` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-families-smoke-v2-20261011` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-noise-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/SYNTHETIC_NOISE.md` |
| `vallr-noise-smoke-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | - |
| `vallr-noise75-20261010` | 1.7 | `adapter/adapter_model.safetensors` | `manifest.json`, `train.log`, `training-metrics.json` | `CompetitiveWordDecoder/SYNTHETIC_NOISE.md` |
| `visual-audio-distillation-pilot-20261002` | 0.2 | `distilled-resume.pt`, `control-resume.pt` | `manifest.json`, `train.log` | `VisualPhoneme/AUDIO_DISTILLATION.md` |

## Removed derived data, 2026-12-07

Deleted because they can be rebuilt from data still on disk or from a public download; the cached features that
training actually reads are kept.

| Removed | Size | Rebuild from |
|---|---|---|
| `datasets/lrs3/fan-crops/raw/pretrain` (274k pretrain mouth crops) | ~205 GB | `datasets/lrs3/raw/pretrain` + `VisualPhoneme/lrs3_pretrain_crops.py crop` with the `manifests/fan/pretrain*-segments.jsonl` manifests (~15 h GPU). Features kept: `checkpoints/autoavsr-features-fan-20261206/pretrain{,2,3}` |
| `datasets/lrs3/frame-cache` (old VisualPhoneme mouth-frame cache) | 22 GB | `datasets/lrs3/raw` via `VisualPhoneme/train.py` data loading |
| `datasets/lrs3/autoavsr-crops` (trainval/test Auto-AVSR crops) | 24 GB | `datasets/lrs3/raw` + `LRS3_landmarks` via `autoavsr_crops`; features kept: `checkpoints/autoavsr-features-20261102` |
| `datasets/seamless-interaction/naturalistic` (raw Seamless videos, batches 0000-0001) | 77 GB | `hf download` per `VisualPhoneme/SEAMLESS_DATA.md`; prepared crops, features and manifests kept in `prepared/` |
| `datasets/grid-pilot/extracted`, `datasets/grid-pilot/frame-cache` | 15 GB | `datasets/grid-pilot/archives` (kept) |

Kept as the only copies of original data: `datasets/lrs3/raw` (LRS3 is no longer officially downloadable),
`datasets/lrs3/downloads` (`trainval.tar.gz`, `LRS3_landmarks.zip`), `datasets/grid-pilot/archives`.

## Resume data of finished lip readers, 2026-12-31

`last.pt` of `enc-mouth`, `enc2-both`, `enc2-mouth`, `enc2-both-large`, `enc2-mouth-large` (20261228) and `enc3-both-seamless-20261229` no longer
holds the optimizer state (16.6 GB). All weights are kept (compared before replacing). Going on from one works with `--reader`, not by resuming the same run.

## USR 2.0 Huge and Llama 3.2 3B, 2026-12-31

Deleted with the owner's OK; neither is part of the current system. `tools/run-multiview` and the old 3B decoders need them downloaded again.

## Reader copies for the 9B rows, 2027-01-01

`last.pt` of `checkpoints/reader-errors-20270101/fold{0,1}` (8.4 GB); their phone paths are kept. About 50 minutes each to train again.
