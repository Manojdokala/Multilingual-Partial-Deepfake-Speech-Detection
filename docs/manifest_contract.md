# Dataset adapter contract (proposed)

All model experiments will consume a standardized manifest, with one record per
utterance. Dataset-specific adapters will be written after inspecting the real files.

Required fields:
- `dataset`: HQ-MPSD or PartialSpoof
- `audio_path`: path relative to project root
- `utterance_id`: dataset-specific unique ID
- `language`: verified source language
- `split`: train, validation, internal_test, or external_test
- `speaker_id` and `source_id`: verified IDs if provided; never inferred from arbitrary filenames without evidence
- `duration_s`: actual recording duration
- `intervals`: annotated nonoverlapping labelled time ranges in seconds
- `utterance_label`: genuine or manipulated, derived using documented dataset semantics

For a standardized interval, genuine = 0, manipulated = 1, ambiguous/transition = ignore (-1).
The source dataset's original label convention must be verified before mapping.
The feature frame grid will be aligned by actual timestamp (initial target 20 ms);
we won't assume that the native frame label resolution is the same.

PartialSpoof evaluation must be reserved for external testing only. No validation,
threshold selection, augmentation fitting, or early stopping on external samples.
HQ-MPSD splits must be speaker/source-disjoint when achievable from available metadata.

Before training:
1. Count audio and matched label files by dataset, language and split.
2. Verify native sample rates, durations, labels, and timestamp bounds.
3. Check missing/duplicate IDs and overlapping speaker/source groups.
4. Validate segments and compare a small set of real annotated examples.
5. Use deterministic splits and save a split manifest.
