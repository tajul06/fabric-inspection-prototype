# Shared `wide_resnet50_2` Backbone + `.npz` Memory Bank Pipeline Design

## Intent & Why
Replace per-pattern full PatchCore ONNX/checkpoint models with a single shared `wide_resnet50_2` ONNX feature-extractor backbone (`models/onnx/patchcore_backbone_wrn50.onnx`) paired with compact `float16` `.npz` memory banks (`models/banks/<pattern_id>.npz`), plus an ephemeral bank builder for few-shot unknown patterns. This eliminates ~250 MB backbone duplication per pattern and enables dynamic few-shot memory banks without PyTorch/Anomalib at inference time.

## Goals & Non-Goals
- **Goals:**
  - Export Anomalib's `Patchcore` (`wide_resnet50_2`, `layers=["layer2", "layer3"]`) `feature_extractor` + `generate_embedding` as a self-contained ONNX model outputting `(B, 1024, 1536)` raw patch embeddings from `256x256` ImageNet-normalized inputs.
  - Provide a recursive CLI (`scripts/extract_ckpt_banks.py`) to extract `model.memory_bank` (`float16`) and calibrated `post_processor` stats (`image_threshold`, `pixel_threshold`, `min`, `max`) from `.ckpt` files into `models/banks/<pattern_id>.npz`.
  - Implement `SharedPatchCoreRunner` in `app/onnx_runner.py` with cached `float16 -> float32` banks, BLAS Euclidean 9-NN scoring, `(32, 32) -> (256, 256)` Gaussian-blurred (`sigma=4`) anomaly maps, calibration normalization, and `build_ephemeral_bank(support_images_bgr)` / `bank_override`.
  - Wire `SharedPatchCoreRunner` non-breakingly into `MLModelManager` (`app/ml_models.py`), routing `<pattern_id>.npz` hits there while falling back to existing `OnnxPatchcoreSession` (`patchcore_{woven,knitted}.onnx`) otherwise.
- **Non-Goals:**
  - Replacing `WinClipFewShotRunner` in `MLModelManager.inspect()` for `unknown` patterns (keep existing `WinCLIP` path untouched; `build_ephemeral_bank` is exposed on `SharedPatchCoreRunner`).
  - Removing existing `patchcore_{woven,knitted}.onnx` or `PatchcoreCkptRunner` fallbacks.

## Approaches Considered
1. **Shared ONNX backbone + NumPy BLAS 9-NN scorer over `float16` `.npz` banks (Chosen):** Exports the backbone once, stores only compact `float16` patch banks + calibration scalars per pattern, and supports `bank_override` for few-shot support images.
2. **Per-pattern full PatchCore ONNX exports:** Rejected because each `.onnx` duplicates the ~250 MB `wide_resnet50_2` weights across 20+ patterns and cannot accept dynamic few-shot banks.

## Architecture & Components
1. **`scripts/export_anomalib_wrn50_backbone.py`:** Instantiates `Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"], pre_trained=True)`, wraps `feature_extractor` + `generate_embedding` into an `nn.Module` taking `(B, 3, 256, 256)` ImageNet-normalized float32 tensors and returning `(B, 1024, 1536)` unnormalized patch embeddings, exports to `models/onnx/patchcore_backbone_wrn50.onnx` with `save_as_external_data=False`, and verifies output shape/finiteness with `onnxruntime`.
2. **`scripts/extract_ckpt_banks.py`:** CLI accepting `--ckpt-dir <folder>` (or `--ckpt <file> --pattern <name>`) and `--output-dir models/banks`. Recursively discovers `.ckpt` files under `--ckpt-dir`, groups by pattern folder, selects the best checkpoint per pattern (`*best*.ckpt` > latest `vN` `model.ckpt` > `last.ckpt` > first `*.ckpt`), derives `<pattern_id>` matching `detect_pattern_anomaly()`'s `pattern_key` convention (`knitted_` -> `knitten_`), loads via `torch.load(..., map_location="cpu", weights_only=False)`, saves `memory_bank` (`float16`) and any `post_processor` stats (`image_threshold`, `pixel_threshold`, `min`, `max`) to `<output-dir>/<pattern_id>.npz`, and prints shape and file size.
3. **`SharedPatchCoreRunner` (`app/onnx_runner.py`):** Loads `patchcore_backbone_wrn50.onnx` once, caches `.npz` banks (`float16 -> float32`), computes BLAS Euclidean distances `sqrt(max(0, ||Q||^2 + ||B||^2 - 2 * Q @ B.T))`, applies Anomalib's 9-NN image score re-weighting, reshapes min patch distances to `(32, 32)`, upsamples to `(256, 256)` with Gaussian blur (`sigma=4`), applies saved calibration stats if present, and provides `build_ephemeral_bank(support_images_bgr)` + `predict(image_bgr, pattern_id=..., bank_override=...)`.
4. **Non-Breaking Wiring (`app/ml_models.py`) & Tests (`tests/test_onnx_runner.py`):** `MLModelManager` lazily instantiates `SharedPatchCoreRunner` when `models/onnx/patchcore_backbone_wrn50.onnx` exists, routes `detect_pattern_anomaly` (and `requires_winclip_fewshot`) to `SharedPatchCoreRunner` when `models/banks/<pattern_key>.npz` exists, and falls back to existing `OnnxPatchcoreSession` otherwise. Unit tests verify `.npz` bank loading, Euclidean 9-NN scoring, `(256, 256)` anomaly map shape, `bank_override`, and `MLModelManager` routing.
