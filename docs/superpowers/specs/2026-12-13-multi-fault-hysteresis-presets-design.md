# Multi-Fault Per-Box Classification, Hysteresis Thresholding, and Admin Presets Design

## Intent & Why
Upgrade defect localization and classification so thin/linear defects (e.g. yarn missing, needle marks) are preserved without merging adjacent distinct faults, every detected bounding box receives its own ProtoNet fault class and confidence, and Admin calibration profiles use practical defaults (`0.50` / `0.55`) with quick-fill sensitivity presets.

## Architecture & Changes
1. **Hysteresis Thresholding (`app/utils.py`):**
   - Add `build_hysteresis_mask(anomaly_map, pixel_threshold=0.60, as_uint8=False)` (and use it in `compute_four_point_score()`):
     - `strong_mask = norm_map >= pixel_threshold`
     - `weak_mask = norm_map >= max(0.25, pixel_threshold * 0.65)`
     - Keep only 8-connected components in `weak_mask` that overlap with at least one pixel in `strong_mask`.
     - Omit morphological closing/dilation so nearby distinct defects stay separate.
2. **Per-Box ProtoNet Classification (`app/ml_models.py`, `app/routes/inspection_helpers.py`):**
   - Add `MLModelManager.classify_defect_boxes(image_bgr, defects, fabric_type, pad_ratio=0.18)`:
     - Crops each `defects[i]["bbox"]` from `image_bgr` with ~18% padding (clamped to image bounds), runs `proto_classifier.predict_topk(crop, k=1)`, and attaches `defect_class` and `confidence` to each `defects[i]`.
   - In `process_inspection_result()` and `execute_inspection_pipeline()` (`app/routes/inspection_helpers.py`), run `classify_defect_boxes()` when `model_manager` is provided, set top-level `anomaly_class` and `anomaly_confidence` from the highest-scoring (or largest) classified defect for backward compatibility, and return `detected_classes` (unique classes in order).
3. **Multi-Fault UI Labels (`app/utils.py`, `app/static/js/inspection.js`):**
   - Update `draw_defect_bounding_boxes()` in `app/utils.py` to draw `<defect_class> <pct>%` (e.g., `Hole 99%`) when `defect_class` is present, falling back to `SEVERITY P<points>`.
   - Update `app/static/js/inspection.js` (`#metric-defect`) to display `detected_classes.join(", ")` when multiple faults are found, falling back to `data.anomaly_class || "normal"`.
4. **Admin Defaults & Sensitivity Presets (`app/models.py`, `app/routes/profiles.py`, `app/templates/index.html`, `app/templates/profiles.html`, `app/static/js/admin.js`):**
   - Update default `image_threshold` to `0.50` and `pixel_threshold` to `0.55` (keep `min_component_area = 0.001`).
   - Add three quick-fill preset buttons (`Strict`: `0.40`/`0.45`, `Balanced`: `0.50`/`0.55`, `Lenient`: `0.65`/`0.70`) above the threshold inputs in the Fabric Profiles Library form (`#view-admin` in `app/templates/index.html`) wired in `app/static/js/admin.js` so admins can still edit before submitting.
5. **Tests (`tests/`):**
   - Add unit tests verifying hysteresis thresholding (thin bridge connected to strong peak preserved; weak noise without strong seed ignored) and multi-box per-defect classification (`defect_class`, `confidence`, `detected_classes`).
