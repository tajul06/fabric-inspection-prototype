# Graph Report - fabric-inspection-prototype  (2026-12-13)

## Corpus Check
- Large corpus: 1290 files · ~82,197 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 1693 nodes · 3784 edges · 123 communities (79 shown, 44 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 295 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 17
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Community 24
- Community 25
- Community 26
- Community 27
- Community 29
- Community 30
- Community 31
- Community 32
- Community 33
- Community 34
- Community 35
- Community 36
- Community 37
- Community 38
- Community 39
- Community 40
- Community 41
- Community 42
- Community 43
- Community 44
- Community 45
- Community 46
- Community 47
- Community 48
- Community 49
- Community 50
- Community 51
- Community 52
- Community 53
- Community 54
- Community 55
- Community 56
- Community 57
- Community 58
- Community 59
- Community 60
- Community 61
- Community 62
- Community 63
- Community 64
- Community 65
- Community 66
- Community 67
- Community 68
- Community 69
- Community 70
- Community 71
- Community 72
- Community 73
- Community 74
- Community 75
- Community 76
- Community 77
- Community 78
- Community 79
- Community 80
- Community 81
- Community 82
- Community 83
- Community 84
- Community 85
- Community 86
- Community 87
- Community 88
- Community 89
- Community 91
- Community 92
- Community 93
- Community 94
- Community 95
- Community 96
- Community 97
- Community 98
- Community 99
- Community 100
- Community 101
- Community 102
- Community 103
- Community 104
- Community 105
- Community 106
- Community 107
- Community 108
- Community 109
- Community 110
- Community 111
- Community 112
- Community 113
- Community 114
- Community 115
- Community 116
- Community 117
- Community 118
- Community 119
- Community 121
- Community 122

## God Nodes (most connected - your core abstractions)
1. `MLModelManager` - 95 edges
2. `t()` - 32 edges
3. `add()` - 31 edges
4. `MLModelManagerAdapter` - 30 edges
5. `InspectionRecord` - 28 edges
6. `apply_clahe_only()` - 28 edges
7. `normalize_map()` - 26 edges
8. `CameraWorker` - 25 edges
9. `compute_four_point_score()` - 23 edges
10. `OnnxProtoClassifier` - 22 edges

## Surprising Connections (you probably didn't know these)
- `test_inspection_record_created_at_is_timezone_aware()` --uses--> `InspectionRecord`  [INFERRED]
  tests/test_bugfixes.py → app/models.py
- `resolve()` --calls--> `get_camera_worker()`  [EXTRACTED]
  tests/test_camera_worker.py → app/camera.py
- `test_config_exposes_production_paths_and_pin()` --uses--> `Config`  [INFERRED]
  tests/test_startup_config.py → app/config.py
- `test_patchcore_detector_matches_original()` --uses--> `PatchcoreDetector`  [INFERRED]
  tests/test_anomaly_detectors.py → app/detectors/patchcore_detector.py
- `test_patchcore_detector_returns_score_map_heatmap()` --uses--> `PatchcoreDetector`  [INFERRED]
  tests/test_anomaly_detectors.py → app/detectors/patchcore_detector.py

## Import Cycles
- None detected.

## Communities (123 total, 44 thin omitted)

### Community 1 - "Community 1"
Cohesion: 0.06
Nodes (26): Config, configure_offline_cache_env(), resolve_base_dir(), create_app(), migrate_sqlite_schema(), register_blueprints(), configure_offline_env(), get_base_dir() (+18 more)

### Community 2 - "Community 2"
Cohesion: 0.06
Nodes (49): rn(), _a(), Ae(), ax(), Bf(), Bh(), cr(), ea() (+41 more)

### Community 3 - "Community 3"
Cohesion: 0.05
Nodes (19): Dn(), eo(), In(), Je(), Jr(), me(), pn(), qe() (+11 more)

### Community 4 - "Community 4"
Cohesion: 0.07
Nodes (11): MLModelManagerAdapter, PatternClassifier, test_adapter_orchestrates_new_components(), test_adapter_anomaly_detector_auto_mode(), test_adapter_anomaly_detector_unknown_mode(), test_patchcore_detector_matches_original(), test_patchcore_detector_returns_score_map_heatmap(), test_adapter_inspect_extracts_proto_crop_even_when_proto_classifier_is_none() (+3 more)

### Community 5 - "Community 5"
Cohesion: 0.05
Nodes (40): arbitraryProperty(), create(), dr(), i(), E_(), Eh(), forVariant(), gk() (+32 more)

### Community 6 - "Community 6"
Cohesion: 0.08
Nodes (39): atrule(), beforeAfter(), block(), body(), checkMissedSemicolon(), Co(), colon(), comment() (+31 more)

### Community 7 - "Community 7"
Cohesion: 0.12
Nodes (17): CameraWorker, FakeCapture, test_camera_routes_start_stream_and_stop(), test_camera_worker_concurrent_start_and_stop_do_not_leak_captures(), factory(), test_camera_worker_handles_initial_read_failure(), test_camera_worker_mjpeg_generator_yields_boundary_frames(), test_camera_worker_returns_503_when_unavailable() (+9 more)

### Community 8 - "Community 8"
Cohesion: 0.15
Nodes (6): _canonical_fabric_label(), _fabric_to_subset_name(), MLModelManager, OnnxPatchcoreSession, classify_defect_boxes(), test_reload_proto_support_delegates_to_classifier()

### Community 9 - "Community 9"
Cohesion: 0.09
Nodes (7): _build_default_transform(), _canonical_fabric_label(), FabricClassifier, OnnxClassifierSession, test_fabric_classifier_matches_original(), test_fabric_classifier_returns_type_and_confidence(), test_onnx_classifier_session_predicts_softmax()

### Community 10 - "Community 10"
Cohesion: 0.15
Nodes (23): get_camera_worker(), get_cached_proto_crop(), api_admin_unlock(), api_delete_profile(), api_export_csv(), api_history(), api_inspect(), api_inspect_latest() (+15 more)

### Community 12 - "Community 12"
Cohesion: 0.09
Nodes (29): B_(), cx(), ec(), F_(), Fh(), fS(), fx(), gx() (+21 more)

### Community 13 - "Community 13"
Cohesion: 0.09
Nodes (10): _extract_image_size(), _extract_pred_anomaly_map(), _extract_pred_score(), _inject_precision_type_compatibility(), _is_cache_miss_error(), PatchcoreCkptRunner, _png_bytes(), test_adapt_winclip_passes_pattern_mode_unknown() (+2 more)

### Community 14 - "Community 14"
Cohesion: 0.10
Nodes (7): IAnomalyDetector, IFabricClassifier, IInspectionPipeline, InspectionOutput, IPatternClassifier, test_per_box_protonet_classification_attaches_class_and_detected_classes(), inspect()

### Community 15 - "Community 15"
Cohesion: 0.19
Nodes (26): appendMetaToFormData(), captureVideoFrameBlob(), collectMetadata(), computeStrideMs(), escapeHtml(), handleStrideParamChange(), initEvents(), renderInspectionResult() (+18 more)

### Community 16 - "Community 16"
Cohesion: 0.12
Nodes (12): AdaptationRun, adapt_home(), add_support_sample(), get_model_manager(), get_support_counts_summary(), _normalize_support_fabric(), _resolve_support_root(), inspection() (+4 more)

### Community 17 - "Community 17"
Cohesion: 0.09
Nodes (4): create_synthetic_fabric_image(), TestHeatmapBlending, TestImagePreprocessing, TestPerformance

### Community 18 - "Community 18"
Cohesion: 0.09
Nodes (26): _2(), as(), B(), c(), cy(), Dl(), dy(), E() (+18 more)

### Community 19 - "Community 19"
Cohesion: 0.14
Nodes (12): FabricProfile, api_profiles(), create_profile_from_payload(), dashboard(), delete_profile_by_id(), export_history_csv_text(), _filtered_history_records(), list_profiles_payload() (+4 more)

### Community 20 - "Community 20"
Cohesion: 0.14
Nodes (9): compute_percentile_stats(), format_latency_report(), _load_benchmark_images(), main(), _post_http_inspect(), run_benchmark(), _run_once(), test_percentile_stats_and_report_verdicts() (+1 more)

### Community 21 - "Community 21"
Cohesion: 0.09
Nodes (9): InspectionRequest, parse_inspection_request(), _parse_positive_float(), _parse_support_shots(), test_execute_inspection_array_image_threshold_override_and_default(), test_parse_inspection_request_accepts_optional_profile_id(), test_parse_inspection_request_extracts_form_data(), test_parse_inspection_request_imports() (+1 more)

### Community 22 - "Community 22"
Cohesion: 0.10
Nodes (23): ao(), At(), ce(), E(), er(), fo(), Gn(), I() (+15 more)

### Community 23 - "Community 23"
Cohesion: 0.11
Nodes (3): apply_clahe_only(), TestPipelineComponents, TestPipelineIntegration

### Community 24 - "Community 24"
Cohesion: 0.15
Nodes (9): _canonicalize_pattern_id(), _ckpt_priority(), derive_pattern_id(), discover_pattern_ckpts(), extract_bank_from_ckpt(), extract_bank_from_onnx(), _inject_precision_type_compatibility(), main() (+1 more)

### Community 25 - "Community 25"
Cohesion: 0.10
Nodes (22): c2(), cs(), El(), f2(), fy(), gg(), h_(), il() (+14 more)

### Community 26 - "Community 26"
Cohesion: 0.11
Nodes (22): cloneDiv(), colorStops(), convertDirection(), fixAngle(), fixDirection(), fixRadial(), isRadial(), isStretch() (+14 more)

### Community 27 - "Community 27"
Cohesion: 0.10
Nodes (21): ai(), ci(), get(), gt(), hr(), ii(), kr(), Mi() (+13 more)

### Community 29 - "Community 29"
Cohesion: 0.16
Nodes (5): InspectionRecord, InspectionRepository, TestDatabaseModels, test_inspection_repository_find_recent(), test_inspection_repository_save()

### Community 30 - "Community 30"
Cohesion: 0.18
Nodes (5): _calibrate_value(), _euclidean_distances(), SharedPatchCoreRunner, _softmax(), test_shared_patchcore_runner_bank_loading_9nn_and_ephemeral()

### Community 31 - "Community 31"
Cohesion: 0.18
Nodes (5): _l2_normalize(), OnnxProtoClassifier, test_proto_loads_from_npz_and_classes_json_without_support_dir(), test_proto_numpy_distances_predict_closest_class(), test_proto_rejects_low_similarity_as_unknown()

### Community 32 - "Community 32"
Cohesion: 0.13
Nodes (20): append(), Cc(), constructor(), createTokenizer(), group(), index(), insertAfter(), insertBefore() (+12 more)

### Community 33 - "Community 33"
Cohesion: 0.10
Nodes (6): test_api_camera_frame_and_inspect_latest_winclip_multipart(), test_api_history_normalizes_legacy_accept_and_exports_csv(), test_api_inspect_latest_503_and_200(), test_api_inspect_pass_zero_points_purges_images(), test_api_inspect_preserves_defect_images_and_applies_profile_thresholds(), test_api_support_add_via_cached_result_id_and_multipart()

### Community 34 - "Community 34"
Cohesion: 0.13
Nodes (4): _canonical_fabric_label(), _canonical_pattern_label(), _fabric_to_subset_name(), PatchcoreDetector

### Community 35 - "Community 35"
Cohesion: 0.16
Nodes (5): _canonical_fabric(), SupportLibraryManager, test_reload_proto_support_rebinds_to_canonical_support_dir(), test_save_support_crop_and_get_support_counts(), test_save_support_crop_rejects_dot_traversal()

### Community 36 - "Community 36"
Cohesion: 0.31
Nodes (6): blend_heatmap_on_original(), build_anomaly_mask(), build_heatmap(), draw_defect_bounding_boxes(), normalize_map(), save_bgr_image()

### Community 38 - "Community 38"
Cohesion: 0.21
Nodes (17): Ke(), rr(), dp(), getAsyncError(), handleError(), L_(), messages(), pp() (+9 more)

### Community 39 - "Community 39"
Cohesion: 0.13
Nodes (17): delete(), _deleteIfExpired(), _emitEvictions(), _entriesAscending(), entriesAscending(), entriesDescending(), get(), _getItemValue() (+9 more)

### Community 40 - "Community 40"
Cohesion: 0.12
Nodes (7): test_backbone_wrapper_outputs_1024_x_1536(), __init__(), test_corrupt_onnx_returns_none_gracefully(), test_ml_model_manager_loads_proto_from_npz_without_support_dir(), test_onnx_patchcore_session_extracts_score_and_map(), test_proto_logit_scale_calibrates_softmax_while_threshold_uses_raw_cosine(), __init__()

### Community 41 - "Community 41"
Cohesion: 0.24
Nodes (10): process_inspection_result(), build_hysteresis_mask(), compute_four_point_score(), normalize_decision_label(), test_compute_four_point_score_decision_boundaries(), test_compute_four_point_score_uses_pass_hold_reject_and_profile_thresholds(), test_hysteresis_flood_guard_prevents_full_frame_merge(), test_hysteresis_keeps_nearby_distinct_defects_separate() (+2 more)

### Community 42 - "Community 42"
Cohesion: 0.15
Nodes (14): add(), already(), au(), checkForWarning(), cleanFromUnprefixed(), cleanOtherPrefixes(), cloneBefore(), convert() (+6 more)

### Community 43 - "Community 43"
Cohesion: 0.13
Nodes (4): test_adapter_inspect_end_to_end_with_all_onnx_sessions(), test_ml_model_manager_prefers_onnx_and_falls_back_on_corrupt(), fake_loader(), test_ml_model_manager_shared_runner_routing_and_fallback()

### Community 44 - "Community 44"
Cohesion: 0.16
Nodes (14): br(), d2(), dx(), h2(), I2(), K_(), kt(), ly() (+6 more)

### Community 45 - "Community 45"
Cohesion: 0.19
Nodes (4): _ensure_anomalib_patchcore_importable(), export_backbone(), main(), PatchcoreBackboneWrapper

### Community 46 - "Community 46"
Cohesion: 0.19
Nodes (3): _canonical_fabric_label(), WinClipDetector, test_winclip_detector_requires_support_images()

### Community 47 - "Community 47"
Cohesion: 0.23
Nodes (13): ae(), be(), br(), Bt(), D(), fr(), Oe(), pt() (+5 more)

### Community 48 - "Community 48"
Cohesion: 0.24
Nodes (13): ar(), Ct(), F(), ft(), H(), Hn(), mr(), nt() (+5 more)

### Community 49 - "Community 49"
Cohesion: 0.17
Nodes (13): De(), fi(), jt(), N(), ni(), no(), qt(), ro() (+5 more)

### Community 50 - "Community 50"
Cohesion: 0.19
Nodes (13): Ah(), Fg(), g_(), IS(), jg(), jo(), L2(), pr() (+5 more)

### Community 51 - "Community 51"
Cohesion: 0.18
Nodes (3): _canonical_pattern_label(), RollLockStore, test_roll_lock_caches_fabric_and_pattern()

### Community 52 - "Community 52"
Cohesion: 0.18
Nodes (4): cache_proto_crop(), execute_inspection_array(), resolve_profile_thresholds(), test_builtin_profile_presets_apply_exact_thresholds()

### Community 53 - "Community 53"
Cohesion: 0.17
Nodes (12): Dr(), ei(), fe(), ht(), kt(), m(), Mt(), qr() (+4 more)

### Community 56 - "Community 56"
Cohesion: 0.18
Nodes (11): aa(), ac(), b2(), bx(), Cl(), ol(), Sg(), v2() (+3 more)

### Community 60 - "Community 60"
Cohesion: 0.22
Nodes (10): an(), cn(), K(), li(), Ln(), pi(), q(), x() (+2 more)

### Community 61 - "Community 61"
Cohesion: 0.20
Nodes (10): check(), isHack(), isNot(), isOr(), isProp(), reduceSpaces(), remove(), replaceWith() (+2 more)

### Community 63 - "Community 63"
Cohesion: 0.22
Nodes (9): et(), Fn(), he(), Ki(), Ot(), Tt(), Un(), wi() (+1 more)

### Community 64 - "Community 64"
Cohesion: 0.22
Nodes (9): applyVariantOffset(), compare(), Lh(), qh(), recalculateVariantOffsets(), remapArbitraryVariantOffsets(), select(), sort() (+1 more)

### Community 65 - "Community 65"
Cohesion: 0.22
Nodes (9): $d(), hh(), Kn(), Ld(), MC(), $p(), V1(), Xn() (+1 more)

### Community 66 - "Community 66"
Cohesion: 0.32
Nodes (3): synthetic_defect_image(), synthetic_knitted_image(), synthetic_woven_image()

### Community 69 - "Community 69"
Cohesion: 0.29
Nodes (7): clean(), cleanBrackets(), parentPrefix(), prefixName(), prefixQuery(), process(), restoreBefore()

### Community 70 - "Community 70"
Cohesion: 0.29
Nodes (7): cm(), dm(), eE(), hm(), mm(), rE(), X_()

### Community 71 - "Community 71"
Cohesion: 0.38
Nodes (7): error(), fromOffset(), origin(), positionBy(), positionInside(), rangeBy(), Wr()

### Community 72 - "Community 72"
Cohesion: 0.57
Nodes (4): _extract_analysis_kwargs(), _extract_string_list(), _extract_string_pairs(), test_main_spec_bundles_ui_and_keeps_models_external()

### Community 73 - "Community 73"
Cohesion: 0.33
Nodes (3): preprocess_imagenet_nchw(), preprocess_unit_nchw(), test_preprocessors_produce_expected_shapes_and_ranges()

### Community 74 - "Community 74"
Cohesion: 0.33
Nodes (6): blueGray(), coolGray(), lightBlue(), qr(), trueGray(), warmGray()

### Community 75 - "Community 75"
Cohesion: 0.33
Nodes (6): calcBefore(), contain3d(), insert(), keyframeParents(), maxPrefixed(), needCascade()

### Community 76 - "Community 76"
Cohesion: 0.33
Nodes (6): Ig(), k2(), Ne(), qg(), Rl(), Y2()

### Community 78 - "Community 78"
Cohesion: 0.40
Nodes (5): A(), Gi(), Sn(), Tr(), Y()

### Community 79 - "Community 79"
Cohesion: 0.40
Nodes (5): clone(), cloneAfter(), da(), save(), Xl()

### Community 80 - "Community 80"
Cohesion: 0.40
Nodes (5): content(), css(), div(), map(), stringify()

### Community 85 - "Community 85"
Cohesion: 0.83
Nodes (3): escapeHtml(), loadProfiles(), syncProfileDropdown()

### Community 87 - "Community 87"
Cohesion: 0.50
Nodes (4): async(), catch(), finally(), then()

### Community 88 - "Community 88"
Cohesion: 0.67
Nodes (4): disabled(), disabledDecl(), disabledValue(), gridStatus()

### Community 89 - "Community 89"
Cohesion: 0.50
Nodes (3): OA(), Pa(), wk()

### Community 91 - "Community 91"
Cohesion: 0.50
Nodes (3): test_prewarm_does_not_load_winclip(), test_winclip_is_lazy_loaded_not_at_init(), fake_winclip()

### Community 92 - "Community 92"
Cohesion: 0.67
Nodes (3): BC(), FC(), RootExit()

### Community 93 - "Community 93"
Cohesion: 0.67
Nodes (3): bd(), ja(), Jk()

### Community 94 - "Community 94"
Cohesion: 0.67
Nodes (3): bo(), TC(), Ue()

### Community 95 - "Community 95"
Cohesion: 0.67
Nodes (3): each(), getIterator(), walk()

### Community 96 - "Community 96"
Cohesion: 1.00
Nodes (3): gR(), M0(), Yu()

### Community 97 - "Community 97"
Cohesion: 0.67
Nodes (3): LS(), ro(), To()

## Knowledge Gaps
- **44 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `MLModelManager` connect `Community 8` to `Community 4`, `Community 9`, `Community 10`, `Community 11`, `Community 13`, `Community 14`, `Community 16`, `Community 20`, `Community 21`, `Community 23`, `Community 30`, `Community 31`, `Community 35`, `Community 40`, `Community 43`, `Community 51`, `Community 81`, `Community 83`, `Community 84`, `Community 91`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `MLModelManager` (e.g. with `MLModelManagerAdapter` and `OnnxClassifierSession`) actually correct?**
  _`MLModelManager` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.022988505747126436 - nodes in this community are weakly interconnected._
- **Why does `MLModelManagerAdapter` connect `Community 4` to `Community 34`, `Community 8`, `Community 9`, `Community 10`, `Community 40`, `Community 43`, `Community 13`, `Community 46`, `Community 16`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `t()` (e.g. with `mr()` and `or()`) actually correct?**
  _`t()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.055191256830601096 - nodes in this community are weakly interconnected._
- **Why does `T()` connect `Community 53` to `Community 0`, `Community 3`, `Community 63`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._