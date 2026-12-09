# Graph Report - fabric-inspection-prototype  (2026-12-09)

## Corpus Check
- Corpus is ~38,799 words - fits in a single context window. You may not need a graph.

## Summary
- 1156 nodes · 2418 edges · 127 communities (68 shown, 59 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 217 edges (avg confidence: 0.85)
- Token cost: 39,778 input · 0 output

## Community Hubs (Navigation)
- Tailwind CSS Parser
- Alpine.js Framework
- App Configuration
- Testing Infrastructure
- Tailwind CSS Layout
- Adaptation Routes
- Tailwind CSS Utilities
- Anomalib ML Library
- Frontend Styling
- Database Models
- ML Model Manager
- Image Processing Utils
- Alpine.js Reactivity
- Tailwind CSS Components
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
- Community 28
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
- Community 84
- Community 85
- Community 86
- Community 87
- Community 88
- Community 89
- Community 90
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
- Community 120
- Community 121
- Community 122
- Community 123
- Community 126

## God Nodes (most connected - your core abstractions)
1. `MLModelManager` - 48 edges
2. `t()` - 32 edges
3. `add()` - 31 edges
4. `apply_clahe_only()` - 24 edges
5. `or()` - 18 edges
6. `r()` - 18 edges
7. `normalize_map()` - 18 edges
8. `Fabric Inspection Prototype (README)` - 17 edges
9. `inspection()` - 16 edges
10. `decl()` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Core Data Flow` --semantically_similar_to--> `Inspection Data Flow Pipeline`  [INFERRED] [semantically similar]
  docs/PROJECT_OVERVIEW.md → README.md
- `Structured Logging Instrumentation` --conceptually_related_to--> `Inspection Data Flow Pipeline`  [INFERRED]
  docs/phase0_progress.md → README.md
- `API Endpoints (Project Overview)` --semantically_similar_to--> `HTTP API Endpoints (README)`  [INFERRED] [semantically similar]
  docs/PROJECT_OVERVIEW.md → README.md
- `POST /inspection Endpoint` --semantically_similar_to--> `HTTP API Endpoints (README)`  [INFERRED] [semantically similar]
  wiki/API-Reference.md → README.md
- `API Endpoints (Project Overview)` --semantically_similar_to--> `API Reference (Wiki)`  [INFERRED] [semantically similar]
  docs/PROJECT_OVERVIEW.md → wiki/API-Reference.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Incremental Refactoring Phases 0-6** — docs_refactoring_plan_phase0_foundation, docs_refactoring_plan_phase1_interfaces, docs_refactoring_plan_phase2_fabric_classifier, docs_refactoring_plan_phase3_pattern_classifier, docs_refactoring_plan_phase4_anomaly_detection, docs_refactoring_plan_phase5_route_refactoring, docs_refactoring_plan_phase6_cleanup [EXTRACTED 1.00]
- **Web UI Template Layer** — app_templates_base_base_layout, app_templates_inspection_inspection_ui, app_templates_dashboard_dashboard_view, app_templates_adapt_fewshot_adapt, app_templates_profiles_profiles_library [INFERRED 0.95]
- **ML Model Stack (Classifier + Detection + Prototype)** — readme_fabric_type_classifier, readme_pattern_classifier, readme_patchcore_anomaly_detection, readme_winclip_fewshot, readme_prototypical_networks [INFERRED 0.85]

## Communities (127 total, 59 thin omitted)

### Community 1 - "Tailwind CSS Parser"
Cohesion: 0.05
Nodes (56): append(), atrule(), beforeAfter(), block(), body(), Cc(), Co(), comment() (+48 more)

### Community 2 - "Alpine.js Framework"
Cohesion: 0.05
Nodes (19): Dn(), eo(), In(), Je(), Jr(), me(), pn(), qe() (+11 more)

### Community 3 - "App Configuration"
Cohesion: 0.09
Nodes (14): Config, create_app(), register_blueprints(), app(), baseline_results_path(), client(), load_baseline_results(), save_baseline_result() (+6 more)

### Community 4 - "Testing Infrastructure"
Cohesion: 0.09
Nodes (4): create_synthetic_fabric_image(), TestHeatmapBlending, TestImagePreprocessing, TestPerformance

### Community 5 - "Tailwind CSS Layout"
Cohesion: 0.09
Nodes (22): gk(), info(), jC(), js(), N(), NC(), no(), Np() (+14 more)

### Community 6 - "Adaptation Routes"
Cohesion: 0.20
Nodes (14): AdaptationRun, adapt_home(), get_model_manager(), _normalize_support_fabric(), _resolve_support_root(), get_model_manager(), inspection(), parse_positive_float() (+6 more)

### Community 7 - "Tailwind CSS Utilities"
Cohesion: 0.11
Nodes (23): B_(), cx(), ec(), F_(), Fh(), fS(), fx(), gx() (+15 more)

### Community 8 - "Anomalib ML Library"
Cohesion: 0.12
Nodes (5): _extract_image_size(), _extract_pred_anomaly_map(), _extract_pred_score(), _inject_precision_type_compatibility(), PatchcoreCkptRunner

### Community 9 - "Frontend Styling"
Cohesion: 0.15
Nodes (22): Ke(), rr(), content(), css(), div(), dp(), getAsyncError(), handleError() (+14 more)

### Community 10 - "Database Models"
Cohesion: 0.13
Nodes (6): FabricProfile, InspectionRecord, dashboard(), profiles_home(), TestDatabaseModels, TestPerformance

### Community 12 - "Image Processing Utils"
Cohesion: 0.30
Nodes (11): blend_api(), local_score_api(), blend_heatmap_on_original(), build_anomaly_mask(), build_heatmap(), compute_four_point_score(), draw_defect_bounding_boxes(), normalize_map() (+3 more)

### Community 13 - "Alpine.js Reactivity"
Cohesion: 0.12
Nodes (19): ci(), get(), gt(), he(), ii(), Mi(), mn(), Mt() (+11 more)

### Community 14 - "Tailwind CSS Components"
Cohesion: 0.12
Nodes (19): cs(), d2(), El(), h_(), h2(), I2(), il(), J_() (+11 more)

### Community 15 - "Community 15"
Cohesion: 0.19
Nodes (19): Anomaly Classifier Support-Set Form, WinCLIP Detector Form, Model Stack, Prototypical Classifier LSP Violation, Executable Build (PyInstaller), CLAHE Preprocessing, Inspection Data Flow Pipeline, Fabric Datasets (AITEX, TILDA, ZJU-Leaper, TFD, ISL-Knit) (+11 more)

### Community 16 - "Community 16"
Cohesion: 0.18
Nodes (3): _canonical_fabric_label(), _canonical_pattern_label(), _fabric_to_subset_name()

### Community 17 - "Community 17"
Cohesion: 0.13
Nodes (18): an(), cn(), fi(), jt(), K(), li(), Ln(), ni() (+10 more)

### Community 19 - "Community 19"
Cohesion: 0.14
Nodes (17): ao(), At(), E(), er(), fo(), Gn(), J(), lo() (+9 more)

### Community 20 - "Community 20"
Cohesion: 0.13
Nodes (17): delete(), _deleteIfExpired(), _emitEvictions(), _entriesAscending(), entriesAscending(), entriesDescending(), get(), _getItemValue() (+9 more)

### Community 21 - "Community 21"
Cohesion: 0.12
Nodes (16): aa(), ac(), b2(), bx(), Cl(), Hl(), J2(), nn() (+8 more)

### Community 22 - "Community 22"
Cohesion: 0.15
Nodes (14): add(), already(), au(), checkForWarning(), cleanFromUnprefixed(), cleanOtherPrefixes(), cloneBefore(), convert() (+6 more)

### Community 23 - "Community 23"
Cohesion: 0.19
Nodes (15): ar(), Ct(), De(), F(), ft(), Hn(), mr(), N() (+7 more)

### Community 24 - "Community 24"
Cohesion: 0.14
Nodes (15): _2(), as(), B(), c(), E(), E2(), negative(), O2() (+7 more)

### Community 25 - "Community 25"
Cohesion: 0.15
Nodes (15): Ae(), cy(), Dl(), dy(), Gl(), Gs(), Je(), mh() (+7 more)

### Community 26 - "Community 26"
Cohesion: 0.21
Nodes (14): _a(), Bf(), en(), ex(), Ff(), K(), Ko(), Nf() (+6 more)

### Community 27 - "Community 27"
Cohesion: 0.16
Nodes (13): dr(), i(), E_(), Eh(), _h(), I_(), Oh(), rs() (+5 more)

### Community 28 - "Community 28"
Cohesion: 0.24
Nodes (14): Few-Shot Adaptation Page, Base Layout Template, Main Navigation Bar, Dashboard View Template, Inference Summary Panel, Inspection UI Template, Live Camera Capture Panel, Fabric Profiles Library Template (+6 more)

### Community 29 - "Community 29"
Cohesion: 0.23
Nodes (13): ae(), be(), br(), Bt(), D(), fr(), Oe(), pt() (+5 more)

### Community 30 - "Community 30"
Cohesion: 0.15
Nodes (13): ce(), Dr(), ei(), fe(), ht(), I(), ir(), kn() (+5 more)

### Community 31 - "Community 31"
Cohesion: 0.23
Nodes (11): rn(), ax(), ea(), lx(), qe(), sx(), _t(), ta() (+3 more)

### Community 32 - "Community 32"
Cohesion: 0.18
Nodes (13): br(), dx(), a(), c(), K_(), kt(), L(), ly() (+5 more)

### Community 34 - "Community 34"
Cohesion: 0.21
Nodes (11): Bh(), cr(), J(), o(), jt(), $o(), Qf(), Qn() (+3 more)

### Community 35 - "Community 35"
Cohesion: 0.20
Nodes (12): Heatmap Local Score Probe, API Endpoints (Project Overview), Core Data Flow, Final Project Overview, System Architecture (Flask + SQLAlchemy + ML), HTTP API Endpoints (README), API Reference (Wiki), API Error Codes & Handling (+4 more)

### Community 37 - "Community 37"
Cohesion: 0.24
Nodes (11): Feature-Flag Rollout Strategy, Phase 2: Extract Fabric Classification, Phase 3: Extract Pattern Classification, Phase 4: Extract Anomaly Detection (Strategy Pattern), Phase 5: Refactor Route Handler, Phase 6: Cleanup, Fat Dictionary Returns (ISP Violation), MLModelManager SRP Violation (God Class) (+3 more)

### Community 38 - "Community 38"
Cohesion: 0.22
Nodes (10): calcBefore(), cleanBrackets(), contain3d(), insert(), keyframeParents(), maxPrefixed(), needCascade(), parentPrefix() (+2 more)

### Community 39 - "Community 39"
Cohesion: 0.20
Nodes (10): check(), isHack(), isNot(), isOr(), isProp(), reduceSpaces(), remove(), replaceWith() (+2 more)

### Community 40 - "Community 40"
Cohesion: 0.27
Nodes (10): isStretch(), old(), possible(), prefixed(), prefixeds(), prefixer(), regexp(), replace() (+2 more)

### Community 42 - "Community 42"
Cohesion: 0.22
Nodes (9): et(), Fn(), H(), Ki(), Tt(), wi(), go(), Ht() (+1 more)

### Community 43 - "Community 43"
Cohesion: 0.22
Nodes (9): applyVariantOffset(), compare(), Lh(), qh(), recalculateVariantOffsets(), remapArbitraryVariantOffsets(), select(), sort() (+1 more)

### Community 44 - "Community 44"
Cohesion: 0.22
Nodes (9): c2(), f2(), fy(), G2(), gg(), mg(), nm(), p2() (+1 more)

### Community 45 - "Community 45"
Cohesion: 0.22
Nodes (9): $d(), hh(), Kn(), Ld(), MC(), $p(), V1(), Xn() (+1 more)

### Community 46 - "Community 46"
Cohesion: 0.22
Nodes (9): Code of Conduct, Contributor Covenant v2.0, Contributing Guide, Classifier Model Interface (load/predict/get_confidence), Adding Pattern-Based Anomaly Detectors, PEP 8 / black / flake8 Code Style, Bug Report Issue Template, Feature Request Issue Template (+1 more)

### Community 49 - "Community 49"
Cohesion: 0.25
Nodes (8): ai(), hr(), kr(), pi(), qn(), ti(), Vr(), X()

### Community 50 - "Community 50"
Cohesion: 0.25
Nodes (8): convertDirection(), fixAngle(), fixDirection(), fixRadial(), isRadial(), newDirection(), revertDirection(), roundFloat()

### Community 51 - "Community 51"
Cohesion: 0.25
Nodes (8): Fg(), IS(), jg(), L2(), pr(), q2(), Ug(), Vg()

### Community 52 - "Community 52"
Cohesion: 0.25
Nodes (8): pytest Testing Workflow, Integration Test Harness (pytest), Structured Logging Instrumentation, Phase 0 Progress Report, Known Gaps and Next Steps, Phase 0: Foundation (Tests & Instrumentation), Phase 1: Extract Interfaces, Dependency Inversion Violation (Concrete MLModelManager)

### Community 55 - "Community 55"
Cohesion: 0.29
Nodes (7): cm(), dm(), eE(), hm(), mm(), rE(), X_()

### Community 56 - "Community 56"
Cohesion: 0.38
Nodes (7): error(), fromOffset(), origin(), positionBy(), positionInside(), rangeBy(), Wr()

### Community 57 - "Community 57"
Cohesion: 0.38
Nodes (7): jf(), Ks(), Mr(), Nr(), Pf(), Wf(), zs()

### Community 58 - "Community 58"
Cohesion: 0.33
Nodes (6): blueGray(), coolGray(), lightBlue(), qr(), trueGray(), warmGray()

### Community 59 - "Community 59"
Cohesion: 0.33
Nodes (6): Ig(), k2(), Ne(), qg(), Rl(), Y2()

### Community 63 - "Community 63"
Cohesion: 0.40
Nodes (5): A(), Gi(), Sn(), Tr(), Y()

### Community 64 - "Community 64"
Cohesion: 0.70
Nodes (5): Ah(), g_(), jo(), Sh(), y_()

### Community 65 - "Community 65"
Cohesion: 0.40
Nodes (5): arbitraryProperty(), create(), forVariant(), recordVariant(), recordVariants()

### Community 66 - "Community 66"
Cohesion: 0.40
Nodes (5): clone(), cloneAfter(), da(), save(), Xl()

### Community 67 - "Community 67"
Cohesion: 0.50
Nodes (5): Python 3.14 Dependency Compatibility Blocker, CPU Requirements (pipreqs), CPU Requirements (pip freeze), CUDA Requirements, Setup Instructions: Environment & Dependencies

### Community 68 - "Community 68"
Cohesion: 0.50
Nodes (4): async(), catch(), finally(), then()

### Community 69 - "Community 69"
Cohesion: 0.67
Nodes (4): cloneDiv(), colorStops(), oldDirection(), oldWebkit()

### Community 70 - "Community 70"
Cohesion: 0.67
Nodes (4): disabled(), disabledDecl(), disabledValue(), gridStatus()

### Community 71 - "Community 71"
Cohesion: 0.50
Nodes (3): OA(), Pa(), wk()

### Community 73 - "Community 73"
Cohesion: 0.67
Nodes (3): BC(), FC(), RootExit()

### Community 74 - "Community 74"
Cohesion: 0.67
Nodes (3): bd(), ja(), Jk()

### Community 75 - "Community 75"
Cohesion: 0.67
Nodes (3): bo(), TC(), Ue()

### Community 76 - "Community 76"
Cohesion: 0.67
Nodes (3): checkMissedSemicolon(), colon(), doubleColon()

### Community 77 - "Community 77"
Cohesion: 0.67
Nodes (3): clean(), prefixName(), prefixQuery()

### Community 78 - "Community 78"
Cohesion: 0.67
Nodes (3): each(), getIterator(), walk()

### Community 79 - "Community 79"
Cohesion: 1.00
Nodes (3): gR(), M0(), Yu()

### Community 80 - "Community 80"
Cohesion: 0.67
Nodes (3): LS(), ro(), To()

### Community 82 - "Community 82"
Cohesion: 0.67
Nodes (3): CLIP (Contrastive Language-Image Pre-training), WinCLIP, Anomaly Detection Models

## Knowledge Gaps
- **43 isolated node(s):** `Fabric Datasets (AITEX, TILDA, ZJU-Leaper, TFD, ISL-Knit)`, `Executable Build (PyInstaller)`, `System Architecture (Flask + SQLAlchemy + ML)`, `Application Configuration (config.py)`, `Phase 6: Cleanup` (+38 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 268 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **59 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `X()` connect `Community 49` to `Tailwind CSS Core`, `Alpine.js Framework`, `Tailwind CSS Utilities`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `MLModelManager` (e.g. with `_resolve_support_root()` and `TestPipelineComponents`) actually correct?**
  _`MLModelManager` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Fabric Datasets (AITEX, TILDA, ZJU-Leaper, TFD, ISL-Knit)`, `Executable Build (PyInstaller)`, `System Architecture (Flask + SQLAlchemy + ML)` to the rest of the system?**
  _43 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Tailwind CSS Core` be split into smaller, more focused modules?**
  _Cohesion score 0.022988505747126436 - nodes in this community are weakly interconnected._
- **Why does `T()` connect `Alpine.js Reactivity` to `Tailwind CSS Core`, `Alpine.js Framework`, `Community 26`, `Community 30`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `t()` (e.g. with `mr()` and `or()`) actually correct?**
  _`t()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `Tailwind CSS Parser` be split into smaller, more focused modules?**
  _Cohesion score 0.05389610389610389 - nodes in this community are weakly interconnected._