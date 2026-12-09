# Professional Refactoring Design - Fabric Inspection Prototype

**Date**: 2026-12-09  
**Author**: Claude Code  
**Status**: Builder Review Pending

## Intent and Why

Transform the fabric inspection prototype from a working but architecturally flawed codebase (SOLID grade: C+, 60/100) into professional-quality production code that is maintainable, extensible, and bug-free.

**Why now**: The system works but has accumulated technical debt that makes it difficult to:
- Add new fabric types or defect detection models
- Test components in isolation
- Debug issues (business logic mixed with I/O, no clear boundaries)
- Onboard new developers (1200-line god classes, tight coupling)

The knowledge graph analysis revealed `MLModelManager` has 48 edges - it's the central bottleneck through which everything connects. The SOLID analysis identified it as a Single Responsibility Principle violation with multiple concerns mixed together. Without refactoring, the codebase will become unmaintainable as requirements evolve.

## Goals

1. **Maintainability**: Clear component boundaries, single responsibilities, easy to understand
2. **Testability**: Each component testable in isolation without loading full ML stack
3. **Extensibility**: Adding new fabric types, models, or classifiers requires minimal code changes
4. **Zero Downtime**: Pipeline stays fully functional at every intermediate step
5. **Professional Quality**: Follows SOLID principles, dependency injection, clean architecture

## Non-Goals

1. **Retraining models**: ML model weights stay unchanged - architecture refactoring only
2. **UI redesign**: Web interface layout/styling remains as-is
3. **Performance optimization**: Not targeting speed improvements (though may occur as side effect)
4. **New features**: Not adding new detection capabilities during refactoring

## Anti-Goals (What Would Make This a Failure)

1. **Breaking the pipeline**: If inspection stops working at any intermediate step
2. **Big-bang deployment**: If all changes must be deployed atomically
3. **Loss of model accuracy**: If refactoring changes inference results
4. **Dropping test coverage**: If new code is untested
5. **Orphaning old code**: If we extract new components but keep the old ones forever

## Constraints

### Hard Constraints
- **Pipeline integrity**: Inspection must work after every phase (feature flags allow rollback)
- **Python 3.14 compatibility**: Existing venv uses Python 3.14.7
- **No model retraining**: Work with existing checkpoints as-is
- **Incremental deployment**: Each phase must be deployable independently

### Soft Constraints
- Prefer composition over inheritance
- Use protocols/interfaces over abstract base classes where appropriate
- Maintain existing directory structure where possible
- Keep git history clean (one phase = one or more focused commits)

## Current State

**What exists now:**

The fabric inspection prototype is a Flask web application with:
- **Code**: 19 Python files, 1021 AST nodes, 2686 edges (from knowledge graph)
- **Docs**: 27 files covering README, wiki, templates, requirements
- **ML Stack**: ResNet50, EfficientNet, PatchCore, WinCLIP, Prototypical Networks
- **Database**: SQLite with SQLAlchemy ORM
- **Frontend**: Alpine.js + Tailwind CSS

**Architecture issues (from SOLID analysis):**

| Component | Issue | Severity |
|-----------|-------|----------|
| `MLModelManager` | 1200+ lines, 7+ responsibilities | HIGH |
| `inspection()` route | 200 lines, mixed concerns | HIGH |
| Fabric types | Hardcoded if/elif chains | HIGH |
| Model loading | No abstractions, direct instantiation | MEDIUM |
| Database access | Routes directly use ORM | MEDIUM |

**Phase 0 status (COMPLETE):**
- ✅ Test infrastructure (23 tests passing)
- ✅ Logging instrumentation (timing at key pipeline stages)
- ✅ Virtual environment (Python 3.14.7)
- ✅ Knowledge graph (1156 nodes showing actual architecture)

## Approaches Considered

### Approach 1: Full Professional Refactoring (SELECTED)

Execute all 6 phases from the incremental refactoring plan. Each phase adds new code alongside old code with feature flags, validates identical behavior, switches default, then removes old code after proving stability.

**Phases:**
1. Extract Interfaces (3 days) - Define protocols, zero code changes
2. Extract Fabric Classifier (2 days) - Pull out ResNet50 classifier
3. Extract Pattern Classifier (3 days) - Pull out EfficientNet classifier
4. Extract Anomaly Detection (3 days) - Pull out PatchCore/WinCLIP with strategy pattern
5. Refactor Route Handler (2 days) - Clean up 200-line inspection route
6. Cleanup (2 days) - Remove old code paths and dead code

**What you get:**
- Isolated, testable components
- Dependency injection with abstractions
- Clean route handlers (20 lines vs. 200 lines)
- No god classes
- Full test coverage

**Timeline:** 17 days  
**Risk:** Low (feature-flagged, validated at each phase)

### Approach 2: Minimum Viable Refactoring (REJECTED)

Stop after Phase 2 (foundation + fabric/pattern classifier extraction).

**Rejected because:** Leaves the hardest problem untouched. The knowledge graph showed `MLModelManager` with 48 edges - stopping halfway means the central bottleneck remains. If committing to professional quality, finish the job. The incremental plan makes the full refactoring as safe as the partial one.

### Approach 3: Big-Bang Rewrite (REJECTED)

Rewrite the entire ML pipeline from scratch in parallel, then swap.

**Rejected because:** Violates the "pipeline must stay intact" constraint. High risk of divergence between old and new implementations. No incremental validation. If the new version has bugs, they're discovered all at once during cutover.

## The How (Decided)

### Phase 1: Extract Interfaces (3 Days)

**Goal**: Define abstractions without changing existing code.

**Approach**: Create protocol interfaces that describe what the system does:
- `IFabricClassifier` - classifies fabric type
- `IPatternClassifier` - classifies pattern within type
- `IAnomalyDetector` - detects anomalies
- `IInspectionPipeline` - orchestrates full inspection

Create adapter wrapper (`MLModelManagerAdapter`) that implements new interfaces while delegating to existing `MLModelManager`. Both old and new APIs work simultaneously.

**Validation**: Tests pass using both direct path and adapter path, producing identical results.

**Risk**: LOW - no production code changes, pure interface definitions

### Phase 2: Extract Fabric Classification (2 Days)

**Goal**: Pull fabric classification into standalone class.

**Steps**:
1. Create `app/classifiers/fabric_classifier.py` - ResNet50 logic extracted
2. Add unit tests for `FabricClassifier` in isolation
3. Update adapter with feature flag: `use_new_fabric_classifier = False`
4. Run baseline tests with both flags, compare results
5. Flip flag to `True` - new code is live, old code stays for rollback
6. After 1-2 weeks proven stable, remove old code

**Validation**: 
- New classifier unit tests pass
- Integration tests pass with both flag states
- Results are byte-for-byte identical

**Risk**: MEDIUM - first extraction establishes pattern, most critical to get right

### Phase 3: Extract Pattern Classification (3 Days)

**Goal**: Pull pattern classification into standalone class.

**Approach**: Same pattern as Phase 2 - extract, test, feature flag, validate, flip, prove, cleanup.

Create `app/classifiers/pattern_classifier.py` with both knitted and woven model loading.

**Risk**: MEDIUM - follows proven Phase 2 pattern

### Phase 4: Extract Anomaly Detection (3 Days)

**Goal**: Extract anomaly detection with strategy pattern for PatchCore vs. WinCLIP.

**Approach**: Most complex extraction due to multiple detection strategies.

Create:
- `app/detectors/anomaly_detector.py` - base strategy interface
- `app/detectors/patchcore_detector.py` - PatchCore implementation
- `app/detectors/winclip_detector.py` - WinCLIP few-shot implementation

Use strategy pattern: select detector at runtime based on pattern mode (auto vs. unknown).

**Validation**:
- Each detector has unit tests
- Integration tests cover both PatchCore and WinCLIP paths
- Anomaly scores match baseline within epsilon

**Risk**: HIGH - most complex component, multiple strategies, largest extraction

### Phase 5: Refactor Route Handler (2 Days)

**Goal**: Clean up 200-line `inspection()` route function.

**Approach**: Extract concerns into focused functions/classes:

```python
# From this (200 lines):
@main_bp.route("/", methods=["GET", "POST"])
def inspection():
    # Form parsing (30 lines)
    # File upload handling (40 lines)
    # ML inference (50 lines)
    # Result processing (40 lines)
    # Database write (20 lines)
    # Response rendering (20 lines)

# To this (20 lines):
@main_bp.route("/", methods=["GET", "POST"])
def inspection():
    if request.method == "GET":
        return render_template("inspection.html", recent_runs=repo.find_recent(8))
    
    try:
        req = parse_inspection_request(request)
        manager = get_model_manager()
        inference = manager.inspect(req.image, req.image, **req.to_kwargs())
        result = process_inspection_result(inference, req.image, uuid.uuid4().hex, PROCESSED_DIR)
        repo.save(InspectionRecord.from_result(result))
        flash("Inspection complete.", "success")
        return render_template("inspection.html", result=result, recent_runs=repo.find_recent(8))
    except Exception as exc:
        flash(f"Inspection failed: {exc}", "danger")
        return render_template("inspection.html", recent_runs=repo.find_recent(8))
```

Extract:
- `parse_inspection_request()` - form validation and parsing
- `process_inspection_result()` - mask generation, bbox drawing, file saving
- `InspectionRepository` - database operations

**Risk**: MEDIUM - touching routes requires care, but logic is well-understood

### Phase 6: Cleanup (2 Days)

**Goal**: Remove old code paths once new code is proven.

**Approach**:
1. Remove feature flags (new implementations are default and stable)
2. Delete old code paths from `MLModelManager`
3. Archive original `MLModelManager` to `app/legacy/` for reference
4. Update documentation to reflect new architecture
5. Run full test suite to confirm nothing broke

**Risk**: LOW - purely cleanup, can be deferred if needed

## Implementation Details

### Feature Flag Mechanism

Feature flags are **module-level boolean constants** in the adapter class. This ensures consistency within a request (process-wide flags, no per-request variation).

```python
# app/adapters/ml_model_manager_adapter.py
USE_NEW_FABRIC_CLASSIFIER = False  # Flip to True when validated
USE_NEW_PATTERN_CLASSIFIER = False
USE_NEW_ANOMALY_DETECTOR = False
```

During each phase:
1. Add new implementation alongside old code
2. Adapter checks flag: `if USE_NEW_FABRIC_CLASSIFIER: ... else: ...`
3. Tests run with both flag states, compare results
4. Flip flag to `True` once validated
5. After 1-2 weeks stable, remove old code path

### Pattern Mode Parameter

The `pattern_mode` parameter (line `app/ml_models.py:1127`) is an **input to the inspection pipeline**, not an output from pattern classification. It controls detection strategy:

- `pattern_mode="auto"` (default): Classify pattern → use pattern-based anomaly detection
- `pattern_mode="unknown"`: Skip pattern classification → use WinCLIP few-shot detection

The refactored interfaces must preserve this parameter as-is to maintain backward compatibility.

### Validation Tolerances

Integration tests validate identical behavior using these epsilon values:

| Output | Validation Method | Tolerance |
|--------|------------------|-----------|
| `anomaly_score` (float) | `abs(new - baseline) < epsilon` | `epsilon = 0.001` |
| `anomaly_map` (ndarray) | `np.allclose(new, baseline, rtol, atol)` | `rtol=1e-5, atol=1e-8` |
| `fabric_confidence`, `pattern_confidence` (float) | `abs(new - baseline) < epsilon` | `epsilon = 0.001` |
| `fabric_type`, `pattern_type` (str) | `new == baseline` | Exact match |
| Bounding boxes (int coords) | `new == baseline` | Exact match (deterministic) |
| `heatmap` (visual output) | Not validated | Derived from `anomaly_map` |

**Rationale**: Anomaly detection uses PyTorch models with deterministic inference (no dropout, batch norm in eval mode). With fixed seeds and inputs, outputs should be reproducible within floating-point precision. Geometric outputs (bounding boxes) are deterministic given identical anomaly maps.

## What's Left to the Builder

### Decisions Builder Must Make

1. **Exact test assertions**: Builder writes specific test cases beyond the examples given (tolerances are decided above)
2. **Error messages**: Exact wording of validation errors and warnings
3. **Logging format details**: Specific log message text (timing instrumentation structure is decided)
4. **Variable names**: Local variable naming in extracted functions
5. **Import order**: Specific import statement ordering

### Decisions Builder Must NOT Make

1. **Phase sequencing**: Phases run in order 1-6, no skipping
2. **Feature flag names**: Use exact names `USE_NEW_FABRIC_CLASSIFIER`, `USE_NEW_PATTERN_CLASSIFIER`, `USE_NEW_ANOMALY_DETECTOR`
3. **Feature flag mechanism**: Module-level constants in adapter (decided above)
4. **Directory structure**: New code goes in `app/classifiers/` and `app/detectors/`
5. **Testing strategy**: Integration tests must validate identical behavior with both flag states using tolerances above
6. **Rollback mechanism**: Old code stays until new code proven stable (1-2 weeks)
7. **Pattern mode handling**: Preserve `pattern_mode` parameter as input (decided above)

## Success Criteria

### Per-Phase Success

Each phase is complete when:
1. ✅ New code written and unit tested
2. ✅ Integration tests pass with feature flag OFF (old code)
3. ✅ Integration tests pass with feature flag ON (new code)
4. ✅ Results are identical between old and new code paths
5. ✅ Feature flag flipped to ON as default
6. ✅ Code committed to git with descriptive message

### Overall Success

The refactoring is successful when:
1. ✅ All 23 existing Phase 0 tests still pass
2. ✅ New component-level tests added for each extracted class
3. ✅ SOLID analysis grade improves from C+ to B+ or higher
4. ✅ `MLModelManager` reduced from 1200 lines to <300 lines
5. ✅ Main `inspection()` route reduced from 200 lines to <30 lines
6. ✅ No regression in model accuracy (inference results unchanged)
7. ✅ Knowledge graph shows cleaner component boundaries (fewer god nodes)

## Rollback Plan

At any phase, if something goes wrong:

**Immediate rollback**: Change feature flag from `True` to `False`  
**Code rollback**: `git revert` the merge commit for that phase  
**Keep tests**: Even on rollback, keep the tests - they're still valuable

The pipeline never breaks because old code is never deleted until new code is proven.

## Timeline and Milestones

| Phase | Days | Milestone | Validation |
|-------|------|-----------|------------|
| 0 | - | Foundation complete | 23 tests pass, logging works |
| 1 | 3 | Interfaces defined | Adapter produces identical results |
| 2 | 2 | Fabric classifier extracted | Unit tests + integration tests pass both ways |
| 3 | 3 | Pattern classifier extracted | Unit tests + integration tests pass both ways |
| 4 | 3 | Anomaly detection extracted | PatchCore + WinCLIP both tested |
| 5 | 2 | Route refactored | Route <30 lines, all tests pass |
| 6 | 2 | Cleanup complete | Old code removed, documentation updated |

**Total: 17 days** (15 days active work + 2 days cleanup)

## Open Questions

None - all decisions made in brainstorming conversation.

## References

- SOLID Analysis: `docs/SOLID_ANALYSIS.md`
- Original Refactoring Plan: `docs/REFACTORING_PLAN.md`
- Phase 0 Progress: `docs/phase0_progress.md`
- Knowledge Graph: `graphify-out/graph.html`
- Test Infrastructure: `tests/test_utils_minimal.py`
