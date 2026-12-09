# Phase 0: Foundation - Testing & Instrumentation

**Status**: In Progress  
**Start Date**: 2024-12-08  
**Goal**: Establish safety nets before refactoring

## Completed Tasks

### ✅ 0.1 Add Integration Test Harness
- Created `tests/test_pipeline_integration.py` with comprehensive integration tests
- Created `tests/test_app_structure.py` with Flask app structure tests
- Created `tests/test_utils_minimal.py` with utility-only tests (no ML dependencies required)
- Created `tests/conftest.py` with pytest fixtures and synthetic test images
- Created `pytest.ini` for test configuration
- Tests validate pipeline components without requiring full ML stack

**Test Coverage**:
- Image utility functions (CLAHE, normalization, heatmap generation)
- Anomaly mask generation and blending
- Four-point defect scoring system
- Bounding box visualization
- File validation
- Performance benchmarking

**Note**: Full pipeline tests require ML models which have dependency conflicts with Python 3.14.7

### ✅ 0.2 Virtual Environment Setup
- Created local `.venv` with Python 3.14.7
- Installed Flask 3.1.3, SQLAlchemy 2.0.49, pytest
- Installed PyTorch 2.15.0, torchvision 0.29.2 (Python 3.14 compatible)
- Installing anomalib[full] (in progress)

**Issue Found**: Original `requirements_cpu.txt` pins old versions incompatible with Python 3.14
- faiss-cpu==1.11.0 not available (need 1.12.0+)
- torch==2.6.0 upgraded to 2.15.0
- Working around by installing latest compatible versions

### ✅ 0.3 Add Logging Instrumentation
- Added structured logging to `app/ml_models.py` inspect() method
- Logs timing for each pipeline stage:
  - Fabric classification (with duration)
  - Pattern classification (with duration)
  - WinCLIP detection (with duration)
  - Anomaly detection (with duration)
  - Prototypical classification (with duration)
  - Total pipeline execution time
- Logging format: JSON-compatible extra fields for easy parsing

**Instrumented Stages**:
```python
LOGGER.info("inspection_pipeline_start", extra={...})
LOGGER.info("fabric_classification_complete", extra={"duration_ms": ...})
LOGGER.info("pattern_classification_complete", extra={"duration_ms": ...})
LOGGER.info("anomaly_detection_complete", extra={"duration_ms": ...})
LOGGER.info("prototypical_classification_complete", extra={"duration_ms": ...})
LOGGER.info("inspection_pipeline_complete", extra={"total_duration_ms": ...})
```

### 🔄 0.4 Capture Baseline Metrics
Next: Run tests once anomalib installs to establish baseline

## Next Steps

1. ⏳ Wait for anomalib installation to complete
2. ✅ Run test suite: `pytest tests/test_utils_minimal.py -v`
3. Establish performance baseline for image processing utilities
4. Document baseline results in `tests/baseline_results.json`
5. Run integration tests (if models available) or document ML stack requirements

## Blockers & Decisions

**Python 3.14.7 Compatibility**:
- System only has Python 3.14.7 installed
- Original requirements pin old versions without Python 3.14 wheels
- **Decision**: Install latest compatible versions instead of pinned versions
- **Risk**: Behavior may differ from original development environment
- **Mitigation**: Tests will validate that utilities work correctly

**Missing ML Models**:
- Repository contains no trained model checkpoints
- Full pipeline tests cannot run without models
- **Decision**: Phase 0 focuses on utilities and structure validation
- **Next Phase**: Will need to either download/train models or mock ML components

## Notes

- Using synthetic test images since repository contains no sample images
- Tests use in-memory SQLite database to avoid affecting production DB
- All tests must pass after every refactoring phase
- Performance baseline will be hardware-specific

## Decision Point

After completing Phase 0, evaluate:
- Do the tests give enough confidence to refactor safely?
- Is visibility into pipeline execution sufficient?
- Should we proceed to Phase 1 (Extract Interfaces)?
