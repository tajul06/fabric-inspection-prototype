# Incremental Refactoring Plan - Pipeline-Safe

**Constraint**: The inspection pipeline must remain fully functional at every step.  
**Strategy**: Wrap, extract, test, migrate - never break existing code paths.  
**Decision Point**: After each phase, evaluate whether to continue based on effort vs. value.

---

## Phase 0: Foundation (Week 1, Days 1-2)
**Goal**: Establish safety nets before touching production code  
**Risk**: LOW  
**Pipeline Impact**: NONE

### Tasks

#### 0.1 Add Integration Test Harness
Create end-to-end test that validates the full pipeline:

```python
# tests/test_pipeline_integration.py
def test_full_inspection_pipeline():
    """Baseline test - must pass after every change"""
    # Load test image
    test_image = load_test_image("knitted_defect_sample.png")
    
    # Run full pipeline
    manager = MLModelManager(MODEL_DIR)
    result = manager.inspect(test_image, test_image)
    
    # Validate structure
    assert "fabric_type" in result
    assert "anomaly_score" in result
    assert "anomaly_map" in result
    assert result["fabric_type"] in ["knitted", "woven"]
    assert 0.0 <= result["anomaly_score"] <= 1.0
```

**Deliverable**: One test that runs the full pipeline end-to-end. If this test passes, the pipeline works.

#### 0.2 Capture Baseline Metrics
Run the test suite on 10-20 sample images and record:
- Execution time per image
- Memory usage
- Anomaly scores
- Classification results

**Deliverable**: `tests/baseline_results.json` - comparison data for validating refactoring doesn't change behavior.

#### 0.3 Add Logging Instrumentation
Add structured logging without changing logic:

```python
# At key pipeline stages
LOGGER.info("fabric_classification_start", extra={"image_shape": image.shape})
LOGGER.info("fabric_classification_complete", extra={
    "fabric_type": fabric_type,
    "confidence": confidence,
    "duration_ms": duration
})
```

**Deliverable**: Log output that shows pipeline execution flow for debugging.

**Decision Point**: Stop here if you just want visibility into the existing system without refactoring.

---

## Phase 1: Extract Interfaces (Week 1, Days 3-5)
**Goal**: Define abstractions without changing existing code  
**Risk**: LOW  
**Pipeline Impact**: NONE (new code alongside old code)

### Tasks

#### 1.1 Define Protocol Interfaces
Create abstract interfaces that describe what the system does:

```python
# app/interfaces.py
from typing import Protocol
import numpy as np

class IFabricClassifier(Protocol):
    """Classifies fabric type (knitted vs woven)"""
    def classify(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Returns (fabric_type, confidence)"""
        ...

class IPatternClassifier(Protocol):
    """Classifies fabric pattern within a type"""
    def classify(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[str, float]:
        """Returns (pattern_type, confidence)"""
        ...

class IAnomalyDetector(Protocol):
    """Detects anomalies in fabric"""
    def detect(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Returns (score, anomaly_map, heatmap)"""
        ...

class IInspectionPipeline(Protocol):
    """Orchestrates full inspection"""
    def inspect(
        self,
        original: np.ndarray,
        preprocessed: np.ndarray,
        **kwargs
    ) -> dict:
        """Returns inspection result dict"""
        ...
```

**Deliverable**: `app/interfaces.py` with protocol definitions. MLModelManager still exists unchanged.

#### 1.2 Create Adapter Wrapper
Wrap existing MLModelManager to implement new interfaces:

```python
# app/adapters.py
class MLModelManagerAdapter:
    """Adapter that makes MLModelManager implement IInspectionPipeline"""
    
    def __init__(self, model_dir: Path):
        self._manager = MLModelManager(model_dir)
    
    def inspect(self, original: np.ndarray, preprocessed: np.ndarray, **kwargs) -> dict:
        # Delegate to existing implementation
        return self._manager.inspect(original, preprocessed, **kwargs)
```

**Deliverable**: Adapter that wraps existing code. Both old and new APIs work.

#### 1.3 Update Tests to Use Both Paths
Test that both the old direct path and new adapter path produce identical results:

```python
def test_adapter_matches_original():
    manager = MLModelManager(MODEL_DIR)
    adapter = MLModelManagerAdapter(MODEL_DIR)
    
    result_old = manager.inspect(image, image)
    result_new = adapter.inspect(image, image)
    
    assert result_old == result_new
```

**Decision Point**: Stop here if you just want better documentation via interfaces without changing architecture.

---

## Phase 2: Extract Fabric Classification (Week 2, Days 1-2)
**Goal**: Pull out first vertical slice into its own class  
**Risk**: MEDIUM  
**Pipeline Impact**: NONE (old path still works)

### Tasks

#### 2.1 Create Standalone FabricClassifier
Extract fabric classification logic into its own class:

```python
# app/classifiers/fabric_classifier.py
class FabricClassifier:
    """Classifies fabric type (knitted vs woven) using ResNet50"""
    
    def __init__(self, model_path: Path, device: torch.device):
        self.device = device
        self.model = self._load_model(model_path)
        self.transform = self._build_transform()
    
    def classify(self, image_bgr: np.ndarray) -> tuple[str, float]:
        # Copied from MLModelManager.classify_fabric()
        # Exact same logic, just isolated
        ...
```

**Deliverable**: New class that does fabric classification independently.

#### 2.2 Add Unit Tests for FabricClassifier
Test the extracted classifier in isolation:

```python
def test_fabric_classifier_knitted():
    classifier = FabricClassifier(FABRIC_MODEL_PATH, device)
    result = classifier.classify(knitted_sample)
    assert result[0] == "knitted"
    assert result[1] > 0.8
```

**Deliverable**: Fast unit tests that don't require full pipeline.

#### 2.3 Update Adapter to Use New Classifier
Make adapter use new code, old code still exists:

```python
class MLModelManagerAdapter:
    def __init__(self, model_dir: Path):
        self._manager = MLModelManager(model_dir)  # Keep old code
        self._fabric_classifier = FabricClassifier(...)  # Add new code
        self._use_new_fabric_classifier = False  # Feature flag
    
    def inspect(self, ...):
        if self._use_new_fabric_classifier:
            fabric_type, conf = self._fabric_classifier.classify(preprocessed)
        else:
            fabric_type, conf = self._manager.classify_fabric(preprocessed)
        # ... rest of pipeline
```

**Deliverable**: Feature flag allows A/B comparison of old vs new implementation.

#### 2.4 Validate Both Paths Produce Same Results
Run baseline tests with both feature flags:

```bash
# Test old path
pytest tests/ --feature-flags=use_old_fabric_classifier

# Test new path  
pytest tests/ --feature-flags=use_new_fabric_classifier

# Compare results - should be identical
```

**Deliverable**: Proof that new implementation behaves identically to old.

#### 2.5 Switch Default to New Implementation
Flip feature flag default to true, old code path still exists for rollback:

```python
self._use_new_fabric_classifier = True  # New default
```

**Deliverable**: New code is live, old code can be reverted with one line change.

**Decision Point**: Stop here if fabric classification was your only concern. Pipeline works with cleaner fabric classifier.

---

## Phase 3: Extract Pattern Classification (Week 2, Days 3-5)
**Goal**: Repeat extraction process for pattern classification  
**Risk**: MEDIUM  
**Pipeline Impact**: NONE (feature flagged)

### Tasks

#### 3.1 Create Standalone PatternClassifier
Extract pattern classification logic:

```python
# app/classifiers/pattern_classifier.py
class PatternClassifier:
    """Classifies fabric pattern using EfficientNet"""
    
    def __init__(self, knitted_model_path: Path, woven_model_path: Path, device: torch.device):
        self.device = device
        self.knitted_model = self._load_model(knitted_model_path)
        self.woven_model = self._load_model(woven_model_path)
        self.transform = self._build_transform()
    
    def classify(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[str, float]:
        # Extracted from MLModelManager.classify_pattern()
        ...
```

#### 3.2 Add Tests + Feature Flag + Validate
Repeat same process as Phase 2:
- Unit tests
- Feature flag in adapter
- Validate identical results
- Switch default

**Deliverable**: Pattern classification extracted, feature flagged, validated.

**Decision Point**: Stop here if you now have testable, isolated classifiers and that's enough value.

---

## Phase 4: Extract Anomaly Detection (Week 3, Days 1-3)
**Goal**: Extract anomaly detection with strategy pattern  
**Risk**: HIGH (most complex component)  
**Pipeline Impact**: NONE (feature flagged)

### Tasks

#### 4.1 Create Anomaly Detector Strategy
Extract with strategy pattern for PatchCore vs WinCLIP:

```python
# app/detectors/anomaly_detector.py
class AnomalyDetectorStrategy(ABC):
    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        pass

class PatchCoreDetector(AnomalyDetectorStrategy):
    """PatchCore-based anomaly detection"""
    def __init__(self, model_path: Path, device: torch.device):
        ...
    
    def detect(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        # Extracted from MLModelManager.detect_pattern_anomaly()
        ...

class WinCLIPDetector(AnomalyDetectorStrategy):
    """WinCLIP few-shot anomaly detection"""
    def __init__(self, device: torch.device):
        ...
    
    def detect(self, image_bgr: np.ndarray, support_images: list[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray]:
        # Extracted from MLModelManager.detect_winclip()
        ...
```

#### 4.2 Add Tests + Feature Flag + Validate
Same process, but with extra care due to complexity.

**Deliverable**: Anomaly detection extracted into strategy pattern.

**Decision Point**: Stop here - you now have all major components isolated and testable. Remaining work is cleanup.

---

## Phase 5: Refactor Route Handler (Week 3, Days 4-5)
**Goal**: Clean up 200-line route function  
**Risk**: MEDIUM  
**Pipeline Impact**: NONE (gradual extraction)

### Tasks

#### 5.1 Extract Request Parsing
```python
# app/services/inspection_service.py
@dataclass
class InspectionRequest:
    image: np.ndarray
    measurement_mode: str
    pattern_mode: str
    fabric_override: str
    support_shots: int
    fabric_width_cm: float | None
    fabric_height_cm: float | None

def parse_inspection_request(request: Request) -> InspectionRequest:
    # Extracted from route handler
    ...
```

#### 5.2 Extract Result Processing
```python
def process_inspection_result(
    inference: dict,
    original: np.ndarray,
    result_id: str,
    processed_dir: Path
) -> dict:
    # Extracted mask generation, bbox drawing, file saving
    ...
```

#### 5.3 Extract Database Persistence
```python
class InspectionRepository:
    def save(self, record: InspectionRecord) -> None:
        db.session.add(record)
        db.session.commit()
    
    def find_recent(self, limit: int) -> list[InspectionRecord]:
        return InspectionRecord.query.order_by(
            InspectionRecord.id.desc()
        ).limit(limit).all()
```

#### 5.4 Slim Down Route to Orchestration Only
```python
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

**Deliverable**: Route handler reduced from 200 lines to ~20 lines of orchestration.

**Decision Point**: Stop here - major refactoring complete, codebase substantially improved.

---

## Phase 6: Cleanup (Week 4, Optional)
**Goal**: Remove old code paths once new code is proven  
**Risk**: LOW (can skip entirely)  
**Pipeline Impact**: NONE (cleanup only)

### Tasks

#### 6.1 Remove Feature Flags
Once new implementations are proven stable (1-2 weeks in production), remove old code paths.

#### 6.2 Archive MLModelManager
Move original MLModelManager to `app/legacy/ml_models.py` for reference.

#### 6.3 Update Documentation
Update README and architecture docs to reflect new structure.

**Deliverable**: Clean codebase with no dead code.

---

## Rollback Plan

At any phase, if something goes wrong:

1. **Immediate rollback**: Change feature flag from `True` to `False`
2. **Code rollback**: `git revert` the merge commit for that phase
3. **Keep tests**: Even if you rollback, keep the tests you wrote

The pipeline never breaks because old code is never deleted until new code is proven.

---

## Effort Estimates

| Phase | Days | Risk | Can Stop? |
|-------|------|------|-----------|
| 0: Foundation | 2 | LOW | Yes - gives visibility |
| 1: Interfaces | 3 | LOW | Yes - gives documentation |
| 2: Fabric Classifier | 2 | MED | Yes - one component improved |
| 3: Pattern Classifier | 3 | MED | Yes - two components improved |
| 4: Anomaly Detection | 3 | HIGH | Yes - core extraction done |
| 5: Route Refactor | 2 | MED | Yes - major work complete |
| 6: Cleanup | 2 | LOW | Yes - optional polish |

**Total if doing all phases**: 17 days (~3.5 weeks)  
**Minimum viable refactoring (Phases 0-2)**: 7 days (~1.5 weeks)

---

## Decision Framework

After each phase, ask:

1. **Is the pipeline more maintainable?** Can you add new features easier?
2. **Is testing better?** Can you validate changes faster?
3. **Is the code clearer?** Can a new developer understand it?
4. **Is it worth continuing?** Does next phase deliver enough value?

You can stop at any phase and have a working system that's better than when you started.

---

## Alternative: Stop After Phase 1

If you complete Phase 0-1 and decide the refactoring isn't worth it, you'll have:
- ✅ Test coverage proving the pipeline works
- ✅ Interface definitions documenting the architecture
- ✅ Logging for debugging
- ✅ Zero pipeline risk (nothing changed)

That alone might be enough value to justify the investment.
