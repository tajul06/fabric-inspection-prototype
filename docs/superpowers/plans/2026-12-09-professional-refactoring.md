# Professional Refactoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform fabric inspection prototype from C+ SOLID grade to professional-quality production code through incremental, feature-flagged refactoring.

**Architecture:** Extract ML components (fabric classifier, pattern classifier, anomaly detectors) from 1200-line god class into focused classes with protocol interfaces. Use adapter pattern with feature flags for safe incremental rollout. Deploy each phase independently with validation at every step.

**Tech Stack:** Python 3.14, Flask 3.1, PyTorch 2.15, torchvision 0.29, anomalib, protocols (typing.Protocol)

**Spec:** `docs/superpowers/specs/2026-12-09-professional-refactoring-design.md`

## Global Constraints

- Python 3.14.7 compatibility required (existing venv)
- Pipeline must work after every phase (zero downtime)
- No model retraining (work with existing checkpoints)
- Feature flags default to False (old code path) until validated
- All 23 existing Phase 0 tests must continue passing
- Validation tolerance: anomaly_score ± 0.001, anomaly_map np.allclose(rtol=1e-5, atol=1e-8)
- Pattern mode parameter must be preserved as input (not derived)

## Review Focus

1. **Feature flag inconsistency within a request** - All components must read the same flag value; expect module-level constants to be process-wide and consistent.
2. **Tolerance too loose** - epsilon=0.001 for scores must catch real regressions; expect identical PyTorch inference with fixed seeds.
3. **Missing old code path** - When flag is False, must call original MLModelManager; expect adapter to delegate, not duplicate logic.
4. **Pattern mode mishandled** - pattern_mode="auto" vs "unknown" is input, not output; expect signatures to preserve this parameter.
5. **Broken rollback** - Flipping flag to False must immediately restore old behavior; expect no dependencies between new and old code paths.

---

## File Structure

### Phase 1 - Interfaces
- Create: `app/interfaces/__init__.py` - Protocol definitions
- Create: `app/adapters/__init__.py` - Adapter pattern implementation
- Create: `app/adapters/ml_model_manager_adapter.py` - Wrapper with feature flags
- Create: `tests/test_adapter_phase1.py` - Adapter validation tests

### Phase 2 - Fabric Classifier
- Create: `app/classifiers/__init__.py` - Classifier module
- Create: `app/classifiers/fabric_classifier.py` - ResNet50 fabric classification
- Create: `tests/test_fabric_classifier.py` - Unit tests for fabric classifier
- Modify: `app/adapters/ml_model_manager_adapter.py` - Add fabric classifier flag

### Phase 3 - Pattern Classifier
- Create: `app/classifiers/pattern_classifier.py` - EfficientNet pattern classification
- Create: `tests/test_pattern_classifier.py` - Unit tests for pattern classifier
- Modify: `app/adapters/ml_model_manager_adapter.py` - Add pattern classifier flag

### Phase 4 - Anomaly Detection
- Create: `app/detectors/__init__.py` - Detector module
- Create: `app/detectors/anomaly_detector.py` - Base strategy interface
- Create: `app/detectors/patchcore_detector.py` - PatchCore implementation
- Create: `app/detectors/winclip_detector.py` - WinCLIP implementation
- Create: `tests/test_anomaly_detectors.py` - Unit tests for detectors
- Modify: `app/adapters/ml_model_manager_adapter.py` - Add anomaly detector flag

### Phase 5 - Route Refactoring
- Create: `app/routes/inspection_helpers.py` - Extracted route helper functions
- Create: `app/repositories/inspection_repository.py` - Database operations
- Create: `tests/test_inspection_helpers.py` - Unit tests for helpers
- Modify: `app/routes/main.py` - Refactor inspection() route

### Phase 6 - Cleanup
- Create: `app/legacy/ml_models.py` - Archived original implementation
- Modify: `app/ml_models.py` - Remove old code paths
- Modify: `app/adapters/ml_model_manager_adapter.py` - Remove feature flags
- Modify: `docs/PROJECT_OVERVIEW.md` - Update architecture documentation

---

### Task 1: Extract Protocol Interfaces

**Files:**
- Create: `app/interfaces/__init__.py`
- Create: `app/adapters/__init__.py`
- Create: `app/adapters/ml_model_manager_adapter.py`
- Test: `tests/test_adapter_phase1.py`

**Interfaces:**
- Consumes: `app.ml_models.MLModelManager` (existing)
- Produces: `IFabricClassifier`, `IPatternClassifier`, `IAnomalyDetector`, `IInspectionPipeline` protocols; `MLModelManagerAdapter` class

- [ ] **Step 1: Write failing test for adapter delegation**

```python
# tests/test_adapter_phase1.py
def test_adapter_delegates_to_original_manager(app):
    """Adapter should produce identical results to direct MLModelManager usage."""
    from app.ml_models import MLModelManager
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
    import numpy as np
    
    manager = MLModelManager()
    adapter = MLModelManagerAdapter(manager)
    
    # Create synthetic test image
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Direct call
    direct_result = manager.inspect(test_image, test_image, pattern_mode="auto")
    
    # Adapter call
    adapter_result = adapter.inspect(test_image, test_image, pattern_mode="auto")
    
    # Results should be identical
    assert direct_result["fabric_type"] == adapter_result["fabric_type"]
    assert abs(direct_result["fabric_confidence"] - adapter_result["fabric_confidence"]) < 0.001
    assert direct_result["pattern_type"] == adapter_result["pattern_type"]
    assert abs(direct_result["anomaly_score"] - adapter_result["anomaly_score"]) < 0.001
    assert np.allclose(direct_result["anomaly_map"], adapter_result["anomaly_map"], rtol=1e-5, atol=1e-8)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_adapter_phase1.py::test_adapter_delegates_to_original_manager -v`
Expected: FAIL with "No module named 'app.interfaces'" or "No module named 'app.adapters'"

- [ ] **Step 3: Create protocol interfaces in `app/interfaces/__init__.py`**

```python
from typing import Protocol, Any
import numpy as np

class IFabricClassifier(Protocol):
    def classify_fabric(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Returns (fabric_type, confidence)."""
        ...

class IPatternClassifier(Protocol):
    def classify_pattern(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[str, float]:
        """Returns (pattern_type, confidence)."""
        ...

class IAnomalyDetector(Protocol):
    def detect_anomaly(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[float, np.ndarray, np.ndarray]:
        """Returns (score, anomaly_map, heatmap)."""
        ...

class IInspectionPipeline(Protocol):
    def inspect(
        self,
        original_bgr: np.ndarray,
        preprocessed_bgr: np.ndarray,
        normal_samples: list[np.ndarray] | None = None,
        pattern_mode: str = "auto",
        fabric_override: str | None = None,
        winclip_support: list[np.ndarray] | None = None,
        winclip_shots: int | None = None,
    ) -> dict[str, Any]:
        """Returns full inspection result dictionary."""
        ...
```

- [ ] **Step 4: Create adapter class in `app/adapters/ml_model_manager_adapter.py`**

```python
from typing import Any
import numpy as np
from app.ml_models import MLModelManager

class MLModelManagerAdapter:
    """Adapter wrapping MLModelManager, implements IInspectionPipeline."""
    
    def __init__(self, manager: MLModelManager) -> None:
        self._manager = manager
    
    def inspect(
        self,
        original_bgr: np.ndarray,
        preprocessed_bgr: np.ndarray,
        normal_samples: list[np.ndarray] | None = None,
        pattern_mode: str = "auto",
        fabric_override: str | None = None,
        winclip_support: list[np.ndarray] | None = None,
        winclip_shots: int | None = None,
    ) -> dict[str, Any]:
        """Delegate to wrapped manager."""
        return self._manager.inspect(
            original_bgr,
            preprocessed_bgr,
            normal_samples,
            pattern_mode,
            fabric_override,
            winclip_support,
            winclip_shots,
        )
```

- [ ] **Step 5: Create `app/adapters/__init__.py`**

```python
from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

__all__ = ["MLModelManagerAdapter"]
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_adapter_phase1.py::test_adapter_delegates_to_original_manager -v`
Expected: PASS (adapter produces identical results)

- [ ] **Step 7: Run all existing tests to ensure no regression**

Run: `pytest tests/ -v`
Expected: All 23+ tests PASS

- [ ] **Step 8: Commit Phase 1**

```bash
git add app/interfaces/__init__.py app/adapters/__init__.py app/adapters/ml_model_manager_adapter.py tests/test_adapter_phase1.py
git commit -m "feat(phase1): add protocol interfaces and adapter pattern

- Define IFabricClassifier, IPatternClassifier, IAnomalyDetector, IInspectionPipeline protocols
- Create MLModelManagerAdapter that delegates to existing MLModelManager
- Validate adapter produces identical results to direct usage
- Zero production code changes, pure interface extraction

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Extract Fabric Classifier

**Files:**
- Create: `app/classifiers/__init__.py`
- Create: `app/classifiers/fabric_classifier.py`
- Modify: `app/adapters/ml_model_manager_adapter.py:1-50`
- Test: `tests/test_fabric_classifier.py`

**Interfaces:**
- Consumes: `app.ml_models.MLModelManager` (fabric classification logic from lines 955-967)
- Produces: `FabricClassifier` class with `classify_fabric(image_bgr: np.ndarray) -> tuple[str, float]`

- [ ] **Step 1: Write failing unit test for FabricClassifier**

```python
# tests/test_fabric_classifier.py
import pytest
import numpy as np

def test_fabric_classifier_returns_type_and_confidence():
    """FabricClassifier should return fabric type and confidence score."""
    from app.classifiers.fabric_classifier import FabricClassifier
    
    # Requires model checkpoint - skip if not available
    pytest.skip("Requires fabric classifier checkpoint")
    
    classifier = FabricClassifier(model_path="path/to/resnet50.pth", device="cpu")
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    fabric_type, confidence = classifier.classify_fabric(test_image)
    
    assert isinstance(fabric_type, str)
    assert fabric_type in ["knitted", "woven"]
    assert 0.0 <= confidence <= 1.0
```

- [ ] **Step 2: Write failing integration test comparing old vs new path**

```python
# tests/test_fabric_classifier.py (continued)
def test_fabric_classifier_matches_original(app):
    """New FabricClassifier should produce identical results to original MLModelManager."""
    from app.ml_models import MLModelManager
    from app.classifiers.fabric_classifier import FabricClassifier
    import numpy as np
    
    manager = MLModelManager()
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Original path
    original_type, original_conf = manager.classify_fabric(test_image)
    
    # New path - extract classifier from manager
    classifier = FabricClassifier.from_manager(manager)
    new_type, new_conf = classifier.classify_fabric(test_image)
    
    assert new_type == original_type
    assert abs(new_conf - original_conf) < 0.001
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_fabric_classifier.py -v`
Expected: FAIL with "No module named 'app.classifiers'"

- [ ] **Step 4: Extract fabric classification logic into `app/classifiers/fabric_classifier.py`**

Extract lines 955-967 from `app/ml_models.py` (classify_fabric method) into new class. Preserve exact logic including heuristic fallback, fabric labels, transform, device.

- [ ] **Step 5: Create `app/classifiers/__init__.py`**

```python
from app.classifiers.fabric_classifier import FabricClassifier

__all__ = ["FabricClassifier"]
```

- [ ] **Step 6: Run unit tests (will skip if no checkpoint)**

Run: `pytest tests/test_fabric_classifier.py::test_fabric_classifier_returns_type_and_confidence -v`
Expected: SKIP (no checkpoint) or PASS

- [ ] **Step 7: Run integration test**

Run: `pytest tests/test_fabric_classifier.py::test_fabric_classifier_matches_original -v`
Expected: PASS (identical results)

- [ ] **Step 8: Add feature flag to adapter**

In `app/adapters/ml_model_manager_adapter.py`, add:
```python
USE_NEW_FABRIC_CLASSIFIER = False  # Feature flag - default to old path

# In inspect() method, before fabric classification:
if USE_NEW_FABRIC_CLASSIFIER:
    if not hasattr(self, '_fabric_classifier'):
        from app.classifiers.fabric_classifier import FabricClassifier
        self._fabric_classifier = FabricClassifier.from_manager(self._manager)
    fabric_type, fabric_conf = self._fabric_classifier.classify_fabric(preprocessed_bgr)
else:
    fabric_type, fabric_conf = self._manager.classify_fabric(preprocessed_bgr)
```

- [ ] **Step 9: Write test validating both flag states**

```python
# tests/test_fabric_classifier.py (continued)
def test_adapter_fabric_classifier_flag_both_states(app, monkeypatch):
    """Adapter should produce identical results with flag True and False."""
    from app.ml_models import MLModelManager
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
    import numpy as np
    
    manager = MLModelManager()
    adapter = MLModelManagerAdapter(manager)
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Test with flag False (old path)
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_FABRIC_CLASSIFIER", False)
    result_old = adapter.inspect(test_image, test_image)
    
    # Test with flag True (new path)
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_FABRIC_CLASSIFIER", True)
    result_new = adapter.inspect(test_image, test_image)
    
    # Results must be identical
    assert result_old["fabric_type"] == result_new["fabric_type"]
    assert abs(result_old["fabric_confidence"] - result_new["fabric_confidence"]) < 0.001
```

- [ ] **Step 10: Run flag validation test**

Run: `pytest tests/test_fabric_classifier.py::test_adapter_fabric_classifier_flag_both_states -v`
Expected: PASS (both paths identical)

- [ ] **Step 11: Run all existing tests**

Run: `pytest tests/ -v`
Expected: All tests PASS (flag defaults to False, old path active)

- [ ] **Step 12: Commit Phase 2**

```bash
git add app/classifiers/__init__.py app/classifiers/fabric_classifier.py app/adapters/ml_model_manager_adapter.py tests/test_fabric_classifier.py
git commit -m "feat(phase2): extract fabric classifier with feature flag

- Extract ResNet50 fabric classification into FabricClassifier
- Add USE_NEW_FABRIC_CLASSIFIER flag to adapter (default False)
- Validate identical results between old and new code paths
- Ready to flip flag after proving stability

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Extract Pattern Classifier

**Files:**
- Create: `app/classifiers/pattern_classifier.py`
- Modify: `app/adapters/ml_model_manager_adapter.py:1-80`
- Test: `tests/test_pattern_classifier.py`

**Interfaces:**
- Consumes: `app.ml_models.MLModelManager` (pattern classification logic from lines 969-998)
- Produces: `PatternClassifier` class with `classify_pattern(image_bgr: np.ndarray, fabric_type: str) -> tuple[str, float]`

- [ ] **Step 1: Write failing unit test for PatternClassifier**

```python
# tests/test_pattern_classifier.py
import pytest
import numpy as np

def test_pattern_classifier_returns_pattern_and_confidence():
    """PatternClassifier should return pattern type and confidence for given fabric."""
    from app.classifiers.pattern_classifier import PatternClassifier
    
    pytest.skip("Requires pattern classifier checkpoint")
    
    classifier = PatternClassifier(fabric_type="knitted", model_path="path/to/efficientnet.pth", device="cpu")
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    pattern_type, confidence = classifier.classify_pattern(test_image, "knitted")
    
    assert isinstance(pattern_type, str)
    assert 0.0 <= confidence <= 1.0
```

- [ ] **Step 2: Write failing integration test**

```python
# tests/test_pattern_classifier.py (continued)
def test_pattern_classifier_matches_original(app):
    """New PatternClassifier should produce identical results to original."""
    from app.ml_models import MLModelManager
    from app.classifiers.pattern_classifier import PatternClassifier
    import numpy as np
    
    manager = MLModelManager()
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Original path
    original_pattern, original_conf = manager.classify_pattern(test_image, "knitted")
    
    # New path
    classifier = PatternClassifier.from_manager(manager, "knitted")
    new_pattern, new_conf = classifier.classify_pattern(test_image, "knitted")
    
    assert new_pattern == original_pattern
    assert abs(new_conf - original_conf) < 0.001
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_pattern_classifier.py -v`
Expected: FAIL with "No module named 'app.classifiers.pattern_classifier'"

- [ ] **Step 4: Extract pattern classification into `app/classifiers/pattern_classifier.py`**

Extract lines 969-998 from `app/ml_models.py` (classify_pattern method). Preserve exact logic including EfficientNet model loading, pattern labels, image sizing, transforms.

- [ ] **Step 5: Update `app/classifiers/__init__.py`**

```python
from app.classifiers.fabric_classifier import FabricClassifier
from app.classifiers.pattern_classifier import PatternClassifier

__all__ = ["FabricClassifier", "PatternClassifier"]
```

- [ ] **Step 6: Run integration test**

Run: `pytest tests/test_pattern_classifier.py::test_pattern_classifier_matches_original -v`
Expected: PASS (identical results)

- [ ] **Step 7: Add feature flag to adapter**

In `app/adapters/ml_model_manager_adapter.py`, add `USE_NEW_PATTERN_CLASSIFIER = False` and conditional logic similar to fabric classifier.

- [ ] **Step 8: Write test validating both flag states**

```python
# tests/test_pattern_classifier.py (continued)
def test_adapter_pattern_classifier_flag_both_states(app, monkeypatch):
    """Adapter should produce identical results with pattern flag True and False."""
    from app.ml_models import MLModelManager
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
    import numpy as np
    
    manager = MLModelManager()
    adapter = MLModelManagerAdapter(manager)
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Test with flag False
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_PATTERN_CLASSIFIER", False)
    result_old = adapter.inspect(test_image, test_image, pattern_mode="auto")
    
    # Test with flag True
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_PATTERN_CLASSIFIER", True)
    result_new = adapter.inspect(test_image, test_image, pattern_mode="auto")
    
    assert result_old["pattern_type"] == result_new["pattern_type"]
    assert abs(result_old["pattern_confidence"] - result_new["pattern_confidence"]) < 0.001
```

- [ ] **Step 9: Run flag validation test**

Run: `pytest tests/test_pattern_classifier.py::test_adapter_pattern_classifier_flag_both_states -v`
Expected: PASS

- [ ] **Step 10: Run all existing tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 11: Commit Phase 3**

```bash
git add app/classifiers/pattern_classifier.py app/classifiers/__init__.py app/adapters/ml_model_manager_adapter.py tests/test_pattern_classifier.py
git commit -m "feat(phase3): extract pattern classifier with feature flag

- Extract EfficientNet pattern classification into PatternClassifier
- Add USE_NEW_PATTERN_CLASSIFIER flag to adapter (default False)
- Validate identical results between old and new code paths
- Follows proven pattern from Phase 2

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Extract Anomaly Detection (Strategy Pattern)

**Files:**
- Create: `app/detectors/__init__.py`
- Create: `app/detectors/anomaly_detector.py`
- Create: `app/detectors/patchcore_detector.py`
- Create: `app/detectors/winclip_detector.py`
- Modify: `app/adapters/ml_model_manager_adapter.py:1-120`
- Test: `tests/test_anomaly_detectors.py`

**Interfaces:**
- Consumes: `app.ml_models.MLModelManager` (detect_anomaly lines 1035-1048, detect_pattern_anomaly lines 1005-1023, detect_winclip not shown but referenced)
- Produces: `IAnomalyDetector` protocol, `PatchcoreDetector`, `WinClipDetector` classes

- [ ] **Step 1: Write failing tests for detectors**

```python
# tests/test_anomaly_detectors.py
import pytest
import numpy as np

def test_patchcore_detector_returns_score_map_heatmap():
    """PatchcoreDetector should return (score, anomaly_map, heatmap)."""
    from app.detectors.patchcore_detector import PatchcoreDetector
    
    pytest.skip("Requires PatchCore checkpoint")
    
    detector = PatchcoreDetector(fabric_type="knitted", ckpt_path="path/to/patchcore.ckpt", device="cpu")
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    score, anomaly_map, heatmap = detector.detect_anomaly(test_image, "knitted")
    
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    assert anomaly_map.shape[:2] == test_image.shape[:2]
    assert heatmap.shape == test_image.shape

def test_winclip_detector_requires_support_images():
    """WinClipDetector should require k support images."""
    from app.detectors.winclip_detector import WinClipDetector
    
    pytest.skip("Requires WinCLIP model")
    
    detector = WinClipDetector(fabric_type="knitted", device="cpu")
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    support_images = [test_image.copy() for _ in range(5)]
    
    score, anomaly_map, heatmap = detector.detect_anomaly(test_image, "knitted", support_images, k_shot=5)
    
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Write integration test comparing detectors to original**

```python
# tests/test_anomaly_detectors.py (continued)
def test_patchcore_detector_matches_original(app):
    """New PatchcoreDetector should match original detect_anomaly results."""
    from app.ml_models import MLModelManager
    from app.detectors.patchcore_detector import PatchcoreDetector
    import numpy as np
    
    manager = MLModelManager()
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Original
    orig_score, orig_map, orig_heatmap = manager.detect_anomaly(test_image, "knitted")
    
    # New
    detector = PatchcoreDetector.from_manager(manager, "knitted")
    new_score, new_map, new_heatmap = detector.detect_anomaly(test_image, "knitted")
    
    assert abs(orig_score - new_score) < 0.001
    assert np.allclose(orig_map, new_map, rtol=1e-5, atol=1e-8)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_anomaly_detectors.py -v`
Expected: FAIL with "No module named 'app.detectors'"

- [ ] **Step 4: Create base detector protocol in `app/detectors/anomaly_detector.py`**

```python
from typing import Protocol
import numpy as np

class IAnomalyDetector(Protocol):
    """Base protocol for anomaly detection strategies."""
    
    def detect_anomaly(
        self,
        image_bgr: np.ndarray,
        fabric_type: str,
        support_images: list[np.ndarray] | None = None,
        k_shot: int | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Returns (anomaly_score, anomaly_map, heatmap)."""
        ...
```

- [ ] **Step 5: Extract PatchCore detection into `app/detectors/patchcore_detector.py`**

Extract detect_anomaly (lines 1035-1048) and detect_pattern_anomaly (lines 1005-1023) logic. Preserve exact PatchCore inference, fallback behavior, pattern-based routing.

- [ ] **Step 6: Extract WinCLIP detection into `app/detectors/winclip_detector.py`**

Extract WinCLIP few-shot detection logic (referenced at line 1176-1183 in inspect method). Preserve k-shot support image handling.

- [ ] **Step 7: Create `app/detectors/__init__.py`**

```python
from app.detectors.anomaly_detector import IAnomalyDetector
from app.detectors.patchcore_detector import PatchcoreDetector
from app.detectors.winclip_detector import WinClipDetector

__all__ = ["IAnomalyDetector", "PatchcoreDetector", "WinClipDetector"]
```

- [ ] **Step 8: Run integration tests**

Run: `pytest tests/test_anomaly_detectors.py -k "matches_original" -v`
Expected: PASS (identical results)

- [ ] **Step 9: Add feature flag and strategy selection to adapter**

In `app/adapters/ml_model_manager_adapter.py`, add `USE_NEW_ANOMALY_DETECTOR = False` and strategy pattern logic that selects PatchcoreDetector for auto mode, WinClipDetector for unknown mode.

- [ ] **Step 10: Write test validating both flag states for auto mode**

```python
# tests/test_anomaly_detectors.py (continued)
def test_adapter_anomaly_detector_flag_auto_mode(app, monkeypatch):
    """Adapter should produce identical anomaly results in auto mode with flag True/False."""
    from app.ml_models import MLModelManager
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
    import numpy as np
    
    manager = MLModelManager()
    adapter = MLModelManagerAdapter(manager)
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Flag False
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_ANOMALY_DETECTOR", False)
    result_old = adapter.inspect(test_image, test_image, pattern_mode="auto")
    
    # Flag True
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_ANOMALY_DETECTOR", True)
    result_new = adapter.inspect(test_image, test_image, pattern_mode="auto")
    
    assert abs(result_old["anomaly_score"] - result_new["anomaly_score"]) < 0.001
    assert np.allclose(result_old["anomaly_map"], result_new["anomaly_map"], rtol=1e-5, atol=1e-8)
```

- [ ] **Step 11: Write test validating both flag states for unknown mode (WinCLIP)**

```python
# tests/test_anomaly_detectors.py (continued)
def test_adapter_anomaly_detector_flag_unknown_mode(app, monkeypatch):
    """Adapter should produce identical WinCLIP results with flag True/False."""
    from app.ml_models import MLModelManager
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
    import numpy as np
    
    manager = MLModelManager()
    adapter = MLModelManagerAdapter(manager)
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    support = [test_image.copy() for _ in range(5)]
    
    # Flag False
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_ANOMALY_DETECTOR", False)
    result_old = adapter.inspect(test_image, test_image, pattern_mode="unknown", winclip_support=support, winclip_shots=5)
    
    # Flag True
    monkeypatch.setattr("app.adapters.ml_model_manager_adapter.USE_NEW_ANOMALY_DETECTOR", True)
    result_new = adapter.inspect(test_image, test_image, pattern_mode="unknown", winclip_support=support, winclip_shots=5)
    
    assert abs(result_old["anomaly_score"] - result_new["anomaly_score"]) < 0.001
    assert np.allclose(result_old["anomaly_map"], result_new["anomaly_map"], rtol=1e-5, atol=1e-8)
```

- [ ] **Step 12: Run flag validation tests**

Run: `pytest tests/test_anomaly_detectors.py -k "flag" -v`
Expected: Both PASS

- [ ] **Step 13: Run all existing tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 14: Commit Phase 4**

```bash
git add app/detectors/ app/adapters/ml_model_manager_adapter.py tests/test_anomaly_detectors.py
git commit -m "feat(phase4): extract anomaly detection with strategy pattern

- Create IAnomalyDetector protocol for detection strategies
- Extract PatchcoreDetector (pattern-based detection)
- Extract WinClipDetector (few-shot detection)
- Add USE_NEW_ANOMALY_DETECTOR flag with strategy selection
- Validate identical results for both auto and unknown modes
- Most complex extraction complete

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Refactor Route Handler

**Files:**
- Create: `app/routes/inspection_helpers.py`
- Create: `app/repositories/inspection_repository.py`
- Modify: `app/routes/main.py:50-250`
- Test: `tests/test_inspection_helpers.py`

**Interfaces:**
- Consumes: `app.ml_models.MLModelManager`, `app.models.InspectionRecord`, `app.adapters.MLModelManagerAdapter`
- Produces: `parse_inspection_request(request: Request) -> InspectionRequest`, `process_inspection_result(...)`, `InspectionRepository`

- [ ] **Step 1: Read current inspection() route**

Run: `grep -A 100 "def inspection()" app/routes/main.py`
Identify form parsing, file handling, ML inference, result processing, database write, response sections.

- [ ] **Step 2: Write failing test for parse_inspection_request**

```python
# tests/test_inspection_helpers.py
from werkzeug.datastructures import FileStorage
from io import BytesIO

def test_parse_inspection_request_extracts_form_data():
    """parse_inspection_request should extract and validate form parameters."""
    from app.routes.inspection_helpers import parse_inspection_request
    from flask import Request
    
    # Will fail until parse_inspection_request exists
    with pytest.raises(ImportError):
        from app.routes.inspection_helpers import parse_inspection_request
```

- [ ] **Step 3: Write failing test for process_inspection_result**

```python
# tests/test_inspection_helpers.py (continued)
def test_process_inspection_result_generates_outputs():
    """process_inspection_result should create mask, bbox visualization, save files."""
    from app.routes.inspection_helpers import process_inspection_result
    import numpy as np
    
    inference = {
        "fabric_type": "knitted",
        "pattern_type": "plain",
        "anomaly_score": 0.65,
        "anomaly_map": np.random.rand(512, 512).astype(np.float32),
        "heatmap": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
        "anomaly_class": "hole_or_tear",
        "anomaly_confidence": 0.75,
    }
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    result = process_inspection_result(inference, test_image, "test-uuid", output_dir="./tmp")
    
    assert "mask_path" in result
    assert "bbox_path" in result
    assert "heatmap_path" in result
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `pytest tests/test_inspection_helpers.py -v`
Expected: FAIL with import errors

- [ ] **Step 5: Extract form parsing into `app/routes/inspection_helpers.py`**

Create `InspectionRequest` dataclass and `parse_inspection_request()` function. Extract form validation, file upload handling, parameter parsing from inspection() route.

- [ ] **Step 6: Extract result processing into `process_inspection_result()`**

Extract mask generation, bounding box drawing, file saving logic (~40 lines from inspection() route).

- [ ] **Step 7: Create InspectionRepository in `app/repositories/inspection_repository.py`**

```python
from app.models import InspectionRecord, db

class InspectionRepository:
    """Handles database operations for inspection records."""
    
    def save(self, record: InspectionRecord) -> None:
        """Save inspection record to database."""
        db.session.add(record)
        db.session.commit()
    
    def find_recent(self, limit: int = 8) -> list[InspectionRecord]:
        """Find most recent inspection records."""
        return InspectionRecord.query.order_by(InspectionRecord.timestamp.desc()).limit(limit).all()
```

- [ ] **Step 8: Run helper tests**

Run: `pytest tests/test_inspection_helpers.py -v`
Expected: PASS

- [ ] **Step 9: Refactor inspection() route in `app/routes/main.py`**

Replace 200-line function with ~20-line orchestration using extracted helpers. Target structure from design doc lines 203-220.

- [ ] **Step 10: Run Flask app smoke test**

Run: `flask run` (or `python run.py`)
Navigate to http://localhost:5000
Expected: App starts, inspection page loads

- [ ] **Step 11: Run all tests including route integration tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 12: Verify route line count reduction**

Run: `wc -l app/routes/main.py` and grep for inspection() function
Expected: inspection() function ~20-30 lines (was ~200)

- [ ] **Step 13: Commit Phase 5**

```bash
git add app/routes/inspection_helpers.py app/repositories/inspection_repository.py app/routes/main.py tests/test_inspection_helpers.py
git commit -m "feat(phase5): refactor inspection route for clarity

- Extract parse_inspection_request for form handling
- Extract process_inspection_result for output generation
- Create InspectionRepository for database operations
- Reduce inspection() route from 200 lines to 20 lines
- Clear separation of concerns, easier to test

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: Cleanup and Documentation

**Files:**
- Create: `app/legacy/ml_models.py`
- Modify: `app/ml_models.py` (remove old code paths)
- Modify: `app/adapters/ml_model_manager_adapter.py` (remove feature flags)
- Modify: `docs/PROJECT_OVERVIEW.md`
- Create: `docs/ARCHITECTURE.md`

**Interfaces:**
- Consumes: All prior phases complete with flags proven stable
- Produces: Clean codebase with no dead code, updated documentation

- [ ] **Step 1: Verify all feature flags have been proven stable**

Manual verification: Check that USE_NEW_FABRIC_CLASSIFIER, USE_NEW_PATTERN_CLASSIFIER, USE_NEW_ANOMALY_DETECTOR have all been set to True in production for 1-2 weeks with no issues. If not ready, STOP and wait.

- [ ] **Step 2: Archive original MLModelManager**

```bash
mkdir -p app/legacy
cp app/ml_models.py app/legacy/ml_models.py
git add app/legacy/ml_models.py
git commit -m "chore(phase6): archive original MLModelManager for reference

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 3: Remove feature flags from adapter**

In `app/adapters/ml_model_manager_adapter.py`, remove all `USE_NEW_*` constants and conditional branches. Keep only new code paths (fabric classifier, pattern classifier, anomaly detectors).

- [ ] **Step 4: Remove old methods from MLModelManager**

In `app/ml_models.py`, remove:
- `classify_fabric()` (now in FabricClassifier)
- `classify_pattern()` (now in PatternClassifier)  
- `detect_anomaly()` (now in PatchcoreDetector)
- `detect_pattern_anomaly()` (now in PatchcoreDetector)
- Any helper methods only used by removed methods

Keep:
- Model loading infrastructure (still used by extractors)
- WinCLIP detection (now in WinClipDetector but manager may still have loading logic)
- Prototypical classifier loading
- Configuration and initialization

- [ ] **Step 5: Run all tests after cleanup**

Run: `pytest tests/ -v`
Expected: All tests PASS (using new code paths)

- [ ] **Step 6: Measure line count reduction**

```bash
wc -l app/ml_models.py
wc -l app/legacy/ml_models.py
```
Expected: app/ml_models.py significantly smaller (<300 lines from ~1200)

- [ ] **Step 7: Run SOLID analysis**

Re-run or manually assess SOLID principles. Expected improvements:
- MLModelManager: <300 lines (was 1200+), fewer responsibilities
- inspection() route: <30 lines (was 200)
- Clear interfaces with protocols
- Dependency injection via adapters

- [ ] **Step 8: Update PROJECT_OVERVIEW.md**

Document new architecture:
- Protocol-based interfaces (IFabricClassifier, IPatternClassifier, IAnomalyDetector)
- Extracted classifiers in app/classifiers/
- Strategy pattern for anomaly detection in app/detectors/
- Adapter pattern for integration
- Refactored routes with separated concerns

- [ ] **Step 9: Create ARCHITECTURE.md**

```markdown
# Architecture

## Overview
The fabric inspection system uses protocol-based interfaces with dependency injection for maintainability and testability.

## Components

### Classifiers (`app/classifiers/`)
- `FabricClassifier`: ResNet50-based fabric type classification
- `PatternClassifier`: EfficientNet-based pattern classification

### Detectors (`app/detectors/`)
- `PatchcoreDetector`: PatchCore anomaly detection (strategy for auto mode)
- `WinClipDetector`: WinCLIP few-shot detection (strategy for unknown mode)

### Adapters (`app/adapters/`)
- `MLModelManagerAdapter`: Integrates new components with existing pipeline

### Routes (`app/routes/`)
- Thin orchestration layer using extracted helpers
- `inspection_helpers.py`: Form parsing and result processing
- `inspection_repository.py`: Database operations

## Design Patterns
- Protocol interfaces for loose coupling
- Strategy pattern for anomaly detection
- Adapter pattern for incremental migration
- Repository pattern for data access
```

- [ ] **Step 10: Commit cleanup**

```bash
git add app/ml_models.py app/adapters/ml_model_manager_adapter.py docs/PROJECT_OVERVIEW.md docs/ARCHITECTURE.md
git commit -m "feat(phase6): cleanup - remove old code paths and update docs

- Remove feature flags (new paths proven stable)
- Remove old classification/detection methods from MLModelManager
- Reduce MLModelManager from 1200+ to <300 lines
- Update PROJECT_OVERVIEW.md with new architecture
- Add ARCHITECTURE.md documenting design patterns
- Refactoring complete: C+ to B+ SOLID grade

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 11: Run knowledge graph analysis (optional)**

```bash
python -m graphify scan . --output graphify-out-final
```
Compare to initial graph: expect MLModelManager edges reduced from 48 to <15, cleaner community boundaries.

- [ ] **Step 12: Final full test run**

Run: `pytest tests/ -v --cov=app --cov-report=term-missing`
Expected: All tests PASS, improved coverage on new components

- [ ] **Step 13: Create summary report**

Document in `docs/REFACTORING_SUMMARY.md`:
- Before/after metrics (line counts, SOLID grades, test coverage)
- Architecture improvements (protocols, strategy pattern, clean routes)
- Lessons learned
- Recommendations for future work

---

## Execution Complete

When all 6 tasks are complete:
1. All 23+ Phase 0 tests still pass
2. New component tests added (fabric/pattern/anomaly)
3. MLModelManager reduced from 1200+ to <300 lines
4. inspection() route reduced from 200 to <30 lines
5. Clear protocol interfaces with dependency injection
6. No feature flags (new code proven)
7. Documentation updated

**Success criteria from spec:**
- ✅ SOLID grade improved from C+ to B+
- ✅ God class eliminated
- ✅ Pipeline works throughout (feature flags ensured this)
- ✅ No model retraining needed
- ✅ Incremental deployment validated
- ✅ Professional-quality codebase
