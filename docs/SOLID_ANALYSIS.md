# SOLID Principles Analysis - Fabric Inspection Prototype

**Analysis Date**: 2024-12-08  
**Codebase Version**: Current main branch

## Executive Summary

This Flask-based fabric inspection system demonstrates **moderate adherence** to SOLID principles. The database layer is well-designed, but the core ML inference and routing layers show significant violations, particularly around Single Responsibility and Dependency Inversion principles. The system is functional but would benefit from refactoring for maintainability and extensibility.

**Overall Grade: C+ (60/100)**

---

## 1. Single Responsibility Principle (SRP)
**"A class should have only one reason to change"**

### ❌ VIOLATIONS

#### `MLModelManager` Class (ml_models.py)
**Severity: HIGH**

The `MLModelManager` class has multiple responsibilities:
- Model discovery and loading
- Fabric type classification
- Pattern classification  
- Anomaly detection (PatchCore)
- WinCLIP few-shot learning
- Prototypical network classification
- Result orchestration

```python
# Single class doing everything:
class MLModelManager:
    def classify_fabric(...)      # Responsibility 1
    def classify_pattern(...)     # Responsibility 2  
    def detect_pattern_anomaly(...) # Responsibility 3
    def detect_winclip(...)       # Responsibility 4
    def inspect(...)              # Orchestration + business logic
```

**Impact**: Any change to one model type forces recompilation/testing of all model types. The class is 1200+ lines.

**Recommendation**: Split into separate classes:
- `FabricClassifier`
- `PatternClassifier`
- `AnomalyDetector` (with strategy pattern for PatchCore/WinCLIP)
- `PrototypicalClassifier`
- `InspectionPipeline` (orchestrator)

#### `inspection()` Route Function (routes/main.py)
**Severity: HIGH**

Single function handles:
- Form parsing and validation
- File upload handling
- Image preprocessing
- ML model invocation
- Result processing
- Database persistence
- Response rendering

```python
@main_bp.route("/", methods=["GET", "POST"])
def inspection():
    # ~200 lines doing everything
```

**Recommendation**: Extract to separate functions/classes:
- `parse_inspection_request()`
- `handle_file_uploads()`
- `run_inspection_pipeline()`
- `save_inspection_results()`

### ✅ GOOD PRACTICES

#### Database Models (models.py)
Each model class has a single, clear responsibility:
- `InspectionRecord` - stores inspection results
- `FabricProfile` - stores fabric profile configs
- `AdaptationRun` - tracks adaptation runs

#### Config Class (config.py)
Clean separation of configuration concerns.

---

## 2. Open/Closed Principle (OCP)
**"Open for extension, closed for modification"**

### ❌ VIOLATIONS

#### Hardcoded Fabric Types
**Severity: HIGH**

Adding a new fabric type requires modifying multiple locations:

```python
# In ml_models.py
if fabric_type == "knitted":
    # knitted logic
elif fabric_type == "woven":
    # woven logic
# Adding "denim" requires editing this file

# In routes/main.py
if fabric_override not in {"auto", "knitted", "woven"}:
    # Need to add "denim" here too
```

**Recommendation**: Use a registry pattern or strategy pattern:

```python
class FabricTypeRegistry:
    _types = {}
    
    @classmethod
    def register(cls, name, classifier):
        cls._types[name] = classifier
    
    @classmethod
    def get_classifier(cls, name):
        return cls._types.get(name)
```

#### Model Loading Logic
**Severity: MEDIUM**

Adding a new model type requires editing the model manager:

```python
# Must modify MLModelManager to add new model types
def __init__(self, model_dir: Path):
    self.fabric_classifier = self._load_fabric_classifier()
    self.knitted_pattern_classifier = self._load_pattern_classifier("knitted")
    self.woven_pattern_classifier = self._load_pattern_classifier("woven")
    # Adding proteinous_pattern_classifier requires code change
```

**Recommendation**: Configuration-driven model loading with plugin architecture.

### ✅ GOOD PRACTICES

#### Blueprint Registration (routes/__init__.py)
New routes can be added without modifying existing code:

```python
def register_blueprints(app: Flask) -> None:
    app.register_blueprint(main_bp)
    app.register_blueprint(adapt_bp)
    app.register_blueprint(profiles_bp)
    # Easy to add new blueprints
```

---

## 3. Liskov Substitution Principle (LSP)
**"Subtypes must be substitutable for their base types"**

### ⚠️ LIMITED APPLICABILITY

The codebase has minimal inheritance hierarchies, making LSP largely non-applicable.

### ❌ VIOLATIONS

#### Prototypical Classifiers
**Severity: MEDIUM**

`KnittedProtoAnomalyClassifier` and presumably `WovenProtoAnomalyClassifier` share no common base class or interface:

```python
class KnittedProtoAnomalyClassifier:
    def predict(self, image_bgr: np.ndarray) -> tuple[str, float] | None:
        ...

# No shared interface means they can't be used polymorphically
```

**Recommendation**: Define abstract base class:

```python
from abc import ABC, abstractmethod

class ProtoAnomalyClassifier(ABC):
    @abstractmethod
    def predict(self, image_bgr: np.ndarray) -> tuple[str, float] | None:
        pass
    
    @abstractmethod
    def reload_support_if_needed(self) -> None:
        pass
```

---

## 4. Interface Segregation Principle (ISP)
**"Clients shouldn't depend on interfaces they don't use"**

### ❌ VIOLATIONS

#### Fat Dictionary Returns
**Severity: MEDIUM**

The `inspect()` method returns a large dictionary with many fields:

```python
return {
    "fabric_type": fabric_type,
    "fabric_confidence": fabric_conf,
    "pattern_type": pattern_type,
    "pattern_confidence": float(np.clip(pattern_conf, 0.0, 1.0)),
    "anomaly_route": route_key,
    "anomaly_score": float(np.clip(anomaly_score, 0.0, 1.0)),
    "anomaly_map": anomaly_map.astype(np.float32),
    "heatmap": heatmap,
    "anomaly_class": anomaly_class,
    "anomaly_confidence": float(np.clip(anomaly_conf, 0.0, 1.0)),
}
```

Clients that only need the anomaly score must receive the entire dictionary including heavy image data.

**Recommendation**: Use typed result objects with optional fields:

```python
@dataclass
class InspectionResult:
    fabric_type: str
    fabric_confidence: float
    anomaly_score: float
    
    # Optional heavy fields
    anomaly_map: Optional[np.ndarray] = None
    heatmap: Optional[np.ndarray] = None
```

#### Monolithic MLModelManager
**Severity: HIGH**

Clients that only need fabric classification must depend on the entire model manager with all models loaded:

```python
manager = get_model_manager()  # Loads ALL models
fabric_type, conf = manager.classify_fabric(image)  # Only needs one
```

**Recommendation**: Separate interfaces:

```python
class IFabricClassifier(Protocol):
    def classify(self, image: np.ndarray) -> tuple[str, float]: ...

class IPatternClassifier(Protocol):
    def classify(self, image: np.ndarray, fabric_type: str) -> tuple[str, float]: ...
```

---

## 5. Dependency Inversion Principle (DIP)
**"Depend on abstractions, not concretions"**

### ❌ VIOLATIONS

#### Route Depends on Concrete Manager
**Severity: HIGH**

```python
def get_model_manager() -> MLModelManager:
    manager = current_app.extensions.get("ml_model_manager")
    if manager is None:
        manager = MLModelManager(Path(current_app.config["MODEL_DIR"]))
        # Direct instantiation of concrete class
```

**Recommendation**: Dependency injection with abstract interface:

```python
class IInspectionService(Protocol):
    def inspect(self, original: np.ndarray, preprocessed: np.ndarray, **kwargs) -> dict: ...

def get_inspection_service() -> IInspectionService:
    return current_app.extensions["inspection_service"]
```

#### Hard-coded Model Paths
**Severity: MEDIUM**

```python
# Models discover their own paths internally
self.fabric_classifier = self._discover_fabric_classifier()
```

**Recommendation**: Inject model loaders:

```python
class ModelLoader(Protocol):
    def load_fabric_classifier(self) -> IFabricClassifier: ...

class MLModelManager:
    def __init__(self, model_loader: ModelLoader):
        self.fabric_classifier = model_loader.load_fabric_classifier()
```

#### Database Access in Routes
**Severity: MEDIUM**

Routes directly import and use SQLAlchemy models:

```python
from ..models import InspectionRecord, db

record = InspectionRecord(...)
db.session.add(record)
db.session.commit()
```

**Recommendation**: Repository pattern:

```python
class InspectionRepository:
    def save(self, record: InspectionRecord) -> None:
        db.session.add(record)
        db.session.commit()
```

---

## Summary by Component

| Component | SRP | OCP | LSP | ISP | DIP | Grade |
|-----------|-----|-----|-----|-----|-----|-------|
| `ml_models.py` | ❌ | ❌ | ⚠️ | ❌ | ❌ | F |
| `routes/main.py` | ❌ | ⚠️ | N/A | ⚠️ | ❌ | D |
| `models.py` | ✅ | ✅ | N/A | ✅ | ✅ | A |
| `config.py` | ✅ | ✅ | N/A | ✅ | ⚠️ | A- |
| `utils.py` | ⚠️ | ✅ | N/A | ✅ | ✅ | B+ |
| `__init__.py` | ✅ | ✅ | N/A | ✅ | ⚠️ | B+ |

---

## Recommended Refactoring Priority

### High Priority (Do First)
1. **Extract inspection pipeline** - Break up 200-line route function
2. **Separate model concerns** - Split `MLModelManager` into focused classes
3. **Add abstractions for fabric types** - Enable extension without modification

### Medium Priority
4. **Implement dependency injection** - Decouple components
5. **Define protocols/interfaces** - Enable polymorphism and testing
6. **Repository pattern for database** - Separate persistence logic

### Low Priority (Nice to Have)
7. **Typed result objects** - Replace dictionaries with dataclasses
8. **Strategy pattern for anomaly detection** - Cleaner model selection
9. **Configuration-driven model loading** - More flexible deployment

---

## Testing Impact

The current violations make the code difficult to test:

- **Cannot mock dependencies** - Everything is tightly coupled
- **Cannot test units in isolation** - God classes require full setup
- **Hard to test edge cases** - Business logic mixed with I/O

After refactoring for SOLID:
- ✅ Mock interfaces for unit tests
- ✅ Test classifiers independently
- ✅ Fast tests without loading actual models

---

## Conclusion

This codebase is **functional but not maintainable** in its current form. The main issues are:

1. **God classes** doing too much (`MLModelManager`, route handlers)
2. **No abstractions** - hard-coded types and direct dependencies
3. **Tight coupling** - cannot swap implementations or test in isolation

**Benefits of refactoring**:
- Easier to add new fabric types or models
- Testable components
- Reusable classifiers
- Clearer responsibilities
- Better performance (lazy loading)

**Estimated refactoring effort**: 2-3 weeks for a skilled developer to implement high-priority changes without breaking existing functionality.
