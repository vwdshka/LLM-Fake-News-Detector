from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass
from typing import Any, Dict, Optional

class ModelStatus(Enum):
    UNINITIALIZED = "uninitialized"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"

@dataclass
class PredictionResult:
    label: str
    confidence: float
    meta: Optional[Dict[str, Any]] = None

class AbstractNewsModel(ABC):
    def __init__(self, name: str, config: Any):
        self.name = name
        self.config = config
        self.status = ModelStatus.UNINITIALIZED
        self.error_message: Optional[str] = None

    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def predict(self, text: str) -> PredictionResult:
        pass

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "error": self.error_message
        }