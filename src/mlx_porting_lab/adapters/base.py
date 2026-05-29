from abc import ABC, abstractmethod
from typing import Any

from mlx_porting_lab.conversion.manifest import PortManifest


class SourceInspection:
    def __init__(self, num_source_tensors: int = 0, keys: list[str] = None):
        self.num_source_tensors = num_source_tensors
        self.keys = keys or []


class ValidationReport:
    def __init__(self, passed: bool, details: dict[str, Any]):
        self.passed = passed
        self.details = details


class ModelPortAdapter(ABC):
    name: str

    @abstractmethod
    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        pass

    @abstractmethod
    def build_target_model(self, manifest: PortManifest) -> Any:
        pass

    @abstractmethod
    def load_source_weights(self, manifest: PortManifest) -> dict[str, Any]:
        pass

    @abstractmethod
    def convert_weights(
        self,
        source_weights: dict[str, Any],
        manifest: PortManifest,
        inspection: SourceInspection,
    ) -> dict[str, Any]:
        pass

    @abstractmethod
    def load_target_weights(
        self, model: Any, converted_weights: dict[str, Any], strict: bool
    ) -> None:
        pass

    @abstractmethod
    def validate(
        self, manifest: PortManifest, model: Any, converted_weights: dict[str, Any]
    ) -> ValidationReport:
        pass
