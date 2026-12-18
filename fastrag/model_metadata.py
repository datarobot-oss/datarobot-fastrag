import os
from enum import Enum
from typing import List
from typing import Literal
from typing import Optional

import yaml
from pydantic import AliasChoices
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from .runtime_parameters_schema import RuntimeParameterDefinition

MODEL_CONFIG_FILENAME = "model-metadata.yaml"


class TargetType(str, Enum):
    BINARY = "binary"
    REGRESSION = "regression"
    ANOMALY = "anomaly"
    UNSTRUCTURED = "unstructured"
    MULTICLASS = "multiclass"
    TEXT_GENERATION = "textgeneration"
    GEO_POINT = "geopoint"
    VECTOR_DATABASE = "vectordatabase"
    AGENTIC_WORKFLOW = "agenticworkflow"

    def is_classification(self) -> bool:
        return self in [self.BINARY, self.MULTICLASS]

    def is_single_column(self) -> bool:
        return self in [
            self.REGRESSION,
            self.ANOMALY,
            self.TEXT_GENERATION,
            self.GEO_POINT,
            self.VECTOR_DATABASE,
            self.AGENTIC_WORKFLOW,
        ]


SERVED_TARGET_TYPES = frozenset(
    {
        TargetType.TEXT_GENERATION,
        TargetType.VECTOR_DATABASE,
        TargetType.AGENTIC_WORKFLOW,
        TargetType.UNSTRUCTURED,
    }
)


class UnsupportedTargetTypeError(ValueError):
    pass


class InferenceModelConfig(BaseModel):
    target_name: str = Field(default="target", alias="targetName")
    positive_class_label: Optional[str] = Field(default=None, alias="positiveClassLabel")
    negative_class_label: Optional[str] = Field(default=None, alias="negativeClassLabel")
    class_labels: Optional[List[str]] = Field(default=None, alias="classLabels")
    prediction_threshold: Optional[float] = Field(default=0.5, alias="predictionThreshold")
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class ModelMetadata(BaseModel):
    name: Optional[str] = None
    type: Literal["inference"] = "inference"
    target_type: TargetType = Field(default=TargetType.REGRESSION, alias="targetType")
    inference_model: InferenceModelConfig = Field(
        default_factory=InferenceModelConfig, alias="inferenceModel"
    )
    runtime_parameters: List[RuntimeParameterDefinition] = Field(
        default_factory=list,
        validation_alias=AliasChoices("runtimeParameters", "runtimeParameterDefinitions"),
    )

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    @classmethod
    def from_yaml(cls, path: str) -> "ModelMetadata":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        metadata = cls.model_validate(data)
        return metadata

    @classmethod
    def for_server(cls, code_dir: str, runtime_params_file: Optional[str]) -> "ModelMetadata":
        """Load the metadata the server runs the model with.

        Precedence: env vars (`TARGET_TYPE`, `TARGET_NAME`, class labels), then
        `<code_dir>/model-metadata.yaml`, then `runtime_params_file` parsed as metadata,
        then defaults.
        """
        metadata_path = os.path.join(code_dir, MODEL_CONFIG_FILENAME)
        metadata = cls()
        if os.path.exists(metadata_path):
            metadata = cls.from_yaml(metadata_path)
        elif runtime_params_file:
            metadata = cls.from_yaml(runtime_params_file)
        metadata.merge_env_overrides()
        return metadata

    def ensure_target_type_served(self) -> None:
        """Raise if the target type was set explicitly and FastRAG does not serve it.

        An unset target type keeps the `regression` default, so local runs without
        any metadata still start.
        """
        if "target_type" not in self.model_fields_set or self.target_type in SERVED_TARGET_TYPES:
            return
        raise UnsupportedTargetTypeError(
            f"FastRAG does not support the {self.target_type.value} target type. "
            "It serves text generation, vector database, agentic workflow and unstructured "
            "models. For regression, classification and other model types use a DRUM-based "
            "drop-in environment."
        )

    def merge_env_overrides(self) -> None:
        if target_type := os.environ.get("TARGET_TYPE"):
            self.target_type = TargetType(target_type.lower())
        if target_name := os.environ.get("TARGET_NAME"):
            # DataRobot exports TARGET_NAME wrapped in double quotes.
            self.inference_model.target_name = target_name.strip('"')
        if pos_label := os.environ.get("POSITIVE_CLASS_LABEL"):
            self.inference_model.positive_class_label = pos_label
        if neg_label := os.environ.get("NEGATIVE_CLASS_LABEL"):
            self.inference_model.negative_class_label = neg_label
        if class_labels := os.environ.get("CLASS_LABELS"):
            self.inference_model.class_labels = [s.strip() for s in class_labels.split(",")]
