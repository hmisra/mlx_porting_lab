from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    hf_repo: str | None = None
    local: bool | None = False
    config_file: str | None = "config.json"
    weights_file: str | None = "model.safetensors"
    tokenizer_file: str | None = None
    mimi_file: str | None = None
    voices_file: str | None = None


class TargetConfig(BaseModel):
    output_dir: str
    dtype: str = "fp16"
    quantization: str | None = None


class ToleranceConfig(BaseModel):
    max_abs_error: float = 1e-5
    cosine_similarity: float = 0.99999


class ParityConfig(BaseModel):
    enabled: bool = False
    tolerance: ToleranceConfig = Field(default_factory=ToleranceConfig)


class SmokeConfig(BaseModel):
    enabled: bool = False
    optional: bool = False


class ValidationConfig(BaseModel):
    strict_load: bool = True
    parity: ParityConfig = Field(default_factory=ParityConfig)
    smoke: SmokeConfig = Field(default_factory=SmokeConfig)


class PortManifest(BaseModel):
    model_id: str
    adapter: str
    source: SourceConfig
    target: TargetConfig
    validation: ValidationConfig
