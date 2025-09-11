import os
from dataclasses import dataclass, field
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()

# Base directories
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.getenv("MODEL_DIR", f"{PERSISTENT_DIR}/models")


@dataclass
class VLLMServerConfig:
    host: str = "localhost"
    port: int = 8001
    protocol: str = "http"
    gpu_ids: List[int] = field(default_factory=lambda: [0])
    tensor_parallel_degree: int = 1

    def base_url(self) -> str:
        return f"{self.protocol}://{self.host}:{self.port}/v1"


@dataclass
class VLLMModelConfig:
    model_path: str
    vllm_server: VLLMServerConfig


# Full configuration object
VLLM_CONFIG: Dict[str, VLLMModelConfig] = {
    "medium": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-medium",
        vllm_server=VLLMServerConfig(port=8001, gpu_ids=[0]),
    ),
    "large-v2": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-large-v2",
        vllm_server=VLLMServerConfig(port=8002, gpu_ids=[1]),
    ),
}
