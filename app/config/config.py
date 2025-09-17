import os
from dataclasses import dataclass, field
from typing import Dict, List
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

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
        vllm_server=VLLMServerConfig(port=8001, gpu_ids=[0])
    ),
    "large-v2": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-large-v2",
        vllm_server=VLLMServerConfig(port=8002, gpu_ids=[1])
    ),
    "medium-finetuned": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-medium-finetuned-merged",
        vllm_server=VLLMServerConfig(port=8003, gpu_ids=[0])
    ),
    "large-v2-finetuned": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-large-v2-finetuned-merged",
        vllm_server=VLLMServerConfig(port=8004, gpu_ids=[1])
    ),
}

class Settings(BaseSettings):
    # Directories
    PERSISTENT_DIR: str = Field('tmp', env='PERSISTENT_DIR')
    MODEL_DIR: str = Field('', env='MODEL_DIR')
    
    # Authentication & Security
    SECRET_KEY: str = Field(..., env='SECRET_KEY')
    ALGORITHM: str = Field('HS256', env='ALGORITHM')
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(30, env='ACCESS_TOKEN_EXPIRE_MINUTES')

    # CORS Configuration
    CORS_ALLOW_ORIGINS: str = Field('*', env='CORS_ALLOW_ORIGINS')
    CORS_ALLOW_CREDENTIALS: bool = Field(True, env='CORS_ALLOW_CREDENTIALS')
    CORS_ALLOW_METHODS: str = Field('*', env='CORS_ALLOW_METHODS')
    CORS_ALLOW_HEADERS: str = Field('*', env='CORS_ALLOW_HEADERS')

    # Rate Limiting
    RATE_LIMIT: str = Field('100/minute', env='RATE_LIMIT')
    MAX_REQUEST_SIZE: int = Field(100 * 1024 * 1024, env='MAX_REQUEST_SIZE')  # 100MB default

    # Stripe
    STRIPE_SECRET_KEY: str = Field('', env='STRIPE_SECRET_KEY')
    STRIPE_WEBHOOK_SECRET: str = Field('', env='STRIPE_WEBHOOK_SECRET')
    PAYMENT_CURRENCY: str = Field('usd', env='PAYMENT_CURRENCY')

    # Database
    SQLALCHEMY_DATABASE_URL_LOCAL: str = Field('', env='SQLALCHEMY_DATABASE_URL_LOCAL')
    SQLALCHEMY_DATABASE_URL_DOCKER: str = Field('', env='SQLALCHEMY_DATABASE_URL_DOCKER')
    USE_DOCKER: bool = Field(False, env='USE_DOCKER')

    # App
    ENV: str = Field('development', env='ENV')

    # API Metadata
    API_TITLE: str = Field('api.shobdo.ai', env='API_TITLE')
    API_DESCRIPTION: str = Field('API documentation', env='API_DESCRIPTION')
    API_VERSION: str = Field('1.0.0', env='API_VERSION')
    CONTACT_NAME: str = Field('Faria Azim', env='CONTACT_NAME')
    CONTACT_EMAIL: str = Field('faria.azim@speechmatic.ai', env='CONTACT_EMAIL')

    model_config = SettingsConfigDict(
        case_sensitive=True, 
        env_file=".env",
        extra='ignore'  # This allows extra env vars without validation errors
    )
    
    def __post_init__(self):
        """Set MODEL_DIR default after initialization if not provided"""
        if not self.MODEL_DIR:
            self.MODEL_DIR = f"{self.PERSISTENT_DIR}/models"

settings = Settings()
