from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class RedisConfig(BaseSettings):
    url: str = Field("redis://localhost:6379", env="REDIS_URL")
    timeout: int = Field(5, env="REDIS_TIMEOUT")
    max_connections: int = Field(50, env="REDIS_MAX_CONNECTIONS")


class DetectionConfig(BaseSettings):
    window_seconds: int = Field(60, env="DETECTION_WINDOW_SECONDS")
    grace_period_seconds: int = Field(300, env="DETECTION_GRACE_PERIOD_SECONDS")
    p_value_threshold: float = Field(0.05, env="DETECTION_P_VALUE_THRESHOLD")
    degradation_threshold: float = Field(0.05, env="DETECTION_DEGRADATION_THRESHOLD")
    latency_percentiles: list[int] = Field([50, 95, 99])
    null_rate_alert_threshold: float = Field(0.01, env="DETECTION_NULL_RATE_THRESHOLD")


class LoggingConfig(BaseSettings):
    batch_size: int = Field(1000, env="LOGGING_BATCH_SIZE")
    flush_interval_ms: int = Field(100, env="LOGGING_FLUSH_INTERVAL_MS")
    retention_hours: int = Field(24, env="LOGGING_RETENTION_HOURS")


class ServerConfig(BaseSettings):
    host: str = Field("0.0.0.0", env="SERVER_HOST")
    port: int = Field(8000, env="SERVER_PORT")
    workers: int = Field(4, env="SERVER_WORKERS")
    champion_model_path: Optional[str] = Field(None, env="CHAMPION_MODEL_PATH")
    challenger_model_path: Optional[str] = Field(None, env="CHALLENGER_MODEL_PATH")


class Config(BaseSettings):
    env: str = Field("development", env="ENV")
    debug: bool = Field(False, env="DEBUG")

    redis: RedisConfig = RedisConfig()
    detection: DetectionConfig = DetectionConfig()
    logging: LoggingConfig = LoggingConfig()
    server: ServerConfig = ServerConfig()

    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"


def get_config() -> Config:
    return Config()
