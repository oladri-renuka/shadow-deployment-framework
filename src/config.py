from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class RedisConfig(BaseSettings):
    url: str = Field("redis://localhost:6379", env="REDIS_URL")
    timeout: int = Field(5, env="REDIS_TIMEOUT")
    max_connections: int = Field(50, env="REDIS_MAX_CONNECTIONS")


class DetectionConfig(BaseSettings):
    # SAMPLE SIZE ASSUMPTION: Configured for ~50 req/sec sustained traffic
    # At 50 req/sec: 180s window = 9,000 predictions
    # Statistical power (alpha=0.0033): ~80% for 10% degradation, ~25% for 5%
    # If traffic <10 req/sec: Increase window_seconds or accept higher blind spot
    # If traffic >200 req/sec: Can decrease window_seconds to 60s

    # Increased from 60s to 180s for better statistical power
    # Longer window = larger sample size = lower false positive rate
    window_seconds: int = Field(180, env="DETECTION_WINDOW_SECONDS")

    grace_period_seconds: int = Field(300, env="DETECTION_GRACE_PERIOD_SECONDS")

    # Decreased from 0.05 to 0.01 per test (stricter, reduces false positives)
    # With Bonferroni correction: 0.01 / 3 = 0.0033 per test
    p_value_threshold: float = Field(0.01, env="DETECTION_P_VALUE_THRESHOLD")

    # Increased from 0.05 to 0.15 to reduce false positives
    # Only flag >15% relative degradation (conservative, reduces false alarms)
    degradation_threshold: float = Field(0.15, env="DETECTION_DEGRADATION_THRESHOLD")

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
