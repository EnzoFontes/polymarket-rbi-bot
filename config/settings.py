"""Typed configuration dataclasses loaded from environment variables via python-dotenv."""

from __future__ import annotations

from dataclasses import dataclass
from os import environ

from dotenv import load_dotenv


@dataclass(frozen=True)
class PolymarketConfig:
    """Polymarket CLOB API connection settings."""

    host: str
    private_key: str
    funder_address: str
    signature_type: int  # 0=EOA, 1=Magic, 2=Proxy
    chain_id: int  # 137 = Polygon mainnet
    api_key: str  # Pre-configured CLOB API key (optional if private_key set)
    api_secret: str  # Pre-configured CLOB API secret
    api_passphrase: str  # Pre-configured CLOB API passphrase


@dataclass(frozen=True)
class AIConfig:
    """AI provider settings — supports Ollama (free/local), OpenRouter, Anthropic."""

    provider: str  # "ollama" | "openrouter" | "anthropic"
    model: str  # e.g. "qwen3:8b", "meta-llama/llama-3.1-8b-instruct:free", "claude-sonnet-4-5-20250929"
    api_key: str  # empty for Ollama, required for OpenRouter/Anthropic
    base_url: str  # "http://localhost:11434" for Ollama, "https://openrouter.ai/api/v1" for OpenRouter
    max_tokens: int  # 1024
    temperature: float  # 0.2


@dataclass(frozen=True)
class TelegramConfig:
    """Telegram bot notification settings."""

    bot_token: str
    chat_id: str
    enabled: bool


@dataclass(frozen=True)
class RiskConfig:
    """Position sizing and risk management parameters."""

    kelly_fraction: float  # 0.25 — quarter Kelly
    ev_threshold: float  # 0.05 — minimum expected value to trade
    max_position_pct: float  # 0.10 — max single position as fraction of bankroll
    max_total_exposure: float  # 0.50 — max total exposure as fraction of bankroll
    max_positions: int  # 10
    max_daily_loss_pct: float  # 0.05 — daily stop-loss as fraction of bankroll
    max_slippage_pct: float  # 0.02 — reject orders exceeding this slippage


@dataclass(frozen=True)
class BotConfig:
    """Operational bot settings."""

    mode: str  # "paper" | "live"
    scan_interval_seconds: int  # 300
    analysis_cooldown_seconds: int  # 60
    min_liquidity_usd: float  # 1000
    min_volume_24h: float  # 500
    initial_bankroll: float  # 1000.0


class Settings:
    """Loads all configuration from .env and exposes typed config objects.

    Attributes:
        polymarket: Polymarket CLOB connection config.
        ai: AI provider config (Ollama, OpenRouter, or Anthropic).
        telegram: Telegram notification config.
        risk: Risk management parameters.
        bot: Operational bot settings.
    """

    def __init__(self) -> None:
        load_dotenv()

        self.polymarket = PolymarketConfig(
            host=environ.get("POLYMARKET_HOST", "https://clob.polymarket.com"),
            private_key=environ.get("POLYMARKET_PRIVATE_KEY", ""),
            funder_address=environ.get("POLYMARKET_FUNDER_ADDRESS", ""),
            signature_type=int(environ.get("POLYMARKET_SIGNATURE_TYPE", "0")),
            chain_id=int(environ.get("POLYMARKET_CHAIN_ID", "137")),
            api_key=environ.get("POLYMARKET_API_KEY", ""),
            api_secret=environ.get("POLYMARKET_API_SECRET", ""),
            api_passphrase=environ.get("POLYMARKET_API_PASSPHRASE", ""),
        )

        self.ai = AIConfig(
            provider=environ.get("AI_PROVIDER", "ollama"),
            model=environ.get("AI_MODEL", "qwen3:8b"),
            api_key=environ.get("AI_API_KEY", ""),
            base_url=environ.get(
                "AI_BASE_URL",
                "http://localhost:11434",
            ),
            max_tokens=int(environ.get("AI_MAX_TOKENS", "1024")),
            temperature=float(environ.get("AI_TEMPERATURE", "0.2")),
        )

        self.telegram = TelegramConfig(
            bot_token=environ.get("TELEGRAM_BOT_TOKEN", ""),
            chat_id=environ.get("TELEGRAM_CHAT_ID", ""),
            enabled=environ.get("TELEGRAM_ENABLED", "true").lower() == "true",
        )

        self.risk = RiskConfig(
            kelly_fraction=float(environ.get("KELLY_FRACTION", "0.25")),
            ev_threshold=float(environ.get("EV_THRESHOLD", "0.05")),
            max_position_pct=float(environ.get("MAX_POSITION_PCT", "0.10")),
            max_total_exposure=float(environ.get("MAX_TOTAL_EXPOSURE", "0.50")),
            max_positions=int(environ.get("MAX_POSITIONS", "10")),
            max_daily_loss_pct=float(environ.get("MAX_DAILY_LOSS_PCT", "0.05")),
            max_slippage_pct=float(environ.get("MAX_SLIPPAGE_PCT", "0.02")),
        )

        self.bot = BotConfig(
            mode=environ.get("BOT_MODE", "paper"),
            scan_interval_seconds=int(environ.get("SCAN_INTERVAL_SECONDS", "300")),
            analysis_cooldown_seconds=int(
                environ.get("ANALYSIS_COOLDOWN_SECONDS", "60")
            ),
            min_liquidity_usd=float(environ.get("MIN_LIQUIDITY_USD", "1000")),
            min_volume_24h=float(environ.get("MIN_VOLUME_24H", "500")),
            initial_bankroll=float(environ.get("INITIAL_BANKROLL", "1000.0")),
        )
