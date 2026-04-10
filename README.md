# Polymarket RBI Bot

AI-powered prediction market trading bot that uses Claude to estimate probabilities, Kelly criterion for sizing, and Bayesian updating to trade YES/NO contracts on Polymarket.

---

## Architecture

The bot is organized in 7 layers, each with a single responsibility:

| Layer | Directory | Role |
|-------|-----------|------|
| Config | `config/` | Typed settings loaded from `.env` |
| Data | `data/` | Polymarket CLOB client, SQLite storage, shared models |
| Strategies | `strategies/` | Claude AI brain + TA confirmers (MACD, RSI, CVD) |
| Bot | `bot/` | Trader, risk manager, order manager, position tracker, Telegram |
| Backtesting | `backtesting/` | Sequential simulation engine, metrics, parameter sweep runner |
| Incubation | `incubation/` | Health monitor, position scaler, trade logger |
| Deploy | `deploy/` | Entry points: `run_bot`, `run_backtest`, `run_monitor` |

**Signal flow:** Market scan -> Claude probability estimate -> EV check -> Kelly size -> GTC limit order -> fill tracking -> position management -> resolution.

---

## Quick Start

```bash
git clone <repo-url>
cd polymarket-rbi-bot

cp .env.example .env
# Edit .env with your keys

pip install -r requirements.txt

python -m deploy.run_bot
```

---

## Configuration

All settings are loaded from `.env`. No defaults require secrets.

| Variable | Default | Description |
|---|---|---|
| `POLYMARKET_HOST` | `https://clob.polymarket.com` | CLOB API endpoint |
| `POLYMARKET_PRIVATE_KEY` | — | Wallet private key (EOA) |
| `POLYMARKET_FUNDER_ADDRESS` | — | Funded wallet address |
| `POLYMARKET_SIGNATURE_TYPE` | `0` | 0=EOA, 1=Magic, 2=Proxy |
| `POLYMARKET_CHAIN_ID` | `137` | Polygon mainnet |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `CLAUDE_MODEL` | `claude-sonnet-4-5-20250929` | Model ID |
| `CLAUDE_TEMPERATURE` | `0.2` | Lower = more deterministic estimates |
| `TELEGRAM_BOT_TOKEN` | — | Bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | — | Authorized operator chat ID |
| `TELEGRAM_ENABLED` | `true` | Disable to run headless |
| `BOT_MODE` | `paper` | `paper` or `live` |
| `KELLY_FRACTION` | `0.25` | Quarter Kelly (never exceed) |
| `EV_THRESHOLD` | `0.05` | Minimum EV to place a trade |
| `MAX_POSITION_PCT` | `0.10` | Max single position as % of bankroll |
| `MAX_TOTAL_EXPOSURE` | `0.50` | Max total exposure as % of bankroll |
| `MAX_POSITIONS` | `10` | Hard cap on concurrent open positions |
| `MAX_DAILY_LOSS_PCT` | `0.05` | Daily stop-loss; triggers halt |
| `MAX_SLIPPAGE_PCT` | `0.02` | Reject fills with slippage above this |
| `SCAN_INTERVAL_SECONDS` | `300` | Market scan frequency |
| `MIN_LIQUIDITY_USD` | `1000` | Skip illiquid markets |
| `MIN_VOLUME_24H` | `500` | Skip low-volume markets |
| `INITIAL_BANKROLL` | `1000.0` | Starting capital for paper mode |

---

## Telegram Commands

| Command | Description |
|---------|-------------|
| `/status` | Portfolio summary: bankroll, open positions, win rate |
| `/positions` | List all open positions with unrealized PnL |
| `/pnl` | Daily PnL history |
| `/scan` | Trigger an immediate market scan cycle |
| `/pause` | Pause trading (scanner loop skips new trades) |
| `/resume` | Resume trading after pause |
| `/close <id>` | Close a specific position by ID |
| `/closeall` | Close all open positions |
| `/settings` | Show current risk config |
| `/mode <paper\|live>` | Switch trading mode at runtime |
| `/help` | List all commands |

---

## Project Structure

```
polymarket-rbi-bot/
├── config/
│   ├── settings.py          # Typed dataclasses from .env
│   └── accounts.py          # Wallet / key management
├── data/
│   ├── models.py            # Shared dataclasses and Pydantic models
│   ├── polymarket_client.py # CLOB API wrapper (sync + asyncio.to_thread)
│   ├── storage.py           # aiosqlite persistence layer
│   └── downloader.py        # Historical price downloader
├── strategies/
│   ├── base_strategy.py     # Abstract base class
│   ├── ai_strategy.py       # Claude probability estimator
│   ├── macd_strategy.py     # MACD histogram confirmer
│   ├── rsi_mean_reversion.py# RSI + VWAP confirmer
│   └── cvd_strategy.py      # Cumulative Volume Delta confirmer
├── bot/
│   ├── trader.py            # Main orchestrator
│   ├── risk_manager.py      # EV, Kelly, portfolio limits
│   ├── order_manager.py     # GTC order lifecycle
│   ├── position_tracker.py  # Mark-to-market, resolution detection
│   └── telegram_bot.py      # aiogram v3 control interface
├── backtesting/
│   ├── engine.py            # Sequential simulation with Kelly sizing
│   ├── metrics.py           # Sharpe, drawdown, Brier score, log loss
│   └── runner.py            # Parallel parameter sweep
├── incubation/
│   ├── monitor.py           # Health checks, resolution detection
│   ├── scaler.py            # Position scaling logic
│   └── logger.py            # Loguru setup with rotation
├── deploy/
│   ├── run_bot.py           # Main entry point
│   ├── run_backtest.py      # Backtest CLI
│   └── run_monitor.py       # Monitor-only entry point
├── tests/
│   ├── conftest.py          # Shared fixtures
│   ├── test_risk_manager.py # EV, Kelly, limits
│   ├── test_backtesting.py  # Engine + metrics
│   └── test_strategies.py   # MACD, RSI, CVD
├── requirements.txt
└── .env.example
```

---

## Backtesting

Prepare a JSON file with historical predictions:

```json
[
  {"estimated_prob": 0.70, "market_price": 0.50, "resolved_yes": true},
  {"estimated_prob": 0.30, "market_price": 0.50, "resolved_yes": false}
]
```

Single run:

```bash
python -m deploy.run_backtest data/entries.json
```

Parameter sweep (tests multiple Kelly/EV combinations in parallel):

```bash
python -m deploy.run_backtest data/entries.json --sweep
```

Output includes: final bankroll, return %, trade count, win rate, profit factor, Sharpe ratio, max drawdown.

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Tech Stack

| Category | Library |
|----------|---------|
| Prediction markets | `py-clob-client` >= 0.34 |
| AI probability estimation | `anthropic` >= 0.86 (Claude claude-sonnet-4-5) |
| Telegram interface | `aiogram` >= 3.25 |
| Blockchain / wallet | `web3` >= 7.12 (Polygon) |
| HTTP client | `httpx` >= 0.27 |
| Numerical computing | `numpy` >= 1.26 |
| Async SQLite storage | `aiosqlite` >= 0.20 |
| Data validation | `pydantic` >= 2.0 |
| Logging | `loguru` >= 0.7 |
| Testing | `pytest` + `pytest-asyncio` |

---

## License

MIT
