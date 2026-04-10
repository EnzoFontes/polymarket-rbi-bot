# Polymarket RBI Bot — Project Rules

## Documentation-First Development

- **Always use context7 MCP** to look up library APIs before implementing. Never rely on training knowledge for library APIs.
- **Always research newest documentation** when adding or changing library usage. Verify API signatures, parameters, and return types against current docs.
- Libraries in this project: `py-clob-client`, `anthropic`, `aiogram`, `web3`, `aiosqlite`, `pydantic`, `numpy`, `httpx`, `loguru`.

## Sub-Agent & Skill Usage

- **Always invoke relevant skills** before responding (bug-hunter, test-writer, security-auditor, code-reviewer, etc.)
- **Spawn parallel sub-agents** when there are 2+ independent tasks (research, testing, implementation)
- Use Explore sub-agents for deep codebase searches
- Use Plan sub-agents for architectural decisions

## Library-Specific Rules

### py-clob-client (v0.34.6+)
- **Synchronous only** — wrap ALL calls with `asyncio.to_thread()`
- No WebSocket support — use polling for market data
- Auth: `client.set_api_creds(client.create_or_derive_api_creds())`
- Order types: GTC only (never FOK or market orders)
- Signature types: 0=EOA, 1=Magic, 2=Browser proxy

### anthropic (v0.86.0+)
- Use `AsyncAnthropic` (not sync `Anthropic`) throughout
- Use `messages.parse()` with Pydantic `output_format` for structured outputs (not raw JSON parsing)
- Model: `claude-sonnet-4-5-20250929` (or as configured in .env)
- Temperature: 0.2 for probability estimation

### aiogram (v3.25.0+)
- Use `Bot`, `Dispatcher`, `Router` pattern (v3 API)
- Use `CallbackData` for structured callbacks
- Use `BaseMiddleware` for auth (restrict to authorized chat_id)
- Use `DefaultBotProperties(parse_mode=ParseMode.HTML)`

### web3.py (v7.12.0+)
- Use `AsyncWeb3(AsyncHTTPProvider())` for all blockchain calls
- USDC.e on Polygon: `0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`

### aiosqlite
- Always use WAL mode: `PRAGMA journal_mode=WAL`
- Use async context managers for all DB operations

## Trading Rules (Non-Negotiable)

- **GTC limit orders only** — never FOK, FAK, or market orders
- **Quarter Kelly (0.25x)** — never exceed kelly_fraction from config
- **EV threshold >5%** — skip trades below threshold
- **Max 2% slippage** — reject orders exceeding slippage limit
- **Paper trading by default** — require explicit toggle to live mode
- **Balance pre-check** before every live trade
- **Duplicate order detection** — never place duplicate orders on same market/side

## Code Standards

- Python 3.11+ with type hints on all functions
- `dataclasses` for data models, `pydantic.BaseModel` only for Claude output parsing
- `loguru` for logging with rotation (`rotation="10 MB"`, `retention="30 days"`)
- `pytest` + `pytest-asyncio` for testing
- All config via `.env` + `python-dotenv` — never hardcode secrets
- Every module has one clear responsibility
- Follow existing patterns in the codebase

## Project Structure

```
config/     — Settings, accounts, configuration dataclasses
data/       — Polymarket API client, storage, market scanner, shared models
strategies/ — Base strategy, AI brain (Claude), TA confirmers (MACD, RSI, CVD)
bot/        — Trader, risk manager, order manager, position tracker, Telegram
backtesting/— Backtest engine, metrics, parallel runner
incubation/ — Monitoring, scaling, trade logging
deploy/     — Entry points (run_bot, run_backtest, run_monitor)
tests/      — pytest test suite
```

## Security

- Never commit `.env` files
- Never log private keys or API secrets
- Validate all external API responses before processing
- Use auth middleware on Telegram bot (restrict to configured chat_id)
- Sanitize all user input from Telegram commands
