"""Telegram control interface for the Polymarket RBI trading bot.

Provides two-way control via aiogram v3: receive commands from the operator,
push proactive alerts on trades and errors.
"""

from __future__ import annotations

from typing import Any, Callable

from aiogram import Bot, Dispatcher, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.dispatcher.middlewares.base import BaseMiddleware
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.filters.callback_data import CallbackData
from aiogram.types import CallbackQuery, Message, TelegramObject
from aiogram.utils.keyboard import InlineKeyboardBuilder
from loguru import logger

from bot.order_manager import OrderManager
from bot.position_tracker import PositionTracker
from bot.risk_manager import RiskManager
from bot.trader import Trader
from config.settings import TelegramConfig
from data.models import AnalysisResult, OrderRecord
from data.storage import Storage


# ---------------------------------------------------------------------------
# Callback data schema
# ---------------------------------------------------------------------------


class PositionCallback(CallbackData, prefix="pos"):
    """Structured callback payload for position inline buttons.

    Attributes:
        action: The action to perform (e.g. ``"close"``).
        position_id: Database row ID of the target position.
    """

    action: str
    position_id: int


# ---------------------------------------------------------------------------
# Auth middleware
# ---------------------------------------------------------------------------


class AuthMiddleware(BaseMiddleware):
    """Reject all updates that do not originate from the configured chat ID.

    Args:
        allowed_chat_id: The integer Telegram chat ID that is permitted to
            interact with the bot.
    """

    def __init__(self, allowed_chat_id: int) -> None:
        super().__init__()
        self._allowed_chat_id = allowed_chat_id

    async def __call__(
        self,
        handler: Callable[..., Any],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        """Pass the update through only when the chat ID matches.

        Args:
            handler: The next handler in the middleware chain.
            event: The incoming Telegram update object.
            data: Shared middleware data dict.

        Returns:
            Result of the downstream handler, or ``None`` if rejected.
        """
        chat_id: int | None = None

        if isinstance(event, Message):
            chat_id = event.chat.id
        elif isinstance(event, CallbackQuery) and event.message:
            chat_id = event.message.chat.id

        if chat_id != self._allowed_chat_id:
            logger.warning(
                f"Rejected update from unauthorised chat_id={chat_id}"
            )
            return None

        return await handler(event, data)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class TelegramControl:
    """Full Telegram bot interface for the trading bot operator.

    Registers all command and callback handlers in ``_register_handlers()``.
    Proactive alert methods (``send_alert``, ``send_trade_alert``) are safe
    to call from any async context.

    Args:
        config: Telegram bot token and chat ID.
        trader: Main trading orchestrator.
        storage: Async SQLite storage layer.
        position_tracker: Open position tracker and P&L calculator.
        order_mgr: GTC order lifecycle manager.
        risk_mgr: EV / Kelly / portfolio risk controller.
        settings_obj: Full application settings (used to read and mutate mode).
    """

    def __init__(
        self,
        config: TelegramConfig,
        trader: Trader,
        storage: Storage,
        position_tracker: PositionTracker,
        order_mgr: OrderManager,
        risk_mgr: RiskManager,
    ) -> None:
        self.config = config
        self.trader = trader
        self.storage = storage
        self.position_tracker = position_tracker
        self.order_mgr = order_mgr
        self.risk_mgr = risk_mgr

        self.bot: Bot = Bot(
            token=config.bot_token,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.dp: Dispatcher = Dispatcher()

        self._router: Router = Router()
        self.dp.include_router(self._router)

        # Attach auth middleware to both message and callback_query observers
        allowed_id = int(config.chat_id)
        self._router.message.middleware(AuthMiddleware(allowed_id))
        self._router.callback_query.middleware(AuthMiddleware(allowed_id))

        self._register_handlers()

    # ------------------------------------------------------------------
    # Handler registration
    # ------------------------------------------------------------------

    def _register_handlers(self) -> None:
        """Register all command and callback_query handlers on the router."""
        router = self._router

        router.message.register(self._cmd_start, CommandStart())
        router.message.register(self._cmd_status, Command("status"))
        router.message.register(self._cmd_positions, Command("positions"))
        router.message.register(self._cmd_pnl, Command("pnl"))
        router.message.register(self._cmd_scan, Command("scan"))
        router.message.register(self._cmd_pause, Command("pause"))
        router.message.register(self._cmd_resume, Command("resume"))
        router.message.register(self._cmd_close, Command("close"))
        router.message.register(self._cmd_closeall, Command("closeall"))
        router.message.register(self._cmd_settings, Command("settings"))
        router.message.register(self._cmd_mode, Command("mode"))
        router.message.register(self._cmd_help, Command("help"))

        router.callback_query.register(
            self._cb_close_position,
            PositionCallback.filter(),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the Telegram polling loop (blocks until cancelled).

        Typically called as a background asyncio task so the trading loop
        can run concurrently.
        """
        logger.info("Starting Telegram bot polling")
        await self.dp.start_polling(self.bot)

    # ------------------------------------------------------------------
    # Helper — mode property on trader.settings
    # ------------------------------------------------------------------

    @property
    def _mode(self) -> str:
        """Current trading mode (``"paper"`` or ``"live"``)."""
        return self.trader.settings.bot.mode

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    async def _cmd_start(self, message: Message) -> None:
        """Handle /start — send welcome message with current mode.

        Args:
            message: Incoming Telegram message.
        """
        mode = self._mode
        mode_icon = "PAPER" if mode == "paper" else "LIVE"
        text = (
            "<b>Polymarket RBI Trading Bot</b>\n\n"
            f"Mode: <code>{mode_icon}</code>\n"
            "Type /help to see all available commands."
        )
        await message.answer(text)
        logger.info("Handled /start")

    async def _cmd_status(self, message: Message) -> None:
        """Handle /status — report full bot health snapshot.

        Args:
            message: Incoming Telegram message.
        """
        summary = await self.position_tracker.get_portfolio_summary()
        bankroll = await self.storage.get_bankroll()

        paused_str = "Yes" if self.trader.paused else "No"
        halt_str = "Yes" if self.risk_mgr.halt else "No"
        last_scan = self.trader.last_scan_at or "Never"

        text = (
            "<b>Bot Status</b>\n\n"
            f"Mode: <code>{self._mode.upper()}</code>\n"
            f"Paused: <code>{paused_str}</code>\n"
            f"Halted (daily loss): <code>{halt_str}</code>\n"
            f"Last scan: <code>{last_scan}</code>\n"
            f"Open positions: <code>{summary.open_positions}</code>\n"
            f"Bankroll: <code>${bankroll:,.2f}</code>"
        )
        await message.answer(text)
        logger.info("Handled /status")

    async def _cmd_positions(self, message: Message) -> None:
        """Handle /positions — list all open positions with close buttons.

        Args:
            message: Incoming Telegram message.
        """
        positions = await self.storage.get_open_positions()

        if not positions:
            await message.answer("<i>No open positions.</i>")
            return

        for pos in positions:
            pnl_sign = "+" if pos.unrealized_pnl >= 0 else ""
            text = (
                f"<b>Position #{pos.id}</b>\n"
                f"Market: <code>{pos.condition_id[:20]}...</code>\n"
                f"Side: <code>{pos.side.upper()}</code>\n"
                f"Entry: <code>${pos.entry_price:.4f}</code> "
                f"| Current: <code>${pos.current_price:.4f}</code>\n"
                f"Size: <code>{pos.size:.4f}</code> shares\n"
                f"Unrealised P&L: "
                f"<code>{pnl_sign}${pos.unrealized_pnl:.2f}</code>\n"
                f"Opened: <code>{pos.opened_at[:19]}</code>\n"
                f"Paper: <code>{'Yes' if pos.is_paper else 'No'}</code>"
            )

            builder = InlineKeyboardBuilder()
            builder.button(
                text=f"Close #{pos.id}",
                callback_data=PositionCallback(
                    action="close", position_id=pos.id
                ),
            )

            await message.answer(text, reply_markup=builder.as_markup())

        logger.info(f"Handled /positions — listed {len(positions)} positions")

    async def _cmd_pnl(self, message: Message) -> None:
        """Handle /pnl — daily and all-time P&L summary.

        Args:
            message: Incoming Telegram message.
        """
        summary = await self.position_tracker.get_portfolio_summary()
        total_pnl = await self.storage.get_total_pnl()
        daily_rows = await self.storage.get_daily_pnl(days=7)

        daily_realized = summary.realized_pnl_today
        daily_sign = "+" if daily_realized >= 0 else ""
        total_sign = "+" if total_pnl >= 0 else ""
        unrealized_sign = "+" if summary.unrealized_pnl >= 0 else ""

        win_rate_str = (
            f"{summary.win_rate:.1%}" if summary.total_trades > 0 else "N/A"
        )

        recent_lines: list[str] = []
        for row in daily_rows[:5]:
            sign = "+" if row.realized_pnl >= 0 else ""
            recent_lines.append(
                f"  {row.date}: <code>{sign}${row.realized_pnl:.2f}</code>"
            )
        recent_block = "\n".join(recent_lines) if recent_lines else "  No data"

        text = (
            "<b>P&L Summary</b>\n\n"
            f"Today (realised): "
            f"<code>{daily_sign}${daily_realized:.2f}</code>\n"
            f"Unrealised: "
            f"<code>{unrealized_sign}${summary.unrealized_pnl:.2f}</code>\n"
            f"All-time realised: "
            f"<code>{total_sign}${total_pnl:.2f}</code>\n"
            f"Win rate (today): <code>{win_rate_str}</code>\n"
            f"Total trades today: <code>{summary.total_trades}</code>\n\n"
            f"<b>Recent daily P&L:</b>\n{recent_block}"
        )
        await message.answer(text)
        logger.info("Handled /pnl")

    async def _cmd_scan(self, message: Message) -> None:
        """Handle /scan — force an immediate scan cycle.

        Args:
            message: Incoming Telegram message.
        """
        await message.answer("<i>Forcing scan cycle, please wait...</i>")

        try:
            results = await self.trader.run_scan_cycle()
        except Exception as exc:
            logger.error(f"/scan command failed: {exc}")
            await message.answer(f"<b>Scan failed:</b> <code>{exc}</code>")
            return

        if not results:
            text = "Scan complete. No trades placed."
        else:
            lines = [f"<b>Scan complete — {len(results)} trade(s) placed:</b>"]
            for r in results:
                ev_str = f"+{r.ev:.1%}" if r.ev >= 0 else f"{r.ev:.1%}"
                lines.append(
                    f"  • {r.recommended_side.upper()} "
                    f"${r.recommended_size:.2f} | "
                    f"EV <code>{ev_str}</code> | "
                    f"P={r.probability:.2f}"
                )
            text = "\n".join(lines)

        await message.answer(text)
        logger.info(f"Handled /scan — {len(results) if results else 0} trades")

    async def _cmd_pause(self, message: Message) -> None:
        """Handle /pause — pause the scanner.

        Args:
            message: Incoming Telegram message.
        """
        if self.trader.paused:
            await message.answer("<i>Bot is already paused.</i>")
            return

        self.trader.pause()
        await message.answer("<b>Bot paused.</b> No new scan cycles will start.")
        logger.info("Handled /pause")

    async def _cmd_resume(self, message: Message) -> None:
        """Handle /resume — resume the scanner.

        Args:
            message: Incoming Telegram message.
        """
        if not self.trader.paused:
            await message.answer("<i>Bot is not paused.</i>")
            return

        self.trader.resume()
        await message.answer("<b>Bot resumed.</b> Scan cycles are active.")
        logger.info("Handled /resume")

    async def _cmd_close(self, message: Message) -> None:
        """Handle /close <id> — close a specific position by database ID.

        Parses the position ID from the trailing text of the command, then
        closes the position at its current mark price.

        Args:
            message: Incoming Telegram message. Expected format: ``/close 42``.
        """
        if not message.text:
            await message.answer(
                "Usage: <code>/close &lt;position_id&gt;</code>"
            )
            return

        parts = message.text.strip().split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            await message.answer(
                "Usage: <code>/close &lt;position_id&gt;</code>\n"
                "Example: <code>/close 42</code>"
            )
            return

        position_id = int(parts[1].strip())
        await self._close_position_by_id(message, position_id)

    async def _cmd_closeall(self, message: Message) -> None:
        """Handle /closeall — cancel all open orders.

        Positions on prediction markets can only be fully exited at resolution
        (or by selling back on the CLOB). This command cancels all pending
        orders and notifies the operator.

        Args:
            message: Incoming Telegram message.
        """
        count = await self.order_mgr.cancel_all()
        positions = await self.storage.get_open_positions()
        pos_count = len(positions)

        text = (
            f"<b>Cancel All</b>\n\n"
            f"Orders cancelled: <code>{count}</code>\n"
            f"Open positions remaining: <code>{pos_count}</code>\n\n"
            "<i>Note: Polymarket positions resolve at contract expiry. "
            "To exit early, use /close &lt;id&gt; on each open position.</i>"
        )
        await message.answer(text)
        logger.info(f"Handled /closeall — cancelled {count} orders")

    async def _cmd_settings(self, message: Message) -> None:
        """Handle /settings — display current risk configuration.

        Args:
            message: Incoming Telegram message.
        """
        cfg = self.risk_mgr.config
        bot_cfg = self.trader.settings.bot

        text = (
            "<b>Current Settings</b>\n\n"
            "<b>Risk parameters:</b>\n"
            f"  EV threshold: <code>{cfg.ev_threshold:.1%}</code>\n"
            f"  Kelly fraction: <code>{cfg.kelly_fraction:.0%}</code>\n"
            f"  Max position size: <code>{cfg.max_position_pct:.0%}</code>\n"
            f"  Max total exposure: <code>{cfg.max_total_exposure:.0%}</code>\n"
            f"  Max positions: <code>{cfg.max_positions}</code>\n"
            f"  Max daily loss: <code>{cfg.max_daily_loss_pct:.0%}</code>\n"
            f"  Max slippage: <code>{cfg.max_slippage_pct:.0%}</code>\n\n"
            "<b>Bot parameters:</b>\n"
            f"  Mode: <code>{bot_cfg.mode.upper()}</code>\n"
            f"  Scan interval: <code>{bot_cfg.scan_interval_seconds}s</code>\n"
            f"  Analysis cooldown: "
            f"<code>{bot_cfg.analysis_cooldown_seconds}s</code>\n"
            f"  Min liquidity: <code>${bot_cfg.min_liquidity_usd:,.0f}</code>\n"
            f"  Min volume 24h: <code>${bot_cfg.min_volume_24h:,.0f}</code>\n"
            f"  Initial bankroll: "
            f"<code>${bot_cfg.initial_bankroll:,.2f}</code>"
        )
        await message.answer(text)
        logger.info("Handled /settings")

    async def _cmd_mode(self, message: Message) -> None:
        """Handle /mode paper|live — toggle the trading mode.

        Parses the target mode from the trailing text and hot-swaps the
        ``BotConfig.mode`` field on the frozen settings dataclass by
        rebuilding it.

        Args:
            message: Incoming Telegram message. Expected format:
                ``/mode paper`` or ``/mode live``.
        """
        if not message.text:
            await message.answer(
                "Usage: <code>/mode paper</code> or <code>/mode live</code>"
            )
            return

        parts = message.text.strip().split(maxsplit=1)
        if len(parts) < 2 or parts[1].strip().lower() not in ("paper", "live"):
            await message.answer(
                "Usage: <code>/mode paper</code> or <code>/mode live</code>"
            )
            return

        new_mode = parts[1].strip().lower()
        current_mode = self._mode

        if new_mode == current_mode:
            await message.answer(
                f"<i>Already in <code>{new_mode.upper()}</code> mode.</i>"
            )
            return

        # BotConfig is a frozen dataclass — rebuild it with the new mode
        from config.settings import BotConfig  # local import to avoid circulars

        old_cfg = self.trader.settings.bot
        new_cfg = BotConfig(
            mode=new_mode,
            scan_interval_seconds=old_cfg.scan_interval_seconds,
            analysis_cooldown_seconds=old_cfg.analysis_cooldown_seconds,
            min_liquidity_usd=old_cfg.min_liquidity_usd,
            min_volume_24h=old_cfg.min_volume_24h,
            initial_bankroll=old_cfg.initial_bankroll,
        )
        # Settings is not frozen — we can replace the attribute directly
        object.__setattr__(self.trader.settings, "bot", new_cfg)

        await message.answer(
            f"<b>Mode changed:</b> "
            f"<code>{current_mode.upper()}</code> "
            f"→ <code>{new_mode.upper()}</code>"
        )
        logger.info(f"Mode changed from {current_mode} to {new_mode} via Telegram")

    async def _cmd_help(self, message: Message) -> None:
        """Handle /help — list all available commands.

        Args:
            message: Incoming Telegram message.
        """
        text = (
            "<b>Available Commands</b>\n\n"
            "/start — Welcome message and current mode\n"
            "/status — Bot health: mode, paused state, last scan, "
            "positions, bankroll\n"
            "/positions — List all open positions with close buttons\n"
            "/pnl — Daily and all-time P&L summary\n"
            "/scan — Force an immediate scan cycle\n"
            "/pause — Pause the market scanner\n"
            "/resume — Resume the market scanner\n"
            "/close &lt;id&gt; — Close a position by ID "
            "(e.g. <code>/close 42</code>)\n"
            "/closeall — Cancel all pending orders\n"
            "/settings — Show current risk and bot settings\n"
            "/mode paper|live — Switch trading mode "
            "(e.g. <code>/mode paper</code>)\n"
            "/help — Show this help message"
        )
        await message.answer(text)
        logger.info("Handled /help")

    # ------------------------------------------------------------------
    # Callback handlers
    # ------------------------------------------------------------------

    async def _cb_close_position(self, callback: CallbackQuery, callback_data: PositionCallback) -> None:
        """Handle inline close-position button presses.

        Closes the position at its current mark price and updates the
        message to reflect the result.

        Args:
            callback: The incoming callback query.
            callback_data: Parsed :class:`PositionCallback` payload.
        """
        if callback_data.action != "close":
            await callback.answer("Unknown action.")
            return

        position_id = callback_data.position_id
        await callback.answer(f"Closing position #{position_id}...")

        await self._close_position_by_id(
            callback.message, position_id  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------
    # Shared close logic
    # ------------------------------------------------------------------

    async def _close_position_by_id(
        self, reply_target: Message, position_id: int
    ) -> None:
        """Close a position by ID and reply with the result.

        Fetches the current mark price of the position and delegates to
        :meth:`PositionTracker.close_position`.

        Args:
            reply_target: Telegram message to reply to.
            position_id: Database row ID of the position to close.
        """
        positions = await self.storage.get_open_positions()
        pos = next((p for p in positions if p.id == position_id), None)

        if pos is None:
            await reply_target.answer(
                f"Position <code>#{position_id}</code> not found "
                "or already closed."
            )
            return

        exit_price = pos.current_price if pos.current_price > 0.0 else pos.entry_price

        try:
            trade = await self.position_tracker.close_position(
                position_id, exit_price
            )
        except ValueError as exc:
            await reply_target.answer(
                f"<b>Could not close position:</b> <code>{exc}</code>"
            )
            return
        except Exception as exc:
            logger.error(f"Unexpected error closing position {position_id}: {exc}")
            await reply_target.answer(
                f"<b>Error closing position #{position_id}:</b> "
                f"<code>{exc}</code>"
            )
            return

        pnl_sign = "+" if trade.pnl >= 0 else ""
        text = (
            f"<b>Position #{position_id} Closed</b>\n\n"
            f"Side: <code>{trade.side.upper()}</code>\n"
            f"Entry: <code>${trade.entry_price:.4f}</code>\n"
            f"Exit: <code>${trade.exit_price:.4f}</code>\n"
            f"Realised P&L: "
            f"<code>{pnl_sign}${trade.pnl:.2f}</code>"
        )
        await reply_target.answer(text)
        logger.info(f"Closed position {position_id} via Telegram, P&L=${trade.pnl:.2f}")

    # ------------------------------------------------------------------
    # Proactive alert methods
    # ------------------------------------------------------------------

    async def send_alert(self, message: str) -> None:
        """Push an HTML-formatted alert to the configured chat.

        Safe to call from any async context (scan loops, error handlers, etc.).

        Args:
            message: HTML-formatted text to send. May contain ``<b>``,
                ``<i>``, and ``<code>`` tags.
        """
        if not self.config.enabled:
            return
        try:
            await self.bot.send_message(
                chat_id=int(self.config.chat_id),
                text=message,
            )
        except Exception as exc:
            logger.error(f"send_alert failed: {exc}")

    async def send_trade_alert(
        self, analysis: AnalysisResult, order: OrderRecord
    ) -> None:
        """Push a rich trade notification with an inline close button.

        Formats a detailed entry signal notification and attaches a
        :class:`PositionCallback` inline button so the operator can close
        the position immediately from the Telegram chat.

        Args:
            analysis: The :class:`~data.models.AnalysisResult` that triggered
                the trade.
            order: The placed :class:`~data.models.OrderRecord`.
        """
        if not self.config.enabled:
            return

        ev_str = f"+{analysis.ev:.1%}" if analysis.ev >= 0 else f"{analysis.ev:.1%}"
        mode_label = "PAPER" if order.is_paper else "LIVE"
        side_label = analysis.recommended_side.upper()

        text = (
            f"<b>New Trade — {mode_label}</b>\n\n"
            f"Side: <code>{side_label}</code>\n"
            f"Size: <code>${analysis.recommended_size:.2f}</code>\n"
            f"Price: <code>${order.price:.4f}</code>\n"
            f"EV: <code>{ev_str}</code>\n"
            f"P(YES): <code>{analysis.probability:.2f}</code> "
            f"(<i>{analysis.confidence}</i>)\n"
            f"Kelly: <code>{analysis.kelly_fraction:.1%}</code>\n"
            f"Market: <code>{analysis.condition_id[:24]}...</code>\n\n"
            f"<i>{analysis.reasoning[:200]}{'...' if len(analysis.reasoning) > 200 else ''}</i>"
        )

        # Try to attach a close button using the live position ID.
        # If the position hasn't been persisted yet we fall back to no button.
        builder = InlineKeyboardBuilder()
        try:
            positions = await self.storage.get_open_positions()
            matching = [
                p for p in positions
                if p.condition_id == analysis.condition_id
            ]
            if matching:
                latest_pos = max(matching, key=lambda p: p.id)
                builder.button(
                    text=f"Close #{latest_pos.id}",
                    callback_data=PositionCallback(
                        action="close", position_id=latest_pos.id
                    ),
                )
        except Exception as exc:
            logger.debug(f"Could not attach close button to trade alert: {exc}")

        markup = builder.as_markup() if builder.export() else None

        try:
            await self.bot.send_message(
                chat_id=int(self.config.chat_id),
                text=text,
                reply_markup=markup,
            )
        except Exception as exc:
            logger.error(f"send_trade_alert failed: {exc}")
