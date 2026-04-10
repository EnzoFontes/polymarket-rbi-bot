"""Async wrapper around the synchronous py-clob-client ClobClient.

All blocking CLOB API calls are dispatched via asyncio.to_thread() so they
do not block the event loop.
"""

from __future__ import annotations

import asyncio

from loguru import logger
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import (
    ApiCreds,
    AssetType,
    BalanceAllowanceParams,
    BookParams,
    OpenOrderParams,
    OrderArgs,
    OrderType,
)
from py_clob_client.order_builder.constants import BUY, SELL

from config.settings import PolymarketConfig


class PolymarketClientError(Exception):
    """Raised when a Polymarket API call fails."""


class PolymarketClient:
    """Async wrapper around the synchronous py-clob-client ClobClient.

    Every method wraps the underlying sync call with asyncio.to_thread() to
    avoid blocking the event loop.

    Args:
        config: Polymarket connection settings loaded from environment.
    """

    def __init__(self, config: PolymarketConfig) -> None:
        self._client = ClobClient(
            config.host,
            key=config.private_key or None,
            chain_id=config.chain_id,
            signature_type=config.signature_type,
            funder=config.funder_address or None,
        )
        # Use pre-configured API creds if provided, otherwise derive from private key.
        if config.api_key:
            self._client.set_api_creds(ApiCreds(
                api_key=config.api_key,
                api_secret=config.api_secret,
                api_passphrase=config.api_passphrase,
            ))
            logger.info("Polymarket client initialized with pre-configured API creds")
        elif config.private_key:
            self._client.set_api_creds(self._client.create_or_derive_api_creds())
            logger.info("Polymarket client initialized with derived API creds")
        else:
            logger.warning("Polymarket client initialized without API creds (paper mode only)")

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    async def get_markets(self, next_cursor: str = "") -> dict:
        """Fetch a paginated list of simplified active markets.

        Args:
            next_cursor: Pagination cursor returned by a previous call.
                Pass an empty string to start from the beginning.

        Returns:
            Dict with keys ``data`` (list of market dicts) and
            ``next_cursor`` (str, empty when no more pages).
        """
        return await asyncio.to_thread(
            self._client.get_simplified_markets, next_cursor
        )

    async def get_market(self, condition_id: str) -> dict:
        """Fetch a specific market by condition ID.

        Args:
            condition_id: Unique market condition identifier.

        Returns:
            Full market detail dict from the CLOB API.
        """
        return await asyncio.to_thread(self._client.get_market, condition_id)

    async def get_orderbook(self, token_id: str):
        """Fetch the orderbook for a specific outcome token.

        Args:
            token_id: CLOB token ID for the outcome (YES or NO).

        Returns:
            ``OrderBookSummary`` object from py-clob-client.
        """
        return await asyncio.to_thread(self._client.get_order_book, token_id)

    async def get_midpoint(self, token_id: str) -> dict:
        """Fetch the midpoint price for a token.

        Args:
            token_id: CLOB token ID.

        Returns:
            Dict with ``mid`` key containing the midpoint price string.
        """
        return await asyncio.to_thread(self._client.get_midpoint, token_id)

    async def get_last_trade_price(self, token_id: str) -> dict:
        """Fetch the last trade price for a token.

        Args:
            token_id: CLOB token ID.

        Returns:
            Dict with ``price`` key containing the last traded price string.
        """
        return await asyncio.to_thread(
            self._client.get_last_trade_price, token_id
        )

    async def get_tick_size(self, token_id: str) -> str:
        """Fetch the minimum price increment (tick size) for a token.

        Args:
            token_id: CLOB token ID.

        Returns:
            Tick size as a string (e.g. ``"0.01"``).
        """
        return await asyncio.to_thread(self._client.get_tick_size, token_id)

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    async def create_limit_order(
        self,
        token_id: str,
        price: float,
        size: float,
        side: str,
    ) -> dict:
        """Create and post a GTC limit order.

        The order is built and signed locally, then submitted to the CLOB.

        Args:
            token_id: Outcome token to trade.
            price: Limit price per share in the range [0.00, 1.00].
            size: Number of shares (USD notional for binary markets).
            side: ``"buy"`` or ``"sell"`` (case-insensitive).

        Returns:
            Order response dict containing at least ``orderID``.

        Raises:
            PolymarketClientError: Re-raised from the underlying client on
                failure (caller should handle).
        """
        order_args = OrderArgs(
            token_id=token_id,
            price=price,
            size=size,
            side=BUY if side.lower() == "buy" else SELL,
        )
        signed = await asyncio.to_thread(self._client.create_order, order_args)
        return await asyncio.to_thread(
            self._client.post_order, signed, OrderType.GTC
        )

    async def cancel_order(self, order_id: str) -> dict:
        """Cancel a single open order by ID.

        Args:
            order_id: Exchange-assigned order identifier.

        Returns:
            Cancellation response dict from the CLOB API.
        """
        return await asyncio.to_thread(self._client.cancel, order_id)

    async def cancel_all(self) -> dict:
        """Cancel all open orders for the authenticated account.

        Returns:
            Cancellation response dict from the CLOB API.
        """
        return await asyncio.to_thread(self._client.cancel_all)

    async def get_open_orders(
        self, params: OpenOrderParams | None = None
    ) -> list:
        """Fetch open orders, optionally filtered by market or asset.

        Args:
            params: Optional ``OpenOrderParams`` to filter by condition ID
                or token ID. Pass ``None`` to fetch all open orders.

        Returns:
            List of open order dicts.
        """
        if params:
            return await asyncio.to_thread(self._client.get_orders, params)
        return await asyncio.to_thread(self._client.get_orders)

    async def get_trades(self, params=None) -> list:
        """Fetch trade history for the authenticated account.

        Args:
            params: Optional trade filter params. Pass ``None`` for all trades.

        Returns:
            List of trade dicts.
        """
        if params:
            return await asyncio.to_thread(self._client.get_trades, params)
        return await asyncio.to_thread(self._client.get_trades)

    # ------------------------------------------------------------------
    # Balance / allowance
    # ------------------------------------------------------------------

    async def get_balance(self) -> dict:
        """Fetch the USDC collateral balance and allowance for the account.

        Returns:
            Dict with ``balance`` and ``allowance`` keys (string amounts).
        """
        params = BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)
        return await asyncio.to_thread(
            self._client.get_balance_allowance, params=params
        )

    async def get_conditional_balance(self, token_id: str) -> dict:
        """Fetch the conditional token balance for a specific outcome.

        Args:
            token_id: CLOB token ID of the outcome to query.

        Returns:
            Dict with ``balance`` and ``allowance`` keys (string amounts).
        """
        params = BalanceAllowanceParams(
            asset_type=AssetType.CONDITIONAL,
            token_id=token_id,
        )
        return await asyncio.to_thread(
            self._client.get_balance_allowance, params=params
        )
