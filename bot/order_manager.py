"""GTC limit order lifecycle management with duplicate detection and slippage protection."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from loguru import logger

from config.settings import RiskConfig
from data.models import OrderRecord
from data.polymarket_client import PolymarketClient
from data.storage import Storage


class DuplicateOrderError(Exception):
    """Raised when attempting to place a duplicate order for the same market and side."""


class SlippageError(Exception):
    """Raised when the requested order price exceeds the configured slippage tolerance."""


class OrderManager:
    """GTC limit order lifecycle management.

    Handles duplicate detection, slippage protection, and paper vs live ordering.
    Paper orders fill immediately; live orders are submitted to the Polymarket CLOB.

    Args:
        client: Async Polymarket CLOB client.
        storage: Async SQLite storage for persisting order records.
        config: Risk parameters supplying ``max_slippage_pct``.
    """

    def __init__(
        self,
        client: PolymarketClient,
        storage: Storage,
        config: RiskConfig,
    ) -> None:
        self.client = client
        self.storage = storage
        self.config = config

    # ------------------------------------------------------------------
    # Place
    # ------------------------------------------------------------------

    async def place_order(
        self,
        condition_id: str,
        token_id: str,
        side: str,
        price: float,
        size: float,
        is_paper: bool = True,
    ) -> OrderRecord:
        """Place a GTC limit order with safety checks.

        Pipeline:
        1. Duplicate check — reject if an open order already exists for the
           same market and side.
        2. Slippage check — reject if the requested price is too far from the
           best orderbook quote.
        3. Place the order (paper fill or live CLOB submission).
        4. Persist the order record to the database.

        Args:
            condition_id: Market condition identifier.
            token_id: CLOB token ID to trade.
            side: ``"buy"`` or ``"sell"``.
            price: Limit price per share (0–1).
            size: Number of shares.
            is_paper: ``True`` for paper trading (fills immediately).

        Returns:
            Persisted :class:`~data.models.OrderRecord`.

        Raises:
            DuplicateOrderError: An open order for this market+side already exists.
            SlippageError: Requested price exceeds slippage tolerance vs orderbook.
        """
        # 1. Duplicate check
        existing = await self.storage.get_open_orders()
        for o in existing:
            if o.condition_id == condition_id and o.side == side:
                raise DuplicateOrderError(
                    f"Already have a {side} order on {condition_id[:16]}..."
                )

        # 2. Slippage check against live orderbook
        try:
            orderbook = await self.client.get_orderbook(token_id)
            asks = getattr(orderbook, "asks", [])
            bids = getattr(orderbook, "bids", [])

            if side == "buy" and asks:
                best_ask = float(asks[0].price)
                if price > best_ask * (1.0 + self.config.max_slippage_pct):
                    raise SlippageError(
                        f"Buy price {price:.4f} exceeds "
                        f"{self.config.max_slippage_pct:.0%} slippage "
                        f"from best ask {best_ask:.4f}"
                    )
            elif side == "sell" and bids:
                best_bid = float(bids[0].price)
                if price < best_bid * (1.0 - self.config.max_slippage_pct):
                    raise SlippageError(
                        f"Sell price {price:.4f} exceeds slippage "
                        f"from best bid {best_bid:.4f}"
                    )
        except (SlippageError, DuplicateOrderError):
            raise
        except Exception as exc:
            logger.warning(f"Orderbook check failed, proceeding: {exc}")

        # 3. Place the order
        now = datetime.now().isoformat()
        if is_paper:
            order_id = f"paper_{uuid4().hex[:12]}"
            status = "filled"  # Paper orders fill immediately
            filled_at = now
            logger.info(
                f"Paper order {order_id}: {side} {size:.4f} shares @ ${price:.4f}"
            )
        else:
            resp = await self.client.create_limit_order(token_id, price, size, side)
            order_id = resp.get(
                "orderID", resp.get("id", f"live_{uuid4().hex[:12]}")
            )
            status = "open"
            filled_at = ""
            logger.info(
                f"Live GTC order {order_id}: {side} {size:.4f} shares @ ${price:.4f}"
            )

        # 4. Persist to storage
        order = OrderRecord(
            order_id=order_id,
            condition_id=condition_id,
            token_id=token_id,
            side=side,
            price=price,
            size=size,
            status=status,
            is_paper=is_paper,
            created_at=now,
            filled_at=filled_at,
        )
        await self.storage.save_order(order)
        return order

    # ------------------------------------------------------------------
    # Fill detection
    # ------------------------------------------------------------------

    async def check_fills(self) -> list[OrderRecord]:
        """Poll open live orders and detect fills.

        Paper orders are always filled at placement time and are skipped here.
        For live orders, queries the Polymarket API; if an order is no longer
        present in the open-orders list it is assumed to have been filled.

        Returns:
            List of :class:`~data.models.OrderRecord` instances that were
            detected as newly filled.
        """
        open_orders = await self.storage.get_open_orders()
        filled: list[OrderRecord] = []

        for order in open_orders:
            if order.is_paper or order.status != "open":
                continue

            try:
                api_orders = await self.client.get_open_orders()
                still_open = any(
                    getattr(o, "id", None) == order.order_id for o in api_orders
                )

                if not still_open:
                    now = datetime.now().isoformat()
                    await self.storage.update_order_status(
                        order.order_id, "filled", now
                    )
                    filled.append(
                        OrderRecord(
                            order_id=order.order_id,
                            condition_id=order.condition_id,
                            token_id=order.token_id,
                            side=order.side,
                            price=order.price,
                            size=order.size,
                            status="filled",
                            is_paper=order.is_paper,
                            created_at=order.created_at,
                            filled_at=now,
                        )
                    )
                    logger.info(f"Order {order.order_id} detected as filled")
            except Exception as exc:
                logger.error(
                    f"Fill check failed for {order.order_id}: {exc}"
                )

        return filled

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a single open order by ID.

        For live orders, also calls the Polymarket CLOB cancel endpoint.
        Updates the local order status to ``"cancelled"`` regardless.

        Args:
            order_id: Exchange-assigned or paper-trade order identifier.

        Returns:
            ``True`` if the order was found and cancelled, ``False`` otherwise.
        """
        order_records = await self.storage.get_open_orders()
        order = next(
            (o for o in order_records if o.order_id == order_id), None
        )
        if not order:
            return False

        if not order.is_paper:
            try:
                await self.client.cancel_order(order_id)
            except Exception as exc:
                logger.error(f"CLOB cancel call failed for {order_id}: {exc}")

        await self.storage.update_order_status(order_id, "cancelled")
        logger.info(f"Cancelled order {order_id}")
        return True

    async def cancel_all(self) -> int:
        """Cancel all open orders.

        Issues a bulk cancel to the CLOB for all live orders, then marks
        every open order as cancelled in local storage.

        Returns:
            Count of orders cancelled.
        """
        orders = await self.storage.get_open_orders()

        live_orders = [o for o in orders if not o.is_paper]
        if live_orders:
            try:
                await self.client.cancel_all()
            except Exception as exc:
                logger.error(f"Bulk CLOB cancel failed: {exc}")

        count = 0
        for order in orders:
            await self.storage.update_order_status(order.order_id, "cancelled")
            count += 1

        logger.info(f"Cancelled {count} orders")
        return count
