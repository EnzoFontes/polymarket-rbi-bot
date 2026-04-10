"""Simple web dashboard to visualize bot trades, positions, and P&L.

Run:  PYTHONPATH=. python deploy/dashboard.py
Open: http://localhost:8050
"""

from __future__ import annotations

import asyncio
import sqlite3
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import threading

DB_PATH = "data/bot.db"


def query_db(sql: str) -> list[dict]:
    """Run a query and return rows as dicts."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []


def build_html() -> str:
    """Build the full dashboard HTML with live data from SQLite."""

    # Fetch data
    positions = query_db(
        "SELECT p.*, m.question FROM positions p "
        "LEFT JOIN markets m ON p.condition_id = m.condition_id "
        "ORDER BY p.is_open DESC, p.opened_at DESC"
    )
    analyses = query_db(
        "SELECT a.*, m.question FROM analyses a "
        "LEFT JOIN markets m ON a.condition_id = m.condition_id "
        "ORDER BY a.created_at DESC LIMIT 50"
    )
    orders = query_db("SELECT * FROM orders ORDER BY created_at DESC LIMIT 50")
    trades = query_db(
        "SELECT t.*, m.question FROM trades t "
        "LEFT JOIN markets m ON t.condition_id = m.condition_id "
        "ORDER BY t.closed_at DESC LIMIT 50"
    )
    daily = query_db("SELECT * FROM daily_pnl ORDER BY date DESC LIMIT 30")

    # Calculate summary stats
    open_positions = [p for p in positions if p.get("is_open")]
    closed_positions = [p for p in positions if not p.get("is_open")]
    total_unrealized = sum(p.get("unrealized_pnl", 0) for p in open_positions)
    total_realized = sum(p.get("realized_pnl", 0) for p in closed_positions)
    total_invested = sum(p.get("size", 0) * p.get("entry_price", 0) for p in open_positions)
    wins = len([t for t in trades if t.get("pnl", 0) > 0])
    total_trades = len(trades)
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    bankroll_row = query_db("SELECT bankroll FROM daily_pnl ORDER BY date DESC LIMIT 1")
    bankroll = bankroll_row[0]["bankroll"] if bankroll_row else 1000.0

    # Build position rows
    def _side_label(side: str, question: str) -> str:
        """Turn buy_yes/buy_no into a readable bet description."""
        q = question.rstrip("?").strip() if question else "?"
        if side == "buy_yes":
            return f'<span class="positive">YES</span> — {q}'
        elif side == "buy_no":
            return f'<span class="negative">NO</span> — {q}'
        return side

    position_rows = ""
    for p in positions:
        question = (p.get("question") or p.get("condition_id", "")[:20] + "...")[:60]
        status = "🟢 Open" if p.get("is_open") else "🔴 Closed"
        pnl = p.get("unrealized_pnl", 0) if p.get("is_open") else p.get("realized_pnl", 0)
        pnl_class = "positive" if pnl >= 0 else "negative"
        pnl_str = f"${pnl:+.2f}"
        side = p.get('side', '')
        bet_label = _side_label(side, question)
        cost = p.get('size', 0) * p.get('entry_price', 0)
        position_rows += f"""
        <tr>
            <td class="question">{bet_label}</td>
            <td>${p.get('entry_price', 0):.4f}</td>
            <td>${p.get('current_price', 0):.4f}</td>
            <td>{p.get('size', 0):.1f}</td>
            <td>${cost:.2f}</td>
            <td class="{pnl_class}">{pnl_str}</td>
            <td>{status}</td>
            <td>{p.get('opened_at', '')[:16]}</td>
        </tr>"""

    # Build analysis rows
    analysis_rows = ""
    for a in analyses:
        question = (a.get("question") or a.get("condition_id", "")[:20] + "...")[:50]
        ev_class = "positive" if a.get("ev", 0) > 0 else "negative"
        analysis_rows += f"""
        <tr>
            <td class="question">{question}</td>
            <td>{a.get('probability', 0):.0%}</td>
            <td>{a.get('confidence', '')}</td>
            <td>${a.get('market_price', 0):.2f}</td>
            <td class="{ev_class}">{a.get('ev', 0):.1%}</td>
            <td>{a.get('kelly_fraction', 0):.1%}</td>
            <td>{a.get('recommended_side', '')}</td>
            <td>${a.get('recommended_size', 0):.2f}</td>
            <td>{a.get('created_at', '')[:16]}</td>
        </tr>"""

    # Build trade rows
    trade_rows = ""
    for t in trades:
        pnl = t.get("pnl", 0)
        pnl_class = "positive" if pnl >= 0 else "negative"
        question = (t.get("question") or t.get("condition_id", "")[:20] + "...")[:60]
        side = t.get('side', '')
        bet_label = _side_label(side, question)
        trade_rows += f"""
        <tr>
            <td class="question">{bet_label}</td>
            <td>${t.get('entry_price', 0):.4f}</td>
            <td>${t.get('exit_price', 0):.4f}</td>
            <td>{t.get('size', 0):.1f}</td>
            <td class="{pnl_class}">${pnl:+.2f}</td>
            <td>{t.get('closed_at', '')[:16]}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Polymarket RBI Bot Dashboard</title>
<meta http-equiv="refresh" content="30">
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: #0a0a0f;
        color: #e0e0e0;
        padding: 20px;
    }}
    h1 {{
        color: #00d4aa;
        font-size: 24px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    h1 span {{ color: #666; font-size: 14px; font-weight: normal; }}
    h2 {{
        color: #888;
        font-size: 16px;
        margin: 25px 0 10px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}
    .cards {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 12px;
        margin-bottom: 25px;
    }}
    .card {{
        background: #12121a;
        border: 1px solid #1e1e2e;
        border-radius: 10px;
        padding: 16px;
    }}
    .card .label {{ color: #666; font-size: 12px; margin-bottom: 4px; }}
    .card .value {{ font-size: 24px; font-weight: 700; }}
    .positive {{ color: #00d4aa; }}
    .negative {{ color: #ff4757; }}
    .neutral {{ color: #ffa502; }}
    table {{
        width: 100%;
        border-collapse: collapse;
        background: #12121a;
        border-radius: 10px;
        overflow: hidden;
        margin-bottom: 20px;
    }}
    th {{
        background: #1a1a2e;
        color: #888;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        padding: 10px 12px;
        text-align: left;
    }}
    td {{
        padding: 8px 12px;
        border-top: 1px solid #1e1e2e;
        font-size: 13px;
    }}
    tr:hover {{ background: #16162a; }}
    .question {{ max-width: 450px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .badge {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
    }}
    .badge-paper {{ background: #2d2d4e; color: #a78bfa; }}
    .badge-live {{ background: #1a3a2a; color: #00d4aa; }}
    .empty {{ color: #444; text-align: center; padding: 30px; }}
</style>
</head>
<body>

<h1>Polymarket RBI Bot <span>Paper Trading Dashboard &bull; Auto-refreshes every 30s</span></h1>

<div class="cards">
    <div class="card">
        <div class="label">Bankroll</div>
        <div class="value">${bankroll:,.2f}</div>
    </div>
    <div class="card">
        <div class="label">Open Positions</div>
        <div class="value">{len(open_positions)}</div>
    </div>
    <div class="card">
        <div class="label">Total Invested</div>
        <div class="value">${total_invested:,.2f}</div>
    </div>
    <div class="card">
        <div class="label">Unrealized P&L</div>
        <div class="value {'positive' if total_unrealized >= 0 else 'negative'}">${total_unrealized:+,.2f}</div>
    </div>
    <div class="card">
        <div class="label">Realized P&L</div>
        <div class="value {'positive' if total_realized >= 0 else 'negative'}">${total_realized:+,.2f}</div>
    </div>
    <div class="card">
        <div class="label">Total Trades</div>
        <div class="value">{total_trades}</div>
    </div>
    <div class="card">
        <div class="label">Win Rate</div>
        <div class="value {'positive' if win_rate >= 50 else 'negative'}">{win_rate:.0f}%</div>
    </div>
    <div class="card">
        <div class="label">AI Analyses</div>
        <div class="value">{len(analyses)}</div>
    </div>
</div>

<h2>Positions</h2>
<table>
    <thead>
        <tr>
            <th>Bet</th><th>Entry</th><th>Current</th>
            <th>Shares</th><th>Cost</th><th>P&L</th><th>Status</th><th>Opened</th>
        </tr>
    </thead>
    <tbody>
        {position_rows if position_rows else '<tr><td colspan="8" class="empty">No positions yet</td></tr>'}
    </tbody>
</table>

<h2>AI Analyses (Last 50)</h2>
<table>
    <thead>
        <tr>
            <th>Market</th><th>AI Prob</th><th>Confidence</th><th>Mkt Price</th>
            <th>EV</th><th>Kelly</th><th>Side</th><th>Size</th><th>Time</th>
        </tr>
    </thead>
    <tbody>
        {analysis_rows if analysis_rows else '<tr><td colspan="9" class="empty">No analyses yet</td></tr>'}
    </tbody>
</table>

<h2>Closed Trades</h2>
<table>
    <thead>
        <tr>
            <th>Bet</th><th>Entry</th><th>Exit</th>
            <th>Size</th><th>P&L</th><th>Closed</th>
        </tr>
    </thead>
    <tbody>
        {trade_rows if trade_rows else '<tr><td colspan="6" class="empty">No closed trades yet</td></tr>'}
    </tbody>
</table>

</body>
</html>"""


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve the dashboard HTML on every request."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        html = build_html()
        self.wfile.write(html.encode("utf-8"))

    def log_message(self, format, *args):
        pass  # Suppress request logging


def main():
    port = 8050
    server = HTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"\n  Polymarket RBI Bot Dashboard")
    print(f"  Open in browser: http://localhost:{port}")
    print(f"  Auto-refreshes every 30 seconds")
    print(f"  Press Ctrl+C to stop\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
