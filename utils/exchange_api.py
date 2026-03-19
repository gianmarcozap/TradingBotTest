"""
exchange_api.py: Polymarket CLOB API wrapper for order execution and position management.
"""
import requests
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class ExchangeAPI:
    """Handles Polymarket CLOB API interactions."""

    def __init__(self):
        self.error_count = 0
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self._authenticate()

    def _authenticate(self):
        if config.POLYMARKET_API_KEY and config.POLYMARKET_SECRET_KEY:
            self.session.headers.update({
                'ApiKey': config.POLYMARKET_API_KEY,
                'Signature': config.POLYMARKET_SECRET_KEY,
            })
            print("🔐 ExchangeAPI: Authenticated with Polymarket API keys.")
        else:
            print("🔓 ExchangeAPI: Running in public mode (no API keys).")

    def _request(self, method: str, endpoint: str, data: dict = None, params: dict = None):
        """Makes HTTP request to CLOB API with error handling."""
        url = f"{config.CLOB_API_URL}{endpoint}"
        try:
            response = self.session.request(method, url, json=data, params=params, timeout=15)
            self.error_count = 0
            return response
        except requests.RequestException as e:
            self.error_count += 1
            print(f"⚠️ API Error ({self.error_count}/{config.MAX_CONSECUTIVE_ERRORS}): {e}")
            if self.error_count >= config.MAX_CONSECUTIVE_ERRORS:
                print("🛑 CRITICAL: Max consecutive errors reached. Pausing bot.")
                sys.exit(1)
            return None

    def get_markets(self, tag_id: str = None) -> list:
        """Fetches active markets from Gamma API."""
        params = {}
        if tag_id:
            params['tag_id'] = tag_id
        resp = self._request('GET', f"{config.GAMMA_API_URL}/markets", params=params)
        if resp and resp.ok:
            return resp.json()
        return []

    def get_market_price(self, token_id: str) -> dict:
        """Gets current bid/ask price for a token."""
        resp = self._request('GET', f"{config.CLOB_API_URL}/prices", params={'market': token_id})
        if resp and resp.ok:
            data = resp.json()
            if data and len(data) > 0:
                return data[0]
        return {'bid': None, 'ask': None}

    def get_positions(self) -> list:
        """Gets user's current positions (balances of tokens)."""
        resp = self._request('GET', f"{config.CLOB_API_URL}/positions")
        if resp and resp.ok:
            return resp.json()
        return []

    def has_position(self, token_id: str) -> tuple:
        """Returns (bool, amount) if user holds shares of token_id."""
        positions = self.get_positions()
        for pos in positions:
            if pos.get('token_id') == token_id:
                amount = float(pos.get('balance', 0))
                if amount > 0:
                    return True, amount
        return False, 0

    def get_orders(self, market: str = None) -> list:
        """Gets user's active orders."""
        params = {}
        if market:
            params['market'] = market
        resp = self._request('GET', f"{config.CLOB_API_URL}/orders", params=params)
        if resp and resp.ok:
            return resp.json()
        return []

    def cancel_all_orders(self, market: str = None):
        """Cancels all pending orders."""
        if config.PAPER_TRADING:
            print("🧪 [PAPER] cancel_all_orders called.")
            return True
        orders = self.get_orders(market)
        for order in orders:
            order_id = order.get('orderID')
            if order_id:
                resp = self._request('DELETE', f"{config.CLOB_API_URL}/orders/{order_id}")
                if resp:
                    print(f"🗑️ Cancelled order: {order_id}")
        return True

    def place_order(self, token_id: str, side: str, amount: float, price: float) -> dict:
        """
        Places an order on Polymarket CLOB.
        side: 'buy' or 'sell'
        price: probability (0-1)
        amount: number of shares
        """
        print(f"🚀 {side.upper()} | Shares: {amount:.4f} | Price: {price:.4f} | Token: {token_id[:20]}...")

        if config.PAPER_TRADING:
            print("🧪 [PAPER TRADE] Order validated. No real order placed.")
            return {'orderID': f'paper_{int(time.time())}'}

        order_data = {
            'token_id': token_id,
            'side': side,
            'size': str(amount),
            'price': str(price),
        }
        resp = self._request('POST', f"{config.CLOB_API_URL}/orders", data=order_data)
        if resp and resp.ok:
            result = resp.json()
            print(f"✅ Order placed: {result.get('orderID')}")
            return result
        print(f"❌ Order failed")
        return None

    def get_ohlcv(self, market_slug: str, timeframe: str, limit: int = 100) -> list:
        """Fetches OHLCV data for a market slug."""
        from data.fetch_data import fetch_price_history
        import time
        end_ts = int(time.time())
        start_ts = end_ts - (limit * 60 * 5)
        history = fetch_price_history(market_slug, start_ts, end_ts)
        if not history:
            return []
        data = []
        for point in history:
            ts = point.get('t', 0)
            p = point.get('p', 0)
            data.append([ts * 1000, p, p, p, p, 0])
        return data

    def buy_shares(self, token_id: str, max_spent: float, price: float) -> dict:
        """Calculates shares to buy and places order."""
        shares = max_spent / price if price > 0 else 0
        return self.place_order(token_id, 'buy', shares, price)

    def sell_shares(self, token_id: str, amount: float, price: float) -> dict:
        """Sells shares at current price."""
        return self.place_order(token_id, 'sell', amount, price)
