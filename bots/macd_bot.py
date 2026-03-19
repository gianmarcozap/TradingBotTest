"""
macd_bot.py: Live trading bot for Polymarket using MACD strategies on probability data.
"""
import time
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.exchange_api import ExchangeAPI
from utils.ai_logger import log_trade_decision
from strategies.macd_strategies import get_macd, strategy1_signals

FAST = 3
SLOW = 15
SIGNAL = 3
STRATEGY_NAME = "MACD(3/15/3) Histogram > 0"

MARKET_TOKEN_ID = None


def get_active_market() -> dict:
    """Fetches the current active BTC 5m market from Polymarket."""
    from data.fetch_data import fetch_btc_5m_markets
    markets = fetch_btc_5m_markets(days_back=1)
    if markets:
        return markets[0]
    return None


def run_bot():
    """Main continuous loop for Polymarket MACD trading."""
    print(f"🤖 Starting Polymarket MACD Bot: {STRATEGY_NAME}")
    print(f"🧪 Paper Trading: {'ON' if config.PAPER_TRADING else 'OFF'}")

    api = ExchangeAPI()

    if not config.ACTIVE_MARKET_SLUG:
        print("⚠️ No ACTIVE_MARKET_SLUG set. Attempting to find active BTC 5m market...")
        market = get_active_market()
        if market:
            slug = market['slug']
            token_id = market.get('token_id_up', '')
            print(f"✅ Found active market: {slug}")
        else:
            print("❌ No active BTC 5m market found. Set ACTIVE_MARKET_SLUG in config.py manually.")
            return
    else:
        slug = config.ACTIVE_MARKET_SLUG
        token_id = None
        print(f"📌 Using configured market: {slug}")

    global MARKET_TOKEN_ID
    MARKET_TOKEN_ID = token_id

    entry_price = None
    entry_token_id = None
    entry_side = None

    while True:
        try:
            print(f"\n⏳ [{time.strftime('%H:%M:%S')}] Checking {slug}...")

            ohlcv = api.get_ohlcv(slug, config.TIMEFRAME, limit=100)
            if not ohlcv:
                print("⚠️ No data fetched. Sleeping 30s...")
                time.sleep(30)
                continue

            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            current_price = df['close'].iloc[-1]

            _, macd_hist, _ = get_macd(df['close'], FAST, SLOW, SIGNAL)
            current_hist = macd_hist.iloc[-1]
            prev_hist = macd_hist.iloc[-2]

            print(f"📊 Price: {current_price:.4f} | MACD Hist: {current_hist:.6f} (Prev: {prev_hist:.6f})")

            if entry_token_id is None:
                if current_hist > 0 and prev_hist <= 0:
                    direction = "buy"
                    print(f"🟢 BUY SIGNAL: Histogram crossed above 0")

                    if MARKET_TOKEN_ID:
                        price_data = api.get_market_price(MARKET_TOKEN_ID)
                        exec_price = price_data.get('ask', current_price)
                    else:
                        exec_price = current_price

                    log_trade_decision(slug, STRATEGY_NAME, direction, exec_price, current_hist, prev_hist)

                    amount = config.MAX_POSITION_SIZE_USD / exec_price
                    print(f"💰 Buying {amount:.4f} shares at ~{exec_price:.4f}")

                    if MARKET_TOKEN_ID:
                        api.buy_shares(MARKET_TOKEN_ID, config.MAX_POSITION_SIZE_USD, exec_price)

                    entry_price = exec_price
                    entry_token_id = MARKET_TOKEN_ID
                    entry_side = 'buy'

                    sl_price = entry_price * (1 - config.DEFAULT_SL_PCT)
                    tp_price = entry_price * (1 + config.DEFAULT_TP_PCT)
                    print(f"🛡️ SL: {sl_price:.4f} | TP: {tp_price:.4f}")
                else:
                    print("👀 No signal. Waiting...")

            else:
                print(f"🛡️ Position open (bought at {entry_price:.4f}). Monitoring...")

                exit_triggered = False

                if current_hist < 0 and prev_hist >= 0:
                    print(f"🔴 EXIT SIGNAL: MACD histogram crossed below 0")
                    exit_triggered = True

                sl_price = entry_price * (1 - config.DEFAULT_SL_PCT)
                tp_price = entry_price * (1 + config.DEFAULT_TP_PCT)

                if current_price <= sl_price:
                    print(f"🛑 STOP LOSS triggered: {current_price:.4f} <= {sl_price:.4f}")
                    exit_triggered = True

                if current_price >= tp_price:
                    print(f"🎯 TAKE PROFIT triggered: {current_price:.4f} >= {tp_price:.4f}")
                    exit_triggered = True

                if exit_triggered:
                    log_trade_decision(slug, STRATEGY_NAME, "sell", current_price, current_hist, prev_hist)
                    if entry_token_id:
                        api.sell_shares(entry_token_id, config.MAX_POSITION_SIZE_USD / entry_price, current_price)
                    entry_price = None
                    entry_token_id = None
                    entry_side = None

            time.sleep(30)

        except KeyboardInterrupt:
            print("\n🛑 Bot stopped by user.")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            time.sleep(10)


if __name__ == "__main__":
    run_bot()
