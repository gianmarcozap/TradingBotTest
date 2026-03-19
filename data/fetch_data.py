"""
fetch_data.py: Polymarket data fetcher optimized for ML.

Features:
  - Raw price history (no synthetic OHLCV)
  - Order book snapshots
  - Trade executions
  - Market metadata (question, strike, outcomes)
  - Open + closed markets
  - Retry with exponential backoff
  - Feature engineering ready for ML models

Outputs:
  - data/raw_prices.parquet      → raw price points with features
  - data/orderbook.parquet       → order book snapshots
  - data/trades.parquet          → individual trades
  - data/markets_meta.parquet   → market metadata
"""
import json
import time
import requests
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timezone
from datetime import timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def _retry_request(method: str, url: str, **kwargs) -> requests.Response:
    """Makes HTTP request with exponential backoff retry."""
    retries = 0
    delay = 1
    while retries <= config.MAX_RETRIES:
        try:
            response = requests.request(method, url, timeout=15, **kwargs)
            if response.status_code == 429:
                print(f"    ⚠️ Rate limited. Waiting {delay}s...")
                time.sleep(delay)
                retries += 1
                delay *= config.RETRY_BACKOFF
                continue
            return response
        except requests.RequestException as e:
            if retries >= config.MAX_RETRIES:
                raise e
            print(f"    ⚠️ Request failed ({retries}/{config.MAX_RETRIES}): {e}")
            time.sleep(delay)
            retries += 1
            delay *= config.RETRY_BACKOFF
    raise Exception("Max retries exceeded")


def fetch_btc_5m_markets(days_back: int, include_open: bool = True) -> list[dict]:
    """
    Fetches BTC 5-min markets (open and closed) from Gamma API.
    Returns list of dicts with full market metadata.
    """
    since_ts = int(time.time()) - (days_back * 24 * 3600)
    markets = []
    offset = 0
    limit = 100

    closed_status = "true" if not include_open else "false"

    if include_open:
        print(f"🔍 Fetching BTC 5-min markets (open + closed, last {days_back} days)...")
    else:
        print(f"🔍 Fetching closed BTC 5-min markets (last {days_back} days)...")

    while True:
        try:
            resp = _retry_request(
                'GET',
                f"{config.GAMMA_API_URL}/events",
                params={
                    "closed": closed_status,
                    "tag_id": config.TAG_ID,
                    "order": "startDate",
                    "ascending": "false",
                    "limit": limit,
                    "offset": offset,
                }
            )
            resp.raise_for_status()
            events = resp.json()

            if not events:
                break

            for event in events:
                slug = event.get("slug", "")
                if "btc-updown-5m" not in slug:
                    continue

                end_date_str = event.get("endDate") or event.get("startDate", "")
                if end_date_str:
                    try:
                        end_ts = int(datetime.fromisoformat(
                            end_date_str.replace("Z", "+00:00")
                        ).timestamp())
                        if end_ts < since_ts and not include_open:
                            continue
                    except Exception:
                        pass

                for market in event.get("markets", []):
                    try:
                        clob_ids = market.get("clobTokenIds") or []
                        if isinstance(clob_ids, str):
                            clob_ids = json.loads(clob_ids)

                        outcomes_raw = market.get("outcomes", "[]")
                        if isinstance(outcomes_raw, str):
                            outcomes = json.loads(outcomes_raw)
                        else:
                            outcomes = outcomes_raw

                        question = market.get("question", "")
                        condition_id = market.get("conditionId", "")
                        market_id = market.get("marketId", "")
                        is_closed = market.get("closed", False)
                        resolution = market.get("resolution", "")

                        if len(clob_ids) >= 2 and len(outcomes) >= 2:
                            up_idx = 0
                            for i, o in enumerate(outcomes):
                                if str(o).upper() in ("UP", "YES", "HIGHER"):
                                    up_idx = i
                                    break

                            markets.append({
                                "slug": slug,
                                "token_id_up": clob_ids[up_idx],
                                "token_id_down": clob_ids[1 - up_idx],
                                "end_date": end_date_str,
                                "question": question,
                                "condition_id": condition_id,
                                "market_id": market_id,
                                "is_closed": is_closed,
                                "resolution": resolution,
                                "outcomes": outcomes,
                                "clob_token_ids": clob_ids,
                                "start_date": event.get("startDate", ""),
                                "volumes": market.get("volumes", []),
                                "liquidity": market.get("liquidity", 0),
                            })
                    except Exception as e:
                        print(f"  ⚠️ Error parsing market {slug}: {e}")
                        continue

            offset += limit
            markets_count = len(markets)
            status = "open" if include_open else "closed"
            print(f"  🔄 Processed {offset} events, BTC 5m {status} markets found: {markets_count}")
            time.sleep(config.SLEEP_SEC)

            if len(events) < limit:
                break

        except requests.RequestException as e:
            print(f"  ❌ Gamma API error: {e}")
            time.sleep(5)
            break

    print(f"✅ Total BTC 5-min markets found: {len(markets)}")
    return markets


def fetch_price_history(token_id: str, start_ts: int, end_ts: int) -> list[dict]:
    """Fetches price history for a token from CLOB API."""
    try:
        url = (
            f"{config.CLOB_API_URL}/prices-history"
            f"?market={token_id}"
            f"&startTs={start_ts}"
            f"&endTs={end_ts}"
            f"&fidelity={config.FIDELITY}"
        )
        resp = _retry_request('GET', url)
        resp.raise_for_status()
        data = resp.json()
        return data.get("history", [])
    except Exception as e:
        print(f"    ⚠️ Error fetching price history for token {token_id[:20]}...: {e}")
        return []


def fetch_order_book(token_id: str, condition_id: str = None) -> dict:
    """Fetches current order book for a token using condition_id."""
    try:
        lookup_id = condition_id or token_id
        url = f"{config.CLOB_API_URL}/book?market={lookup_id}"
        resp = _retry_request('GET', url)
        if resp.status_code == 400 and condition_id:
            url = f"{config.CLOB_API_URL}/book?market={token_id}"
            resp = _retry_request('GET', url)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"    ⚠️ Error fetching order book: {e}")
        return {}


def fetch_trades(token_id: str, limit: int = 100) -> list[dict]:
    """Fetches recent trades for a token."""
    try:
        url = f"{config.CLOB_API_URL}/trades?market={token_id}&limit={limit}"
        resp = _retry_request('GET', url)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"    ⚠️ Error fetching trades for token {token_id[:20]}...: {e}")
        return []


def process_raw_prices(markets: list[dict]) -> pd.DataFrame:
    """
    Processes price history into ML-ready DataFrame.
    Each row = one price point with engineered features.
    """
    print("\n📊 Processing raw price data with ML features...")
    all_rows = []

    for i, mkt in enumerate(markets):
        token_id = mkt["token_id_up"]
        slug = mkt["slug"]

        end_ts = int(time.time())
        start_ts = end_ts - (config.DAYS_BACK * 24 * 3600)

        try:
            market_ts = int(slug.split("-")[-1])
            start_ts = market_ts - 600
            end_ts = market_ts + 600
        except (ValueError, IndexError):
            pass

        history = fetch_price_history(token_id, start_ts, end_ts)

        if not history:
            print(f"  ⚠️ [{i+1}/{len(markets)}] No price data for {slug}")
            time.sleep(config.SLEEP_SEC)
            continue

        for j, point in enumerate(history):
            ts = point.get("t", 0)
            price = float(point.get("p", 0))

            row = {
                "timestamp": pd.to_datetime(ts, unit="s", utc=True).tz_localize(None),
                "slug": slug,
                "token_id": token_id,
                "price": price,
                "market_idx": i,
                "is_closed": mkt["is_closed"],
                "resolution": mkt.get("resolution", ""),
                "question": mkt.get("question", ""),
                "liquidity": mkt.get("liquidity", 0),
            }
            all_rows.append(row)

        print(f"  ✅ [{i+1}/{len(markets)}] {slug} → {len(history)} points")
        time.sleep(config.SLEEP_SEC)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = _add_price_features(df)

    print(f"✅ Total price points: {len(df)}")
    return df


def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds engineered features for ML models."""
    df = df.copy()

    df["price_diff"] = df.groupby("slug")["price"].diff()
    df["price_pct_change"] = df.groupby("slug")["price"].pct_change()

    df["price_ma_5"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    df["price_ma_10"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(10, min_periods=1).mean()
    )
    df["price_ma_20"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(20, min_periods=1).mean()
    )

    df["price_std_5"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(5, min_periods=1).std()
    )
    df["price_std_10"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(10, min_periods=1).std()
    )

    df["price_zscore_5"] = (df["price"] - df["price_ma_5"]) / df["price_std_5"].replace(0, 1)
    df["price_zscore_10"] = (df["price"] - df["price_ma_10"]) / df["price_std_10"].replace(0, 1)

    df["price_min_10"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(10, min_periods=1).min()
    )
    df["price_max_10"] = df.groupby("slug")["price"].transform(
        lambda x: x.rolling(10, min_periods=1).max()
    )
    df["price_range_pct"] = (df["price_max_10"] - df["price_min_10"]) / df["price"].replace(0, 1)

    df["momentum_5"] = df.groupby("slug")["price"].transform(
        lambda x: x - x.shift(5)
    )
    df["momentum_10"] = df.groupby("slug")["price"].transform(
        lambda x: x - x.shift(10)
    )

    df["cross_ma5_ma10"] = ((df["price_ma_5"] > df["price_ma_10"]) & 
                            (df.groupby("slug")["price_ma_5"].shift(1) <= df.groupby("slug")["price_ma_10"].shift(1))).astype(int)
    df["cross_ma5_below_ma10"] = ((df["price_ma_5"] < df["price_ma_10"]) & 
                                   (df.groupby("slug")["price_ma_5"].shift(1) >= df.groupby("slug")["price_ma_10"].shift(1))).astype(int)

    df["dist_from_50"] = df["price"] - 0.5
    df["dist_from_0"] = df["price"]
    df["dist_from_1"] = 1 - df["price"]

    df["high_prob_zone"] = (df["price"] > 0.7).astype(int)
    df["low_prob_zone"] = (df["price"] < 0.3).astype(int)
    df["mid_zone"] = ((df["price"] >= 0.3) & (df["price"] <= 0.7)).astype(int)

    df["extreme_move"] = (df["price_pct_change"].abs() > 0.05).astype(int)

    return df


def process_orderbooks(markets: list[dict], sample_size: int = 5) -> pd.DataFrame:
    """
    Fetches order book snapshots for sample markets.
    Returns imbalance metrics useful for ML.
    """
    print("\n📊 Fetching order book snapshots...")
    all_rows = []

    sample_markets = markets[:sample_size]

    for i, mkt in enumerate(sample_markets):
        token_id = mkt["token_id_up"]
        slug = mkt["slug"]

        condition_id = mkt.get("condition_id", "")
        book = fetch_order_book(token_id, condition_id)
        if not book:
            continue

        bids = book.get("bids", [])
        asks = book.get("asks", [])

        bid_volumes = [float(b.get("size", 0)) for b in bids[:10]]
        ask_volumes = [float(a.get("size", 0)) for a in asks[:10]]
        bid_prices = [float(b.get("price", 0)) for b in bids[:10]]
        ask_prices = [float(a.get("price", 0)) for a in asks[:10]]

        total_bid_vol = sum(bid_volumes)
        total_ask_vol = sum(ask_volumes)
        imbalance = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol + 1e-10)

        mid_price = (bid_prices[0] + ask_prices[0]) / 2 if bid_prices and ask_prices else 0
        spread = ask_prices[0] - bid_prices[0] if bid_prices and ask_prices else 0

        row = {
            "timestamp": pd.Timestamp.now(tz="UTC").tz_localize(None),
            "slug": slug,
            "token_id": token_id,
            "mid_price": mid_price,
            "spread": spread,
            "total_bid_volume": total_bid_vol,
            "total_ask_volume": total_ask_vol,
            "imbalance": imbalance,
            "best_bid_price": bid_prices[0] if bid_prices else 0,
            "best_ask_price": ask_prices[0] if ask_prices else 0,
            "best_bid_size": bid_volumes[0] if bid_volumes else 0,
            "best_ask_size": ask_volumes[0] if ask_volumes else 0,
        }

        for j in range(min(10, len(bid_volumes))):
            row[f"bid_size_{j}"] = bid_volumes[j] if j < len(bid_volumes) else 0
        for j in range(min(10, len(ask_volumes))):
            row[f"ask_size_{j}"] = ask_volumes[j] if j < len(ask_volumes) else 0

        all_rows.append(row)
        print(f"  ✅ [{i+1}/{len(sample_markets)}] {slug} | imbalance: {imbalance:.3f}")
        time.sleep(config.SLEEP_SEC)

    if not all_rows:
        return pd.DataFrame()

    return pd.DataFrame(all_rows)


def process_trades(markets: list[dict], sample_size: int = 10) -> pd.DataFrame:
    """
    Fetches recent trades for sample markets.
    Returns individual trade data for volume analysis.
    """
    print("\n📊 Fetching recent trades...")
    all_rows = []

    sample_markets = markets[:sample_size]

    for i, mkt in enumerate(sample_markets):
        token_id = mkt["token_id_up"]
        slug = mkt["slug"]

        trades = fetch_trades(token_id, limit=100)
        if not trades:
            continue

        for trade in trades:
            row = {
                "timestamp": pd.to_datetime(trade.get("ts", 0), unit="ms", utc=True).tz_localize(None),
                "slug": slug,
                "token_id": token_id,
                "price": float(trade.get("price", 0)),
                "size": float(trade.get("size", 0)),
                "side": trade.get("side", ""),
                "trade_id": trade.get("tradeId", ""),
            }
            all_rows.append(row)

        print(f"  ✅ [{i+1}/{len(sample_markets)}] {slug} → {len(trades)} trades")
        time.sleep(config.SLEEP_SEC)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def process_markets_metadata(markets: list[dict]) -> pd.DataFrame:
    """Saves market metadata for backtesting reference."""
    if not markets:
        return pd.DataFrame()

    rows = []
    for mkt in markets:
        row = {
            "slug": mkt["slug"],
            "token_id_up": mkt["token_id_up"],
            "token_id_down": mkt["token_id_down"],
            "question": mkt["question"],
            "start_date": mkt.get("start_date", ""),
            "end_date": mkt.get("end_date", ""),
            "is_closed": mkt["is_closed"],
            "resolution": mkt.get("resolution", ""),
            "condition_id": mkt.get("condition_id", ""),
            "market_id": mkt.get("market_id", ""),
            "outcomes": str(mkt.get("outcomes", [])),
            "volumes": str(mkt.get("volumes", [])),
            "liquidity": mkt.get("liquidity", 0),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    """Main execution: fetch all data and save to parquet files."""
    print("🚀 Polymarket ML Data Fetcher")
    print(f"📅 Days back: {config.DAYS_BACK}")
    print(f"📡 Include open markets: {config.INCLUDE_OPEN_MARKETS}")
    print(f"⏱️  Sleep: {config.SLEEP_SEC}s | Retries: {config.MAX_RETRIES}")
    print("=" * 50)

    markets = fetch_btc_5m_markets(config.DAYS_BACK, config.INCLUDE_OPEN_MARKETS)

    if not markets:
        print("❌ No markets found.")
        return

    df_prices = process_raw_prices(markets)
    if not df_prices.empty:
        prices_path = os.path.join(DATA_DIR, "raw_prices.parquet")
        df_prices.to_parquet(prices_path, index=False)
        print(f"\n💾 Raw prices saved: {prices_path} | Shape: {df_prices.shape}")
        print(f"📊 Features: {list(df_prices.columns)}")

    df_markets = process_markets_metadata(markets)
    if not df_markets.empty:
        markets_path = os.path.join(DATA_DIR, "markets_meta.parquet")
        df_markets.to_parquet(markets_path, index=False)
        print(f"💾 Market metadata saved: {markets_path} | Shape: {df_markets.shape}")

    df_orderbook = process_orderbooks(markets, sample_size=10)
    if not df_orderbook.empty:
        ob_path = os.path.join(DATA_DIR, "orderbook.parquet")
        df_orderbook.to_parquet(ob_path, index=False)
        print(f"💾 Order books saved: {ob_path} | Shape: {df_orderbook.shape}")

    df_trades = process_trades(markets, sample_size=10)
    if not df_trades.empty:
        trades_path = os.path.join(DATA_DIR, "trades.parquet")
        df_trades.to_parquet(trades_path, index=False)
        print(f"💾 Trades saved: {trades_path} | Shape: {df_trades.shape}")

    print("\n✅ Data fetching complete!")
    print("📌 Next: python main.py --mode backtest")


def fetch_data_binance():
    """Fallback: fetch BTC/USDT from Binance using ccxt."""
    import ccxt

    print("🔄 Fallback mode: downloading from Binance...")

    exchange = ccxt.binance({"enableRateLimit": True})
    since = exchange.milliseconds() - (config.DAYS_BACK * 24 * 60 * 60 * 1000)
    now = exchange.milliseconds()
    all_ohlcv = []
    symbol = 'BTC/USDT'

    while since < now:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, config.TIMEFRAME, since=since, limit=500)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            print(f"  🔄 {len(ohlcv)} candles... {exchange.iso8601(ohlcv[-1][0])}")
            time.sleep(exchange.rateLimit / 1000)
        except Exception as e:
            print(f"  ❌ Error: {e}")
            break

    if not all_ohlcv:
        return

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df = df.astype(float)
    df = df[~df.index.duplicated(keep="first")]

    df = _add_price_features(df.reset_index().rename(columns={"timestamp": "ts"}))

    safe_symbol = symbol.replace("/", "_").replace("-", "_")
    filepath = os.path.join(DATA_DIR, f"{safe_symbol}_{config.TIMEFRAME}.parquet")
    df.to_parquet(filepath)
    print(f"✅ {len(df)} candles saved to {filepath}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--binance":
        fetch_data_binance()
    else:
        main()
