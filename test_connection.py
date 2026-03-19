"""
test_connection.py: Tests Polymarket CLOB API connectivity.
"""
import requests
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config


def test_connection():
    """Tests connectivity to Polymarket Gamma and CLOB APIs."""
    print(f"🚀 Testing Polymarket API connectivity...")
    print(f"🧪 Paper Trading: {'ON' if config.PAPER_TRADING else 'OFF'}")

    errors = []

    print("\n📡 Testing Gamma API (markets)...")
    try:
        resp = requests.get(
            f"{config.GAMMA_API_URL}/markets",
            params={"closed": "false", "limit": 1},
            timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        print(f"✅ Gamma API OK | Markets found: {len(data)}")
    except Exception as e:
        errors.append(f"Gamma API: {e}")
        print(f"❌ Gamma API failed: {e}")

    print("\n📡 Testing CLOB API (prices)...")
    try:
        resp = requests.get(f"{config.CLOB_API_URL}/prices", timeout=15)
        resp.raise_for_status()
        data = resp.json()
        print(f"✅ CLOB API OK | Price entries: {len(data)}")
        if data:
            print(f"   Sample: {data[0]}")
    except Exception as e:
        errors.append(f"CLOB API: {e}")
        print(f"❌ CLOB API failed: {e}")

    if config.POLYMARKET_API_KEY:
        print("\n📡 Testing authenticated endpoints (positions)...")
        try:
            session = requests.Session()
            session.headers.update({
                'Content-Type': 'application/json',
                'ApiKey': config.POLYMARKET_API_KEY,
                'Signature': config.POLYMARKET_SECRET_KEY or '',
            })
            resp = session.get(f"{config.CLOB_API_URL}/positions", timeout=15)
            if resp.ok:
                print(f"✅ Authenticated access OK | Positions: {len(resp.json())}")
            else:
                print(f"⚠️ Auth returned status {resp.status_code}")
        except Exception as e:
            errors.append(f"Auth: {e}")
            print(f"⚠️ Auth test failed: {e}")
    else:
        print("\n🔓 No API key set — skipping authenticated endpoints.")

    if errors:
        print(f"\n❌ {len(errors)} error(s) found:")
        for e in errors:
            print(f"   - {e}")
    else:
        print("\n✅ All Polymarket endpoints reachable!")


if __name__ == "__main__":
    test_connection()
