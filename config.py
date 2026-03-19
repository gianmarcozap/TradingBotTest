"""
config.py: Core configuration for Polymarket trading and data fetching.
"""
import os
from dotenv import load_dotenv

load_dotenv()

EXCHANGE_ID = 'polymarket'

POLYMARKET_API_KEY = os.getenv('POLYMARKET_API_KEY')
POLYMARKET_SECRET_KEY = os.getenv('POLYMARKET_SECRET_KEY')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')

CLOB_API_URL = 'https://clob.polymarket.com'
GAMMA_API_URL = 'https://gamma-api.polymarket.com'

PAPER_TRADING = True
MAX_POSITION_SIZE_USD = 10.0
DEFAULT_SL_PCT = 0.05
DEFAULT_TP_PCT = 0.10
MAX_CONSECUTIVE_ERRORS = 3

TIMEFRAME = '5m'
ACTIVE_MARKET_SLUG = None

DAYS_BACK = 30
FIDELITY = 1
TAG_ID = '21'
INCLUDE_OPEN_MARKETS = True
SLEEP_SEC = 0.7
MAX_RETRIES = 3
RETRY_BACKOFF = 2
