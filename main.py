"""
main.py: Orchestrator entry point for the trading bot.
"""
import config
import argparse
from backtest.run_backtest import main as run_backtests
from backtest.optimize_strategies import optimize_strategy
from bots.macd_bot import run_bot

def main():
    """Main execution block."""
    print("🚀 Starting Moon Dev Style Trading Bot Orchestrator...")
    print(f"🛡️ Paper Trading Mode: {'🟢 ON' if config.PAPER_TRADING else '🔴 OFF (LIVE)'}")
    print("="*50)
    
    parser = argparse.ArgumentParser(description="Algorithmic Trading Bot Orchestrator")
    parser.add_argument(
        '--mode', 
        choices=['backtest', 'optimize', 'live'], 
        default='backtest', 
        help="Choose what mode to run: backtest (default), optimize, or live"
    )
    
    args = parser.parse_args()
    
    if args.mode == 'backtest':
        print("📊 Mode Selected: Backtesting")
        run_backtests()
    elif args.mode == 'optimize':
        print("⚙️ Mode Selected: Parameter Optimization")
        optimize_strategy()
    elif args.mode == 'live':
        print("🤖 Mode Selected: Live Trading Execution")
        run_bot()

if __name__ == "__main__":
    main()
