"""
ai_logger.py: Integrates Anthropic Claude API for AI analysis and logs trades.
"""
import anthropic
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def log_trade_decision(symbol, strategy_name, direction, price, current_hist, prev_hist):
    """
    Logs every trade decision locally with timestamp, market, strategy, direction, and MACD values.
    Sends details to Claude for sentiment analysis.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Format the log string
    log_msg = (
        f"[{timestamp}] 🎯 TRADE DECISION\n"
        f"   Market:   {symbol}\n"
        f"   Strategy: {strategy_name}\n"
        f"   Action:   {direction.upper()}\n"
        f"   Price:    ${price:,.2f}\n"
        f"   MACD:     Hist {current_hist:.4f} (Prev: {prev_hist:.4f})\n"
        f"{'-'*40}"
    )
    
    print(log_msg)
    
    # Write to local file
    log_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trade_logs.txt")
    with open(log_file, "a") as f:
        f.write(log_msg + "\n")
        
    # AI Integration Rule: Analyze the trade using Claude
    if config.ANTHROPIC_API_KEY and config.ANTHROPIC_API_KEY != 'your_anthropic_api_key_here':
        try:
            print("🧠 Requesting AI Analysis from Claude...")
            client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
            
            prompt = (
                f"You are a quant trading assistant. Analyze this execution:\n"
                f"Action: {direction.upper()} on {symbol} at ${price}.\n"
                f"Strategy: {strategy_name} (MACD Histogram)\n"
                f"MACD Histogram changed from {prev_hist:.4f} to {current_hist:.4f}.\n"
                f"Is this a strong signal based on MACD momentum? Reply in 1 concise sentence with emojis."
            )
            
            response = client.messages.create(
                model="claude-sonnet-4-20250514", # As specified in requirements
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}]
            )
            
            ai_text = response.content[0].text
            print(f"🤖 Claude Insights: {ai_text}\n")
            
            # Log AI response as well
            with open(log_file, "a") as f:
                f.write(f"   AI: {ai_text}\n{'-'*40}\n")
                
        except Exception as e:
            print(f"⚠️ Could not reach Claude AI: {e}\n")
