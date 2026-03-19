"""
optimize_strategies.py: Optimización de parámetros MACD con VectorBT usando datos de Polymarket.
Hace grid search vectorizado y genera heatmap de resultados.
"""
import pandas as pd
import numpy as np
import os
import sys
import itertools

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from strategies.macd_strategies import get_macd
from backtest.run_backtest import load_polymarket_data, resample_for_backtest, INITIAL_CASH, COMMISSION, PLOT_DIR

try:
    import vectorbt as vbt
except ImportError:
    print("❌ VectorBT no instalado. Ejecuta: pip install vectorbt")
    sys.exit(1)

FAST_RANGE = range(2, 9, 1)
SLOW_RANGE = range(10, 26, 2)
SIGNAL_RANGE = range(2, 8, 1)


def optimize_strategy():
    """
    Prueba todas las combinaciones de parámetros MACD y rankea por Sharpe Ratio.
    Imprime el Top 5 y guarda el heatmap completo en CSV.
    """
    print("📥 Cargando datos de Polymarket para optimización...")
    raw = load_polymarket_data()
    if raw.empty:
        return

    df = resample_for_backtest(raw, freq='1T')
    if df.empty:
        return

    close = df['close']

    combos = list(itertools.product(FAST_RANGE, SLOW_RANGE, SIGNAL_RANGE))
    combos = [(f, s, sig) for f, s, sig in combos if f < s]
    total = len(combos)

    print(f"⚙️ Probando {total} combinaciones MACD...")
    print("⏳ Esto puede tardar unos minutos...\n")

    results = []
    for i, (fast, slow, signal) in enumerate(combos):
        if i % 30 == 0:
            print(f"🔄 Progreso: {i}/{total} ({100*i//total}%)")

        try:
            _, hist, _ = get_macd(close, fast, slow, signal)

            entries = ((hist > 0) & (hist.shift(1) <= 0)).fillna(False)
            exits = ((hist < 0) & (hist.shift(1) >= 0)).fillna(False)

            if entries.sum() < 5:
                continue

            portfolio = vbt.Portfolio.from_signals(
                close=close,
                entries=entries,
                exits=exits,
                init_cash=INITIAL_CASH,
                fees=COMMISSION,
                freq='1T',
            )

            stats = portfolio.stats()
            ret = stats.get('Total Return [%]', 0) or 0
            sharpe = stats.get('Sharpe Ratio', 0) or 0
            sortino = stats.get('Sortino Ratio', 0) or 0
            dd = stats.get('Max Drawdown [%]', 0) or 0

            results.append({
                'fast': fast,
                'slow': slow,
                'signal': signal,
                'return_pct': round(float(ret), 2),
                'win_rate': round(float(stats.get('Win Rate [%]', 0) or 0), 2),
                'sharpe': round(float(sharpe), 3),
                'sortino': round(float(sortino), 3),
                'max_drawdown': round(float(dd), 2),
                'total_trades': int(stats.get('Total Trades', 0) or 0),
                'expectancy': round(float(stats.get('Expectancy', 0) or 0), 4),
            })

        except Exception:
            continue

    if not results:
        print("❌ No se obtuvieron resultados.")
        return

    results_df = pd.DataFrame(results).sort_values('sharpe', ascending=False)

    print("\n" + "="*60)
    print("🏆 TOP 5 COMBINACIONES POR SHARPE RATIO")
    print("="*60)

    for idx, (_, row) in enumerate(results_df.head(5).iterrows()):
        print(
            f"\n#{idx+1} | MACD({row['fast']}/{row['slow']}/{row['signal']})"
            f"\n   Retorno:    {row['return_pct']}%"
            f"\n   Win Rate:   {row['win_rate']}%"
            f"\n   Sharpe:     {row['sharpe']}"
            f"\n   Drawdown:   {row['max_drawdown']}%"
            f"\n   Trades:     {row['total_trades']}"
        )

    heatmap_path = os.path.join(PLOT_DIR, "optimization_heatmap.csv")
    results_df.to_csv(heatmap_path, index=False)
    print(f"\n📊 Heatmap guardado: {heatmap_path}")

    best = results_df.iloc[0]
    print(f"\n🥇 MEJOR: MACD({best['fast']}/{best['slow']}/{best['signal']})")
    print(f"   Sharpe: {best['sharpe']} | Return: {best['return_pct']}% | Trades: {best['total_trades']}")


if __name__ == "__main__":
    optimize_strategy()
