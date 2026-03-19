"""
run_backtest.py: Runs MACD strategies on Polymarket raw price data using VectorBT.
Generates interactive Plotly charts.
"""
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from strategies.macd_strategies import strategy1_signals, strategy2_signals, strategy3_signals

try:
    import vectorbt as vbt
except ImportError:
    print("❌ VectorBT no instalado. Ejecuta: pip install vectorbt")
    sys.exit(1)

INITIAL_CASH = 10_000.0
COMMISSION = 0.0
PLOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_polymarket_data() -> pd.DataFrame:
    """Carga raw_prices.parquet de Polymarket y preprocesa para backtesting."""
    filepath = os.path.join(DATA_DIR, 'data', 'raw_prices.parquet')

    if not os.path.exists(filepath):
        print(f"❌ Archivo no encontrado: {filepath}")
        print("💡 Ejecuta primero: python data/fetch_data.py")
        return pd.DataFrame()

    df = pd.read_parquet(filepath)

    if df.empty:
        print("❌ raw_prices.parquet está vacío.")
        return pd.DataFrame()

    df = df.copy()

    if df['timestamp'].dt.tz is not None:
        df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"✅ Data cargada: {len(df)} puntos | {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"📊 Unique markets: {df['slug'].nunique()} | Slugs: {list(df['slug'].unique()[:3])}...")

    return df


def resample_for_backtest(df: pd.DataFrame, freq: str = '5T') -> pd.DataFrame:
    """
    Resamplea datos crudos a OHLCV agregados por timeframe.
    Cada barra = {open, high, low, close, volume_synthetic}.
    """
    if df.empty:
        return pd.DataFrame()

    df = df.set_index('timestamp')

    resampled = pd.DataFrame()
    resampled['close'] = df['price'].resample(freq).last()
    resampled['open'] = df['price'].resample(freq).first()
    resampled['high'] = df['price'].resample(freq).max()
    resampled['low'] = df['price'].resample(freq).min()
    resampled['volume'] = df['price'].resample(freq).count()

    resampled = resampled.dropna()
    resampled.index = resampled.index.tz_localize(None) if resampled.index.tz else resampled.index

    print(f"📊 Resampleado a {freq}: {len(resampled)} barras | {resampled.index[0]} → {resampled.index[-1]}")

    return resampled


def safe_filename(name: str) -> str:
    """Convierte nombre a filename seguro para Windows."""
    replacements = {
        '>': '_gt_',
        '<': '_lt_',
        ':': '_',
        '"': '_',
        '/': '_',
        '\\': '_',
        '|': '_',
        '?': '_',
        '*': '_',
        '(': '_',
        ')': '_',
        ' ': '_',
    }
    safe = name
    for old, new in replacements.items():
        safe = safe.replace(old, new)
    safe = '__'.join(safe.split('_')) 
    return safe.lower()


def run_strategy(df: pd.DataFrame, entries: pd.Series, exits: pd.Series, name: str):
    """Ejecuta backtest con VectorBT y genera gráfico HTML."""
    if entries.sum() == 0:
        print(f"\n⚠️ {name}: Sin señales de entrada. Saltando.")
        return None

    print(f"\n{'='*60}")
    print(f"🚀 {name}")
    print(f"{'='*60}")
    print(f"📊 Entradas: {entries.sum()} | Salidas: {exits.sum()}")

    portfolio = vbt.Portfolio.from_signals(
        close=df['close'],
        entries=entries,
        exits=exits,
        init_cash=INITIAL_CASH,
        fees=COMMISSION,
        freq='1T',
    )

    stats = portfolio.stats()

    print(f"\n💰 Capital inicial:     ${INITIAL_CASH:,.2f}")
    print(f"💵 Capital final:       ${stats.get('End Value', 0):,.2f}")
    print(f"📈 Retorno total:       {stats.get('Total Return [%]', 0):.2f}%")
    print(f"🏆 Win Rate:            {stats.get('Win Rate [%]', 0):.2f}%")
    print(f"📉 Max Drawdown:        {stats.get('Max Drawdown [%]', 0):.2f}%")
    print(f"🔁 Total trades:        {stats.get('Total Trades', 0)}")
    print(f"⚡ Sharpe Ratio:        {stats.get('Sharpe Ratio', 0):.3f}")
    print(f"📊 Sortino Ratio:       {stats.get('Sortino Ratio', 0):.3f}")
    print(f"🎯 Expectancy:          ${stats.get('Expectancy', 0):.4f}")

    safe_name = safe_filename(name)
    plot_path = os.path.join(PLOT_DIR, f"backtest_{safe_name}.html")

    try:
        fig = portfolio.plot()
        fig.write_html(plot_path)
        print(f"\n📊 Gráfico: {plot_path}")
    except Exception as e:
        print(f"⚠️ No se pudo generar gráfico: {e}")

    return stats


def main():
    """Ejecuta los 3 backtests con datos de Polymarket."""
    print("📥 Cargando datos de Polymarket...")
    raw = load_polymarket_data()

    if raw.empty:
        return

    df = resample_for_backtest(raw, freq='1T')

    if df.empty:
        print("❌ No hay suficientes datos para resamplear.")
        return

    close = df['close']

    print("\n" + "="*60)
    print("📌 DATOS DEL BACKTEST")
    print("="*60)
    print(f"⏱️  Timeframe: 1 minuto (resampleado de raw_prices.parquet)")
    print(f"📊 Puntos originales: {len(raw)} | Barras resampleadas: {len(df)}")
    print(f"💰 Capital: ${INITIAL_CASH:,.2f} | Commission: {COMMISSION*100:.1f}%")
    print(f"📅 Rango: {df.index[0]} → {df.index[-1]}")
    print("="*60)

    e1, x1 = strategy1_signals(close)
    run_strategy(df, e1, x1, "Strategy_1_MACD_3_15_3_Histogram_crossover")

    e2, x2 = strategy2_signals(close)
    run_strategy(df, e2, x2, "Strategy_2_MACD_4_16_3_Line_vs_Signal")

    e3, x3 = strategy3_signals(close)
    run_strategy(df, e3, x3, "Strategy_3_MACD_6_20_5_Histogram_threshold")

    print("\n✅ Backtest completo!")


if __name__ == "__main__":
    main()
