"""Download hourly OHLCV candles for Bybit USDT perpetuals (public API, no key needed).

Incremental: re-reads the existing CSV and only fetches newer candles. Output: data/raw/<SYMBOL><interval>.csv
"""
import asyncio
import aiohttp
import pandas as pd
from datetime import datetime, timedelta
import ssl
import certifi
import os

async def fetch_data(session, symbol, interval, start_timestamp, end_timestamp, ssl_context, retries=3):
    url = 'https://api.bybit.com/v5/market/kline'
    params = {
        'category': 'linear',
        'symbol': symbol,
        'interval': interval,
        'start': start_timestamp,
        'end': end_timestamp,
        'limit': 1000
    }

    for attempt in range(1, retries + 1):
        try:
            async with session.get(url, params=params, ssl=ssl_context) as response:
                if response.status != 200:
                    print(f"HTTP error {response.status} on attempt {attempt}")
                    await asyncio.sleep(2 * attempt)
                    continue
                data = await response.json()
                if data.get('retCode') == 0:
                    return data.get('result', {}).get('list', [])
                else:
                    print(f"API error: {data.get('retMsg', 'Unknown error')}")
        except Exception as e:
            print(f"Exception: {e}")
        await asyncio.sleep(2 * attempt)
    return []

async def fetch_kline(symbol, interval='5', start_time=None):
    end_time = datetime.now()
    if start_time is None:
        start_time = datetime(2017, 1, 1)

    interval_minutes = int(interval)
    chunk_hours = (1000 * interval_minutes) // 60 - 1

    ssl_context = ssl.create_default_context(cafile=certifi.where())
    semaphore = asyncio.Semaphore(10)

    time_chunks = []
    current_time = start_time
    while current_time < end_time:
        next_time = min(current_time + timedelta(hours=chunk_hours), end_time)
        time_chunks.append((int(current_time.timestamp() * 1000), int(next_time.timestamp() * 1000)))
        current_time = next_time

    all_data = []
    async with aiohttp.ClientSession() as session:
        async def sem_fetch(start, end):
            async with semaphore:
                return await fetch_data(session, symbol, interval, start, end, ssl_context)

        tasks = [sem_fetch(start, end) for start, end in time_chunks]
        results = await asyncio.gather(*tasks)

    for r in results:
        if r:
            all_data.extend(r)

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data, columns=['start_time', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
    df['start_time'] = pd.to_numeric(df['start_time'], errors='coerce').astype('int64')
    return df.sort_values(by='start_time').reset_index(drop=True)

async def fetch_and_update(symbols, interval='5', output_path='./', buffer_candles=5):
    interval_minutes = int(interval)
    buffer_delta = timedelta(minutes=interval_minutes * buffer_candles)

    for symbol in symbols:
        print(f"\n▶ Fetching data for {symbol}...")
        file_path = os.path.join(output_path, f"{symbol}{interval}.csv")

        # Determine fetch start time
        if os.path.exists(file_path):
            df_existing = pd.read_csv(file_path)
            df_existing['start_time'] = pd.to_numeric(df_existing['start_time'], errors='coerce').astype('Int64')
            df_existing = df_existing.dropna(subset=['start_time'])
            df_existing = df_existing.sort_values(by='start_time').reset_index(drop=True)

            if df_existing.empty:
                start_time = datetime(2017, 1, 1)
            else:
                latest_ts = int(df_existing['start_time'].iloc[-1])
                start_time = datetime.fromtimestamp(latest_ts / 1000.0) - buffer_delta
                # Drop the last N candles
                df_existing = df_existing.iloc[:-buffer_candles].reset_index(drop=True)
        else:
            df_existing = pd.DataFrame()
            start_time = datetime(2017, 1, 1)

        df_new = await fetch_kline(symbol, interval, start_time=start_time)
        if df_new.empty:
            print(f"⚠ No new data for {symbol}.")
            continue

        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined = df_combined.dropna(subset=['start_time']).copy()
        df_combined['start_time'] = df_combined['start_time'].astype('int64')
        df_combined = df_combined.drop_duplicates(subset=['start_time'])
        df_combined = df_combined.sort_values(by='start_time').reset_index(drop=True)

        df_combined.to_csv(file_path, index=False)
        print(f"✅ Saved {len(df_combined)} rows to {file_path}")
        await asyncio.sleep(1)  # Rate limit delay

if __name__ == "__main__":
    symbols = [
        'ADAUSDT', 'BNBUSDT', 'BTCUSDT', 'DASHUSDT', 'DOGEUSDT',
        'ETHUSDT', 'NEOUSDT', 'SOLUSDT', 'TRXUSDT', 'XMRUSDT', 
        'XRPUSDT', 'TONUSDT', 'SYNUSDT'
    ]
    interval = '60'
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw')
    os.makedirs(output_path, exist_ok=True)
    asyncio.run(fetch_and_update(symbols, interval, output_path))
