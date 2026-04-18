import okx.MarketData as MarketData
from datetime import datetime, timedelta
import pandas as pd
import time

def get_multi_day_candles(symbol, days=7, bar='1m'):
    """
    获取指定币种的多日分钟价格数据

    参数:
        symbol: 交易对，如 'BTC-USDT'
        days: 获取的天数
        bar: K线周期，如 '1m'(1分钟), '5m'(5分钟), '15m'(15分钟), '1H'(1小时)等

    返回:
        DataFrame: 包含时间、开盘价、最高价、最低价、收盘价、成交量等信息
    """

    # 创建 MarketData 客户端（无需 API key，公共数据）
    marketDataAPI = MarketData.MarketAPI(flag='0')  # flag='0'表示实盘

    # 计算时间范围
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)

    all_candles = []

    # OKX API 每次最多返回 100 条数据，需要分批获取
    current_time = end_time

    print(f"开始获取 {symbol} 的 {days} 天 {bar} K线数据...")

    while current_time > start_time:
        # 转换为毫秒时间戳
        after_timestamp = int(current_time.timestamp() * 1000)

        try:
            # 获取K线数据
            result = marketDataAPI.get_candlesticks(
                instId=symbol,
                bar=bar,
                after=str(after_timestamp),
                limit='100'
            )

            if result['code'] == '0' and result['data']:
                candles = result['data']
                all_candles.extend(candles)

                # 更新时间，继续获取更早的数据
                oldest_timestamp = int(candles[-1][0])
                current_time = datetime.fromtimestamp(oldest_timestamp / 1000)

                print(f"已获取 {len(all_candles)} 条数据，最早时间: {current_time}")

                # 避免请求过快
                time.sleep(0.2)
            else:
                print(f"获取数据失败: {result}")
                break

        except Exception as e:
            print(f"发生错误: {e}")
            break

    # 转换为 DataFrame
    if all_candles:
        df = pd.DataFrame(all_candles, columns=[
            'timestamp', 'open', 'high', 'low', 'close',
            'volume', 'volCcy', 'volCcyQuote', 'confirm'
        ])

        # 转换时间戳为可读日期
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')

        # 转换价格和成交量为数值类型
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 按时间排序
        df = df.sort_values('timestamp').reset_index(drop=True)

        # 过滤到指定时间范围
        df = df[df['timestamp'] >= start_time]

        print(f"\n成功获取 {len(df)} 条数据")
        print(f"时间范围: {df['timestamp'].min()} 至 {df['timestamp'].max()}")

        return df
    else:
        print("未获取到任何数据")
        return None


# 使用示例
if __name__ == "__main__":
    symbol = 'AIXBT-USDT'
    days = 7
    bar = '1m'  # 可选: '1m', '5m', '15m', '30m', '1H', '4H', '1D' 等

    df = get_multi_day_candles(symbol, days=days, bar=bar)

    if df is not None:
        # 显示前几行数据
        print("\n数据预览:")
        print(df.head(10))

        # 显示基本统计信息
        print("\n价格统计:")
        print(df[['open', 'high', 'low', 'close', 'volume']].describe())

        # 保存到 CSV 文件
        filename = f"{symbol.replace('-', '_')}_{days}days_{bar}.csv"
        df.to_csv(filename, index=False)
        print(f"\n数据已保存到: {filename}")