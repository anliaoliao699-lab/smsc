import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 1. 数据加载
def load_data(file_path):
    """
    加载时间序列欺诈数据
    """
    print("正在加载数据...")
    df = pd.read_csv(file_path)
    print(f"数据加载完成，共 {df.shape[0]} 行，{df.shape[1]} 列")
    return df

# 2. 时间戳处理
def process_timestamp(df, timestamp_col):
    """
    处理时间戳列：确保格式正确、排序并设置为索引
    """
    print("正在处理时间戳...")
    if pd.api.types.is_numeric_dtype(df[timestamp_col]):
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], unit='s')
    else:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
    nat_count = df[timestamp_col].isna().sum()
    if nat_count > 0:
        print(f"警告：{nat_count}个时间戳无法转换，将被删除")
        df = df.dropna(subset=[timestamp_col])
    df = df.sort_values(by=timestamp_col)
    df = df.set_index(timestamp_col)
    time_diff = df.index.to_series().diff().value_counts()
    if len(time_diff) > 1:
        print("警告：时间戳间隔不一致，可能需要进行重采样")
        print(f"时间间隔统计：\n{time_diff.head()}")
    return df

# 3. 缺失值处理
def handle_missing_values(df, target_cols=None):
    """
    处理缺失值：检测并填充缺失数据
    """
    print("正在处理缺失值...")
    if target_cols is None:
        target_cols = df.columns
    missing_report = df[target_cols].isna().sum()
    missing_percent = (missing_report / len(df)) * 100
    missing_data = pd.DataFrame({
        '缺失值数量': missing_report,
        '缺失比例(%)': missing_percent
    })
    missing_data = missing_data[missing_data['缺失值数量'] > 0].sort_values('缺失比例(%)', ascending=False)
    for col in target_cols:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].interpolate(method='linear')
                df[col] = df[col].fillna(method='bfill').fillna(method='ffill')
                print(f"列 '{col}' 的 {missing_count} 个缺失值已使用线性插值处理")
            else:
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
                print(f"列 '{col}' 的 {missing_count} 个缺失值已使用前向/后向填充处理")
    remaining_missing = df[target_cols].isna().sum().sum()
    if remaining_missing > 0:
        print(f"警告：填充后仍有 {remaining_missing} 个缺失值")
    return df, missing_data

# 4. 异常值检测与处理
def detect_and_handle_outliers(df, numeric_cols=None, method='zscore', threshold=3.0):
    """
    检测并处理异常值
    """
    print("正在检测异常值...")
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    outlier_report = {}
    for col in numeric_cols:
        if method == 'zscore':
            z_scores = np.abs(stats.zscore(df[col].dropna()))
            outliers_mask = z_scores > threshold
            outliers_count = outliers_mask.sum()
            if outliers_count > 0:
                outlier_report[col] = {
                    '异常值数量': outliers_count,
                    '异常值比例(%)': (outliers_count / len(df[col].dropna())) * 100,
                    '异常值索引': df[col].dropna().index[outliers_mask]
                }
                df[col] = df[col].copy()
                outlier_indices = outlier_report[col]['异常值索引']
                window_size = min(30, len(df) // 10)
                for idx in outlier_indices:
                    pos = df.index.get_loc(idx)
                    start = max(0, pos - window_size // 2)
                    end = min(len(df), pos + window_size // 2)
                    # 使用 pd.concat 替代 append
                    window_values = pd.concat([df[col].iloc[start:pos], df[col].iloc[pos+1:end]])
                    df.loc[idx, col] = window_values.median()
                print(f"列 '{col}' 中检测到 {outliers_count} 个异常值，已使用窗口中位数替换")
        elif method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outliers_count = outliers_mask.sum()
            if outliers_count > 0:
                outlier_report[col] = {
                    '异常值数量': outliers_count,
                    '异常值比例(%)': (outliers_count / len(df)) * 100,
                    '异常值索引': df.index[outliers_mask]
                }
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
                print(f"列 '{col}' 中检测到 {outliers_count} 个异常值，已截断至IQR边界")
    outlier_summary = pd.DataFrame({
        '异常值数量': [report['异常值数量'] for col, report in outlier_report.items()],
        '异常值比例(%)': [report['异常值比例(%)'] for col, report in outlier_report.items()]
    }, index=outlier_report.keys())
    return df, outlier_summary

# 5. 季节性和趋势分析
def analyze_seasonality_trend(df, target_col, period=None):
    """
    分析时间序列的季节性和趋势
    """
    print(f"正在分析 '{target_col}' 的季节性和趋势...")
    if not df.index.is_monotonic_increasing:
        print("警告：时间序列索引不是单调递增的，将进行排序")
        df = df.sort_index()
    if period is None:
        if isinstance(df.index, pd.DatetimeIndex):
            inferred_freq = pd.infer_freq(df.index)
            if inferred_freq:
                if 'D' in inferred_freq:
                    period = 7
                elif 'H' in inferred_freq:
                    period = 24
                elif 'T' in inferred_freq or 'min' in inferred_freq:
                    period = 60
                else:
                    period = 12
            else:
                period = 12
        else:
            period = 12
    try:
        result = seasonal_decompose(df[target_col], model='additive', period=period)
        plt.figure(figsize=(12, 10))
        plt.subplot(411)
        plt.plot(df[target_col], label='原始数据')
        plt.legend(loc='best')
        plt.title(f"{target_col} - 原始时间序列")
        plt.subplot(412)
        plt.plot(result.trend, label='趋势')
        plt.legend(loc='best')
        plt.title("趋势")
        plt.subplot(413)
        plt.plot(result.seasonal, label='季节性')
        plt.legend(loc='best')
        plt.title("季节性")
        plt.subplot(414)
        plt.plot(result.resid, label='残差')
        plt.legend(loc='best')
        plt.title("残差")
        plt.tight_layout()
        adf_result = adfuller(df[target_col].dropna())
        adf_summary = pd.Series({
            'ADF统计量': adf_result[0],
            'p值': adf_result[1],
            '滞后阶数': adf_result[2],
            '观测值数量': adf_result[3],
            '是否平稳': adf_result[1] < 0.05
        })
        print(f"ADF检验结果：\n{adf_summary}")
        if adf_result[1] > 0.05:
            print("警告：时间序列不平稳，可能需要差分处理")
        return result, adf_summary
    except Exception as e:
        print(f"季节性分解失败：{e}")
        return None, None

# 6. 数据标准化/归一化
def normalize_data(df, numeric_cols=None, method='standard'):
    """
    对数值特征进行标准化或归一化
    """
    print("正在进行数据标准化...")
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    df_normalized = df.copy()
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("不支持的标准化方法。请使用'standard'或'minmax'")
    df_normalized[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df_normalized, scaler

# 7. 特征工程
def create_time_features(df):
    """
    从时间戳创建时间特征
    """
    print("正在创建时间特征...")
    if not isinstance(df.index, pd.DatetimeIndex):
        print("警告：索引不是DatetimeIndex类型，无法创建时间特征")
        return df
    df_features = df.copy()
    df_features['hour'] = df_features.index.hour
    df_features['day'] = df_features.index.day
    df_features['weekday'] = df_features.index.weekday
    df_features['month'] = df_features.index.month
    df_features['year'] = df_features.index.year
    df_features['quarter'] = df_features.index.quarter
    df_features['hour_sin'] = np.sin(2 * np.pi * df_features.index.hour / 24)
    df_features['hour_cos'] = np.cos(2 * np.pi * df_features.index.hour / 24)
    df_features['day_sin'] = np.sin(2 * np.pi * df_features.index.day / 31)
    df_features['day_cos'] = np.cos(2 * np.pi * df_features.index.day / 31)
    df_features['month_sin'] = np.sin(2 * np.pi * df_features.index.month / 12)
    df_features['month_cos'] = np.cos(2 * np.pi * df_features.index.month / 12)
    df_features['weekday_sin'] = np.sin(2 * np.pi * df_features.index.weekday / 7)
    df_features['weekday_cos'] = np.cos(2 * np.pi * df_features.index.weekday / 7)
    df_features['is_weekend'] = df_features.index.weekday >= 5
    df_features['is_business_hour'] = (df_features.index.hour >= 9) & (df_features.index.hour < 18)
    df_features['is_month_start'] = df_features.index.is_month_start
    df_features['is_month_end'] = df_features.index.is_month_end
    df_features['is_quarter_start'] = df_features.index.is_quarter_start
    df_features['is_quarter_end'] = df_features.index.is_quarter_end
    df_features['is_year_start'] = df_features.index.is_year_start
    df_features['is_year_end'] = df_features.index.is_year_end
    return df_features

def create_lag_features(df, target_cols, lag_periods=[1, 7, 30]):
    """
    创建滞后特征
    """
    print("正在创建滞后特征...")
    df_features = df.copy()
    for col in target_cols:
        for lag in lag_periods:
            df_features[f'{col}_lag_{lag}'] = df_features[col].shift(lag)
    return df_features

def create_rolling_features(df, target_cols, windows=[7, 14, 30], functions=['mean', 'std', 'min', 'max']):
    """
    创建滚动窗口特征
    """
    print("正在创建滚动窗口特征...")
    df_features = df.copy()
    for col in target_cols:
        for window in windows:
            for func in functions:
                if func == 'mean':
                    df_features[f'{col}_roll_{window}_{func}'] = df_features[col].rolling(window=window).mean()
                elif func == 'std':
                    df_features[f'{col}_roll_{window}_{func}'] = df_features[col].rolling(window=window).std()
                elif func == 'min':
                    df_features[f'{col}_roll_{window}_{func}'] = df_features[col].rolling(window=window).min()
                elif func == 'max':
                    df_features[f'{col}_roll_{window}_{func}'] = df_features[col].rolling(window=window).max()
    return df_features

def create_ewm_features(df, target_cols, spans=[7, 14, 30]):
    """
    创建指数加权移动平均特征
    """
    print("正在创建指数加权移动平均特征...")
    df_features = df.copy()
    for col in target_cols:
        for span in spans:
            df_features[f'{col}_ewm_{span}'] = df_features[col].ewm(span=span).mean()
    return df_features

def create_diff_features(df, target_cols, periods=[1, 7]):
    """
    创建差分特征
    """
    print("正在创建差分特征...")
    df_features = df.copy()
    for col in target_cols:
        for period in periods:
            df_features[f'{col}_diff_{period}'] = df_features[col].diff(period)
    return df_features

def create_pct_change_features(df, target_cols, periods=[1, 7]):
    """
    创建百分比变化特征
    """
    print("正在创建百分比变化特征...")
    df_features = df.copy()
    for col in target_cols:
        for period in periods:
            df_features[f'{col}_pct_{period}'] = df_features[col].pct_change(period)
    return df_features

def create_anomaly_pattern_features(df, target_cols):
    """
    创建异常模式相关特征
    """
    print("正在创建异常模式特征...")
    df_features = df.copy()
    for col in target_cols:
        df_features[f'{col}_zscore'] = (df_features[col] - df_features[col].mean()) / df_features[col].std()
        df_features[f'{col}_is_anomaly'] = df_features[f'{col}_zscore'].abs() > 3
        df_features[f'{col}_spike'] = df_features[col].diff().abs()
        def detect_consecutive_anomalies(series, window=3, threshold=3):
            z_scores = (series - series.rolling(window=window*2).mean()) / series.rolling(window=window*2).std()
            z_scores = z_scores.fillna(0)
            consecutive_anomalies = pd.Series(0, index=series.index)
            anomaly_mask = z_scores.abs() > threshold
            for i in range(len(series) - window + 1):
                if anomaly_mask.iloc[i:i+window].all():
                    consecutive_anomalies.iloc[i:i+window] = 1
            return consecutive_anomalies
        df_features[f'{col}_consecutive_anomaly'] = detect_consecutive_anomalies(df_features[col])
    return df_features

# 数据清理主函数
def preprocess_time_series_data(file_path, timestamp_col, target_col, categorical_cols=None, numerical_cols=None):
    """
    时间序列数据的完整预处理流程（包含分类元数据保留）
    """
    # 1. 加载数据
    df = load_data(file_path)

    # 2. 明确保留的元数据字段（如未指定）
    if categorical_cols is None:
        categorical_cols = ['location', 'device_used', 'payment_channel']
        categorical_cols = [col for col in categorical_cols if col in df.columns]

    # 3. 保留关键列
    keep_cols = [timestamp_col, target_col] + categorical_cols
    df = df[keep_cols]

    # 4. 时间戳处理
    df = process_timestamp(df, timestamp_col)

    # 5. 缺失值处理
    df, missing_report = handle_missing_values(df)

    # 6. 异常值处理（只针对数值列）
    if numerical_cols is None:
        numerical_cols = [target_col]
    df, outlier_report = detect_and_handle_outliers(df, numeric_cols=numerical_cols)

    # 7. 特征工程
    df_features = create_time_features(df)
    df_features = create_lag_features(df_features, [target_col])
    df_features = create_rolling_features(df_features, [target_col])
    df_features = create_ewm_features(df_features, [target_col])
    df_features = create_diff_features(df_features, [target_col])
    df_features = create_pct_change_features(df_features, [target_col])
    df_features = create_anomaly_pattern_features(df_features, [target_col])

    # 8. 标准化数值特征
    df_features_numeric = df_features.select_dtypes(include=['number']).columns.tolist()
    df_normalized, scaler = normalize_data(df_features, numeric_cols=df_features_numeric, method='standard')

    # 9. 合并分类变量（保持原始形式）
    for col in categorical_cols:
        if col in df.columns:
            df_normalized[col] = df[col].astype(str)

    return df_normalized

# 主调用
if __name__ == "__main__":
    # 执行清理流程，保留元数据字段
    cleaned_data = preprocess_time_series_data(
        'C:/Users/24191/Desktop/smsc/financial_fraud_detection_dataset.csv',
        timestamp_col='timestamp',
        target_col='amount',
        categorical_cols=['location', 'device_used', 'payment_channel']
    )
    # 保存结果
    cleaned_data.to_csv('C:/Users/24191/Desktop/smsc/cleaned_data.csv', index=False)
    print("✅ 清理后的数据已保存到 cleaned_data.csv，包含元数据字段 location, device_used, payment_channel")
