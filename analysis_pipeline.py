"""
数据分析与可视化流水线 - 修复版
修复了以下问题：
1. 多数据源加载失败
2. 缺失值处理逻辑错误
3. 自定义聚合函数计算错误
4. 时间序列处理失败
5. 异常值检测和处理
6. 复杂可视化图表生成失败
7. 性能问题
8. 错误处理不完善
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from typing import List, Dict, Tuple, Optional, Union
import gc

warnings.filterwarnings('ignore')


def load_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    加载单个CSV文件
    
    Args:
        file_path: CSV文件路径
        
    Returns:
        DataFrame或None（如果加载失败）
    """
    try:
        if not os.path.exists(file_path):
            print(f"Error: File {file_path} does not exist")
            return None
        
        if not file_path.endswith('.csv'):
            print(f"Error: File {file_path} is not a CSV file")
            return None
        
        df = pd.read_csv(file_path)
        
        if df.empty:
            print(f"Warning: File {file_path} is empty")
            return None
        
        print(f"Successfully loaded {file_path}: {len(df)} rows, {len(df.columns)} columns")
        return df
        
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
        return None


def merge_data_sources(file_paths: List[str]) -> Optional[pd.DataFrame]:
    """
    从多个CSV文件加载并合并数据
    
    修复：使用 axis=0 纵向拼接，而不是 axis=1
    
    Args:
        file_paths: CSV文件路径列表
        
    Returns:
        合并后的DataFrame或None
    """
    try:
        if not file_paths:
            print("Error: No file paths provided")
            return None
        
        dataframes = []
        for path in file_paths:
            df = load_data(path)
            if df is not None:
                dataframes.append(df)
        
        if not dataframes:
            print("Error: No valid dataframes to merge")
            return None
        
        # 修复：使用 axis=0 纵向拼接（按行），而不是 axis=1
        merged_df = pd.concat(dataframes, axis=0, ignore_index=True)
        
        print(f"Successfully merged {len(dataframes)} data sources: {len(merged_df)} total rows")
        return merged_df
        
    except Exception as e:
        print(f"Error merging data sources: {str(e)}")
        return None


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗数据，处理缺失值
    
    修复：不同列使用不同的缺失值处理策略
    - 数值列（age, income, spending_score）：使用中位数填充
    - 类别列（region）：使用众数填充
    - 日期列：转换为datetime类型
    
    Args:
        df: 输入DataFrame
        
    Returns:
        清洗后的DataFrame
    """
    if df is None or df.empty:
        return df
    
    df_cleaned = df.copy()
    
    # 定义列的处理策略
    numeric_columns = ['age', 'income', 'spending_score']
    categorical_columns = ['region']
    date_columns = ['purchase_date']
    
    # 处理数值列：使用中位数填充
    for col in numeric_columns:
        if col in df_cleaned.columns:
            missing_count = df_cleaned[col].isna().sum()
            if missing_count > 0:
                median_value = df_cleaned[col].median()
                df_cleaned[col] = df_cleaned[col].fillna(median_value)
                print(f"Filled {missing_count} missing values in {col} with median: {median_value}")
    
    # 处理类别列：使用众数填充
    for col in categorical_columns:
        if col in df_cleaned.columns:
            missing_count = df_cleaned[col].isna().sum()
            if missing_count > 0:
                mode_value = df_cleaned[col].mode()
                if len(mode_value) > 0:
                    df_cleaned[col] = df_cleaned[col].fillna(mode_value[0])
                    print(f"Filled {missing_count} missing values in {col} with mode: {mode_value[0]}")
    
    # 处理日期列：转换为datetime
    for col in date_columns:
        if col in df_cleaned.columns:
            df_cleaned[col] = pd.to_datetime(df_cleaned[col], errors='coerce')
    
    return df_cleaned


def detect_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> Tuple[pd.DataFrame, int]:
    """
    检测并处理异常值
    
    修复：正确处理NaN值，使用IQR方法
    
    Args:
        df: 输入DataFrame
        column: 要检测的列名
        method: 检测方法，默认'iqr'
        
    Returns:
        (清洗后的DataFrame, 异常值数量)
    """
    if df is None or df.empty:
        return df, 0
    
    if column not in df.columns:
        print(f"Warning: Column {column} not found in dataframe")
        return df, 0
    
    df_cleaned = df.copy()
    
    # 获取非NaN值进行计算
    valid_data = df_cleaned[column].dropna()
    
    if len(valid_data) == 0:
        return df_cleaned, 0
    
    try:
        if method == 'iqr':
            # 计算IQR
            Q1 = valid_data.quantile(0.25)
            Q3 = valid_data.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 标记异常值（不包括NaN）
            outlier_mask = (df_cleaned[column] < lower_bound) | (df_cleaned[column] > upper_bound)
            outlier_count = outlier_mask.sum()
            
            # 移除异常值
            df_cleaned = df_cleaned[~outlier_mask]
            
            print(f"Detected and removed {outlier_count} outliers in {column}")
            return df_cleaned, int(outlier_count)
        
        else:
            print(f"Warning: Unknown outlier detection method: {method}")
            return df_cleaned, 0
            
    except Exception as e:
        print(f"Error in outlier detection: {str(e)}")
        return df_cleaned, 0


def calculate_weighted_average(df: pd.DataFrame, value_col: str, weight_col: str) -> float:
    """
    计算加权平均值
    
    修复：正确处理加权平均计算
    
    Args:
        df: 输入DataFrame
        value_col: 值列名
        weight_col: 权重列名
        
    Returns:
        加权平均值
    """
    if df is None or df.empty:
        return 0.0
    
    if value_col not in df.columns or weight_col not in df.columns:
        print(f"Warning: Required columns not found")
        return 0.0
    
    # 移除NaN值
    valid_data = df[[value_col, weight_col]].dropna()
    
    if len(valid_data) == 0:
        return 0.0
    
    values = valid_data[value_col]
    weights = valid_data[weight_col]
    
    # 确保数值类型
    values = pd.to_numeric(values, errors='coerce')
    weights = pd.to_numeric(weights, errors='coerce')
    
    # 再次移除可能产生的NaN
    mask = ~(np.isnan(values) | np.isnan(weights))
    values = values[mask]
    weights = weights[mask]
    
    if len(values) == 0 or weights.sum() == 0:
        return 0.0
    
    # 正确计算加权平均
    weighted_avg = (values * weights).sum() / weights.sum()
    
    return float(weighted_avg)


def aggregate_time_series(df: pd.DataFrame, date_col: str, value_col: str, 
                         window: str = '7D') -> pd.DataFrame:
    """
    时间序列聚合
    
    修复：正确处理日期索引和rolling窗口
    
    Args:
        df: 输入DataFrame
        date_col: 日期列名
        value_col: 值列名
        window: 时间窗口，默认'7D'
        
    Returns:
        聚合后的DataFrame
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    if date_col not in df.columns or value_col not in df.columns:
        print(f"Warning: Required columns not found")
        return df.copy()
    
    df_agg = df.copy()
    
    # 确保日期列是datetime类型
    df_agg[date_col] = pd.to_datetime(df_agg[date_col], errors='coerce')
    
    # 移除无效日期
    df_agg = df_agg.dropna(subset=[date_col, value_col])
    
    if len(df_agg) == 0:
        return df_agg
    
    # 设置日期索引
    df_agg = df_agg.set_index(date_col)
    
    # 对数值列进行排序
    df_agg = df_agg.sort_index()
    
    try:
        # 修复：在Series上使用rolling，而不是DataFrame
        series = df_agg[value_col]
        
        # 计算滚动平均和滚动和
        df_agg['rolling_mean'] = series.rolling(window=window, min_periods=1).mean()
        df_agg['rolling_sum'] = series.rolling(window=window, min_periods=1).sum()
        
        # 重置索引
        df_agg = df_agg.reset_index()
        
        print(f"Successfully aggregated time series with window {window}")
        return df_agg
        
    except Exception as e:
        print(f"Error in time series aggregation: {str(e)}")
        # 返回原始数据，添加空列
        df_agg = df.copy()
        df_agg['rolling_mean'] = np.nan
        df_agg['rolling_sum'] = np.nan
        return df_agg


def calculate_complex_stats(df: pd.DataFrame) -> Dict:
    """
    计算复杂的统计指标
    
    Args:
        df: 输入DataFrame
        
    Returns:
        统计结果字典
    """
    if df is None or df.empty:
        return {}
    
    stats = {}
    
    # 数值列统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        stats['mean'] = df[numeric_cols].mean().to_dict()
        stats['median'] = df[numeric_cols].median().to_dict()
        stats['std'] = df[numeric_cols].std().to_dict()
        
        # 修复：处理相关性计算时的空值
        valid_numeric = df[numeric_cols].dropna()
        if len(valid_numeric) > 1 and len(numeric_cols) > 1:
            try:
                corr_matrix = valid_numeric.corr()
                stats['correlation'] = corr_matrix.to_dict()
            except Exception as e:
                print(f"Warning: Could not calculate correlation: {str(e)}")
                stats['correlation'] = {}
    
    return stats


def create_complex_visualizations(df: pd.DataFrame, output_dir: str) -> Dict[str, str]:
    """
    创建复杂的可视化图表
    
    修复：正确处理空数据和图表生成
    
    Args:
        df: 输入DataFrame
        output_dir: 输出目录
        
    Returns:
        图表路径字典
    """
    chart_paths = {}
    
    if df is None or df.empty:
        print("Warning: Empty dataframe, skipping visualizations")
        return chart_paths
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 1. 热力图 - 修复：确保有足够的数据
    if len(numeric_cols) > 1:
        try:
            valid_numeric = df[numeric_cols].dropna()
            if len(valid_numeric) > 1:
                plt.figure(figsize=(10, 8))
                corr_matrix = valid_numeric.corr()
                
                # 修复：检查相关性矩阵是否为空
                if not corr_matrix.empty and not corr_matrix.isna().all().all():
                    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                               square=True, fmt='.2f')
                    plt.title('Correlation Heatmap')
                    plt.tight_layout()
                    
                    heatmap_path = os.path.join(output_dir, 'heatmap.png')
                    plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    
                    chart_paths['heatmap'] = heatmap_path
                    print(f"Created heatmap: {heatmap_path}")
        except Exception as e:
            print(f"Error creating heatmap: {str(e)}")
            plt.close()
    
    # 2. 箱线图
    if numeric_cols:
        try:
            plt.figure(figsize=(12, 6))
            df[numeric_cols].boxplot()
            plt.title('Box Plot of Numeric Columns')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            boxplot_path = os.path.join(output_dir, 'boxplot.png')
            plt.savefig(boxplot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            chart_paths['boxplot'] = boxplot_path
            print(f"Created boxplot: {boxplot_path}")
        except Exception as e:
            print(f"Error creating boxplot: {str(e)}")
            plt.close()
    
    # 3. 子图
    if len(numeric_cols) >= 2:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # 直方图
            df[numeric_cols[0]].hist(ax=axes[0], bins=20, edgecolor='black')
            axes[0].set_title(f'Distribution of {numeric_cols[0]}')
            axes[0].set_xlabel(numeric_cols[0])
            axes[0].set_ylabel('Frequency')
            
            # 散点图
            if len(numeric_cols) >= 2:
                valid_data = df[[numeric_cols[0], numeric_cols[1]]].dropna()
                if len(valid_data) > 0:
                    axes[1].scatter(valid_data[numeric_cols[0]], valid_data[numeric_cols[1]], alpha=0.6)
                    axes[1].set_title(f'{numeric_cols[0]} vs {numeric_cols[1]}')
                    axes[1].set_xlabel(numeric_cols[0])
                    axes[1].set_ylabel(numeric_cols[1])
            
            plt.tight_layout()
            
            subplot_path = os.path.join(output_dir, 'subplots.png')
            plt.savefig(subplot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            chart_paths['subplots'] = subplot_path
            print(f"Created subplots: {subplot_path}")
        except Exception as e:
            print(f"Error creating subplots: {str(e)}")
            plt.close()
    
    return chart_paths


def optimize_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """
    优化内存使用
    
    修复：降低内存消耗
    
    Args:
        df: 输入DataFrame
        
    Returns:
        优化后的DataFrame
    """
    if df is None or df.empty:
        return df
    
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    df_optimized = df.copy()
    
    # 优化数值类型
    for col in df_optimized.columns:
        col_type = df_optimized[col].dtype
        
        # 只处理数值类型列
        if pd.api.types.is_integer_dtype(col_type):
            c_min = df_optimized[col].min()
            c_max = df_optimized[col].max()
            
            if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                df_optimized[col] = df_optimized[col].astype(np.int8)
            elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                df_optimized[col] = df_optimized[col].astype(np.int16)
            elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df_optimized[col] = df_optimized[col].astype(np.int32)
        
        elif pd.api.types.is_float_dtype(col_type):
            c_min = df_optimized[col].min()
            c_max = df_optimized[col].max()
            
            # 安全地比较浮点数范围
            try:
                if pd.notna(c_min) and pd.notna(c_max):
                    if (c_min > np.finfo(np.float32).min and 
                        c_max < np.finfo(np.float32).max):
                        df_optimized[col] = df_optimized[col].astype(np.float32)
            except (TypeError, ValueError):
                pass
        
        elif col_type == object:
            # 优化字符串类型
            num_unique_values = len(df_optimized[col].unique())
            num_total_values = len(df_optimized[col])
            if num_total_values > 0 and num_unique_values / num_total_values < 0.5:
                df_optimized[col] = df_optimized[col].astype('category')
    
    end_mem = df_optimized.memory_usage(deep=True).sum() / 1024**2
    
    print(f"Memory optimized: {start_mem:.2f} MB -> {end_mem:.2f} MB "
          f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
    
    return df_optimized


def run_full_pipeline(file_paths: List[str] = None, output_dir: str = 'output') -> Optional[pd.DataFrame]:
    """
    运行完整的数据分析流水线
    
    修复：完善的错误处理
    
    Args:
        file_paths: 输入文件路径列表
        output_dir: 输出目录
        
    Returns:
        处理后的DataFrame或None
    """
    try:
        print("=" * 60)
        print("Starting Data Analysis Pipeline")
        print("=" * 60)
        
        # 1. 加载和合并数据
        if file_paths is None:
            # 使用示例数据
            print("No file paths provided, creating sample data...")
            df = pd.DataFrame({
                'customer_id': range(1, 101),
                'age': np.random.randint(18, 80, 100),
                'income': np.random.randint(30000, 150000, 100),
                'spending_score': np.random.randint(0, 100, 100),
                'region': np.random.choice(['North', 'South', 'East', 'West'], 100),
                'purchase_date': pd.date_range('2024-01-01', periods=100, freq='D'),
                'churn': np.random.choice([0, 1], 100)
            })
        else:
            df = merge_data_sources(file_paths)
        
        if df is None or df.empty:
            print("Error: Failed to load data")
            return None
        
        print(f"\nData loaded: {len(df)} rows, {len(df.columns)} columns")
        
        # 2. 清洗数据
        print("\n--- Cleaning Data ---")
        df = clean_data(df)
        
        # 3. 检测异常值
        print("\n--- Detecting Outliers ---")
        if 'income' in df.columns:
            df, outlier_count = detect_outliers(df, 'income')
        
        # 4. 优化内存
        print("\n--- Optimizing Memory ---")
        df = optimize_memory_usage(df)
        
        # 5. 计算统计指标
        print("\n--- Calculating Statistics ---")
        stats = calculate_complex_stats(df)
        print(f"Statistics calculated for {len(stats)} metrics")
        
        # 6. 计算加权平均
        print("\n--- Calculating Weighted Average ---")
        if 'income' in df.columns and 'spending_score' in df.columns:
            weighted_avg = calculate_weighted_average(df, 'income', 'spending_score')
            print(f"Weighted average income (by spending score): {weighted_avg:.2f}")
        
        # 7. 时间序列聚合
        print("\n--- Time Series Aggregation ---")
        if 'purchase_date' in df.columns and 'spending_score' in df.columns:
            df_ts = aggregate_time_series(df, 'purchase_date', 'spending_score', '7D')
            if 'rolling_mean' in df_ts.columns:
                print(f"Time series aggregation completed")
        
        # 8. 创建可视化
        print("\n--- Creating Visualizations ---")
        charts = create_complex_visualizations(df, output_dir)
        print(f"Created {len(charts)} visualizations")
        
        # 9. 保存结果
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'processed_data.csv')
        df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")
        
        print("\n" + "=" * 60)
        print("Pipeline completed successfully!")
        print("=" * 60)
        
        return df
        
    except Exception as e:
        # 修复：正确处理错误消息格式化
        error_msg = str(e) if e is not None else "Unknown error"
        print(f"\nError in pipeline: {error_msg}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # 运行完整流水线
    result = run_full_pipeline()
    
    if result is not None:
        print(f"\nFinal dataset shape: {result.shape}")
        print(f"\nFirst few rows:")
        print(result.head())
