"""
数据分析流水线测试 - 完整测试套件
"""

import pytest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from analysis_pipeline import (
    load_data, merge_data_sources, clean_data, detect_outliers,
    calculate_weighted_average, aggregate_time_series,
    calculate_complex_stats, create_complex_visualizations,
    optimize_memory_usage, run_full_pipeline
)


@pytest.fixture
def sample_data_1():
    return pd.DataFrame({
        'customer_id': [1, 2, 3, 4, 5],
        'age': [25, 30, np.nan, 40, 45],
        'income': [50000, 60000, 70000, np.nan, 90000],
        'spending_score': [75, 82, 68, np.nan, 95],
        'region': ['North', 'South', 'East', 'West', np.nan],
        'purchase_date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
        'churn': [0, 1, 0, 0, 1]
    })


@pytest.fixture
def sample_data_2():
    return pd.DataFrame({
        'customer_id': [6, 7, 8, 9, 10],
        'age': [50, 55, 60, 65, 70],
        'income': [100000, 110000, 120000, 130000, 140000],
        'spending_score': [88, 72, 91, 65, 85],
        'region': ['North', 'South', 'East', 'West', 'North'],
        'purchase_date': ['2024-01-06', '2024-01-07', '2024-01-08', '2024-01-09', '2024-01-10'],
        'churn': [0, 0, 1, 0, 1]
    })


def test_load_data_valid_file(sample_data_1):
    """测试加载有效文件"""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, 'test.csv')
        sample_data_1.to_csv(path, index=False)
        
        result = load_data(path)
        assert result is not None
        assert len(result) == 5
        assert 'customer_id' in result.columns


def test_load_data_invalid_file():
    """测试加载无效文件"""
    result = load_data('nonexistent_file.csv')
    assert result is None


def test_load_data_non_csv():
    """测试加载非CSV文件"""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, 'test.txt')
        with open(path, 'w') as f:
            f.write('test')
        
        result = load_data(path)
        assert result is None


def test_merge_multiple_data_sources(sample_data_1, sample_data_2):
    """测试合并多个数据源"""
    with tempfile.TemporaryDirectory() as temp_dir:
        path1 = os.path.join(temp_dir, 'data1.csv')
        path2 = os.path.join(temp_dir, 'data2.csv')
        sample_data_1.to_csv(path1, index=False)
        sample_data_2.to_csv(path2, index=False)
        
        merged = merge_data_sources([path1, path2])
        assert merged is not None
        assert len(merged) == 10
        assert 'customer_id' in merged.columns


def test_merge_data_sources_empty_list():
    """测试合并空列表"""
    result = merge_data_sources([])
    assert result is None


def test_merge_data_sources_invalid_files():
    """测试合并无效文件"""
    result = merge_data_sources(['nonexistent1.csv', 'nonexistent2.csv'])
    assert result is None


def test_missing_values_strategy(sample_data_1):
    """测试缺失值处理策略"""
    cleaned = clean_data(sample_data_1.copy())
    
    # 检查所有缺失值是否被处理
    assert not cleaned['age'].isna().any()
    assert not cleaned['income'].isna().any()
    assert not cleaned['spending_score'].isna().any()
    assert not cleaned['region'].isna().any()
    
    # 检查数值列使用中位数填充
    assert cleaned['age'].iloc[2] == sample_data_1['age'].median()
    assert cleaned['income'].iloc[3] == sample_data_1['income'].median()
    
    # 检查类别列使用众数填充
    assert cleaned['region'].iloc[4] == sample_data_1['region'].mode()[0]


def test_clean_data_empty_dataframe():
    """测试清洗空DataFrame"""
    empty_df = pd.DataFrame()
    result = clean_data(empty_df)
    assert result is not None


def test_clean_data_none():
    """测试清洗None"""
    result = clean_data(None)
    assert result is None


def test_weighted_average_calculation(sample_data_1):
    """测试加权平均计算"""
    # 删除包含任何NaN的行，这样只保留第1、2行
    # 注意：第3行age为NaN，第4行income/spending_score为NaN，第5行region为NaN
    df = sample_data_1.dropna()
    weighted_avg = calculate_weighted_average(df, 'income', 'spending_score')
    
    # 只使用第1、2行（所有列都不为NaN的行）
    expected = (50000*75 + 60000*82) / (75 + 82)
    assert abs(weighted_avg - expected) < 0.01


def test_weighted_average_empty_dataframe():
    """测试空DataFrame的加权平均"""
    result = calculate_weighted_average(pd.DataFrame(), 'col1', 'col2')
    assert result == 0.0


def test_weighted_average_missing_columns():
    """测试缺失列的加权平均"""
    df = pd.DataFrame({'a': [1, 2, 3]})
    result = calculate_weighted_average(df, 'nonexistent', 'weight')
    assert result == 0.0


def test_weighted_average_zero_weights():
    """测试权重为0的加权平均"""
    df = pd.DataFrame({
        'value': [1, 2, 3],
        'weight': [0, 0, 0]
    })
    result = calculate_weighted_average(df, 'value', 'weight')
    assert result == 0.0


def test_time_series_aggregation(sample_data_1):
    """测试时间序列聚合"""
    df = sample_data_1.dropna()
    aggregated = aggregate_time_series(df, 'purchase_date', 'spending_score', '7D')
    
    assert 'rolling_mean' in aggregated.columns
    assert 'rolling_sum' in aggregated.columns
    assert not aggregated['rolling_mean'].isna().all()


def test_time_series_aggregation_empty_dataframe():
    """测试空DataFrame的时间序列聚合"""
    result = aggregate_time_series(pd.DataFrame(), 'date', 'value')
    assert isinstance(result, pd.DataFrame)


def test_time_series_aggregation_missing_columns():
    """测试缺失列的时间序列聚合"""
    df = pd.DataFrame({'a': [1, 2, 3]})
    result = aggregate_time_series(df, 'nonexistent_date', 'nonexistent_value')
    assert isinstance(result, pd.DataFrame)


def test_outlier_detection(sample_data_1):
    """测试异常值检测"""
    df_with_outlier = sample_data_1.copy()
    df_with_outlier.loc[0, 'income'] = 1000000  # 添加异常值
    
    cleaned, outlier_count = detect_outliers(df_with_outlier, 'income')
    
    assert outlier_count >= 1
    assert len(cleaned) <= len(df_with_outlier) - 1


def test_outlier_detection_no_outliers(sample_data_1):
    """测试无异常值的情况"""
    cleaned, outlier_count = detect_outliers(sample_data_1.copy(), 'income')
    assert outlier_count == 0
    assert len(cleaned) == len(sample_data_1)


def test_outlier_detection_missing_column():
    """测试缺失列的异常值检测"""
    df = pd.DataFrame({'a': [1, 2, 3]})
    cleaned, outlier_count = detect_outliers(df, 'nonexistent')
    assert outlier_count == 0


def test_outlier_detection_empty_dataframe():
    """测试空DataFrame的异常值检测"""
    cleaned, outlier_count = detect_outliers(pd.DataFrame(), 'col')
    assert outlier_count == 0


def test_outlier_detection_all_nan():
    """测试全为NaN的异常值检测"""
    df = pd.DataFrame({'col': [np.nan, np.nan, np.nan]})
    cleaned, outlier_count = detect_outliers(df, 'col')
    assert outlier_count == 0


def test_heatmap_generation(sample_data_1):
    """测试热力图生成"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        assert 'heatmap' in charts
        assert os.path.exists(charts['heatmap'])


def test_boxplot_generation(sample_data_1):
    """测试箱线图生成"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        assert 'boxplot' in charts
        assert os.path.exists(charts['boxplot'])


def test_subplots_generation(sample_data_1):
    """测试子图生成"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        assert 'subplots' in charts
        assert os.path.exists(charts['subplots'])


def test_visualization_empty_dataframe():
    """测试空DataFrame的可视化"""
    with tempfile.TemporaryDirectory() as temp_dir:
        charts = create_complex_visualizations(pd.DataFrame(), temp_dir)
        assert charts == {}


def test_visualization_none():
    """测试None的可视化"""
    with tempfile.TemporaryDirectory() as temp_dir:
        charts = create_complex_visualizations(None, temp_dir)
        assert charts == {}


def test_memory_usage(sample_data_1):
    """测试内存优化"""
    # 创建较大的数据集
    large_df = pd.concat([sample_data_1] * 100, ignore_index=True)
    
    start_mem = large_df.memory_usage(deep=True).sum() / 1024**2
    optimized = optimize_memory_usage(large_df)
    end_mem = optimized.memory_usage(deep=True).sum() / 1024**2
    
    # 验证内存确实减少了
    assert end_mem <= start_mem


def test_memory_usage_empty_dataframe():
    """测试空DataFrame的内存优化"""
    result = optimize_memory_usage(pd.DataFrame())
    assert result is not None


def test_memory_usage_none():
    """测试None的内存优化"""
    result = optimize_memory_usage(None)
    assert result is None


def test_complex_stats_calculation(sample_data_1):
    """测试复杂统计计算"""
    df = sample_data_1.dropna()
    stats = calculate_complex_stats(df)
    
    assert 'mean' in stats
    assert 'median' in stats
    assert 'std' in stats


def test_complex_stats_empty_dataframe():
    """测试空DataFrame的统计计算"""
    stats = calculate_complex_stats(pd.DataFrame())
    assert stats == {}


def test_complex_stats_none():
    """测试None的统计计算"""
    stats = calculate_complex_stats(None)
    assert stats == {}


def test_error_handling():
    """测试错误处理"""
    # 测试各种边界情况
    
    # 1. 无效文件路径
    result = load_data('')
    assert result is None
    
    # 2. 合并空列表
    result = merge_data_sources([])
    assert result is None
    
    # 3. 清洗None
    result = clean_data(None)
    assert result is None
    
    # 4. 异常值检测无效列
    df = pd.DataFrame({'a': [1, 2, 3]})
    cleaned, count = detect_outliers(df, 'nonexistent')
    assert count == 0


def test_full_pipeline_workflow():
    """测试完整流水线"""
    with tempfile.TemporaryDirectory() as temp_dir:
        # 创建测试数据文件
        data1 = pd.DataFrame({
            'customer_id': [1, 2, 3],
            'age': [25, 30, 35],
            'income': [50000, 60000, 70000],
            'spending_score': [75, 82, 68],
            'region': ['North', 'South', 'East'],
            'purchase_date': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'churn': [0, 1, 0]
        })
        
        data2 = pd.DataFrame({
            'customer_id': [4, 5, 6],
            'age': [40, 45, 50],
            'income': [80000, 90000, 100000],
            'spending_score': [88, 72, 91],
            'region': ['West', 'North', 'South'],
            'purchase_date': ['2024-01-04', '2024-01-05', '2024-01-06'],
            'churn': [0, 1, 0]
        })
        
        path1 = os.path.join(temp_dir, 'data1.csv')
        path2 = os.path.join(temp_dir, 'data2.csv')
        data1.to_csv(path1, index=False)
        data2.to_csv(path2, index=False)
        
        output_dir = os.path.join(temp_dir, 'output')
        
        # 运行完整流水线
        result = run_full_pipeline([path1, path2], output_dir)
        
        assert result is not None
        assert len(result) == 6
        assert os.path.exists(output_dir)


def test_full_pipeline_no_files():
    """测试无文件输入的完整流水线"""
    with tempfile.TemporaryDirectory() as temp_dir:
        result = run_full_pipeline(None, temp_dir)
        assert result is not None
        assert len(result) == 100  # 默认生成100行数据


def test_full_pipeline_invalid_files():
    """测试无效文件的完整流水线"""
    with tempfile.TemporaryDirectory() as temp_dir:
        result = run_full_pipeline(['nonexistent.csv'], temp_dir)
        assert result is None


def test_purchase_date_conversion(sample_data_1):
    """测试日期转换"""
    cleaned = clean_data(sample_data_1.copy())
    assert pd.api.types.is_datetime64_any_dtype(cleaned['purchase_date'])


def test_correlation_with_single_column():
    """测试单列相关性计算"""
    df = pd.DataFrame({'a': [1, 2, 3, 4, 5]})
    stats = calculate_complex_stats(df)
    assert 'correlation' not in stats or stats['correlation'] == {}


def test_heatmap_with_insufficient_data():
    """测试数据不足时的热力图"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = pd.DataFrame({'a': [1, 2, 3]})  # 只有一列数值
        charts = create_complex_visualizations(df, temp_dir)
        # 应该不生成热力图或生成空的热力图
        assert isinstance(charts, dict)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
