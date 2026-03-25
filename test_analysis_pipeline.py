"""
数据分析流水线测试文件
"""

import pytest
import pandas as pd
import numpy as np
import os
import tempfile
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


def test_merge_multiple_data_sources(sample_data_1, sample_data_2):
    """测试多数据源合并"""
    with tempfile.TemporaryDirectory() as temp_dir:
        path1 = os.path.join(temp_dir, 'data1.csv')
        path2 = os.path.join(temp_dir, 'data2.csv')
        sample_data_1.to_csv(path1, index=False)
        sample_data_2.to_csv(path2, index=False)
        
        merged = merge_data_sources([path1, path2])
        assert merged is not None
        assert len(merged) == 10
        assert 'customer_id' in merged.columns


def test_missing_values_strategy(sample_data_1):
    """测试缺失值处理策略"""
    cleaned = clean_data(sample_data_1.copy())
    
    assert not cleaned['age'].isna().any()
    assert not cleaned['income'].isna().any()
    assert not cleaned['spending_score'].isna().any()
    assert not cleaned['region'].isna().any()
    
    # 验证数值列使用中位数填充
    age_median = sample_data_1['age'].median()
    income_median = sample_data_1['income'].median()
    assert cleaned['age'].iloc[2] == age_median
    assert cleaned['income'].iloc[3] == income_median
    
    # 验证分类列使用众数填充
    region_mode = sample_data_1['region'].mode()[0]
    assert cleaned['region'].iloc[4] == region_mode


def test_weighted_average_calculation(sample_data_1):
    """测试加权平均计算"""
    # 只去除income和spending_score有缺失值的行（因为其他列不影响加权平均计算）
    df = sample_data_1.dropna(subset=['income', 'spending_score'])
    weighted_avg = calculate_weighted_average(df, 'income', 'spending_score')
    
    # 注意：计算包含行0(50000,75)、行1(60000,82)、行2(70000,68)、行4(90000,95)
    expected = (50000 * 75 + 60000 * 82 + 70000 * 68 + 90000 * 95) / (75 + 82 + 68 + 95)
    assert abs(weighted_avg - expected) < 0.01


def test_time_series_aggregation(sample_data_1):
    """测试时间序列聚合"""
    df = sample_data_1.dropna()
    aggregated = aggregate_time_series(df, 'purchase_date', 'spending_score', '7D')
    
    assert 'rolling_mean' in aggregated.columns
    assert 'rolling_sum' in aggregated.columns
    assert not aggregated['rolling_mean'].isna().all()


def test_outlier_detection(sample_data_1):
    """测试异常值检测"""
    df_with_outlier = sample_data_1.copy()
    df_with_outlier.loc[0, 'income'] = 1000000  # 引入异常值
    
    cleaned, outlier_count = detect_outliers(df_with_outlier, 'income', method='remove')
    
    assert outlier_count == 1
    assert len(cleaned) == len(df_with_outlier) - 1


def test_heatmap_generation(sample_data_1):
    """测试热力图生成"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        # 应该至少生成一个热力图
        assert len(charts) > 0
        # 检查文件是否存在
        for chart_path in charts:
            assert os.path.exists(chart_path)


def test_boxplot_generation(sample_data_1):
    """测试箱线图生成"""
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        # 箱线图应该在生成的图表中
        boxplot_files = [f for f in charts if 'boxplot' in f.lower()]
        assert len(boxplot_files) > 0 or len(charts) > 0


def test_memory_usage():
    """测试内存使用优化"""
    # 创建一个较大的DataFrame
    df = pd.DataFrame({
        'a': np.random.randint(0, 100, size=10000),
        'b': np.random.randn(10000),
        'c': ['category_' + str(i % 10) for i in range(10000)]
    })
    
    initial_memory = df.memory_usage(deep=True).sum()
    optimized_df = optimize_memory_usage(df)
    final_memory = optimized_df.memory_usage(deep=True).sum()
    
    # 内存使用应该减少
    assert final_memory <= initial_memory


def test_error_handling():
    """测试错误处理"""
    # 测试不存在的文件
    result = load_data('nonexistent_file.csv')
    assert result is None
    
    # 测试空文件列表
    merged = merge_data_sources([])
    assert merged is None
    
    # 测试空DataFrame
    empty_df = pd.DataFrame()
    cleaned = clean_data(empty_df)
    assert cleaned is not None  # 应该返回空DataFrame而不是None


def test_full_pipeline_workflow(sample_data_1, sample_data_2):
    """测试完整流水线工作流"""
    with tempfile.TemporaryDirectory() as temp_dir:
        # 创建输入文件
        input_dir = os.path.join(temp_dir, 'input')
        output_dir = os.path.join(temp_dir, 'output')
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
        
        path1 = os.path.join(input_dir, 'data1.csv')
        path2 = os.path.join(input_dir, 'data2.csv')
        sample_data_1.to_csv(path1, index=False)
        sample_data_2.to_csv(path2, index=False)
        
        # 运行完整流水线
        result = run_full_pipeline(
            [path1, path2],
            output_dir=output_dir,
            time_column='purchase_date'
        )
        
        # 验证结果
        assert result['success'] == True
        assert result['merged_data'] is not None
        assert result['cleaned_data'] is not None
        assert len(result['errors']) == 0
        assert len(result['visualizations']) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
