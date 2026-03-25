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
    cleaned = clean_data(sample_data_1.copy())
    
    assert not cleaned['age'].isna().any()
    assert not cleaned['income'].isna().any()
    assert not cleaned['spending_score'].isna().any()
    assert not cleaned['region'].isna().any()
    
    assert cleaned['age'].iloc[2] == sample_data_1['age'].median()
    assert cleaned['income'].iloc[3] == sample_data_1['income'].median()
    assert cleaned['region'].iloc[4] == sample_data_1['region'].mode()[0]


def test_weighted_average_calculation(sample_data_1):
    df = sample_data_1.dropna(subset=['income', 'spending_score'])
    weighted_avg = calculate_weighted_average(df, 'income', 'spending_score')
    
    expected = (50000*75 + 60000*82 + 70000*68 + 90000*95) / (75 + 82 + 68 + 95)
    assert abs(weighted_avg - expected) < 0.01


def test_time_series_aggregation(sample_data_1):
    df = sample_data_1.dropna()
    aggregated = aggregate_time_series(df, 'purchase_date', 'spending_score', '7D')
    
    assert aggregated is not None
    assert 'rolling_mean' in aggregated.columns
    assert 'rolling_sum' in aggregated.columns
    assert not aggregated['rolling_mean'].isna().all()


def test_outlier_detection(sample_data_1):
    df_with_outlier = sample_data_1.copy()
    df_with_outlier.loc[0, 'income'] = 1000000
    
    cleaned, outlier_count = detect_outliers(df_with_outlier, 'income')
    
    assert outlier_count == 1
    assert len(cleaned) == len(df_with_outlier) - 1


def test_heatmap_generation(sample_data_1):
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        assert charts is not None
        assert len(charts) >= 1
        heatmap_path = os.path.join(temp_dir, 'heatmap.png')
        assert os.path.exists(heatmap_path)


def test_boxplot_generation(sample_data_1):
    with tempfile.TemporaryDirectory() as temp_dir:
        df = sample_data_1.dropna()
        charts = create_complex_visualizations(df, temp_dir)
        
        assert charts is not None
        boxplot_path = os.path.join(temp_dir, 'boxplot.png')
        assert os.path.exists(boxplot_path)


def test_memory_usage(sample_data_1):
    original_memory = sample_data_1.memory_usage(deep=True).sum()
    optimized = optimize_memory_usage(sample_data_1)
    optimized_memory = optimized.memory_usage(deep=True).sum()
    
    assert optimized is not None
    assert len(optimized) == len(sample_data_1)
    assert optimized_memory <= original_memory


def test_error_handling():
    result = merge_data_sources([])
    assert result is None
    
    result = merge_data_sources(None)
    assert result is None
    
    result = load_data('/nonexistent/path.csv')
    assert result is None
    
    df = pd.DataFrame()
    result = clean_data(df)
    assert result is not None
    assert result.empty
    
    result = detect_outliers(None, 'income')
    assert result[0] is None
    
    result = calculate_weighted_average(None, 'income', 'spending_score')
    assert result == 0.0


def test_full_pipeline_workflow(sample_data_1, sample_data_2):
    with tempfile.TemporaryDirectory() as temp_dir:
        path1 = os.path.join(temp_dir, 'data1.csv')
        path2 = os.path.join(temp_dir, 'data2.csv')
        sample_data_1.to_csv(path1, index=False)
        sample_data_2.to_csv(path2, index=False)
        
        output_dir = os.path.join(temp_dir, 'output')
        result = run_full_pipeline([path1, path2], output_dir)
        
        assert result['success'] is True
        assert result['cleaned_data'] is not None
        assert result['stats'] is not None


def test_load_data_with_invalid_input():
    result = load_data(None)
    assert result is None
    
    result = load_data(123)
    assert result is None


def test_merge_data_with_invalid_files():
    result = merge_data_sources(['/nonexistent/file1.csv', '/nonexistent/file2.csv'])
    assert result is None


def test_calculate_complex_stats(sample_data_1):
    df = sample_data_1.dropna()
    stats = calculate_complex_stats(df)
    
    assert stats is not None
    assert 'income' in stats
    assert 'mean' in stats['income']
    assert 'median' in stats['income']


def test_aggregate_time_series_with_invalid_input():
    result = aggregate_time_series(None, 'date', 'value', '7D')
    assert result is None
    
    df = pd.DataFrame({'date': ['2024-01-01'], 'value': [100]})
    result = aggregate_time_series(df, 'nonexistent', 'value', '7D')
    assert result is None


def test_detect_outliers_with_non_numeric():
    df = pd.DataFrame({'category': ['A', 'B', 'C']})
    result, count = detect_outliers(df, 'category')
    assert result is not None
    assert count == 0


def test_create_visualizations_with_empty_data():
    with tempfile.TemporaryDirectory() as temp_dir:
        df = pd.DataFrame()
        result = create_complex_visualizations(df, temp_dir)
        assert result is None


def test_optimize_memory_with_none():
    result = optimize_memory_usage(None)
    assert result is None


def test_weighted_average_with_missing_columns():
    df = pd.DataFrame({'a': [1, 2, 3]})
    result = calculate_weighted_average(df, 'nonexistent', 'weight')
    assert result == 0.0


def test_weighted_average_with_nan_weights():
    df = pd.DataFrame({
        'value': [10, 20, 30],
        'weight': [1, np.nan, 3]
    })
    result = calculate_weighted_average(df, 'value', 'weight')
    expected = (10*1 + 30*3) / (1 + 3)
    assert abs(result - expected) < 0.01


def test_clean_data_with_custom_strategies():
    df = pd.DataFrame({
        'a': [1, np.nan, 3],
        'b': [np.nan, 2, 3]
    })
    strategies = {'a': 'mean', 'b': 'zero'}
    result = clean_data(df, strategies)
    
    assert result is not None
    assert result['a'].iloc[1] == df['a'].mean()
    assert result['b'].iloc[0] == 0


def test_run_full_pipeline_with_no_files():
    result = run_full_pipeline([])
    assert result['success'] is False
    assert result['error'] is not None
