import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import gc
from typing import Optional, List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path: str) -> Optional[pd.DataFrame]:
    if file_path is None or not isinstance(file_path, str):
        print("Error: Invalid file path provided")
        return None
    
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return None
    
    try:
        df = pd.read_csv(file_path)
        if df.empty:
            print(f"Warning: File {file_path} is empty")
            return None
        return df
    except pd.errors.EmptyDataError:
        print(f"Error: File {file_path} contains no data")
        return None
    except pd.errors.ParserError as e:
        print(f"Error parsing file {file_path}: {e}")
        return None
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return None


def merge_data_sources(file_paths: List[str]) -> Optional[pd.DataFrame]:
    if file_paths is None or not isinstance(file_paths, (list, tuple)):
        print("Error: file_paths must be a list of file paths")
        return None
    
    if len(file_paths) == 0:
        print("Error: No file paths provided")
        return None
    
    dataframes = []
    for path in file_paths:
        df = load_data(path)
        if df is not None and not df.empty:
            dataframes.append(df)
    
    if len(dataframes) == 0:
        print("Error: No valid data could be loaded from any file")
        return None
    
    try:
        if len(dataframes) == 1:
            return dataframes[0].copy()
        
        merged = pd.concat(dataframes, axis=0, ignore_index=True)
        return merged
    except Exception as e:
        print(f"Error merging data sources: {e}")
        return None


def clean_data(df: pd.DataFrame, 
               strategies: Optional[Dict[str, str]] = None) -> Optional[pd.DataFrame]:
    if df is None:
        print("Error: Input DataFrame is None")
        return None
    
    if df.empty:
        print("Warning: Input DataFrame is empty")
        return df.copy()
    
    result = df.copy()
    
    default_strategies = {
        'age': 'median',
        'income': 'median',
        'spending_score': 'median',
        'region': 'mode',
        'purchase_date': 'drop',
        'churn': 'mode'
    }
    
    if strategies is not None:
        default_strategies.update(strategies)
    
    for column in result.columns:
        if column not in default_strategies:
            if result[column].dtype in ['int64', 'float64']:
                default_strategies[column] = 'median'
            elif result[column].dtype == 'object':
                default_strategies[column] = 'mode'
    
    for column, strategy in default_strategies.items():
        if column not in result.columns:
            continue
            
        if result[column].isna().sum() == 0:
            continue
        
        try:
            if strategy == 'median':
                if result[column].dtype in ['int64', 'float64']:
                    median_val = result[column].median()
                    if pd.notna(median_val):
                        result[column] = result[column].fillna(median_val)
            elif strategy == 'mean':
                if result[column].dtype in ['int64', 'float64']:
                    mean_val = result[column].mean()
                    if pd.notna(mean_val):
                        result[column] = result[column].fillna(mean_val)
            elif strategy == 'mode':
                mode_vals = result[column].mode()
                if len(mode_vals) > 0:
                    result[column] = result[column].fillna(mode_vals.iloc[0])
            elif strategy == 'drop':
                result = result.dropna(subset=[column])
            elif strategy == 'zero':
                result[column] = result[column].fillna(0)
            elif strategy == 'ffill':
                result[column] = result[column].ffill()
            elif strategy == 'bfill':
                result[column] = result[column].bfill()
        except Exception as e:
            print(f"Warning: Could not apply strategy '{strategy}' to column '{column}': {e}")
    
    return result


def detect_outliers(df: pd.DataFrame, 
                    column: str, 
                    method: str = 'iqr',
                    action: str = 'remove') -> Tuple[Optional[pd.DataFrame], int]:
    if df is None or df.empty:
        print("Error: Input DataFrame is None or empty")
        return None, 0
    
    if column not in df.columns:
        print(f"Error: Column '{column}' not found in DataFrame")
        return df.copy(), 0
    
    if df[column].dtype not in ['int64', 'float64']:
        print(f"Error: Column '{column}' is not numeric")
        return df.copy(), 0
    
    result = df.copy()
    col_data = result[column].dropna()
    
    if len(col_data) == 0:
        print(f"Warning: No valid data in column '{column}'")
        return result, 0
    
    if method == 'iqr':
        Q1 = col_data.quantile(0.25)
        Q3 = col_data.quantile(0.75)
        IQR = Q3 - Q1
        
        if IQR == 0:
            return result, 0
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outlier_mask = (result[column] < lower_bound) | (result[column] > upper_bound)
        outlier_count = outlier_mask.sum()
        
        if action == 'remove':
            result = result[~outlier_mask].reset_index(drop=True)
        elif action == 'cap':
            result.loc[result[column] < lower_bound, column] = lower_bound
            result.loc[result[column] > upper_bound, column] = upper_bound
        elif action == 'mark':
            result[f'{column}_is_outlier'] = outlier_mask.astype(int)
        
        return result, int(outlier_count)
    else:
        print(f"Warning: Method '{method}' not implemented, using IQR")
        return detect_outliers(df, column, 'iqr', action)


def calculate_weighted_average(df: pd.DataFrame,
                               value_column: str,
                               weight_column: str) -> float:
    if df is None or df.empty:
        print("Error: Input DataFrame is None or empty")
        return 0.0
    
    if value_column not in df.columns:
        print(f"Error: Value column '{value_column}' not found")
        return 0.0
    
    if weight_column not in df.columns:
        print(f"Error: Weight column '{weight_column}' not found")
        return 0.0
    
    valid_mask = df[value_column].notna() & df[weight_column].notna()
    valid_df = df[valid_mask]
    
    if valid_df.empty:
        print("Warning: No valid data after removing NaN values")
        return 0.0
    
    values = valid_df[value_column].astype(float)
    weights = valid_df[weight_column].astype(float)
    
    if weights.sum() == 0:
        print("Warning: Sum of weights is zero")
        return 0.0
    
    weighted_avg = (values * weights).sum() / weights.sum()
    
    return float(weighted_avg)


def aggregate_time_series(df: pd.DataFrame,
                          date_column: str,
                          value_column: str,
                          window: str = '7D') -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        print("Error: Input DataFrame is None or empty")
        return None
    
    if date_column not in df.columns:
        print(f"Error: Date column '{date_column}' not found")
        return None
    
    if value_column not in df.columns:
        print(f"Error: Value column '{value_column}' not found")
        return None
    
    result = df.copy()
    
    try:
        result[date_column] = pd.to_datetime(result[date_column], errors='coerce')
    except Exception as e:
        print(f"Error converting date column: {e}")
        return None
    
    result = result.dropna(subset=[date_column, value_column])
    
    if result.empty:
        print("Warning: No valid data after removing NaN values")
        return None
    
    result = result.sort_values(date_column).reset_index(drop=True)
    result = result.set_index(date_column)
    
    try:
        result['rolling_mean'] = result[value_column].rolling(window=window, min_periods=1).mean()
        result['rolling_sum'] = result[value_column].rolling(window=window, min_periods=1).sum()
        result['rolling_std'] = result[value_column].rolling(window=window, min_periods=1).std()
    except Exception as e:
        print(f"Error calculating rolling statistics: {e}")
        return None
    
    result = result.reset_index()
    
    return result


def calculate_complex_stats(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df is None or df.empty:
        print("Error: Input DataFrame is None or empty")
        return None
    
    stats = {}
    
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) == 0:
        print("Warning: No numeric columns found")
        return {'error': 'No numeric columns found'}
    
    for col in numeric_columns:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            continue
        
        stats[col] = {
            'mean': float(col_data.mean()) if not col_data.empty else None,
            'median': float(col_data.median()) if not col_data.empty else None,
            'std': float(col_data.std()) if len(col_data) > 1 else 0.0,
            'min': float(col_data.min()) if not col_data.empty else None,
            'max': float(col_data.max()) if not col_data.empty else None,
            'q1': float(col_data.quantile(0.25)) if not col_data.empty else None,
            'q3': float(col_data.quantile(0.75)) if not col_data.empty else None,
            'skewness': float(col_data.skew()) if len(col_data) > 2 else None,
            'kurtosis': float(col_data.kurtosis()) if len(col_data) > 3 else None
        }
    
    if len(numeric_columns) >= 2:
        try:
            corr_matrix = df[numeric_columns].corr()
            stats['correlation'] = corr_matrix.to_dict()
        except Exception as e:
            print(f"Warning: Could not calculate correlation: {e}")
            stats['correlation'] = None
    
    return stats


def create_complex_visualizations(df: pd.DataFrame,
                                  output_dir: str) -> Optional[List[str]]:
    if df is None or df.empty:
        print("Error: Input DataFrame is None or empty")
        return None
    
    if output_dir is None:
        print("Error: Output directory is None")
        return None
    
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
        except Exception as e:
            print(f"Error creating output directory: {e}")
            return None
    
    saved_files = []
    
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) == 0:
        print("Warning: No numeric columns for visualization")
        return []
    
    valid_df = df[numeric_columns].dropna()
    
    if valid_df.empty:
        print("Warning: No valid data for visualization")
        return []
    
    try:
        plt.figure(figsize=(10, 8))
        if len(numeric_columns) >= 2:
            corr_matrix = valid_df[numeric_columns].corr()
            if not corr_matrix.empty and not corr_matrix.isna().all().all():
                sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
                plt.title('Correlation Heatmap')
                plt.tight_layout()
                heatmap_path = os.path.join(output_dir, 'heatmap.png')
                plt.savefig(heatmap_path, dpi=100, bbox_inches='tight')
                plt.close()
                saved_files.append(heatmap_path)
            else:
                plt.close()
    except Exception as e:
        print(f"Warning: Could not create heatmap: {e}")
        plt.close()
    
    try:
        plt.figure(figsize=(12, 6))
        boxplot_cols = [col for col in numeric_columns if valid_df[col].notna().sum() > 0]
        if len(boxplot_cols) > 0:
            data_for_boxplot = valid_df[boxplot_cols]
            if not data_for_boxplot.empty:
                data_for_boxplot.boxplot()
                plt.title('Boxplot of Numeric Columns')
                plt.xticks(rotation=45)
                plt.tight_layout()
                boxplot_path = os.path.join(output_dir, 'boxplot.png')
                plt.savefig(boxplot_path, dpi=100, bbox_inches='tight')
                plt.close()
                saved_files.append(boxplot_path)
            else:
                plt.close()
        else:
            plt.close()
    except Exception as e:
        print(f"Warning: Could not create boxplot: {e}")
        plt.close()
    
    try:
        n_cols = min(3, len(numeric_columns))
        n_rows = (len(numeric_columns) + n_cols - 1) // n_cols
        
        if n_rows > 0 and n_cols > 0:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            if n_rows == 1 and n_cols == 1:
                axes = np.array([[axes]])
            elif n_rows == 1 or n_cols == 1:
                axes = axes.reshape(n_rows, n_cols)
            
            for idx, col in enumerate(numeric_columns):
                row = idx // n_cols
                col_idx = idx % n_cols
                ax = axes[row, col_idx]
                
                col_data = valid_df[col].dropna()
                if len(col_data) > 0:
                    ax.hist(col_data, bins=20, edgecolor='black', alpha=0.7)
                    ax.set_title(f'Distribution of {col}')
                    ax.set_xlabel(col)
                    ax.set_ylabel('Frequency')
            
            for idx in range(len(numeric_columns), n_rows * n_cols):
                row = idx // n_cols
                col_idx = idx % n_cols
                axes[row, col_idx].set_visible(False)
            
            plt.tight_layout()
            subplot_path = os.path.join(output_dir, 'subplots.png')
            plt.savefig(subplot_path, dpi=100, bbox_inches='tight')
            plt.close()
            saved_files.append(subplot_path)
    except Exception as e:
        print(f"Warning: Could not create subplots: {e}")
        plt.close()
    
    return saved_files


def optimize_memory_usage(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None:
        print("Error: Input DataFrame is None")
        return None
    
    if df.empty:
        return df.copy()
    
    result = df.copy()
    
    for col in result.columns:
        col_type = result[col].dtype
        
        if col_type in ['int64']:
            c_min = result[col].min()
            c_max = result[col].max()
            
            if c_min >= 0:
                if c_max < 255:
                    result[col] = result[col].astype(np.uint8)
                elif c_max < 65535:
                    result[col] = result[col].astype(np.uint16)
                elif c_max < 4294967295:
                    result[col] = result[col].astype(np.uint32)
            else:
                if c_min > -128 and c_max < 127:
                    result[col] = result[col].astype(np.int8)
                elif c_min > -32768 and c_max < 32767:
                    result[col] = result[col].astype(np.int16)
                elif c_min > -2147483648 and c_max < 2147483647:
                    result[col] = result[col].astype(np.int32)
        
        elif col_type in ['float64']:
            result[col] = result[col].astype(np.float32)
        
        elif col_type == 'object':
            unique_count = result[col].nunique()
            total_count = len(result[col])
            
            if unique_count / total_count < 0.5:
                result[col] = result[col].astype('category')
    
    gc.collect()
    
    return result


def run_full_pipeline(file_paths: Optional[List[str]] = None,
                      output_dir: Optional[str] = None) -> Dict[str, Any]:
    results = {
        'success': False,
        'merged_data': None,
        'cleaned_data': None,
        'stats': None,
        'outlier_count': 0,
        'visualizations': [],
        'error': None
    }
    
    try:
        if file_paths is None or len(file_paths) == 0:
            results['error'] = 'No file paths provided'
            return results
        
        merged_data = merge_data_sources(file_paths)
        if merged_data is None:
            results['error'] = 'Failed to merge data sources'
            return results
        
        results['merged_data'] = merged_data
        
        cleaned_data = clean_data(merged_data)
        if cleaned_data is None:
            results['error'] = 'Failed to clean data'
            return results
        
        results['cleaned_data'] = cleaned_data
        
        numeric_cols = cleaned_data.select_dtypes(include=[np.number]).columns.tolist()
        if 'income' in numeric_cols:
            cleaned_data, outlier_count = detect_outliers(cleaned_data, 'income')
            results['outlier_count'] = outlier_count
        
        results['cleaned_data'] = cleaned_data
        
        stats = calculate_complex_stats(cleaned_data)
        results['stats'] = stats
        
        if output_dir is not None:
            visualizations = create_complex_visualizations(cleaned_data, output_dir)
            results['visualizations'] = visualizations if visualizations else []
        
        optimized_data = optimize_memory_usage(cleaned_data)
        results['optimized_data'] = optimized_data
        
        results['success'] = True
        
    except Exception as e:
        error_msg = str(e) if e is not None else 'Unknown error'
        results['error'] = error_msg
        print(f"Pipeline error: {error_msg}")
    
    return results


if __name__ == '__main__':
    import tempfile
    
    with tempfile.TemporaryDirectory() as temp_dir:
        df1 = pd.DataFrame({
            'customer_id': [1, 2, 3],
            'age': [25, 30, 35],
            'income': [50000, 60000, 70000],
            'spending_score': [75, 82, 68],
            'region': ['North', 'South', 'East'],
            'purchase_date': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'churn': [0, 1, 0]
        })
        
        df2 = pd.DataFrame({
            'customer_id': [4, 5],
            'age': [40, 45],
            'income': [80000, 90000],
            'spending_score': [88, 95],
            'region': ['West', 'North'],
            'purchase_date': ['2024-01-04', '2024-01-05'],
            'churn': [0, 1]
        })
        
        path1 = os.path.join(temp_dir, 'data1.csv')
        path2 = os.path.join(temp_dir, 'data2.csv')
        df1.to_csv(path1, index=False)
        df2.to_csv(path2, index=False)
        
        output_dir = os.path.join(temp_dir, 'output')
        
        result = run_full_pipeline([path1, path2], output_dir)
        
        if result['success']:
            print("Pipeline completed successfully!")
            print(f"Rows processed: {len(result['cleaned_data'])}")
            print(f"Outliers detected: {result['outlier_count']}")
            print(f"Visualizations created: {len(result['visualizations'])}")
        else:
            print(f"Pipeline failed: {result.get('error', 'Unknown error')}")
