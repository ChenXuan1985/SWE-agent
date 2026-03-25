"""
数据分析与可视化流水线模块 - 优化版
提供完整的数据加载、清洗、分析和可视化功能
优化内存使用和环境兼容性
"""

from __future__ import annotations

import sys
import os
import warnings
import gc
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path

# 过滤不必要的警告
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=PendingDeprecationWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

# 延迟导入：基础库先导入
import pandas as pd
import numpy as np

# 全局配置
_IS_GUI_AVAILABLE = None
_DEFAULT_FIGSIZE = (10, 6)


def _is_gui_available() -> bool:
    """检查是否有可用的GUI显示，决定matplotlib后端"""
    global _IS_GUI_AVAILABLE
    if _IS_GUI_AVAILABLE is not None:
        return _IS_GUI_AVAILABLE
    
    # 默认使用非交互式后端以节省内存
    _IS_GUI_AVAILABLE = False
    return _IS_GUI_AVAILABLE


def _import_matplotlib():
    """安全导入matplotlib，根据环境选择合适的后端"""
    try:
        import matplotlib
        if not _is_gui_available():
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:
        warnings.warn(f"matplotlib 导入失败: {e}")
        raise


def _import_seaborn():
    """安全导入seaborn"""
    try:
        import seaborn as sns
        # 设置简约风格，节省内存
        sns.set_style("whitegrid", {'axes.grid': False})
        return sns
    except ImportError as e:
        warnings.warn(f"seaborn 导入失败: {e}")
        raise


def _clear_plot(plt=None):
    """清理绘图内存"""
    if plt is None:
        try:
            plt = sys.modules.get('matplotlib.pyplot')
            if plt:
                plt.clf()
                plt.close('all')
        except:
            pass
    else:
        plt.clf()
        plt.close('all')
    gc.collect()


def load_data(file_path: str, **kwargs) -> Optional[pd.DataFrame]:
    """
    从CSV文件加载数据
    
    Args:
        file_path: 文件路径
        **kwargs: 传递给pd.read_csv的额外参数
        
    Returns:
        加载的DataFrame，失败时返回None
    """
    try:
        path = Path(file_path)
        if not path.exists():
            warnings.warn(f"警告: 文件不存在 {file_path}")
            return None
            
        # 使用更省内存的方式读取
        read_kwargs = {
            'low_memory': False,
            'keep_default_na': True,
            **kwargs
        }
        
        df = pd.read_csv(path, **read_kwargs)
        
        if df.empty:
            warnings.warn(f"警告: 文件为空 {file_path}")
            return None
            
        return df
    except Exception as e:
        warnings.warn(f"加载文件 {file_path} 时出错: {str(e)}")
        return None


def merge_data_sources(file_paths: List[str], axis: int = 0, **kwargs) -> Optional[pd.DataFrame]:
    """
    从多个CSV文件加载并合并数据
    
    Args:
        file_paths: 文件路径列表
        axis: 合并轴 (0=按行, 1=按列)
        **kwargs: 传递给pd.concat的额外参数
        
    Returns:
        合并后的DataFrame，失败时返回None
    """
    dataframes = []
    
    for path in file_paths:
        df = load_data(path)
        if df is not None and not df.empty:
            dataframes.append(df)
        else:
            warnings.warn(f"跳过无效文件: {path}")
    
    if not dataframes:
        warnings.warn("错误: 没有有效的数据文件可以合并")
        return None
        
    try:
        merged = pd.concat(dataframes, axis=axis, ignore_index=(axis == 0), **kwargs)
        # 合并后清理内存
        gc.collect()
        return merged
    except Exception as e:
        warnings.warn(f"合并数据时出错: {str(e)}")
        return None


def clean_data(df: pd.DataFrame, 
               strategies: Optional[Dict[str, str]] = None,
               custom_values: Optional[Dict[str, Union[int, float, str]]] = None) -> pd.DataFrame:
    """
    清洗数据，处理缺失值
    
    Args:
        df: 输入DataFrame
        strategies: 各列的缺失值处理策略 (median, mean, mode, drop, custom)
        custom_values: 自定义填充值的字典
        
    Returns:
        清洗后的DataFrame
    """
    if df is None or df.empty:
        return df
        
    df_clean = df.copy()
    
    # 默认策略
    if strategies is None:
        strategies = {}
        for col in df_clean.columns:
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                strategies[col] = 'median'
            else:
                strategies[col] = 'mode'
                
    if custom_values is None:
        custom_values = {}
    
    for col, strategy in strategies.items():
        if col not in df_clean.columns:
            continue
            
        if df_clean[col].isna().any():
            if strategy == 'median' and pd.api.types.is_numeric_dtype(df_clean[col]):
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
            elif strategy == 'mean' and pd.api.types.is_numeric_dtype(df_clean[col]):
                mean_val = df_clean[col].mean()
                df_clean[col] = df_clean[col].fillna(mean_val)
            elif strategy == 'mode':
                if not df_clean[col].mode().empty:
                    mode_val = df_clean[col].mode().iloc[0]
                    df_clean[col] = df_clean[col].fillna(mode_val)
            elif strategy == 'drop':
                df_clean = df_clean.dropna(subset=[col]).reset_index(drop=True)
            elif strategy == 'custom' and col in custom_values:
                df_clean[col] = df_clean[col].fillna(custom_values[col])
            elif strategy == 'ffill':
                df_clean[col] = df_clean[col].ffill()
            elif strategy == 'bfill':
                df_clean[col] = df_clean[col].bfill()
    
    gc.collect()
    return df_clean


def detect_outliers(df: pd.DataFrame, 
                    column: str,
                    iqr_factor: float = 1.5,
                    method: str = 'remove') -> Tuple[pd.DataFrame, int]:
    """
    使用IQR方法检测和处理异常值
    
    Args:
        df: 输入DataFrame
        column: 要检测的列名
        iqr_factor: IQR因子，通常为1.5
        method: 处理方法 ('remove', 'cap', 'mark')
        
    Returns:
        (处理后的DataFrame, 异常值数量)
    """
    if df is None or df.empty or column not in df.columns:
        return df, 0
        
    if not pd.api.types.is_numeric_dtype(df[column]):
        warnings.warn(f"警告: 列 {column} 不是数值类型，无法检测异常值")
        return df, 0
        
    df_clean = df.copy()
    
    # 计算IQR时排除NaN值
    valid_data = df_clean[column].dropna()
    if len(valid_data) == 0:
        return df_clean, 0
        
    # 计算IQR
    q1 = valid_data.quantile(0.25)
    q3 = valid_data.quantile(0.75)
    iqr = q3 - q1
    
    lower_bound = q1 - iqr_factor * iqr
    upper_bound = q3 + iqr_factor * iqr
    
    # 识别异常值（注意保留NaN值，使用isna()来判断）
    is_outlier = (df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)
    outlier_count = int(is_outlier.sum())
    
    if outlier_count > 0:
        if method == 'remove':
            # 保留非异常值和NaN值
            keep_mask = (~is_outlier) | (df_clean[column].isna())
            df_clean = df_clean[keep_mask].reset_index(drop=True)
        elif method == 'cap':
            # 只对非NaN值进行截断
            mask = ~df_clean[column].isna()
            df_clean.loc[mask, column] = df_clean.loc[mask, column].clip(lower=lower_bound, upper=upper_bound)
        elif method == 'mark':
            df_clean[f'{column}_is_outlier'] = is_outlier.astype(int)
    
    return df_clean, outlier_count


def calculate_weighted_average(df: pd.DataFrame, 
                               value_column: str,
                               weight_column: str) -> float:
    """
    计算加权平均值
    
    Args:
        df: 输入DataFrame
        value_column: 值列名
        weight_column: 权重列名
        
    Returns:
        加权平均值
    """
    if df is None or df.empty:
        return 0.0
        
    if value_column not in df.columns or weight_column not in df.columns:
        return 0.0
        
    # 只去除指定列的缺失值，而不是整行
    valid_mask = df[value_column].notna() & df[weight_column].notna()
    df_valid = df[valid_mask]
    
    if len(df_valid) == 0:
        return 0.0
        
    # 确保权重不为零或负数
    df_valid = df_valid[df_valid[weight_column] > 0]
    
    if len(df_valid) == 0:
        return 0.0
        
    try:
        weighted_sum = (df_valid[value_column] * df_valid[weight_column]).sum()
        weight_sum = df_valid[weight_column].sum()
        
        if weight_sum == 0:
            return 0.0
            
        return float(weighted_sum / weight_sum)
    except Exception as e:
        warnings.warn(f"计算加权平均时出错: {str(e)}")
        return 0.0


def aggregate_time_series(df: pd.DataFrame,
                          time_column: str,
                          value_column: str,
                          window: str = '7D',
                          agg_funcs: List[str] = None) -> pd.DataFrame:
    """
    时间序列聚合，计算滚动窗口统计
    
    Args:
        df: 输入DataFrame
        time_column: 时间列名
        value_column: 值列名
        window: 窗口大小 (如 '7D' 表示7天, '24H' 表示24小时)
        agg_funcs: 聚合函数列表
        
    Returns:
        包含滚动统计的DataFrame
    """
    if df is None or df.empty:
        return pd.DataFrame()
        
    if time_column not in df.columns or value_column not in df.columns:
        return pd.DataFrame()
        
    if agg_funcs is None:
        agg_funcs = ['mean', 'sum', 'std']
        
    df_ts = df.copy()
    
    # 转换为 datetime
    try:
        df_ts[time_column] = pd.to_datetime(df_ts[time_column], errors='coerce')
    except Exception as e:
        warnings.warn(f"转换时间列时出错: {str(e)}")
        return pd.DataFrame()
        
    # 按时间排序并移除无效时间
    df_ts = df_ts.dropna(subset=[time_column])
    df_ts = df_ts.sort_values(time_column)
    
    if len(df_ts) == 0:
        return pd.DataFrame()
    
    # 设置时间索引
    df_ts = df_ts.set_index(time_column)
    
    try:
        # 计算滚动窗口统计
        rolling = df_ts[value_column].rolling(window=window, min_periods=1)
        
        result_df = df_ts[[value_column]].copy()
        
        for func in agg_funcs:
            if func == 'mean':
                result_df[f'rolling_{func}'] = rolling.mean()
            elif func == 'sum':
                result_df[f'rolling_{func}'] = rolling.sum()
            elif func == 'std':
                result_df[f'rolling_{func}'] = rolling.std()
            elif func == 'min':
                result_df[f'rolling_{func}'] = rolling.min()
            elif func == 'max':
                result_df[f'rolling_{func}'] = rolling.max()
            elif func == 'count':
                result_df[f'rolling_{func}'] = rolling.count()
                
        # 重置索引以便于后续处理
        result_df = result_df.reset_index()
        
        return result_df
    except Exception as e:
        warnings.warn(f"时间序列聚合时出错: {str(e)}")
        return pd.DataFrame()


def calculate_complex_stats(df: pd.DataFrame,
                            group_by: Optional[str] = None,
                            numeric_columns: Optional[List[str]] = None) -> Dict:
    """
    计算复杂的统计指标
    
    Args:
        df: 输入DataFrame
        group_by: 可选的分组列名
        numeric_columns: 要计算统计的数值列列表
        
    Returns:
        统计结果字典
    """
    if df is None or df.empty:
        return {}
        
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 只保留存在的数值列
    numeric_columns = [col for col in numeric_columns if col in df.columns]
    
    if not numeric_columns:
        return {}
        
    stats = {}
    
    try:
        if group_by and group_by in df.columns:
            # 分组前清理NA
            df_group = df.dropna(subset=[group_by])
            if len(df_group) > 0:
                grouped = df_group.groupby(group_by, dropna=False)
                stats['grouped_stats'] = grouped[numeric_columns].agg([
                    'count', 'mean', 'median', 'std', 'min', 'max'
                ]).to_dict('index')
        else:
            stats['global_stats'] = df[numeric_columns].agg([
                'count', 'mean', 'median', 'std', 'min', 'max'
            ]).to_dict()
            
        # 计算相关性矩阵
        if len(numeric_columns) >= 2:
            corr_matrix = df[numeric_columns].corr()
            stats['correlation_matrix'] = corr_matrix.to_dict()
            
        return stats
    except Exception as e:
        warnings.warn(f"计算统计数据时出错: {str(e)}")
        return {}


def create_complex_visualizations(df: pd.DataFrame,
                                  output_dir: str,
                                  columns: Optional[List[str]] = None,
                                  time_column: Optional[str] = None,
                                  max_plots: int = 4) -> List[str]:
    """
    创建复杂的可视化图表（热力图、箱线图、子图等）
    
    Args:
        df: 输入DataFrame
        output_dir: 输出目录
        columns: 要可视化的列名列表
        time_column: 可选的时间列名用于时间序列图
        max_plots: 最大生成图表数量（限制内存使用）
        
    Returns:
        生成的图表文件路径列表
    """
    if df is None or df.empty:
        return []
        
    # 导入绘图库（延迟导入）
    try:
        plt = _import_matplotlib()
        sns = _import_seaborn()
    except ImportError:
        warnings.warn("绘图库不可用，跳过可视化生成")
        return []
    
    try:
        Path(output_dir).mkdir(exist_ok=True, parents=True)
    except Exception as e:
        warnings.warn(f"创建输出目录失败: {str(e)}")
        return []
        
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 只保留存在的数值列，并限制数量
    columns = [col for col in columns if col in df.columns and 
               pd.api.types.is_numeric_dtype(df[col])][:10]  # 限制列数
    
    if not columns:
        warnings.warn("没有可用于可视化的数值列")
        return []
        
    generated_files = []
    
    try:
        # 1. 相关性热力图 (如果有至少2列)
        if len(columns) >= 2 and len(generated_files) < max_plots:
            fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
            corr_matrix = df[columns].corr()
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, 
                        annot=True, 
                        cmap='coolwarm', 
                        center=0,
                        mask=mask,
                        square=True,
                        fmt='.2f',
                        ax=ax,
                        annot_kws={'size': 8})
            ax.set_title('Correlation Matrix')
            plt.tight_layout()
            heatmap_path = str(Path(output_dir) / 'correlation_heatmap.png')
            fig.savefig(heatmap_path, dpi=150, bbox_inches='tight')
            generated_files.append(heatmap_path)
            _clear_plot(plt)
        
        # 2. 箱线图
        if len(columns) >= 1 and len(generated_files) < max_plots:
            fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
            df_box = df[columns].copy()
            # 标准化以便于比较
            df_box = (df_box - df_box.mean()) / df_box.std()
            # 使用pandas内置的箱线图，减少依赖
            df_box.boxplot(ax=ax)
            ax.set_title('Boxplots (Standardized)')
            ax.tick_params(axis='x', rotation=45, labelsize=8)
            plt.tight_layout()
            boxplot_path = str(Path(output_dir) / 'boxplots.png')
            fig.savefig(boxplot_path, dpi=150, bbox_inches='tight')
            generated_files.append(boxplot_path)
            _clear_plot(plt)
        
        # 3. 分布图子图 (限制子图数量)
        if len(columns) >= 1 and len(generated_files) < max_plots:
            plot_cols = min(3, len(columns))
            plot_rows = min(2, (len(columns) + plot_cols - 1) // plot_cols)
            
            fig, axes = plt.subplots(plot_rows, plot_cols, figsize=(4 * plot_cols, 3 * plot_rows))
            axes = axes.flatten() if plot_rows * plot_cols > 1 else [axes]
            
            for i, col in enumerate(columns[:plot_rows * plot_cols]):
                if i < len(axes):
                    ax = axes[i]
                    # 使用直方图替代KDE，更快更省内存
                    df[col].hist(ax=ax, bins=20, alpha=0.7)
                    ax.set_title(f'{col}', fontsize=10)
                    ax.tick_params(axis='x', rotation=45, labelsize=7)
                    ax.tick_params(axis='y', labelsize=7)
            
            # 隐藏多余的子图
            for i in range(len(columns[:plot_rows * plot_cols]), len(axes)):
                axes[i].axis('off')
                
            plt.tight_layout()
            dist_path = str(Path(output_dir) / 'distributions.png')
            fig.savefig(dist_path, dpi=150, bbox_inches='tight')
            generated_files.append(dist_path)
            _clear_plot(plt)
        
        # 4. 时间序列图（如果有时间列）
        if time_column and time_column in df.columns and len(generated_files) < max_plots:
            try:
                df_ts = df.copy()
                df_ts[time_column] = pd.to_datetime(df_ts[time_column], errors='coerce')
                df_ts = df_ts.dropna(subset=[time_column])
                df_ts = df_ts.sort_values(time_column)
                
                if len(df_ts) > 0 and len(columns) >= 1:
                    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
                    # 只画前3个列
                    for col in columns[:3]:
                        ax.plot(df_ts[time_column], df_ts[col], label=col, linewidth=1)
                    ax.set_title('Time Series')
                    ax.tick_params(axis='x', rotation=45, labelsize=8)
                    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
                    plt.tight_layout()
                    ts_path = str(Path(output_dir) / 'time_series.png')
                    fig.savefig(ts_path, dpi=150, bbox_inches='tight')
                    generated_files.append(ts_path)
                    _clear_plot(plt)
            except Exception as e:
                warnings.warn(f"生成时间序列图时出错: {str(e)}")
                _clear_plot(plt)
        
        return generated_files
    except Exception as e:
        warnings.warn(f"生成可视化图表时出错: {str(e)}")
        _clear_plot(plt)
        return generated_files
    finally:
        _clear_plot(plt)
        gc.collect()


def optimize_memory_usage(df: pd.DataFrame,
                          verbose: bool = False) -> pd.DataFrame:
    """
    优化DataFrame的内存使用
    
    Args:
        df: 输入DataFrame
        verbose: 是否打印优化信息
        
    Returns:
        内存优化后的DataFrame
    """
    if df is None or df.empty:
        return df
        
    df_opt = df.copy()
    
    if verbose:
        start_mem = df_opt.memory_usage(deep=True).sum() / 1024**2
        print(f'优化前内存使用: {start_mem:.2f} MB')
    
    for col in df_opt.columns:
        col_type = df_opt[col].dtype
        
        if col_type != object:
            if pd.api.types.is_integer_dtype(df_opt[col]):
                # 尝试转换为更小的整数类型
                c_min = df_opt[col].min()
                c_max = df_opt[col].max()
                
                if c_min >= 0:
                    if c_max <= 255:
                        df_opt[col] = df_opt[col].astype(np.uint8)
                    elif c_max <= 65535:
                        df_opt[col] = df_opt[col].astype(np.uint16)
                    elif c_max <= 4294967295:
                        df_opt[col] = df_opt[col].astype(np.uint32)
                    else:
                        df_opt[col] = df_opt[col].astype(np.uint64)
                else:
                    if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                        df_opt[col] = df_opt[col].astype(np.int8)
                    elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                        df_opt[col] = df_opt[col].astype(np.int16)
                    elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                        df_opt[col] = df_opt[col].astype(np.int32)
                    else:
                        df_opt[col] = df_opt[col].astype(np.int64)
            elif pd.api.types.is_float_dtype(df_opt[col]):
                # 尝试转换为更小的浮点类型
                df_opt[col] = df_opt[col].astype(np.float32)
        else:
            # 对于object类型，如果基数较低，转换为category
            if df_opt[col].nunique() / len(df_opt[col]) < 0.5:
                df_opt[col] = df_opt[col].astype('category')
    
    if verbose:
        end_mem = df_opt.memory_usage(deep=True).sum() / 1024**2
        print(f'优化后内存使用: {end_mem:.2f} MB')
        print(f'减少了 {100 * (start_mem - end_mem) / start_mem:.1f}%')
    
    gc.collect()
    return df_opt


def run_full_pipeline(file_paths: List[str],
                      output_dir: str = 'output',
                      time_column: Optional[str] = None,
                      group_by: Optional[str] = None,
                      enable_visualization: bool = True) -> Dict:
    """
    运行完整的数据分析流水线
    
    Args:
        file_paths: 输入文件路径列表
        output_dir: 输出目录
        time_column: 时间列名
        group_by: 分组列名
        enable_visualization: 是否启用可视化（可以关闭以节省内存）
        
    Returns:
        包含所有结果的字典
    """
    results = {
        'success': False,
        'merged_data': None,
        'cleaned_data': None,
        'statistics': {},
        'visualizations': [],
        'errors': [],
        'warnings': []
    }
    
    # 捕获警告
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        try:
            # 1. 加载和合并数据
            print("步骤1: 加载和合并数据...")
            merged_data = merge_data_sources(file_paths)
            if merged_data is None:
                results['errors'].append("无法加载或合并数据")
                return results
            results['merged_data'] = merged_data
            print(f"成功合并 {len(merged_data)} 行数据")
            
            # 2. 内存优化
            print("步骤2: 优化内存使用...")
            merged_data = optimize_memory_usage(merged_data, verbose=True)
            results['merged_data'] = merged_data
            
            # 3. 数据清洗
            print("步骤3: 清洗数据...")
            cleaned_data = clean_data(merged_data)
            results['cleaned_data'] = cleaned_data
            print("数据清洗完成")
            
            # 4. 异常值检测和处理
            print("步骤4: 检测异常值...")
            numeric_cols = cleaned_data.select_dtypes(include=[np.number]).columns.tolist()
            outlier_info = {}
            
            for col in numeric_cols:
                if col in ['customer_id', 'churn']:  # 跳过某些列
                    continue
                cleaned_data, count = detect_outliers(cleaned_data, col, method='cap')
                if count > 0:
                    outlier_info[col] = count
                    print(f"  列 {col} 发现 {count} 个异常值")
            
            results['outlier_info'] = outlier_info
            results['cleaned_data'] = cleaned_data
            
            # 5. 计算统计数据
            print("步骤5: 计算统计数据...")
            statistics = calculate_complex_stats(cleaned_data, group_by)
            results['statistics'] = statistics
            print("统计计算完成")
            
            # 6. 生成可视化
            if enable_visualization:
                print("步骤6: 生成可视化图表...")
                viz_files = create_complex_visualizations(cleaned_data, output_dir, 
                                                          time_column=time_column)
                results['visualizations'] = viz_files
                print(f"生成了 {len(viz_files)} 个可视化文件")
            
            # 7. 计算加权平均示例
            if 'income' in cleaned_data.columns and 'spending_score' in cleaned_data.columns:
                print("步骤7: 计算加权平均...")
                weighted_avg = calculate_weighted_average(cleaned_data, 'income', 'spending_score')
                results['weighted_average_income_by_spending'] = weighted_avg
                print(f"收入的加权平均值: {weighted_avg:.2f}")
            
            # 8. 时间序列聚合（如果有时间列）
            if time_column and time_column in cleaned_data.columns:
                print("步骤8: 时间序列聚合...")
                numeric_cols = cleaned_data.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    ts_aggregated = aggregate_time_series(cleaned_data, time_column, numeric_cols[0])
                    results['time_series_aggregated'] = ts_aggregated
                    print("时间序列聚合完成")
            
            results['success'] = True
            print("流水线执行完成!")
            
        except Exception as e:
            error_msg = f"流水线执行出错: {str(e)}"
            results['errors'].append(error_msg)
            print(error_msg)
            import traceback
            traceback.print_exc()
        
        # 收集警告
        results['warnings'] = [str(warning.message) for warning in w]
    
    gc.collect()
    return results


if __name__ == "__main__":
    # 示例用法
    import argparse
    
    parser = argparse.ArgumentParser(description='数据分析流水线')
    parser.add_argument('--input', nargs='+', help='输入CSV文件路径')
    parser.add_argument('--output', default='analysis_output', help='输出目录')
    parser.add_argument('--no-viz', action='store_true', help='禁用可视化')
    parser.add_argument('--time-column', help='时间列名')
    
    args = parser.parse_args()
    
    if args.input:
        result = run_full_pipeline(
            args.input, 
            output_dir=args.output,
            time_column=args.time_column,
            enable_visualization=not args.no_viz
        )
        
        if result['success']:
            print("\n=== 执行成功 ===")
            print(f"处理数据行数: {len(result['cleaned_data'])}")
            print(f"生成可视化文件: {len(result['visualizations'])}")
            if result['warnings']:
                print(f"警告数量: {len(result['warnings'])}")
        else:
            print("\n=== 执行失败 ===")
            print(f"错误信息: {result['errors']}")
    else:
        print("请提供输入文件路径，例如:")
        print("python analysis_pipeline.py --input data1.csv data2.csv --output output_dir")
