import pytest
import numpy as np
from ml_pipeline import MLModel
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

@pytest.fixture
def data():
    data = load_iris()
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=0.2, random_state=42)

def test_feature_engineering(data):
    """测试特征工程是否正确应用标准化"""
    X_train, X_test, _, _ = data
    model = MLModel()
    
    X_train_scaled = model.feature_engineering(X_train)
    
    # 检查均值是否接近 0
    mean = np.mean(X_train_scaled, axis=0)
    assert np.all(np.abs(mean) < 0.1), f"特征均值不为 0: {mean}"
    
    # 检查标准差是否接近 1
    std = np.std(X_train_scaled, axis=0)
    assert np.all(np.abs(std - 1) < 0.1), f"特征标准差不为 1: {std}"

def test_model_training(data):
    """测试模型能否正常训练"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    # 应该能够正常训练
    model.train(X_train, y_train)
    
    # 应该能够进行预测
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "预测结果长度不匹配"

def test_evaluation_metrics(data):
    """测试评估指标计算是否正确"""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2])
    
    model = MLModel()
    metrics = model.evaluate(y_true, y_pred)
    
    # 准确率应该是 5/6 ≈ 0.8333
    assert abs(metrics["accuracy"] - 0.8333) < 0.001, f"准确率错误: {metrics['accuracy']}"
    
    # 宏平均 F1 分数应该约为 0.8333
    assert abs(metrics["f1_score"] - 0.8333) < 0.001, f"F1 分数错误: {metrics['f1_score']}"

def test_end_to_end(data):
    """端到端测试"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    model.train(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = model.evaluate(y_test, y_pred)
    
    # 在这个数据集上，准确率应该至少达到 0.9
    assert metrics["accuracy"] >= 0.9, f"准确率过低: {metrics['accuracy']}"


# ==================== 回归测试用例 ====================

def test_scaler_not_fitted_before_training(data):
    """回归测试：确认在训练前调用predict会抛出错误"""
    _, X_test, _, _ = data
    model = MLModel()
    
    # 未训练就预测应该抛出错误
    with pytest.raises(ValueError, match="Model has not been trained"):
        model.predict(X_test)

def test_feature_engineering_transform_without_fit(data):
    """回归测试：确认在未fit的情况下调用transform会抛出错误"""
    X_train, X_test, _, _ = data
    model = MLModel()
    
    # 先调用feature_engineering(fit=False)应该抛出错误
    with pytest.raises(ValueError, match="Scaler has not been fitted"):
        model.feature_engineering(X_test, fit=False)
    
    # 先fit再transform应该正常工作
    X_train_scaled = model.feature_engineering(X_train, fit=True)
    X_test_scaled = model.feature_engineering(X_test, fit=False)
    
    assert X_train_scaled.shape == X_train.shape
    assert X_test_scaled.shape == X_test.shape

def test_model_convergence_warning():
    """回归测试：确认足够的迭代次数使模型收敛"""
    from sklearn.linear_model import LogisticRegression
    
    # 验证max_iter设置足够大
    model = MLModel()
    # 应该没有收敛警告
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        X = np.random.rand(100, 4)
        y = np.random.randint(0, 3, 100)
        model.train(X, y)
        convergence_warnings = [x for x in w if "convergence" in str(x.message).lower()]
        assert len(convergence_warnings) == 0, f"应该没有收敛警告，但收到了 {len(convergence_warnings)} 个"

def test_f1_score_correct_multi_class():
    """回归测试：多分类F1分数计算正确性"""
    from sklearn.metrics import f1_score as sklearn_f1_score
    
    model = MLModel()
    
    # 测试案例1：完全正确的预测
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    metrics = model.evaluate(y_true, y_pred)
    expected_f1 = sklearn_f1_score(y_true, y_pred, average='micro')
    assert abs(metrics["f1_score"] - expected_f1) < 0.001, f"F1分数错误: {metrics['f1_score']}, 期望: {expected_f1}"
    
    # 测试案例2：部分错误的预测
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    metrics = model.evaluate(y_true, y_pred)
    expected_f1 = sklearn_f1_score(y_true, y_pred, average='micro')
    assert abs(metrics["f1_score"] - expected_f1) < 0.001, f"F1分数错误: {metrics['f1_score']}, 期望: {expected_f1}"

def test_scaler_consistency_between_train_predict(data):
    """回归测试：确保训练和预测时使用相同的scaler参数"""
    X_train, X_test, _, _ = data
    model = MLModel()
    
    # 训练模型
    model.train(X_train, y_train=np.random.randint(0, 3, len(X_train)))
    
    # 手动获取scaler参数
    scaler_mean = model.scaler.mean_
    scaler_scale = model.scaler.scale_
    
    # 手动标准化测试数据
    X_test_manual_scaled = (X_test - scaler_mean) / scaler_scale
    
    # 使用模型预测（内部会进行标准化）
    y_pred = model.predict(X_test)
    
    # 验证scaler正确应用 - 通过检查手动标准化和模型内部标准化的一致性
    X_test_scaled_by_model = model.scaler.transform(X_test)
    np.testing.assert_array_almost_equal(X_test_manual_scaled, X_test_scaled_by_model)
    
    # 验证均值和标准差正确
    scaler = StandardScaler()
    scaler.fit(X_train)
    np.testing.assert_array_almost_equal(scaler_mean, scaler.mean_)
    np.testing.assert_array_almost_equal(scaler_scale, scaler.scale_)
