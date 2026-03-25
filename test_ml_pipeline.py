import pytest
import numpy as np
from ml_pipeline import MLModel
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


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
    
    mean = np.mean(X_train_scaled, axis=0)
    assert np.all(np.abs(mean) < 0.1), f"特征均值不为 0: {mean}"
    
    std = np.std(X_train_scaled, axis=0)
    assert np.all(np.abs(std - 1) < 0.1), f"特征标准差不为 1: {std}"


def test_model_training(data):
    """测试模型能否正常训练"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    model.train(X_train, y_train)
    
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "预测结果长度不匹配"


def test_evaluation_metrics():
    """测试评估指标计算是否正确"""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2])
    
    model = MLModel()
    metrics = model.evaluate(y_true, y_pred)
    
    expected_accuracy = 5 / 6
    assert abs(metrics["accuracy"] - expected_accuracy) < 0.001, f"准确率错误: {metrics['accuracy']}"
    
    expected_f1 = f1_score(y_true, y_pred, average='macro')
    assert abs(metrics["f1_score"] - expected_f1) < 0.001, f"F1 分数错误: {metrics['f1_score']}"


def test_end_to_end(data):
    """端到端测试"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    model.train(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = model.evaluate(y_test, y_pred)
    
    assert metrics["accuracy"] >= 0.9, f"准确率过低: {metrics['accuracy']}"


def test_scaler_state_consistency():
    """回归测试：确保 scaler 状态一致性"""
    X = np.array([[1, 2], [3, 4], [5, 6]])
    model = MLModel()
    
    model.feature_engineering(X)
    
    assert model._is_fitted, "feature_engineering 后 scaler 应该被标记为已拟合"
    
    X_new = np.array([[2, 3], [4, 5]])
    X_transformed = model.scaler.transform(X_new)
    
    assert X_transformed is not None, "scaler 应该能够转换新数据"


def test_train_without_feature_engineering():
    """回归测试：确保不调用 feature_engineering 也能正常训练"""
    data = load_iris()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = MLModel()
    
    model.train(X_train, y_train)
    
    assert model._is_fitted, "train 后 scaler 应该被标记为已拟合"
    
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "预测结果长度不匹配"


def test_f1_score_multiclass():
    """回归测试：确保 F1 分数对多分类问题正确计算"""
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 2, 2, 0, 1, 1])
    
    model = MLModel()
    metrics = model.evaluate(y_true, y_pred)
    
    expected_f1 = f1_score(y_true, y_pred, average='macro')
    assert abs(metrics["f1_score"] - expected_f1) < 0.001, f"多分类 F1 分数错误: {metrics['f1_score']}"
