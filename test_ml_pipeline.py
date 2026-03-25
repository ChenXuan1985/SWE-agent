import pytest
import numpy as np
from ml_pipeline import MLModel, ModelNotFittedError, InvalidInputError
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


@pytest.fixture
def data():
    data = load_iris()
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ==================== 基础功能测试 ====================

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
    
    # 宏平均 F1 分数应该约为 0.8222
    assert abs(metrics["f1_score"] - 0.8222) < 0.001, f"F1 分数错误: {metrics['f1_score']}"


def test_end_to_end(data):
    """端到端测试"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    model.train(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = model.evaluate(y_test, y_pred)
    
    # 在这个数据集上，准确率应该至少达到 0.9
    assert metrics["accuracy"] >= 0.9, f"准确率过低: {metrics['accuracy']}"


# ==================== 状态管理测试 ====================

def test_is_fitted_flag():
    """测试 _is_fitted 状态标记"""
    model = MLModel()
    
    # 初始状态应该为 False
    assert not model.is_fitted()
    assert not model._is_scaler_fitted
    
    # 创建简单数据
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([0, 1, 0])
    
    # 训练后应该为 True
    model.train(X, y)
    assert model.is_fitted()
    assert model._is_scaler_fitted


def test_predict_before_train_raises_error():
    """测试未训练就预测应该抛出异常"""
    model = MLModel()
    X = np.array([[1, 2], [3, 4]])
    
    with pytest.raises(ModelNotFittedError):
        model.predict(X)


def test_predict_proba_before_train_raises_error():
    """测试未训练就预测概率应该抛出异常"""
    model = MLModel()
    X = np.array([[1, 2], [3, 4]])
    
    with pytest.raises(ModelNotFittedError):
        model.predict_proba(X)


def test_get_feature_dim():
    """测试获取特征维度"""
    model = MLModel()
    
    # 初始状态应该为 None
    assert model.get_feature_dim() is None
    
    # 训练后应该返回正确的维度
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    y = np.array([0, 1, 0])
    model.train(X, y)
    
    assert model.get_feature_dim() == 3


def test_reset():
    """测试重置功能"""
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([0, 1, 0])
    
    model = MLModel()
    model.train(X, y)
    
    # 确认已训练
    assert model.is_fitted()
    assert model.get_feature_dim() == 2
    
    # 重置
    model.reset()
    
    # 确认状态已重置
    assert not model.is_fitted()
    assert not model._is_scaler_fitted
    assert model.get_feature_dim() is None
    
    # 重置后预测应该报错
    with pytest.raises(ModelNotFittedError):
        model.predict(X)


# ==================== 错误处理测试 ====================

def test_none_input_raises_error():
    """测试 None 输入应该抛出异常"""
    model = MLModel()
    
    with pytest.raises(InvalidInputError, match="不能为 None"):
        model.feature_engineering(None)


def test_empty_input_raises_error():
    """测试空输入应该抛出异常"""
    model = MLModel()
    
    with pytest.raises(InvalidInputError, match="不能为空"):
        model.feature_engineering(np.array([]))


def test_wrong_dimensions_raises_error():
    """测试维度错误应该抛出异常"""
    model = MLModel()
    
    # 一维数组应该报错
    with pytest.raises(InvalidInputError, match="必须是二维数组"):
        model.feature_engineering(np.array([1, 2, 3]))


def test_mismatched_labels_raises_error():
    """测试标签数量不匹配应该抛出异常"""
    model = MLModel()
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([0, 1])  # 只有 2 个标签，但 X 有 3 个样本
    
    with pytest.raises(InvalidInputError, match="数量不匹配"):
        model.train(X, y)


def test_wrong_feature_dim_raises_error():
    """测试预测时特征维度不匹配应该抛出异常"""
    X_train = np.array([[1, 2, 3], [4, 5, 6]])
    y_train = np.array([0, 1])
    X_test = np.array([[1, 2]])  # 只有 2 维，但训练时是 3 维
    
    model = MLModel()
    model.train(X_train, y_train)
    
    with pytest.raises(InvalidInputError, match="维度不匹配"):
        model.predict(X_test)


def test_evaluate_none_input_raises_error():
    """测试评估时 None 输入应该抛出异常"""
    model = MLModel()
    
    with pytest.raises(InvalidInputError, match="不能为 None"):
        model.evaluate(None, np.array([0, 1]))
    
    with pytest.raises(InvalidInputError, match="不能为 None"):
        model.evaluate(np.array([0, 1]), None)


def test_evaluate_mismatched_length_raises_error():
    """测试评估时长度不匹配应该抛出异常"""
    model = MLModel()
    
    with pytest.raises(InvalidInputError, match="长度不匹配"):
        model.evaluate(np.array([0, 1, 2]), np.array([0, 1]))


def test_evaluate_empty_input_raises_error():
    """测试评估时空输入应该抛出异常"""
    model = MLModel()
    
    with pytest.raises(InvalidInputError, match="不能为空"):
        model.evaluate(np.array([]), np.array([]))


# ==================== 边界情况测试 ====================

def test_single_sample():
    """测试单样本情况（至少 2 个类别）"""
    X = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    y = np.array([0, 1])
    
    model = MLModel()
    model.train(X, y)
    
    # 预测单样本
    X_test = np.array([[2, 3, 4, 5]])
    pred = model.predict(X_test)
    assert len(pred) == 1


def test_list_input():
    """测试列表输入应该能自动转换"""
    model = MLModel()
    
    # 使用列表而不是 numpy 数组
    X = [[1, 2], [3, 4], [5, 6]]
    y = [0, 1, 0]
    
    model.train(X, y)
    pred = model.predict(X)
    assert len(pred) == 3


def test_predict_proba():
    """测试概率预测功能"""
    X_train, X_test, y_train, y_test = train_test_split(
        *load_iris(return_X_y=True), test_size=0.2, random_state=42
    )
    
    model = MLModel()
    model.train(X_train, y_train)
    
    # 预测概率
    proba = model.predict_proba(X_test)
    
    # 检查概率形状
    assert proba.shape == (len(X_test), 3)  # 鸢尾花有 3 个类别
    
    # 检查概率和为 1
    assert np.allclose(np.sum(proba, axis=1), 1.0)
    
    # 检查概率在 0-1 之间
    assert np.all(proba >= 0) and np.all(proba <= 1)


# ==================== 回归测试 ====================

def test_scaler_fitted_before_predict(data):
    """回归测试：确保 scaler 在预测前已经拟合"""
    X_train, X_test, y_train, y_test = data
    model = MLModel()
    
    # 必须先训练（这样 scaler 才会被拟合）
    model.train(X_train, y_train)
    
    # 然后才能预测
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test)


def test_f1_score_calculation():
    """回归测试：验证 F1 分数使用 sklearn 正确计算"""
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 2, 1, 0, 0, 1])
    
    model = MLModel()
    metrics = model.evaluate(y_true, y_pred)
    
    # 手动计算宏平均 F1 验证
    from sklearn.metrics import f1_score
    expected_f1 = f1_score(y_true, y_pred, average='macro')
    assert abs(metrics["f1_score"] - expected_f1) < 0.0001, \
        f"F1 分数计算错误: {metrics['f1_score']} != {expected_f1}"


# ==================== 配置参数测试 ====================

def test_custom_max_iter():
    """测试自定义 max_iter 参数"""
    model = MLModel(max_iter=100)
    assert model.model.max_iter == 100


def test_custom_random_state():
    """测试自定义 random_state 参数"""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 使用相同的 random_state 应该得到相同的结果
    model1 = MLModel(random_state=42)
    model2 = MLModel(random_state=42)
    
    model1.train(X_train, y_train)
    model2.train(X_train, y_train)
    
    pred1 = model1.predict(X_test)
    pred2 = model2.predict(X_test)
    
    assert np.array_equal(pred1, pred2)


def test_convergence_with_high_max_iter():
    """测试使用较大的 max_iter 确保收敛"""
    X, y = load_iris(return_X_y=True)
    
    model = MLModel(max_iter=1000)
    model.train(X, y)
    
    # 应该没有收敛警告，且能正常预测
    pred = model.predict(X)
    assert len(pred) == len(y)
