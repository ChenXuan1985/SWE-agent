import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


class ModelNotFittedError(Exception):
    """当模型未训练就进行预测时抛出"""
    pass


class InvalidInputError(Exception):
    """当输入数据无效时抛出"""
    pass


class MLModel:
    def __init__(self, max_iter=200, random_state=None):
        """
        初始化机器学习模型
        
        Args:
            max_iter: 逻辑回归最大迭代次数
            random_state: 随机种子
        """
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=max_iter, random_state=random_state)
        self._is_fitted = False
        self._is_scaler_fitted = False
        self._feature_dim = None
    
    def _validate_input(self, X, y=None, is_training=False):
        """
        验证输入数据的有效性
        
        Args:
            X: 特征矩阵
            y: 标签（可选）
            is_training: 是否为训练阶段
        """
        if X is None:
            raise InvalidInputError("输入特征 X 不能为 None")
        
        if not isinstance(X, np.ndarray):
            try:
                X = np.array(X)
            except (ValueError, TypeError) as e:
                raise InvalidInputError(f"无法将输入转换为 numpy 数组: {e}")
        
        if X.size == 0:
            raise InvalidInputError("输入特征 X 不能为空")
        
        if len(X.shape) != 2:
            raise InvalidInputError(f"输入特征 X 必须是二维数组，当前维度: {len(X.shape)}")
        
        if y is not None:
            if not isinstance(y, np.ndarray):
                try:
                    y = np.array(y)
                except (ValueError, TypeError) as e:
                    raise InvalidInputError(f"无法将标签转换为 numpy 数组: {e}")
            
            if y.size == 0:
                raise InvalidInputError("标签 y 不能为空")
            
            if len(y) != len(X):
                raise InvalidInputError(
                    f"特征和标签数量不匹配: X 有 {len(X)} 个样本，y 有 {len(y)} 个样本"
                )
        
        # 训练时记录特征维度，预测时检查维度一致性
        if is_training:
            self._feature_dim = X.shape[1]
        elif self._feature_dim is not None and X.shape[1] != self._feature_dim:
            raise InvalidInputError(
                f"特征维度不匹配: 训练时使用了 {self._feature_dim} 维特征，"
                f"但输入数据有 {X.shape[1]} 维"
            )
        
        return X, y
    
    def feature_engineering(self, X):
        """
        特征工程：标准化特征
        
        Args:
            X: 输入特征矩阵
            
        Returns:
            标准化后的特征矩阵
        """
        X, _ = self._validate_input(X)
        X_scaled = self.scaler.fit_transform(X)
        self._is_scaler_fitted = True
        return X_scaled
    
    def train(self, X_train, y_train):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
        """
        X_train, y_train = self._validate_input(X_train, y_train, is_training=True)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        self._is_scaler_fitted = True
        
        try:
            self.model.fit(X_train_scaled, y_train)
            self._is_fitted = True
        except Exception as e:
            self._is_fitted = False
            raise RuntimeError(f"模型训练失败: {e}")
    
    def predict(self, X_test):
        """
        预测
        
        Args:
            X_test: 测试特征
            
        Returns:
            预测结果
        """
        if not self._is_fitted:
            raise ModelNotFittedError(
                "模型尚未训练，请先调用 train() 方法训练模型"
            )
        
        if not self._is_scaler_fitted:
            raise ModelNotFittedError(
                "标准化器尚未拟合，请先调用 train() 或 feature_engineering() 方法"
            )
        
        X_test, _ = self._validate_input(X_test)
        
        try:
            X_test_scaled = self.scaler.transform(X_test)
            return self.model.predict(X_test_scaled)
        except Exception as e:
            raise RuntimeError(f"预测失败: {e}")
    
    def predict_proba(self, X_test):
        """
        预测概率
        
        Args:
            X_test: 测试特征
            
        Returns:
            各类别的预测概率
        """
        if not self._is_fitted:
            raise ModelNotFittedError(
                "模型尚未训练，请先调用 train() 方法训练模型"
            )
        
        if not self._is_scaler_fitted:
            raise ModelNotFittedError(
                "标准化器尚未拟合，请先调用 train() 或 feature_engineering() 方法"
            )
        
        X_test, _ = self._validate_input(X_test)
        
        try:
            X_test_scaled = self.scaler.transform(X_test)
            return self.model.predict_proba(X_test_scaled)
        except Exception as e:
            raise RuntimeError(f"概率预测失败: {e}")
    
    def evaluate(self, y_true, y_pred):
        """
        计算评估指标：准确率和 F1 分数
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            
        Returns:
            包含 accuracy 和 f1_score 的字典
        """
        if y_true is None or y_pred is None:
            raise InvalidInputError("真实标签和预测标签都不能为 None")
        
        if len(y_true) != len(y_pred):
            raise InvalidInputError(
                f"标签长度不匹配: y_true 有 {len(y_true)} 个，y_pred 有 {len(y_pred)} 个"
            )
        
        if len(y_true) == 0:
            raise InvalidInputError("标签不能为空")
        
        try:
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            return {
                "accuracy": accuracy,
                "f1_score": f1
            }
        except Exception as e:
            raise RuntimeError(f"评估指标计算失败: {e}")
    
    def is_fitted(self):
        """检查模型是否已训练"""
        return self._is_fitted
    
    def get_feature_dim(self):
        """获取训练时的特征维度"""
        return self._feature_dim
    
    def reset(self):
        """重置模型状态"""
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=self.model.max_iter,
            random_state=self.model.random_state
        )
        self._is_fitted = False
        self._is_scaler_fitted = False
        self._feature_dim = None


def main():
    # 加载数据
    data = load_iris()
    X, y = data.data, data.target
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 创建并训练模型
    ml_model = MLModel(max_iter=200, random_state=42)
    ml_model.train(X_train, y_train)
    
    # 预测和评估
    y_pred = ml_model.predict(X_test)
    metrics = ml_model.evaluate(y_test, y_pred)
    
    print("评估结果:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"F1 分数: {metrics['f1_score']:.4f}")


if __name__ == "__main__":
    main()
