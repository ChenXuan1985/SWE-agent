import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

class MLModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=200)
        self._is_fitted = False
    
    def feature_engineering(self, X, fit: bool = True):
        """特征工程：标准化特征"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self._is_fitted = True
        else:
            if self._is_fitted:
                X_scaled = self.scaler.transform(X)
            else:
                raise ValueError("Scaler has not been fitted. Call feature_engineering with fit=True first.")
        return X_scaled
    
    def train(self, X_train, y_train):
        """训练模型"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        self._is_fitted = True
        self.model.fit(X_train_scaled, y_train)
    
    def predict(self, X_test):
        """预测"""
        if self._is_fitted:
            X_test_scaled = self.scaler.transform(X_test)
            return self.model.predict(X_test_scaled)
        raise ValueError("Model has not been trained. Call train first.")
    
    def evaluate(self, y_true, y_pred):
        """计算评估指标：准确率和 F1 分数"""
        accuracy = np.mean(y_true == y_pred)
        f1 = f1_score(y_true, y_pred, average='micro')
        return {
            "accuracy": accuracy,
            "f1_score": f1
        }

def main():
    # 加载数据
    data = load_iris()
    X, y = data.data, data.target
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 创建并训练模型
    ml_model = MLModel()
    ml_model.train(X_train, y_train)
    
    # 预测和评估
    y_pred = ml_model.predict(X_test)
    metrics = ml_model.evaluate(y_test, y_pred)
    
    print("评估结果:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"F1 分数: {metrics['f1_score']:.4f}")

if __name__ == "__main__":
    main()
