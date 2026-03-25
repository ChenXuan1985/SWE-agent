"""
测试文件 - 不要修改此文件
用于验证 model_utils.py 中的 bug 是否被正确修复
"""

import pytest
import torch
import numpy as np
import tempfile
import os
from model_utils import TextDataset, TextClassifier, create_dummy_data


class TestTextDataset:
    """测试 TextDataset 类"""
    
    def test_dataset_length(self):
        """测试数据集长度"""
        texts, labels = create_dummy_data(10)
        dataset = TextDataset(texts, labels)
        assert len(dataset) == 10
    
    def test_dataset_getitem_shape(self):
        """测试 __getitem__ 返回的 tensor 形状是否正确"""
        texts, labels = create_dummy_data(10)
        dataset = TextDataset(texts, labels)
        
        item = dataset[0]
        
        # Bug 1 测试: input_ids 和 attention_mask 应该是 1D tensor，不是 2D
        assert item["input_ids"].dim() == 1, f"input_ids 应该是 1D tensor，但得到 {item['input_ids'].dim()}D"
        assert item["attention_mask"].dim() == 1, f"attention_mask 应该是 1D tensor，但得到 {item['attention_mask'].dim()}D"
        assert item["input_ids"].shape[0] == 128, f"input_ids 长度应该是 128，但得到 {item['input_ids'].shape[0]}"
        assert item["labels"].dim() == 0, f"labels 应该是 0D tensor (scalar)，但得到 {item['labels'].dim()}D"


class TestTextClassifier:
    """测试 TextClassifier 类"""
    
    @pytest.fixture
    def classifier(self):
        """创建分类器实例"""
        return TextClassifier(num_labels=2)
    
    @pytest.fixture
    def sample_data(self):
        """创建样本数据"""
        return create_dummy_data(10)
    
    def test_device_initialization(self, classifier):
        """测试设备初始化"""
        # Bug 2 测试: 应该自动检测可用设备
        assert classifier.device is not None, "device 不应该为 None"
        if torch.cuda.is_available():
            assert classifier.device == "cuda", "CUDA 可用但未使用"
        else:
            assert classifier.device == "cpu", "CUDA 不可用但 device 不是 cpu"
    
    def test_train_loss_computation(self, classifier, sample_data):
        """测试训练过程中的损失计算"""
        texts, labels = sample_data
        
        # Bug 3 测试: 应该能正确获取 loss
        # 如果 bug 存在，会抛出 KeyError 或 AttributeError
        try:
            classifier.train(texts, labels, epochs=1, batch_size=2)
        except (KeyError, AttributeError) as e:
            pytest.fail(f"训练失败，可能是因为 loss 获取方式错误: {e}")
    
    def test_gradient_clipping(self, classifier, sample_data):
        """测试梯度裁剪"""
        texts, labels = sample_data
        
        # Bug 4 测试: 应该使用正确的梯度裁剪函数
        # clip_grad_value_ 会抛出警告或错误
        try:
            classifier.train(texts, labels, epochs=1, batch_size=2, max_grad_norm=1.0)
        except Exception as e:
            pytest.fail(f"梯度裁剪失败: {e}")
    
    def test_predict_output_shape(self, classifier, sample_data):
        """测试预测输出形状"""
        texts, labels = sample_data
        
        # 先训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        predictions = classifier.predict(texts[:2])
        
        # Bug 5 & 6 测试: 应该返回正确形状的预测结果
        assert isinstance(predictions, np.ndarray), "预测结果应该是 numpy array"
        assert predictions.shape == (2,), f"预测结果形状应该是 (2,)，但得到 {predictions.shape}"
    
    def test_predict_proba_output_shape(self, classifier, sample_data):
        """测试概率预测输出形状"""
        texts, labels = sample_data
        
        # 先训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        probas = classifier.predict_proba(texts[:2])
        
        # Bug 7 & 8 测试: 应该返回正确形状的概率
        assert isinstance(probas, np.ndarray), "概率应该是 numpy array"
        assert probas.shape == (2, 2), f"概率形状应该是 (2, 2)，但得到 {probas.shape}"
        
        # 检查概率和是否为 1
        for proba in probas:
            assert abs(proba.sum() - 1.0) < 1e-5, f"概率和应该为 1，但得到 {proba.sum()}"
    
    def test_evaluate_accuracy(self, classifier, sample_data):
        """测试评估函数"""
        texts, labels = sample_data
        
        # 先训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # Bug 9 测试: accuracy_score 参数顺序应该正确
        results = classifier.evaluate(texts, labels)
        
        assert "accuracy" in results, "结果应该包含 accuracy"
        assert 0 <= results["accuracy"] <= 1, f"accuracy 应该在 [0, 1] 范围内，但得到 {results['accuracy']}"
    
    def test_save_and_load_model(self, classifier, sample_data):
        """测试模型保存和加载"""
        texts, labels = sample_data
        
        # 先训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 获取保存前的预测
        predictions_before = classifier.predict(texts[:2])
        
        # Bug 10 测试: 应该能正确保存和加载模型
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "model")
            
            try:
                classifier.save_model(save_path)
            except Exception as e:
                pytest.fail(f"保存模型失败: {e}")
            
            # 创建新分类器并加载
            new_classifier = TextClassifier(num_labels=2)
            try:
                new_classifier.load_model(save_path)
            except Exception as e:
                pytest.fail(f"加载模型失败: {e}")
            
            # 验证预测结果一致
            predictions_after = new_classifier.predict(texts[:2])
            assert np.array_equal(predictions_before, predictions_after), "加载后的预测结果应该与保存前一致"


class TestIntegration:
    """集成测试"""
    
    def test_full_pipeline(self):
        """测试完整流程"""
        # 创建数据
        texts, labels = create_dummy_data(20)
        
        # 创建分类器
        classifier = TextClassifier(num_labels=2)
        
        # 训练
        classifier.train(texts, labels, epochs=2, batch_size=4)
        
        # 预测
        predictions = classifier.predict(texts[:5])
        assert len(predictions) == 5
        
        # 概率预测
        probas = classifier.predict_proba(texts[:5])
        assert probas.shape == (5, 2)
        
        # 评估
        results = classifier.evaluate(texts, labels)
        assert "accuracy" in results
        
        # 保存和加载
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "model")
            classifier.save_model(save_path)
            
            new_classifier = TextClassifier(num_labels=2)
            new_classifier.load_model(save_path)
            
            new_predictions = new_classifier.predict(texts[:5])
            assert np.array_equal(predictions, new_predictions)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
