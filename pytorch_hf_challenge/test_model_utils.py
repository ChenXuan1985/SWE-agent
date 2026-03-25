"""
PyTorch + Hugging Face 文本分类工具库的测试文件
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

from model_utils import TextDataset, TextClassifier


class TestTextDataset:
    """测试 TextDataset 类"""
    
    def test_dataset_length(self):
        """测试数据集长度"""
        texts = ["This is a test", "Another test"]
        labels = [0, 1]
        dataset = TextDataset(texts, labels)
        assert len(dataset) == 2
    
    def test_dataset_getitem_shape(self):
        """测试 __getitem__ 返回的 tensor 形状 - 测试 Bug 1"""
        texts = ["This is a test sentence"]
        labels = [0]
        dataset = TextDataset(texts, labels, max_length=32)
        
        item = dataset[0]
        
        # 检查返回的 tensor 是 1D 的（已经 squeeze 过）
        assert item['input_ids'].dim() == 1, f"input_ids 应该是 1D，但得到 {item['input_ids'].dim()}D"
        assert item['attention_mask'].dim() == 1, f"attention_mask 应该是 1D，但得到 {item['attention_mask'].dim()}D"
        assert item['labels'].dim() == 0, f"labels 应该是 0D (scalar)，但得到 {item['labels'].dim()}D"
        
        # 检查形状
        assert item['input_ids'].shape[0] == 32
        assert item['attention_mask'].shape[0] == 32
    
    def test_dataset_getitem_values(self):
        """测试 __getitem__ 返回的值"""
        texts = ["Hello world"]
        labels = [1]
        dataset = TextDataset(texts, labels, max_length=16)
        
        item = dataset[0]
        
        # 检查数据类型
        assert isinstance(item['input_ids'], torch.Tensor)
        assert isinstance(item['attention_mask'], torch.Tensor)
        assert isinstance(item['labels'], torch.Tensor)
        
        # 检查 labels 值
        assert item['labels'].item() == 1


class TestTextClassifier:
    """测试 TextClassifier 类"""
    
    @pytest.fixture
    def sample_data(self):
        """提供样本数据"""
        texts = [
            "This is a positive review",
            "This is a negative review",
            "Another positive example",
            "Another negative example"
        ]
        labels = [1, 0, 1, 0]
        return texts, labels
    
    def test_init_device_detection(self):
        """测试初始化时设备检测 - 测试 Bug 2"""
        classifier = TextClassifier(num_labels=2)
        
        # 检查设备是否被正确设置
        assert classifier.device is not None
        assert isinstance(classifier.device, str)
        # 设备应该是 cuda 或 cpu
        assert classifier.device in ['cuda', 'cpu'] or classifier.device.startswith('cuda:')
    
    def test_init_model_on_device(self):
        """测试模型是否在正确的设备上"""
        classifier = TextClassifier(num_labels=2)
        
        # 检查模型参数是否在正确的设备上
        model_device = next(classifier.model.parameters()).device
        expected_device = torch.device(classifier.device)
        assert model_device == expected_device
    
    def test_train_no_error(self, sample_data):
        """测试训练过程不报错 - 测试 Bug 3 和 Bug 4"""
        texts, labels = sample_data
        classifier = TextClassifier(num_labels=2)
        
        # 应该能正常训练而不抛出异常
        try:
            classifier.train(texts, labels, epochs=1, batch_size=2)
        except (AttributeError, TypeError) as e:
            pytest.fail(f"训练过程中出现错误: {e}")
    
    def test_predict_output_shape(self, sample_data):
        """测试预测输出形状 - 测试 Bug 5 和 Bug 6"""
        texts, labels = sample_data
        classifier = TextClassifier(num_labels=2)
        
        # 先简单训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 预测
        test_texts = texts[:2]
        predictions = classifier.predict(test_texts, batch_size=2)
        
        # 检查输出形状
        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (2,), f"预测形状应该是 (2,)，但得到 {predictions.shape}"
        
        # 检查预测值是有效的类别
        assert all(p in [0, 1] for p in predictions)
    
    def test_predict_proba_output_shape(self, sample_data):
        """测试预测概率输出形状 - 测试 Bug 7 和 Bug 8"""
        texts, labels = sample_data
        classifier = TextClassifier(num_labels=2)
        
        # 先简单训练一下
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 预测概率
        test_texts = texts[:2]
        probabilities = classifier.predict_proba(test_texts, batch_size=2)
        
        # 检查输出形状
        assert isinstance(probabilities, np.ndarray)
        assert probabilities.shape == (2, 2), f"概率形状应该是 (2, 2)，但得到 {probabilities.shape}"
        
        # 检查概率和为 1
        assert np.allclose(probabilities.sum(axis=1), 1.0), "概率和应该为 1"
        
        # 检查概率在 0-1 之间
        assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    
    def test_evaluate_accuracy(self, sample_data):
        """测试评估准确率 - 测试 Bug 9"""
        texts, labels = sample_data
        classifier = TextClassifier(num_labels=2)
        
        # 训练
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 评估
        result = classifier.evaluate(texts, labels, batch_size=2)
        
        # 检查结果
        assert 'accuracy' in result
        assert isinstance(result['accuracy'], float)
        assert 0.0 <= result['accuracy'] <= 1.0
    
    def test_save_and_load_model(self, sample_data):
        """测试保存和加载模型 - 测试 Bug 10"""
        texts, labels = sample_data
        classifier = TextClassifier(num_labels=2)
        
        # 训练
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 保存模型
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_model"
            
            try:
                classifier.save_model(save_path)
            except AttributeError as e:
                pytest.fail(f"保存模型时出现错误: {e}")
            
            # 检查文件是否被创建
            assert save_path.exists()
            assert (save_path / "config.json").exists() or (save_path / "model.bin").exists()
            
            # 加载模型
            new_classifier = TextClassifier(num_labels=2)
            new_classifier.load_model(save_path)
            
            # 验证加载的模型可以预测
            predictions = new_classifier.predict(texts[:2], batch_size=2)
            assert predictions.shape == (2,)
    
    def test_end_to_end(self, sample_data):
        """端到端测试"""
        texts, labels = sample_data
        
        # 创建分类器
        classifier = TextClassifier(num_labels=2)
        
        # 训练
        classifier.train(texts, labels, epochs=1, batch_size=2)
        
        # 预测
        predictions = classifier.predict(texts)
        assert len(predictions) == len(texts)
        
        # 预测概率
        probabilities = classifier.predict_proba(texts)
        assert probabilities.shape == (len(texts), 2)
        
        # 评估
        result = classifier.evaluate(texts, labels)
        assert 'accuracy' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
