import pytest
import numpy as np
import torch
import os
import shutil
from model_utils import TextDataset, TextClassifier

class TestTextDataset:
    def test_getitem_returns_correct_shape(self):
        texts = ["Hello world", "Test sentence"]
        labels = [0, 1]
        dataset = TextDataset(texts, labels, max_length=16)
        
        item = dataset[0]
        # 检查是否去掉了 batch 维度
        assert item["input_ids"].shape == (16,), f"Expected (16,), got {item['input_ids'].shape}"
        assert item["attention_mask"].shape == (16,), f"Expected (16,), got {item['attention_mask'].shape}"
        assert item["labels"].shape == (), f"Expected (), got {item['labels'].shape}"

class TestTextClassifier:
    @pytest.fixture
    def classifier(self):
        return TextClassifier(model_name="distilbert-base-uncased", num_labels=2)
    
    @pytest.fixture
    def sample_data(self):
        return {
            "train_texts": [
                "I love this movie! It's amazing!",
                "This film is terrible, I hate it.",
                "Great acting and wonderful plot.",
                "Worst movie I've ever seen."
            ],
            "train_labels": [1, 0, 1, 0],
            "test_texts": [
                "Absolutely fantastic film!",
                "Really bad movie, don't waste your time."
            ],
            "test_labels": [1, 0]
        }
    
    def test_device_setting(self, classifier):
        # 测试设备是否正确设置
        assert classifier.device is not None, "Device should be set"
        assert classifier.device in ["cpu", "cuda", "mps"], f"Invalid device: {classifier.device}"
    
    def test_train_loss_calculation(self, classifier, sample_data):
        # 测试训练流程
        result = classifier.train(
            sample_data["train_texts"],
            sample_data["train_labels"],
            batch_size=2,
            epochs=1
        )
        assert "train_loss" in result
        assert len(result["train_loss"]) == 1
        assert result["train_loss"][0] > 0
    
    def test_predict_returns_correct_shape(self, classifier, sample_data):
        # 测试预测输出形状
        predictions = classifier.predict(sample_data["test_texts"], batch_size=2)
        assert predictions.shape == (2,), f"Expected (2,), got {predictions.shape}"
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_predict_proba_returns_probabilities(self, classifier, sample_data):
        # 测试预测概率
        proba = classifier.predict_proba(sample_data["test_texts"], batch_size=2)
        assert proba.shape == (2, 2), f"Expected (2, 2), got {proba.shape}"
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5), "Probabilities should sum to 1"
        assert np.all(proba >= 0) and np.all(proba <= 1), "Probabilities should be between 0 and 1"
    
    def test_evaluate_accuracy(self, classifier, sample_data):
        # 测试评估准确率
        result = classifier.evaluate(sample_data["test_texts"], sample_data["test_labels"], batch_size=2)
        assert "accuracy" in result
        accuracy = result["accuracy"]
        assert 0.0 <= accuracy <= 1.0, f"Accuracy should be between 0 and 1, got {accuracy}"
    
    def test_save_and_load_model(self, classifier, sample_data, tmp_path):
        # 测试模型保存和加载
        save_path = tmp_path / "test_model"
        
        # 先训练一下
        classifier.train(
            sample_data["train_texts"],
            sample_data["train_labels"],
            batch_size=2,
            epochs=1
        )
        
        # 保存模型
        classifier.save_model(str(save_path))
        
        # 检查文件是否存在
        assert os.path.exists(save_path / "config.json")
        assert os.path.exists(save_path / "tokenizer_config.json")
        
        # 加载模型
        new_classifier = TextClassifier(model_name="distilbert-base-uncased", num_labels=2)
        new_classifier.load_model(str(save_path))
        
        # 验证两个模型的预测结果一致
        pred1 = classifier.predict(sample_data["test_texts"], batch_size=2)
        pred2 = new_classifier.predict(sample_data["test_texts"], batch_size=2)
        np.testing.assert_array_equal(pred1, pred2)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
