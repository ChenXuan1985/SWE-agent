"""
PyTorch + Hugging Face 文本分类工具库
包含多个 bug 需要修复
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from sklearn.metrics import accuracy_score
import numpy as np
from typing import List, Optional, Tuple


class TextDataset(Dataset):
    """文本数据集类"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer_name: str = "distilbert-base-uncased", max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Bug 1 修复: 使用 squeeze(0) 去掉 batch 维度
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


class TextClassifier:
    """文本分类器类"""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", num_labels: int = 2):
        self.model_name = model_name
        self.num_labels = num_labels
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Bug 2 修复: 自动检测可用设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def train(
        self, 
        train_texts: List[str], 
        train_labels: List[int],
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        max_grad_norm: float = 1.0
    ) -> None:
        """训练模型"""
        
        self.model.to(self.device)
        self.model.train()
        
        dataset = TextDataset(train_texts, train_labels, self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        for epoch in range(epochs):
            total_loss = 0
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                # Bug 3 修复: 使用 outputs.loss 获取损失
                loss = outputs.loss
                
                loss.backward()
                
                # Bug 4 修复: 使用 clip_grad_norm_ 进行梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """预测文本类别"""
        
        self.model.to(self.device)
        self.model.eval()
        
        predictions = []
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    text,
                    max_length=128,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                
                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Bug 5 修复: 使用 outputs.logits 获取 logits
                logits = outputs.logits
                
                # Bug 6 修复: 使用 dim=1 进行 argmax
                pred = torch.argmax(logits, dim=1)
                predictions.append(pred.item())
        
        return np.array(predictions)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """预测文本类别概率"""
        
        self.model.to(self.device)
        self.model.eval()
        
        all_probas = []
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    text,
                    max_length=128,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                
                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Bug 7 修复: 使用 outputs.logits 获取 logits
                logits = outputs.logits
                
                # Bug 8 修复: 使用 dim=1 进行 softmax
                probas = torch.softmax(logits, dim=1)
                all_probas.append(probas.cpu().numpy())
        
        return np.vstack(all_probas)
    
    def evaluate(self, texts: List[str], labels: List[int]) -> dict:
        """评估模型性能"""
        
        predictions = self.predict(texts)
        
        # Bug 9 修复: accuracy_score 参数顺序应该是 (y_true, y_pred)
        accuracy = accuracy_score(labels, predictions)
        
        return {
            "accuracy": accuracy,
            "num_samples": len(texts)
        }
    
    def save_model(self, save_path: str) -> None:
        """保存模型"""
        
        # Bug 10 修复: 使用 save_pretrained 保存模型
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
    
    def load_model(self, load_path: str) -> None:
        """加载模型"""
        self.model = AutoModelForSequenceClassification.from_pretrained(load_path)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)


def create_dummy_data(num_samples: int = 10) -> Tuple[List[str], List[int]]:
    """创建虚拟数据用于测试"""
    
    texts = [
        "This is a positive example.",
        "This is a negative example.",
        "Great product, I love it!",
        "Terrible experience, would not recommend.",
        "Amazing quality and fast shipping.",
        "Very disappointed with the purchase.",
        "Excellent customer service!",
        "Worst product ever, total waste of money.",
        "Highly recommended to everyone!",
        "Complete disaster, avoid at all costs."
    ] * (num_samples // 10 + 1)
    
    labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * (num_samples // 10 + 1)
    
    return texts[:num_samples], labels[:num_samples]
