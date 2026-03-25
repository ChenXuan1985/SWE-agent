"""
PyTorch + Hugging Face 文本分类工具库
包含 10 个需要修复的 bug
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
from pathlib import Path
from typing import List, Union, Optional


class TextDataset(Dataset):
    """文本数据集类"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer_name: str = "bert-base-uncased", max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Fix 1: squeeze 去掉 batch 维度
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class TextClassifier:
    """基于 Hugging Face Transformers 的文本分类器"""
    
    def __init__(self, model_name: str = "bert-base-uncased", num_labels: int = 2, device: Optional[str] = None):
        """
        初始化分类器
        
        Args:
            model_name: 预训练模型名称
            num_labels: 分类标签数量
            device: 计算设备
        """
        self.model_name = model_name
        self.num_labels = num_labels
        
        # Fix 2: 检测可用设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def train(self, train_texts: List[str], train_labels: List[int], epochs: int = 3, batch_size: int = 16, lr: float = 2e-5):
        """
        训练模型
        
        Args:
            train_texts: 训练文本列表
            train_labels: 训练标签列表
            epochs: 训练轮数
            batch_size: 批次大小
            lr: 学习率
        """
        dataset = TextDataset(train_texts, train_labels, self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = AdamW(self.model.parameters(), lr=lr)
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                # Fix 3: 使用 outputs.loss 获取损失
                loss = outputs.loss
                
                loss.backward()
                
                # Fix 4: 使用 torch.nn.utils.clip_grad_norm_ 进行梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    def predict(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """
        预测标签
        
        Args:
            texts: 待预测文本列表
            batch_size: 批次大小
            
        Returns:
            预测标签数组
        """
        dataset = TextDataset(texts, [0] * len(texts), self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size)
        
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Fix 5: 使用 outputs.logits 获取 logits
                # Fix 6: argmax 使用 dim=1
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(preds)
        
        return np.array(predictions)
    
    def predict_proba(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """
        预测概率
        
        Args:
            texts: 待预测文本列表
            batch_size: 批次大小
            
        Returns:
            预测概率数组
        """
        dataset = TextDataset(texts, [0] * len(texts), self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size)
        
        self.model.eval()
        probabilities = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Fix 7: 使用 outputs.logits 获取 logits
                # Fix 8: softmax 使用 dim=1
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probabilities.extend(probs)
        
        return np.array(probabilities)
    
    def evaluate(self, texts: List[str], labels: List[int], batch_size: int = 16) -> dict:
        """
        评估模型
        
        Args:
            texts: 评估文本列表
            labels: 真实标签列表
            batch_size: 批次大小
            
        Returns:
            包含准确率的字典
        """
        predictions = self.predict(texts, batch_size)
        
        # Fix 9: accuracy_score 参数顺序应该是 (y_true, y_pred)
        accuracy = accuracy_score(labels, predictions)
        
        return {'accuracy': accuracy}
    
    def save_model(self, save_path: Union[str, Path]):
        """
        保存模型
        
        Args:
            save_path: 保存路径
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Fix 10: 使用 save_pretrained 保存模型
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
    
    def load_model(self, load_path: Union[str, Path]):
        """
        加载模型
        
        Args:
            load_path: 加载路径
        """
        load_path = Path(load_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(load_path)
        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
