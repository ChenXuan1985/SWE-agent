import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score
from typing import List, Dict
import numpy as np


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer_name: str = "distilbert-base-uncased", max_length: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.texts = texts
        self.labels = labels
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


class TextClassifier:
    def __init__(self, model_name: str = "distilbert-base-uncased", num_labels: int = 2, device: str = None):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Bug 2 fixed: Auto-detect available device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.model = self.model.to(self.device)
    
    def train(self, train_texts: List[str], train_labels: List[int], 
              batch_size: int = 8, epochs: int = 3, learning_rate: float = 2e-5,
              max_grad_norm: float = 1.0) -> Dict[str, List[float]]:
        self.model.train()
        dataset = TextDataset(train_texts, train_labels, self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_loss = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in dataloader:
                optimizer.zero_grad()
                
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**inputs)
                
                # Bug 3 fixed: Use outputs.loss instead of outputs[0]
                loss = outputs.loss
                
                loss.backward()
                
                # Bug 4 fixed: Use clip_grad_norm_ instead of clip_grad_norm
                nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            total_loss.append(avg_loss)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
        
        return {"train_loss": total_loss}
    
    def predict(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        self.model.eval()
        dataset = TextDataset(texts, [0] * len(texts), self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        predictions = []
        
        with torch.no_grad():
            for batch in dataloader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                
                # Bug 5 fixed: Use outputs.logits instead of outputs[0]
                outputs = self.model(**inputs)
                logits = outputs.logits
                
                # Bug 6 fixed: Use dim=1 instead of dim=0
                preds = torch.argmax(logits, dim=1)
                predictions.extend(preds.cpu().numpy())
        
        return np.array(predictions)
    
    def predict_proba(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        self.model.eval()
        dataset = TextDataset(texts, [0] * len(texts), self.model_name)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        probabilities = []
        
        with torch.no_grad():
            for batch in dataloader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                
                # Bug 7 fixed: Use outputs.logits instead of outputs[0]
                outputs = self.model(**inputs)
                logits = outputs.logits
                
                # Bug 8 fixed: Use dim=1 instead of dim=0
                probs = torch.softmax(logits, dim=1)
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(probabilities)
    
    def evaluate(self, texts: List[str], labels: List[int], batch_size: int = 8) -> Dict[str, float]:
        predictions = self.predict(texts, batch_size)
        
        # Bug 9 fixed: Correct parameter order (y_true, y_pred)
        accuracy = accuracy_score(labels, predictions)
        return {"accuracy": accuracy}
    
    def save_model(self, save_path: str) -> None:
        # Bug 10 fixed: Use save_pretrained instead of torch.save
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
    
    def load_model(self, load_path: str) -> None:
        self.model = AutoModelForSequenceClassification.from_pretrained(load_path)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
        self.model = self.model.to(self.device)
