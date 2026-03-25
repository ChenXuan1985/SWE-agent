import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Test 1: TextDataset shape bug
print("=" * 60)
print("Test 1: TextDataset shape bug")
print("=" * 60)

class SimpleTextDataset(Dataset):
    def __init__(self):
        self.texts = ['Hello', 'World']
        self.labels = [0, 1]
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Buggy implementation - with extra batch dimension
        item = {
            'input_ids': torch.randn(1, 16),  # (1, 16) instead of (16,)
            'attention_mask': torch.ones(1, 16),
            'labels': torch.tensor([self.labels[idx]], dtype=torch.long)  # (1,) instead of scalar
        }
        return item

dataset = SimpleTextDataset()
dataloader = DataLoader(dataset, batch_size=2)
batch = next(iter(dataloader))

print(f"Buggy input_ids shape: {batch['input_ids'].shape} (should be: (2, 16))")
print(f"Buggy labels shape: {batch['labels'].shape} (should be: (2,))")

# Fixed version
class FixedTextDataset(SimpleTextDataset):
    def __getitem__(self, idx):
        item = {
            'input_ids': torch.randn(16),  # (16,) - remove batch dimension
            'attention_mask': torch.ones(16),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)  # scalar
        }
        return item

fixed_dataset = FixedTextDataset()
fixed_dataloader = DataLoader(fixed_dataset, batch_size=2)
fixed_batch = next(iter(fixed_dataloader))

print(f"\nFixed input_ids shape: {fixed_batch['input_ids'].shape}")
print(f"Fixed labels shape: {fixed_batch['labels'].shape}")

# Test 2: Device setting bug
print("\n" + "=" * 60)
print("Test 2: Device setting bug")
print("=" * 60)

# Buggy device detection
device_buggy = None
print(f"Buggy device: {device_buggy} (should be: 'cpu' or 'cuda')")

# Fixed device detection
if torch.cuda.is_available():
    device_fixed = "cuda"
else:
    device_fixed = "cpu"
print(f"Fixed device: {device_fixed}")

# Test 3: Output indexing bug vs proper attribute access
print("\n" + "=" * 60)
print("Test 3: Output access pattern demonstration")
print("=" * 60)

# Simulating transformers ModelOutput
class MockOutput:
    def __init__(self):
        self.loss = torch.tensor(0.5)
        self.logits = torch.randn(2, 2)
    
    def __getitem__(self, idx):
        if idx == 0:
            return self.loss
        elif idx == 1:
            return self.logits
        raise IndexError()

output = MockOutput()

# Buggy: using index access which can be problematic
try:
    buggy_loss = output[0]
    buggy_logits = output[1]
    print(f"Indexed access - loss: {buggy_loss.item()}, logits shape: {buggy_logits.shape}")
except Exception as e:
    print(f"Indexed access failed: {e}")

# Fixed: using proper attribute access
fixed_loss = output.loss
fixed_logits = output.logits
print(f"Attribute access - loss: {fixed_loss.item()}, logits shape: {fixed_logits.shape}")

# Test 4: Gradient clipping function name
print("\n" + "=" * 60)
print("Test 4: Gradient clipping function check")
print("=" * 60)

print("Has clip_grad_norm_ (correct):", hasattr(nn.utils, 'clip_grad_norm_'))
print("Has clip_grad_norm (deprecated/buggy):", hasattr(nn.utils, 'clip_grad_norm'))

# Test 5: argmax and softmax dimension bugs
print("\n" + "=" * 60)
print("Test 5: argmax/softmax dimension bugs")
print("=" * 60)

logits = torch.tensor([[2.0, 1.0], [0.5, 3.0]])  # Shape: (batch_size, num_classes) = (2, 2)
print(f"Logits:\n{logits}")
print(f"Logits shape: {logits.shape}")

# Buggy: dim=0 (wrong - reduces over batch dimension)
buggy_preds = torch.argmax(logits, dim=0)
print(f"\nBuggy argmax (dim=0): {buggy_preds.numpy()} - shape: {buggy_preds.shape}")

# Fixed: dim=1 (correct - reduces over class dimension)
fixed_preds = torch.argmax(logits, dim=1)
print(f"Fixed argmax (dim=1): {fixed_preds.numpy()} - shape: {fixed_preds.shape}")

# Softmax test
buggy_softmax = torch.softmax(logits, dim=0)
print(f"\nBuggy softmax (dim=0) row sums: {buggy_softmax.sum(dim=1).numpy()} (should be ~1.0)")

fixed_softmax = torch.softmax(logits, dim=1)
print(f"Fixed softmax (dim=1) row sums: {fixed_softmax.sum(dim=1).numpy()} (should be ~1.0)")

# Test 6: accuracy_score parameter order
print("\n" + "=" * 60)
print("Test 6: accuracy_score parameter order")
print("=" * 60)

from sklearn.metrics import accuracy_score

y_true = [1, 0, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0]

print(f"True labels: {y_true}")
print(f"Predictions: {y_pred}")

# Buggy order
buggy_acc = accuracy_score(y_pred, y_true)
print(f"Buggy order (y_pred, y_true): {buggy_acc:.3f}")

# Correct order
correct_acc = accuracy_score(y_true, y_pred)
print(f"Correct order (y_true, y_pred): {correct_acc:.3f}")

print("\n" + "=" * 60)
print("All bug demonstrations completed!")
print("=" * 60)
