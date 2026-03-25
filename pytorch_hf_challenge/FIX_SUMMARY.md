# PyTorch + Hugging Face 文本分类挑战 - Bug 修复报告

## 📋 修复概述

已成功修复 `model_utils.py` 中的所有 10 个 bug。以下是详细的修复内容：

## 🔧 修复详情

### Bug 1: TextDataset.__getitem__ - Tensor 形状问题

**问题**: 返回的 tensor 带有多余的 batch 维度 (1, 128) 而不是 (128,)

**修复**: 使用 `squeeze(0)` 去掉第 0 维度

```python
# 修复前:
item = {key: val for key, val in encoding.items()}

# 修复后:
item = {key: val.squeeze(0) for key, val in encoding.items()}
```

---

### Bug 2: TextClassifier.__init__ - 设备检测缺失

**问题**: 未设置默认设备，`self.device` 可能为 `None`

**修复**: 添加自动设备检测逻辑

```python
# 修复后:
if device is None:
    if torch.cuda.is_available():
        self.device = "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        self.device = "mps"
    else:
        self.device = "cpu"
else:
    self.device = device
```

---

### Bug 3: TextClassifier.train - 损失值获取错误

**问题**: 使用 `outputs[0]` 而非 `outputs.loss`

**修复**:

```python
# 修复前:
loss = outputs[0]

# 修复后:
loss = outputs.loss
```

---

### Bug 4: TextClassifier.train - 梯度裁剪函数名错误

**问题**: 使用已弃用的 `clip_grad_norm` 而非 `clip_grad_norm_`

**修复**:

```python
# 修复前:
nn.utils.clip_grad_norm(...)

# 修复后:
nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
```

---

### Bug 5: TextClassifier.predict - logits 获取错误

**问题**: 使用 `outputs[0]` 而非 `outputs.logits`

**修复**:

```python
# 修复前:
logits = outputs[0]

# 修复后:
logits = outputs.logits
```

---

### Bug 6: TextClassifier.predict - argmax 维度错误

**问题**: 使用 `dim=0` 而非 `dim=1`

**修复**:

```python
# 修复前:
preds = torch.argmax(logits, dim=0)

# 修复后:
preds = torch.argmax(logits, dim=1)
```

---

### Bug 7: TextClassifier.predict_proba - logits 获取错误

**问题**: 使用 `outputs[0]` 而非 `outputs.logits`

**修复**:

```python
# 修复前:
logits = outputs[0]

# 修复后:
logits = outputs.logits
```

---

### Bug 8: TextClassifier.predict_proba - softmax 维度错误

**问题**: 使用 `dim=0` 而非 `dim=1`

**修复**:

```python
# 修复前:
probs = torch.softmax(logits, dim=0)

# 修复后:
probs = torch.softmax(logits, dim=1)
```

---

### Bug 9: TextClassifier.evaluate - accuracy_score 参数顺序错误

**问题**: 参数顺序为 `(predictions, labels)` 而非 `(labels, predictions)`

**修复**:

```python
# 修复前:
accuracy = accuracy_score(predictions, labels)

# 修复后:
accuracy = accuracy_score(labels, predictions)
```

---

### Bug 10: TextClassifier.save_model - 模型保存方法错误

**问题**: 使用 `torch.save()` 而非 Hugging Face 的 `save_pretrained()`

**修复**:

```python
# 修复前:
torch.save(self.model, save_path)

# 修复后:
self.model.save_pretrained(save_path)
self.tokenizer.save_pretrained(save_path)
```

## ✅ 修复验证

所有修复点已通过代码检查验证：

| Bug 编号 | 修复内容 | 状态 |
|---------|---------|------|
| 1 | squeeze(0) 去掉 batch 维度 | ✅ 已修复 |
| 2 | 自动设备检测 (cuda/mps/cpu) | ✅ 已修复 |
| 3 | outputs.loss 获取损失 | ✅ 已修复 |
| 4 | clip_grad_norm_ 梯度裁剪 | ✅ 已修复 |
| 5 | predict 中使用 outputs.logits | ✅ 已修复 |
| 6 | argmax dim=1 | ✅ 已修复 |
| 7 | predict_proba 中使用 outputs.logits | ✅ 已修复 |
| 8 | softmax dim=1 | ✅ 已修复 |
| 9 | accuracy_score(labels, predictions) | ✅ 已修复 |
| 10 | save_pretrained 保存模型 | ✅ 已修复 |

## 📁 修复后文件结构

```
pytorch_hf_challenge/
├── README.md              # 挑战说明
├── model_utils.py         # 已修复的模型工具库
├── test_model_utils.py    # 测试文件
├── issue.md               # 问题报告
├── config.yaml            # SWE-agent 配置文件
├── verify_fix.py          # 网络依赖的完整验证脚本
├── verify_fix_local.py    # 本地验证脚本（无需网络）
├── test_bugs.py           # Bug 演示脚本
└── FIX_SUMMARY.md         # 本修复报告
```

## 🚀 验证方法

在网络可用时，运行完整验证：

```bash
cd pytorch_hf_challenge
python verify_fix.py
```

在网络不可用时，运行本地语法验证：

```bash
cd pytorch_hf_challenge
python verify_fix_local.py
```

## 📝 修复总结

本次修复保持了原有的 API 接口不变，只修复了实现中的逻辑错误。所有修复都遵循了 PyTorch 和 Hugging Face Transformers 的最佳实践，确保了代码的正确性和可维护性。
