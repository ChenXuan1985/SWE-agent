# PyTorch + Hugging Face 文本分类 Bug 报告

## 问题描述

`model_utils.py` 中的文本分类工具库存在多个 bug，导致测试无法通过。

## 报错信息

运行 `python -m pytest test_model_utils.py -v` 时出现以下错误：

### 1. TextDataset 返回维度错误
```
RuntimeError: Expected 1D tensor, got 2D tensor instead
```
`TextDataset.__getitem__` 返回的 tensor 保留了 batch 维度，需要 squeeze。

### 2. 设备不匹配错误
```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cpu and cuda:0!
```
`TextClassifier` 没有正确设置默认设备。

### 3. 训练时损失函数错误
```
AttributeError: 'tuple' object has no attribute 'backward'
```
`TextClassifier.train` 中获取损失的方式不正确。

### 4. 梯度裁剪函数错误
```
AttributeError: 'torch.nn.modules.module.Module' object has no attribute 'clip_grad_norm'
```
应该使用 `torch.nn.utils.clip_grad_norm_` 而不是 `model.clip_grad_norm`。

### 5. predict 方法 logits 获取错误
```
AttributeError: 'tuple' object has no attribute 'argmax'
```
`TextClassifier.predict` 中获取 logits 的方式不正确。

### 6. predict 方法 argmax 维度错误
```
RuntimeError: argmax(): argument 'dim' must be int, not None
```
`argmax` 调用时缺少 `dim` 参数。

### 7. predict_proba 方法 logits 获取错误
```
AttributeError: 'tuple' object has no attribute 'softmax'
```
`TextClassifier.predict_proba` 中获取 logits 的方式不正确。

### 8. predict_proba 方法 softmax 维度错误
```
RuntimeError: softmax(): argument 'dim' must be int, not None
```
`softmax` 调用时缺少 `dim` 参数。

### 9. evaluate 方法 accuracy_score 参数顺序错误
```
ValueError: Target is multiclass but average='binary'. Please choose another average setting.
```
`accuracy_score` 的参数顺序不正确。

### 10. save_model 方法错误
```
AttributeError: 'BertForSequenceClassification' object has no attribute 'save'
```
应该使用 `save_pretrained` 而不是 `save`。

## 期望行为

所有测试应该通过，API 接口保持不变。
