# Bug 报告：PyTorch + Hugging Face 文本分类工具库问题

## 问题描述

在使用 `model_utils.py` 进行文本分类时，出现了多个问题导致代码无法正常运行。需要修复以下 bug。

## 报错信息汇总

### 问题 1: TextDataset.__getitem__ 返回的 tensor 形状错误

**现象**: DataLoader 返回的 batch 维度不正确，导致模型训练时出现形状不匹配错误。

**错误信息**:
```
RuntimeError: Expected 3-dimensional input for 3-dimensional weight [64, 768, 3], but got 4-dimensional input of size [8, 1, 128, 768] instead
```

**可能原因**: `TextDataset.__getitem__` 返回的 tensor 没有去掉 batch 维度，每个 tensor 形状是 (1, 128) 而不是 (128,)。


### 问题 2: TextClassifier.__init__ 没有设置默认设备

**现象**: 训练时出现设备不匹配错误，因为模型和数据在不同设备上。

**错误信息**:
```
RuntimeError: Tensor for 'out' is on CPU, Tensor for argument #1 'self' is on CPU, but expected them to be on GPU (under AutoCastVariables)
```

**可能原因**: 没有检测可用设备并设置默认值，`self.device` 可能为 `None`。


### 问题 3: TextClassifier.train 损失函数获取错误

**现象**: 训练时损失值计算错误，或者训练在 CPU 上但数据在 GPU 上。

**错误信息**:
```
TypeError: 'SequenceClassifierOutput' object is not subscriptable
```

**可能原因**: 使用 `outputs[0]` 而不是 `outputs.loss` 来获取损失值。


### 问题 4: TextClassifier.train 梯度裁剪函数错误

**现象**: 梯度裁剪不生效，可能导致训练不稳定。

**错误信息**:
```
AttributeError: module 'torch.nn.utils' has no attribute 'clip_grad_norm'
```

**可能原因**: 使用了已废弃的 `clip_grad_norm`，正确的函数名是 `clip_grad_norm_`（带下划线后缀）。


### 问题 5: TextClassifier.predict logits 获取错误

**现象**: 预测结果不可用，出现索引错误。

**错误信息**:
```
IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)
```

**可能原因**: 使用 `outputs[0]` 而不是 `outputs.logits` 来获取 logits。


### 问题 6: TextClassifier.predict argmax 的 dim 错误

**现象**: 预测结果形状错误，返回的是每个 batch 的预测而不是每个样本的预测。

**错误信息**:
```
ValueError: all the input arrays must have same number of dimensions, but the array at index 0 has 1 dimension(s) and the array at index 1 has 2 dimension(s)
```

**可能原因**: `torch.argmax(logits, dim=0)` 应该是 `dim=1`。


### 问题 7: TextClassifier.predict_proba logits 获取错误

**现象**: 概率计算错误，与 predict 方法类似的问题。

**可能原因**: 使用 `outputs[0]` 而不是 `outputs.logits` 来获取 logits。


### 问题 8: TextClassifier.predict_proba softmax 的 dim 错误

**现象**: 概率归一化错误，每行概率之和不为 1。

**错误信息**:
```
AssertionError: Probabilities should sum to 1
```

**可能原因**: `torch.softmax(logits, dim=0)` 应该是 `dim=1`。


### 问题 9: TextClassifier.evaluate accuracy_score 参数顺序错误

**现象**: 准确率计算结果始终为 0 或错误值。

**可能原因**: `accuracy_score(predictions, labels)` 参数顺序错误，应该是 `accuracy_score(labels, predictions)`。


### 问题 10: TextClassifier.save_model 保存模型方法错误

**现象**: 模型保存后无法正确加载，或与 Hugging Face 格式不兼容。

**错误信息**:
```
AttributeError: Can't get attribute 'BertForSequenceClassification' on <module '__main__'>
```

**可能原因**: 使用 `torch.save()` 而不是 Hugging Face 的 `save_pretrained()` 方法。


## 测试方法

运行以下命令测试修复情况：

```bash
cd pytorch_hf_challenge
python -m pytest test_model_utils.py -v
```

## 预期结果

修复后所有测试应该通过，API 接口保持不变。
