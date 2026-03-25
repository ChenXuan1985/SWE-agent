# Bug 报告：model_utils.py 存在多个错误

## 问题描述

在运行 `test_model_utils.py` 测试时，发现 `model_utils.py` 中存在多个 bug，导致测试失败。

## 报错信息

### Bug 1: TextDataset.__getitem__ 返回的 tensor 形状错误

```
AssertionError: input_ids 应该是 1D tensor，但得到 2D
```

**原因**: tokenizer 返回的 tensor 包含 batch 维度 (shape: [1, 128])，需要使用 `squeeze(0)` 去掉。

### Bug 2: TextClassifier 没有自动检测设备

```
AssertionError: CUDA 可用但未使用
```

**原因**: `__init__` 中硬编码 `self.device = "cpu"`，应该自动检测 CUDA 是否可用。

### Bug 3: 训练时损失获取错误

```
KeyError: 'loss'
```

**原因**: 应该使用 `outputs.loss` 而不是 `outputs["loss"]` 来获取损失值。

### Bug 4: 梯度裁剪函数错误

```
UserWarning: torch.nn.utils.clip_grad_value_ is deprecated
```

**原因**: 应该使用 `clip_grad_norm_` 而不是 `clip_grad_value_` 进行梯度裁剪。

### Bug 5 & 6: predict 方法 logits 获取和 argmax 维度错误

```
KeyError: 'logits'
AssertionError: 预测结果形状应该是 (2,)，但得到 (1,)
```

**原因**: 
- 应该使用 `outputs.logits` 而不是 `outputs["logits"]`
- argmax 应该使用 `dim=1` 而不是 `dim=-1`

### Bug 7 & 8: predict_proba 方法 logits 获取和 softmax 维度错误

```
KeyError: 'logits'
AssertionError: 概率形状应该是 (2, 2)，但得到 (1, 2)
```

**原因**:
- 应该使用 `outputs.logits` 而不是 `outputs["logits"]`
- softmax 应该使用 `dim=1` 而不是 `dim=-1`

### Bug 9: evaluate 方法 accuracy_score 参数顺序错误

```
AssertionError: accuracy 应该在 [0, 1] 范围内
```

**原因**: `accuracy_score` 参数顺序应该是 `(y_true, y_pred)`，即 `(labels, predictions)`。

### Bug 10: save_model 方法保存模型错误

```
AttributeError: 'dict' object has no attribute 'config'
```

**原因**: 应该使用 `self.model.save_pretrained(save_path)` 而不是 `torch.save(self.model, save_path)`。

## 预期修复

请修复上述所有 bug，确保所有测试通过。
