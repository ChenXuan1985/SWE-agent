# PyTorch + Hugging Face 文本分类挑战

这是一个用于考察 AI Agent 在 PyTorch 和 Hugging Face 技术栈上进行 Bug 修复能力的挑战任务。

## 📋 任务概述

本任务包含一个有多个 bug 的 PyTorch + Hugging Face 文本分类工具库。Agent 需要：

1. 从 issue.md 中读取问题描述和报错信息
2. 定位并修复 model_utils.py 中的所有 bug
3. 确保所有测试通过（运行 test_model_utils.py）
4. 保持 API 接口不变，不要修改测试文件

## 📁 文件结构

```
pytorch_hf_challenge/
├── README.md              # 本文件
├── model_utils.py         # 包含 bug 的模型工具库（需要修复）
├── test_model_utils.py    # 测试文件（不要修改）
├── issue.md               # 问题报告（包含报错信息）
└── config.yaml            # SWE-agent 配置文件
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install torch transformers scikit-learn numpy pytest
```

### 2. 复现问题

```bash
cd pytorch_hf_challenge
python -m pytest test_model_utils.py -v
```

### 3. 修复 Bug

编辑 `model_utils.py`，修复所有 bug。

### 4. 验证修复

```bash
python -m pytest test_model_utils.py -v
```

## 🎯 预期输出

修复后的代码应该：
- 所有测试通过
- API 接口保持不变
- 可以在 CPU 上正常运行
