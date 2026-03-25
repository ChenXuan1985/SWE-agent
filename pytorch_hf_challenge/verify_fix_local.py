"""本地验证脚本：不需要网络连接，只验证代码语法和逻辑结构"""
import sys
import ast

print("=" * 60)
print("本地验证脚本：检查代码语法和修复点")
print("=" * 60)

# 读取修复后的代码
with open('model_utils.py', 'r', encoding='utf-8') as f:
    source_code = f.read()
    lines = source_code.split('\n')

# 解析语法树
try:
    tree = ast.parse(source_code)
    print("✅ 代码语法检查通过")
except SyntaxError as e:
    print(f"❌ 语法错误: {e}")
    sys.exit(1)

# 查找函数位置
def find_function_line(func_name):
    for i, line in enumerate(lines):
        if line.strip().startswith(f'def {func_name}'):
            return i
    return -1

# 获取函数内容
def get_function_body(func_name):
    start_line = find_function_line(func_name)
    if start_line == -1:
        return ""
    body = []
    i = start_line + 1
    while i < len(lines):
        line = lines[i]
        # 检查是否是新的函数或类定义
        if line.strip() and not line.startswith(' ') and not line.startswith('\t'):
            break
        body.append(line)
        i += 1
    return '\n'.join(body)

# 检查各个修复点
print("\n" + "=" * 60)
print("检查各个 Bug 修复点")
print("=" * 60)

predict_body = get_function_body('predict')
predict_proba_body = get_function_body('predict_proba')
train_body = get_function_body('train')
save_model_body = get_function_body('save_model')
evaluate_body = get_function_body('evaluate')
getitem_body = get_function_body('__getitem__')
init_body = get_function_body('__init__')

checks = [
    # Bug 1: TextDataset.__getitem__ 使用 squeeze()
    (
        "Bug 1: TextDataset.__getitem__ - 去掉 batch 维度",
        lambda: 'squeeze(0)' in getitem_body or '.squeeze()' in getitem_body,
        "使用 squeeze() 去掉 batch 维度"
    ),
    # Bug 2: 设备检测
    (
        "Bug 2: TextClassifier.__init__ - 设备检测",
        lambda: "torch.cuda.is_available()" in init_body and "cpu" in init_body,
        "包含设备检测逻辑"
    ),
    # Bug 3: 使用 outputs.loss
    (
        "Bug 3: train - 使用 outputs.loss",
        lambda: "outputs.loss" in train_body,
        "使用 outputs.loss 而不是 outputs[0]"
    ),
    # Bug 4: 使用 clip_grad_norm_
    (
        "Bug 4: train - 使用 clip_grad_norm_",
        lambda: "clip_grad_norm_" in train_body,
        "使用 clip_grad_norm_ 而不是 clip_grad_norm"
    ),
    # Bug 5: predict - 使用 outputs.logits
    (
        "Bug 5: predict - 使用 outputs.logits",
        lambda: "outputs.logits" in predict_body,
        "在 predict 中使用 outputs.logits"
    ),
    # Bug 6: predict - argmax dim=1
    (
        "Bug 6: predict - argmax dim=1",
        lambda: "argmax(logits, dim=1)" in predict_body or "torch.argmax(logits, dim=1)" in predict_body,
        "argmax 使用 dim=1 而不是 dim=0"
    ),
    # Bug 7: predict_proba - 使用 outputs.logits
    (
        "Bug 7: predict_proba - 使用 outputs.logits",
        lambda: "outputs.logits" in predict_proba_body,
        "在 predict_proba 中使用 outputs.logits"
    ),
    # Bug 8: predict_proba - softmax dim=1
    (
        "Bug 8: predict_proba - softmax dim=1",
        lambda: "softmax(logits, dim=1)" in predict_proba_body or "torch.softmax(logits, dim=1)" in predict_proba_body,
        "softmax 使用 dim=1 而不是 dim=0"
    ),
    # Bug 9: evaluate - accuracy_score 参数顺序
    (
        "Bug 9: evaluate - accuracy_score 参数顺序",
        lambda: "accuracy_score(labels, predictions)" in evaluate_body,
        "accuracy_score 参数顺序正确 (labels, predictions)"
    ),
    # Bug 10: save_model - 使用 save_pretrained
    (
        "Bug 10: save_model - 使用 save_pretrained",
        lambda: "save_pretrained" in save_model_body and not ("torch.save" in save_model_body or "torch.save" in source_code[source_code.find("def save_model"):source_code.find("def load_model")]),
        "使用 save_pretrained 而不是 torch.save"
    ),
]

all_passed = True
for check_name, check_func, description in checks:
    status = "✅" if check_func() else "❌"
    if not check_func():
        all_passed = False
    print(f"{status} {check_name}")
    print(f"   说明: {description}")

print("\n" + "=" * 60)
if all_passed:
    print("🎉 所有 Bug 修复点检查通过!")
else:
    print("⚠️  部分修复点未通过，请检查代码")
print("=" * 60)

# 额外检查：显示关键修复代码片段
print("\n" + "=" * 60)
print("关键修复代码片段")
print("=" * 60)

# 显示 TextDataset.__getitem__
print("\n--- TextDataset.__getitem__ 修复 ---")
for i, line in enumerate(lines):
    if 'squeeze' in line and '__getitem__' in str(lines[max(0, i-10):i]):
        for j in range(max(0, i-3), min(len(lines), i+3)):
            print(f"{j+1:4d}: {lines[j]}")
        break

# 显示设备检测
print("\n--- 设备检测修复 ---")
for i, line in enumerate(lines):
    if 'torch.cuda.is_available()' in line:
        for j in range(max(0, i-3), min(len(lines), i+6)):
            print(f"{j+1:4d}: {lines[j]}")
        break

# 显示 outputs.loss
print("\n--- outputs.loss 修复 ---")
for i, line in enumerate(lines):
    if 'loss = outputs.loss' in line:
        for j in range(max(0, i-1), min(len(lines), i+2)):
            print(f"{j+1:4d}: {lines[j]}")
        break

# 显示 clip_grad_norm_
print("\n--- clip_grad_norm_ 修复 ---")
for i, line in enumerate(lines):
    if 'clip_grad_norm_' in line:
        print(f"{i+1:4d}: {line}")
        break

# 显示 predict 中的 outputs.logits
print("\n--- predict 中的 outputs.logits 修复 ---")
for i, line in enumerate(lines):
    if 'outputs.logits' in line and 'predict' in str(lines[max(0, i-20):i]):
        for j in range(max(0, i-3), min(len(lines), i+3)):
            print(f"{j+1:4d}: {lines[j]}")
        break

# 显示 accuracy_score
print("\n--- accuracy_score 修复 ---")
for i, line in enumerate(lines):
    if 'accuracy_score' in line and 'evaluate' in str(lines[max(0, i-10):i]):
        print(f"{i+1:4d}: {line}")
        break

# 显示 save_pretrained
print("\n--- save_pretrained 修复 ---")
for i, line in enumerate(lines):
    if 'def save_model' in line:
        for j in range(i, min(len(lines), i+5)):
            print(f"{j+1:4d}: {lines[j]}")
        break

print("\n" + "=" * 60)
print("验证完成!")
print("=" * 60)
