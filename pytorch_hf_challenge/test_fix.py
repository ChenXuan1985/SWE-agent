import sys
try:
    from model_utils import TextDataset, TextClassifier
    print('✅ 模块导入成功')
    
    # 测试设备检测
    classifier = TextClassifier(model_name='distilbert-base-uncased', num_labels=2)
    print(f'✅ 设备检测: {classifier.device}')
    
    # 测试 TextDataset
    texts = ['Hello world', 'Test sentence']
    labels = [0, 1]
    dataset = TextDataset(texts, labels, tokenizer_name='distilbert-base-uncased', max_length=16)
    item = dataset[0]
    print(f'✅ Tensor形状: input_ids={item[\"input_ids\"].shape}, labels={item[\"labels\"].shape}')
    
    print()
    print('🎉 所有基本功能验证通过!')
    
except Exception as e:
    print(f'❌ 错误: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
