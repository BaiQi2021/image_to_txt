"""
评估脚本 - 计算 BLEU, METEOR, CIDEr 等指标
"""
import os
import torch
from tqdm import tqdm
import json
from collections import defaultdict

from config import Config
from model import ViTGPT2Captioner
from dataset import create_dataloaders


def calculate_bleu(references, hypothesis):
    """
    计算 BLEU 分数 (使用简化版本)
    references: list of reference sentences (可以有多个参考)
    hypothesis: generated sentence
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
        # 分词
        hypothesis_tokens = hypothesis.lower().split()
        reference_tokens_list = [ref.lower().split() for ref in references]
        
        # 使用平滑函数避免 0 分
        smooth = SmoothingFunction().method4
        
        # 计算 BLEU-1, BLEU-2, BLEU-3, BLEU-4
        bleu1 = sentence_bleu(reference_tokens_list, hypothesis_tokens, 
                             weights=(1, 0, 0, 0), smoothing_function=smooth)
        bleu2 = sentence_bleu(reference_tokens_list, hypothesis_tokens, 
                             weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
        bleu3 = sentence_bleu(reference_tokens_list, hypothesis_tokens, 
                             weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
        bleu4 = sentence_bleu(reference_tokens_list, hypothesis_tokens, 
                             weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
        
        return bleu1, bleu2, bleu3, bleu4
    except ImportError:
        print("警告: 未安装 nltk，无法计算 BLEU 分数")
        return 0, 0, 0, 0


def evaluate_model(model, data_loader, tokenizer, device, use_beam_search=False):
    """
    评估模型在数据集上的表现
    
    Returns:
        results: 包含各项指标的字典
        predictions: 所有预测结果
    """
    model.eval()
    
    # 收集所有图像的预测和真实标注
    # 因为 Flickr8k 每张图有 5 个标注，我们需要按图像分组
    image_to_captions = defaultdict(list)
    image_to_prediction = {}
    
    print("生成预测...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(data_loader)):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids']
            
            # 生成描述
            if use_beam_search:
                generated_texts = model.generate_beam_search(
                    pixel_values, tokenizer, max_length=20, num_beams=5
                )
            else:
                generated_texts = model.generate(
                    pixel_values, tokenizer, max_length=20, num_beams=1
                )
            
            # 记录结果
            for i in range(len(generated_texts)):
                # 获取真实标注
                original_text = tokenizer.decode(input_ids[i], skip_special_tokens=True)
                
                # 获取图像索引 (batch_idx * batch_size + i)
                image_idx = batch_idx * data_loader.batch_size + i
                
                # 存储
                image_to_captions[image_idx].append(original_text)
                
                # 只存储第一次遇到该图像时的预测（因为同一张图可能有多个标注）
                if image_idx not in image_to_prediction:
                    image_to_prediction[image_idx] = generated_texts[i]
    
    # 计算评估指标
    print("\n计算评估指标...")
    
    bleu1_scores = []
    bleu2_scores = []
    bleu3_scores = []
    bleu4_scores = []
    
    predictions_list = []
    
    for image_idx in tqdm(image_to_prediction.keys()):
        prediction = image_to_prediction[image_idx]
        references = image_to_captions[image_idx]
        
        # 计算 BLEU
        b1, b2, b3, b4 = calculate_bleu(references, prediction)
        bleu1_scores.append(b1)
        bleu2_scores.append(b2)
        bleu3_scores.append(b3)
        bleu4_scores.append(b4)
        
        predictions_list.append({
            'image_idx': image_idx,
            'prediction': prediction,
            'references': references
        })
    
    # 汇总结果
    results = {
        'bleu1': sum(bleu1_scores) / len(bleu1_scores) if bleu1_scores else 0,
        'bleu2': sum(bleu2_scores) / len(bleu2_scores) if bleu2_scores else 0,
        'bleu3': sum(bleu3_scores) / len(bleu3_scores) if bleu3_scores else 0,
        'bleu4': sum(bleu4_scores) / len(bleu4_scores) if bleu4_scores else 0,
    }
    
    return results, predictions_list


def main():
    # 配置
    config = Config()
    
    # 设备
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n加载数据集...")
    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(config)
    
    # 加载模型
    print("\n加载模型...")
    model = ViTGPT2Captioner(
        vit_model_name=config.VIT_MODEL_NAME,
        gpt_model_name=config.GPT2_MODEL_NAME,
        freeze_vit=False  # 评估时不需要冻结
    )
    
    # 加载最佳模型权重
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型: {checkpoint_path}")
        print(f"训练轮次: {checkpoint['epoch']}")
        print(f"验证损失: {checkpoint['loss']:.4f}")
    else:
        print(f"错误: 未找到模型文件 {checkpoint_path}")
        return
    
    model = model.to(device)
    
    # 评估测试集
    print("\n" + "=" * 80)
    print("评估测试集 (Greedy Search)")
    print("=" * 80)
    
    results, predictions = evaluate_model(model, test_loader, tokenizer, device, use_beam_search=False)
    
    print("\n评估结果:")
    print(f"  BLEU-1: {results['bleu1']:.4f}")
    print(f"  BLEU-2: {results['bleu2']:.4f}")
    print(f"  BLEU-3: {results['bleu3']:.4f}")
    print(f"  BLEU-4: {results['bleu4']:.4f}")
    
    # 保存结果
    results_file = os.path.join(config.RESULTS_DIR, "evaluation_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {results_file}")
    
    # 保存预测
    predictions_file = os.path.join(config.RESULTS_DIR, "predictions.json")
    with open(predictions_file, 'w', encoding='utf-8') as f:
        json.dump(predictions[:50], f, indent=2, ensure_ascii=False)  # 只保存前 50 个
    print(f"预测结果已保存到: {predictions_file}")
    
    # 显示一些样例
    print("\n" + "=" * 80)
    print("预测样例:")
    print("=" * 80)
    
    for i, pred in enumerate(predictions[:5]):
        print(f"\n样例 {i+1}:")
        print(f"  预测: {pred['prediction']}")
        print(f"  参考:")
        for j, ref in enumerate(pred['references'][:3]):  # 只显示前 3 个参考
            print(f"    {j+1}. {ref}")
    
    print("\n" + "=" * 80)
    print("评估完成!")
    print("=" * 80)


if __name__ == "__main__":
    # 下载 NLTK 数据（如果需要）
    try:
        import nltk
        nltk.download('punkt', quiet=True)
    except:
        pass
    
    main()

