"""
推理脚本 - 生成测试集结果提交文件
"""
import os
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import ViTImageProcessor, GPT2Tokenizer
from model import ViTGPT2Captioner
from config import Config

def main():
    # 1. 配置和路径
    config = Config()
    test_image_dir = os.path.join(config.BASE_DIR, "flickr8k_result", "test", "images")
    output_csv = os.path.join(config.BASE_DIR, "flickr8k_result", "sample_submission.csv")
    
    # 检查最佳模型是否存在
    model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(model_path):
        print(f"警告：未找到最佳模型 {model_path}，将尝试加载最新的检查点")
        # 简单的逻辑：找数字最大的 checkpoint
        checkpoints = [f for f in os.listdir(config.CHECKPOINT_DIR) if f.startswith("checkpoint")]
        if not checkpoints:
            raise FileNotFoundError("没有找到任何模型检查点！")
        checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        model_path = os.path.join(config.CHECKPOINT_DIR, checkpoints[-1])
    
    print(f"使用模型: {model_path}")

    # 2. 设备
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 3. 加载模型和处理器
    print("加载模型和处理器...")
    processor = ViTImageProcessor.from_pretrained(config.VIT_MODEL_NAME)
    tokenizer = GPT2Tokenizer.from_pretrained(config.GPT2_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = ViTGPT2Captioner(
        vit_model_name=config.VIT_MODEL_NAME,
        gpt_model_name=config.GPT2_MODEL_NAME,
        freeze_vit=False # 推理时不需要冻结逻辑，加载权重即可
    )
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # 4. 获取测试图片列表
    image_files = [f for f in os.listdir(test_image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    image_files.sort() # 排序以保证一致性
    print(f"找到 {len(image_files)} 张测试图片")

    # 5. 推理循环
    results = []
    
    print("开始生成描述...")
    with torch.no_grad():
        for img_name in tqdm(image_files):
            img_path = os.path.join(test_image_dir, img_name)
            
            try:
                # 加载和处理图像
                image = Image.open(img_path).convert("RGB")
                pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
                
                # 生成描述
                # 使用 Beam Search 获取更好的效果
                generated_texts = model.generate_beam_search(
                    pixel_values, 
                    tokenizer, 
                    max_length=config.MAX_GENERATION_LENGTH, 
                    num_beams=config.NUM_BEAMS
                )
                
                caption = generated_texts[0]
                results.append({"image_id": img_name, "caption": caption})
                
            except Exception as e:
                print(f"处理图片 {img_name} 时出错: {e}")
                results.append({"image_id": img_name, "caption": "error"})

    # 6. 保存结果
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"\n结果已保存至: {output_csv}")
    print("前5行预览:")
    print(df.head())

if __name__ == "__main__":
    main()
