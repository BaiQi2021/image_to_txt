"""
推理脚本 - 对单张图像生成描述
"""
import os
import torch
from PIL import Image
from transformers import ViTImageProcessor, GPT2Tokenizer

from config import Config
from model import ViTGPT2Captioner


def generate_caption(image_path, model, processor, tokenizer, device, use_beam_search=True):
    """
    为单张图像生成描述
    
    Args:
        image_path: 图像路径
        model: 训练好的模型
        processor: ViT 图像预处理器
        tokenizer: GPT-2 tokenizer
        device: 设备
        use_beam_search: 是否使用 beam search
    
    Returns:
        generated_text: 生成的描述
    """
    # 加载图像
    image = Image.open(image_path).convert("RGB")
    
    # 预处理
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)
    
    # 生成
    model.eval()
    with torch.no_grad():
        if use_beam_search:
            generated_texts = model.generate_beam_search(
                pixel_values, tokenizer, max_length=20, num_beams=5
            )
        else:
            generated_texts = model.generate(
                pixel_values, tokenizer, max_length=20, num_beams=1
            )
    
    return generated_texts[0]


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="图像描述生成推理")
    parser.add_argument("--image", type=str, required=True, help="图像路径")
    parser.add_argument("--checkpoint", type=str, default=None, 
                       help="模型检查点路径 (默认使用 best_model.pt)")
    parser.add_argument("--beam_search", action="store_true", 
                       help="是否使用 Beam Search")
    
    args = parser.parse_args()
    
    # 配置
    config = Config()
    
    # 设备
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"使用设备: {device}")
    
    # 加载预处理器和分词器
    print("\n加载预处理器...")
    processor = ViTImageProcessor.from_pretrained(config.VIT_MODEL_NAME)
    tokenizer = GPT2Tokenizer.from_pretrained(config.GPT2_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    print("加载模型...")
    model = ViTGPT2Captioner(
        vit_model_name=config.VIT_MODEL_NAME,
        gpt_model_name=config.GPT2_MODEL_NAME,
        freeze_vit=False
    )
    
    # 加载权重
    if args.checkpoint is None:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    else:
        checkpoint_path = args.checkpoint
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型: {checkpoint_path}")
    else:
        print(f"错误: 未找到模型文件 {checkpoint_path}")
        return
    
    model = model.to(device)
    
    # 生成描述
    print(f"\n处理图像: {args.image}")
    if not os.path.exists(args.image):
        print(f"错误: 图像文件不存在")
        return
    
    caption = generate_caption(
        args.image, model, processor, tokenizer, device, 
        use_beam_search=args.beam_search
    )
    
    print("\n" + "=" * 80)
    print(f"生成的描述: {caption}")
    print("=" * 80)


if __name__ == "__main__":
    main()

