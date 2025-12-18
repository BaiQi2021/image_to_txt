"""
Flickr8k 数据集加载器
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
from transformers import ViTImageProcessor, GPT2Tokenizer


class Flickr8kDataset(Dataset):
    """Flickr8k 数据集类"""
    
    def __init__(self, image_dir, captions_file, image_list_file, 
                 processor, tokenizer, max_length=32):
        """
        Args:
            image_dir: 图像目录路径
            captions_file: 标注文件路径 (Flickr8k.token.txt)
            image_list_file: 图像列表文件 (train/dev/test)
            processor: ViT 图像预处理器
            tokenizer: GPT-2 分词器
            max_length: 文本最大长度
        """
        self.image_dir = image_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        self.data = self._load_data(captions_file, image_list_file)
        
    def _load_data(self, captions_file, image_list_file):
        """加载标注数据"""
        # 1. 读取该 split 的图像列表
        with open(image_list_file, 'r') as f:
            image_list = set([line.strip() for line in f.readlines()])
        
        # 2. 读取所有标注
        captions_dict = {}
        with open(captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 格式: image_name#caption_id\tcaption
                parts = line.split('\t')
                if len(parts) != 2:
                    continue
                
                image_caption_id, caption = parts
                # 提取图像文件名（去掉 #0-4 后缀）
                image_name = image_caption_id.split('#')[0]
                
                # 只保留当前 split 的图像
                if image_name in image_list:
                    if image_name not in captions_dict:
                        captions_dict[image_name] = []
                    captions_dict[image_name].append(caption)
        
        # 3. 展开为 (image, caption) 对
        data = []
        for image_name, captions in captions_dict.items():
            for caption in captions:
                data.append({
                    'image': image_name,
                    'caption': caption
                })
        
        print(f"加载了 {len(data)} 个图像-文本对 (来自 {len(captions_dict)} 张图像)")
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = os.path.join(self.image_dir, item['image'])
        caption = item['caption']
        
        # 1. 处理图像
        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        except Exception as e:
            print(f"错误：无法加载图像 {image_path}: {e}")
            # 返回一个空白图像
            image = Image.new('RGB', (224, 224), color='white')
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        
        # 2. 处理文本 (添加 EOS token)
        # GPT-2 使用 EOS token 作为结束标记
        caption_with_eos = caption + self.tokenizer.eos_token
        
        encodings = self.tokenizer(
            caption_with_eos,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = encodings.input_ids.squeeze(0)
        attention_mask = encodings.attention_mask.squeeze(0)
        
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }


def create_dataloaders(config):
    """创建训练、验证和测试数据加载器"""
    from torch.utils.data import DataLoader
    
    # 初始化预处理器
    processor = ViTImageProcessor.from_pretrained(config.VIT_MODEL_NAME)
    tokenizer = GPT2Tokenizer.from_pretrained(config.GPT2_MODEL_NAME)
    
    # GPT-2 默认没有 pad_token，我们设置为 eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 创建数据集
    train_dataset = Flickr8kDataset(
        image_dir=config.IMAGE_DIR,
        captions_file=config.CAPTIONS_FILE,
        image_list_file=config.TRAIN_IMAGES_FILE,
        processor=processor,
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH
    )
    
    val_dataset = Flickr8kDataset(
        image_dir=config.IMAGE_DIR,
        captions_file=config.CAPTIONS_FILE,
        image_list_file=config.DEV_IMAGES_FILE,
        processor=processor,
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH
    )
    
    test_dataset = Flickr8kDataset(
        image_dir=config.IMAGE_DIR,
        captions_file=config.CAPTIONS_FILE,
        image_list_file=config.TEST_IMAGES_FILE,
        processor=processor,
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH
    )
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, tokenizer

