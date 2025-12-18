"""
配置文件 - ViT-GPT2 图像描述生成模型
"""
import os

class Config:
    # 路径配置
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "flickr8k_result", "data")
    IMAGE_DIR = os.path.join(DATA_DIR, "images")
    CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")
    
    # 训练/验证划分比例
    TRAIN_SPLIT = 0.8
    
    # 输出路径
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
    RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
    
    # 模型配置
    VIT_MODEL_NAME = "google/vit-base-patch16-224"
    GPT2_MODEL_NAME = "gpt2"
    
    # 训练超参数
    BATCH_SIZE = 16  # 根据显存调整，如果显存足够可以设为 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 5e-5  # GPT-2 微调学习率 (降低以防止过拟合)
    PROJECTOR_LEARNING_RATE = 5e-4 # 投影层学习率 (新初始化层，可以使用稍大一点的学习率)
    WARMUP_STEPS = 500
    MAX_LENGTH = 32  # 文本最大长度
    
    # ViT 微调策略
    FREEZE_VIT = True  # 是否冻结 ViT
    UNFREEZE_VIT_EPOCH = 5  # 在第几个 epoch 解冻 ViT
    VIT_LEARNING_RATE = 1e-5  # ViT 解冻后的学习率
    
    # GPT-2 微调策略
    FREEZE_GPT_EPOCHS = 1  # 前 N 个 epoch 冻结 GPT-2 (只训练 Projector)
    
    # 生成配置
    MAX_GENERATION_LENGTH = 20
    NUM_BEAMS = 5  # Beam Search 宽度
    
    # 其他配置
    SEED = 42
    NUM_WORKERS = 4  # DataLoader 的 worker 数量
    SAVE_EVERY_N_EPOCHS = 1  # 每 N 个 epoch 保存一次模型
    EVAL_EVERY_N_STEPS = 500  # 每 N 步评估一次
    
    # 设备配置
    DEVICE = "cuda"  # 如果没有 GPU 会自动切换到 CPU
    
    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)
        os.makedirs(cls.RESULTS_DIR, exist_ok=True)

