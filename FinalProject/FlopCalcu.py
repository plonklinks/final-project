import torch
from fvcore.nn import FlopCountAnalysis, flop_count_table
import models  # 你原来的 model 构造文件

# ==== 用户配置区域 ====
model_path = "./pruned.pth.tar"  # 改成你要测的模型文件
dataset = 'cifar10'
arch = 'vgg'
depth = 19

# 如果是剪枝模型请提供 cfg，否则设置为 None
cfg = [53, 64, 'M', 128, 128, 'M', 254, 237, 197, 186, 'M', 79, 11, 4, 3, 'M', 1, 1, 17, 290]
# cfg = None  # 如果是原始未剪枝模型就取消注释这行

# ==== 构建模型 ====
if cfg is not None:
    model = models.__dict__[arch](dataset=dataset, depth=depth, cfg=cfg)
else:
    model = models.__dict__[arch](dataset=dataset, depth=depth)

# 加载权重
checkpoint = torch.load(model_path, map_location='cpu')
model.load_state_dict(checkpoint['state_dict'], strict=False)
model.eval()

# ==== 创建输入并计算 FLOPs ====
input_tensor = torch.randn(1, 3, 32, 32)  # 对于 CIFAR 使用 3x32x32
flops = FlopCountAnalysis(model, input_tensor)

# ==== 打印结果 ====
print(flop_count_table(flops, max_depth=3))
print(f"Total FLOPs: {flops.total() / 1e6:.2f} MFLOPs")
