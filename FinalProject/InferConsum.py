import torch
from torchvision import datasets, transforms
import models
from codecarbon import EmissionsTracker

# ==== 1. 参数配置 ====
BATCH_SIZE = 256
DEVICE = torch.device("cuda:0")
MODEL_PATH = "./distilled_student.pth.tar"  # 普通或量化模型都可
datasetpath = './data.svhn'
datasetname = "svhn"
modelname = 'vgg'
depth = 19

# ==== 2. 数据集（测试集） ====
if datasetname == 'mnist':
    normalize = transforms.Normalize((0.1307,), (0.3081,))
elif datasetname == 'cifar10':
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
else:
    # Use a generic normalization for other datasets if needed
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

transform_test = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])
test_loader = torch.utils.data.DataLoader(
    datasets.SVHN(root=datasetpath, split="train", transform=transform_test),
    batch_size=BATCH_SIZE, shuffle=False
)

# ==== 3. 加载模型 ====
pruned_ckpt = torch.load('./pruned.pth.tar', map_location=DEVICE)
cfg = pruned_ckpt['cfg']

def load_model():
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

    # 提取 state_dict
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # 判断是否量化模型
    is_quantized = any(".scale" in k or ".zero_point" in k for k in state_dict.keys())

    if is_quantized:
        print("检测到量化模型，构建量化网络结构加载...")
        model = models.__dict__[modelname](dataset=datasetname , depth=depth)

        # 融合卷积+BN+ReLU（如果模型定义了）
        if hasattr(model, "fuse_model"):
            model.fuse_model()

        # 设置 qconfig
        model.qconfig = torch.quantization.get_default_qconfig('fbgemm')

        # QAT prepare 和 convert
        torch.quantization.prepare(model, inplace=True)
        torch.quantization.convert(model, inplace=True)

        # 加载量化权重
        model.load_state_dict(state_dict)
    else:
        print("检测到普通浮点模型，直接加载...")
        model = models.__dict__[modelname](dataset=datasetname , depth=depth,cfg = cfg)
        model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# ==== 4. 推理测试函数 ====
def inference():
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    acc = 100. * correct / total
    print(f"推理准确率: {acc:.2f}%")

# ==== 5. 主执行 ====
if __name__ == '__main__':
    print("开始推理耗能测试...")

    tracker = EmissionsTracker(
        output_dir="./",
        output_file="inference_emissions.csv",
        measure_power_secs=1
    )
    tracker.start()

    inference()

    tracker.stop()
    emissions_data = tracker.final_emissions_data
    total_emissions = emissions_data.emissions
    print(f"推理总碳排放: {total_emissions:.6f} kgCO2eq")