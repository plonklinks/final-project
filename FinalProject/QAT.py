import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.quantization import get_default_qat_qconfig, prepare_qat, convert
from torchvision import datasets, transforms
import models
from codecarbon import EmissionsTracker

# ------------------ 参数配置 ------------------
BATCH_SIZE = 64
TEST_BATCH_SIZE = 256
EPOCHS = 3
LR = 0.01
SAVE_PATH = './qat_logs'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
datasetpath = './data.svhn'
datasetname = "svhn"
modelname = 'vgg'
depth = 19

# ------------------ 数据加载 ------------------
normalization_params = {
    'mnist': ((0.1307,), (0.3081,)),
    'cifar10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    'cifar100': ((0.5071, 0.4867, 0.4409), (0.2673, 0.2564, 0.2762)),
}

if datasetname in normalization_params:
    normalize_train = transforms.Normalize(normalization_params[datasetname][0], normalization_params[datasetname][1])
    normalize_test = transforms.Normalize(normalization_params[datasetname][0], normalization_params[datasetname][1])
else:
    normalize_train = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    normalize_test = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize_train,
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    normalize_test,
])

train_loader = torch.utils.data.DataLoader(
    datasets.SVHN(root=datasetpath, split="train", download=True, transform=transform_train),
    batch_size=BATCH_SIZE, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    datasets.SVHN(root=datasetpath, split="test", transform=transform_test),
    batch_size=TEST_BATCH_SIZE, shuffle=False)

# ------------------ 加载剪枝后的**浮点**模型 ------------------
checkpoint = torch.load('./distilled_student.pth.tar', map_location=DEVICE)
pruned_ckpt = torch.load('./pruned.pth.tar', map_location=DEVICE)
custom_cfg = pruned_ckpt['cfg']
model = models.__dict__[modelname](dataset=datasetname, depth=depth, cfg=custom_cfg)
# 首先加载剪枝后模型的参数，此时模型是普通的浮点模型
model.load_state_dict(checkpoint['state_dict'])
model.to(DEVICE)
print("✅ 成功加载剪枝后的浮点模型参数。")

# ------------------ 模型融合 ------------------
if hasattr(model, "fuse_model"):
    model.fuse_model()
print(" 模型融合完成。")

# ------------------ 配置量化感知训练 ------------------
model.qconfig = get_default_qat_qconfig('fbgemm')
prepare_qat(model, inplace=True)
print("QAT预处理完成，模型已准备好进行微调。")


# ------------------ 训练设置 ------------------
optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

def train(model, epoch):
    # ... (train函数不变)
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print(f"Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}")

def test(model):
    # ... (test函数不变)
    model.eval()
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
    print(f'\nTest Accuracy: {correct}/{total} ({acc:.2f}%)\n')
    return acc

# ------------------ QAT 微调 ------------------
if __name__ == '__main__':
    tracker = EmissionsTracker(output_dir="./", output_file="qat_emissions.csv", measure_power_secs=1)
    tracker.start()

    best_acc = 0.
    # 这一步会开始QAT微调，模型会在训练中学习量化参数
    for epoch in range(1, EPOCHS + 1):
        train(model, epoch)
        acc = test(model)
        if acc > best_acc:
            best_acc = acc
            if not os.path.exists(SAVE_PATH):
                os.makedirs(SAVE_PATH)
            # 在微调过程中保存带有“脚手架”的QAT模型
            torch.save({'state_dict': model.state_dict()}, os.path.join(SAVE_PATH, 'qat_best_fake.pth'))

    # ------------------ 转换为真正的量化模型 ------------------
    quantized_model = convert(model.eval().cpu(), inplace=False)
    torch.save({
        'epoch': EPOCHS,
        'state_dict': quantized_model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, os.path.join(SAVE_PATH, 'qat_model_int8.pth.tar'))
    print("QAT 量化完成，模型已保存。Best Accuracy: {:.2f}%".format(best_acc))

    tracker.stop()
    emissions_data = tracker.final_emissions_data
    print(f"训练总碳排放: {emissions_data.emissions:.6f} kgCO2eq")

