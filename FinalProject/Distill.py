import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import torch.nn.functional as F
import os
import models
from codecarbon import EmissionsTracker

# ==== 1. 配置参数 ====
BATCH_SIZE = 128
EPOCHS = 10
LR = 0.01
T = 4.0
ALPHA = 0.7
DEVICE = torch.device("cuda:0")

datasetpath = './data.svhn'
datasetname = "svhn"
modelname = 'vgg'
depth = 19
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
    datasets.SVHN(root=datasetpath, split='train', download=True, transform=transform_train),
    batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    datasets.SVHN(root=datasetpath, split='test', transform=transform_test),
    batch_size=256, shuffle=False)

# ==== 3. 模型加载 ====
# 提供剪枝后的 cfg

# 教师模型（原始完整模型）
teacher = models.__dict__[modelname](dataset=datasetname , depth=depth)
teacher_ckpt = torch.load('./logs/model_best.pth.tar', map_location=DEVICE)
teacher.load_state_dict(teacher_ckpt['state_dict'])
teacher.to(DEVICE)
teacher.eval()  # 评估模式

# 学生模型（剪枝后）
pruned_ckpt = torch.load('./pruned.pth.tar', map_location=DEVICE)
student_cfg = pruned_ckpt['cfg']
student = models.__dict__[modelname](dataset=datasetname , depth=depth, cfg=student_cfg)
student.load_state_dict(pruned_ckpt['state_dict'])
student.to(DEVICE)

# ==== 4. 优化器 ====
optimizer = optim.SGD(student.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)

# ==== 5. 蒸馏损失函数 ====
def distill_loss(student_logits, teacher_logits, labels, T, alpha):
    loss_kd = nn.KLDivLoss(reduction='batchmean')(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1)
    ) * (T * T)
    loss_ce = F.cross_entropy(student_logits, labels)
    return alpha * loss_kd + (1 - alpha) * loss_ce

# ==== 6. 训练函数 ====
def train():
    student.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        correct = 0
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)

            with torch.no_grad():
                teacher_output = teacher(data)

            student_output = student(data)
            loss = distill_loss(student_output, teacher_output, target, T, ALPHA)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = student_output.argmax(dim=1)
            correct += pred.eq(target).sum().item()

        acc = 100. * correct / len(train_loader.dataset)
        print(f'Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f} | Accuracy: {acc:.2f}%')

# ==== 7. 测试函数 ====
def test():
    student.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = student(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
    acc = 100. * correct / len(test_loader.dataset)
    print(f'\nTest Accuracy: {acc:.2f}%')

# ==== 8. 执行 ====
if __name__ == '__main__':
    print("Start distillation training...")

    # 启动 CodeCarbon 耗能追踪
    tracker = EmissionsTracker(output_dir="./", output_file="distillation_emissions.csv", measure_power_secs=1)
    tracker.start()

    train()
    test()

    # 停止追踪
    tracker.stop()

    emissions_data = tracker.final_emissions_data
    total_emissions = emissions_data.emissions
    print(f"训练总碳排放: {total_emissions:.6f} kgCO2eq")

    torch.save({
        'epoch': EPOCHS,
        'state_dict': student.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, 'distilled_student.pth.tar')
    print("Distilled student model saved to distilled_student.pth")