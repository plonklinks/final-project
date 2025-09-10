import math
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

__all__ = ['vgg']

defaultcfg = {
    11: [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    13: [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    16: [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],
    19: [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512],
}


class vgg(nn.Module):
    def __init__(self, dataset='cifar10', depth=19, init_weights=True, cfg=None):
        super(vgg, self).__init__()
        if cfg is None:
            cfg = defaultcfg[depth]

        # 根据数据集设置输入通道数和输出类别数
        if dataset == 'cifar10' or dataset == 'svhn':
            num_classes = 10
            in_channels = 3
        elif dataset == 'cifar100':
            num_classes = 100
            in_channels = 3
        elif dataset == 'mnist':
            num_classes = 10
            in_channels = 1
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        self.features = self.make_layers(cfg, in_channels, True)
        self.classifier = nn.Linear(cfg[-1], num_classes)
        if init_weights:
            self._initialize_weights()

    def make_layers(self, cfg, in_channels, batch_norm=False):
        layers = []
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1, bias=False)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        y = self.classifier(x)
        return y

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(0.5)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    def fuse_model(self):
        # 你的 VGG 实现是顺序的，不需要这个
        pass


if __name__ == '__main__':

    # CIFAR10/SVHN
    net_cifar = vgg(dataset='cifar10')
    x_cifar = torch.randn(16, 3, 32, 32)
    y_cifar = net_cifar(x_cifar)
    print(f"CIFAR10/SVHN output shape: {y_cifar.shape}")

    # CIFAR100
    net_cifar100 = vgg(dataset='cifar100')
    x_cifar100 = torch.randn(16, 3, 32, 32)
    y_cifar100 = net_cifar100(x_cifar100)
    print(f"CIFAR100 output shape: {y_cifar100.shape}")

    # MNIST
    net_mnist = vgg(dataset='mnist')
    x_mnist = torch.randn(16, 1, 28, 28)
    y_mnist = net_mnist(x_mnist)
    print(f"MNIST output shape: {y_mnist.shape}")