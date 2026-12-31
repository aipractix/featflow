"""IResNet topology matching InsightFace arcface_torch for 112x112 inputs.
Independent implementation following the upstream architecture and state dict names.
Reference: https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/backbones/iresnet.py
"""
import torch
from torch import nn

DEPTHS = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3),
          50: (3, 4, 14, 3), 100: (3, 13, 30, 3)}

class IBasicBlock(nn.Module):
    def __init__(self, inp, out, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inp)
        self.conv1 = nn.Conv2d(inp, out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out)
        self.prelu = nn.PReLU(out)
        self.conv2 = nn.Conv2d(out, out, 3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.downsample = (nn.Sequential(nn.Conv2d(inp, out, 1, stride=stride, bias=False), nn.BatchNorm2d(out))
                           if stride != 1 or inp != out else None)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        return self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x)))))) + residual

class IResNet(nn.Module):
    def __init__(self, depth, embedding_size=512, imgsz=(112,112), dropout=0.0, init="kaiming"):
        super().__init__()
        if depth not in DEPTHS:
            raise ValueError(f'Unsupported IResNet depth: {depth}')
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU(64)
        inp = 64
        for i, (out, count) in enumerate(zip((64,128,256,512), DEPTHS[depth]), 1):
            setattr(self, f'layer{i}', nn.Sequential(IBasicBlock(inp, out, 2), *[IBasicBlock(out,out) for _ in range(count-1)]))
            inp = out
        self.bn2 = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout(dropout)
        h,w = ((s+15)//16 for s in imgsz)
        self.fc = nn.Linear(512*h*w, embedding_size)
        self.features = nn.BatchNorm1d(embedding_size)
        self.features.weight.requires_grad_(False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if init == 'insightface': nn.init.normal_(m.weight, 0, 0.1)
                else: nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        if init == "kaiming":
            # Stable residual initialization for deep networks before BN running statistics exist.
            for m in self.modules():
                if isinstance(m, IBasicBlock): nn.init.zeros_(m.bn3.weight)

    def forward_features(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        for layer in (self.layer1,self.layer2,self.layer3,self.layer4): x = layer(x)
        return self.bn2(x)

    def forward_embedding(self, x):
        x = self.dropout(torch.flatten(x,1))
        # Keep the projection and final BN in FP32, including under outer AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.features(self.fc(x.float()))

    def forward(self, x):
        return self.forward_embedding(self.forward_features(x))

ORIGINAL_DEPTHS = {'iresnet18_original':18, 'iresnet34':34, 'iresnet50':50, 'iresnet100':100,
                   'iresnet34_original':34,'iresnet50_original':50,'iresnet100_original':100}
