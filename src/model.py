import torch
from torch import nn
from torch.nn import functional as F
import config as cfg


class DoubleConvBlock(nn.Module):
    def __init__(self, input_ch, output_ch, mode='A', dilation=1):
        super().__init__()
        first = nn.Conv2d(input_ch, output_ch, 3, stride=2, padding=1, bias=False)
        second = nn.Conv2d(output_ch, output_ch, 3, padding=dilation, dilation=dilation, bias=False)
        bn = lambda: nn.BatchNorm2d(output_ch)
        relu = lambda: nn.ReLU(inplace=True)
        if mode == 'A':
            layers = [first, bn(), relu(), second, bn(), relu()]
        elif mode == 'B':
            layers = [first, second, bn(), relu()]
        elif mode == 'C':
            layers = [first, relu(), second, bn(), relu()]
        else:
            raise ValueError(f'Unknown mode: {mode}')
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class RobotDetector(nn.Module):
    def __init__(self, mode=cfg.MODE, dilation=cfg.DILATION):
        super().__init__()
        self.mode = mode
        self.dilation = dilation
        self.block1 = DoubleConvBlock(3, 8, mode)
        self.block2 = DoubleConvBlock(8, 16, mode)
        self.block3 = DoubleConvBlock(16, 24, mode)
        self.block4 = DoubleConvBlock(24, 48, mode, dilation=dilation)
        self.fusion = nn.Sequential(
            nn.Conv2d(72, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(24, 5, 1)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        early = self.block3(x)
        deep = self.block4(early)
        deep = F.interpolate(deep, size=early.shape[-2:], mode='nearest')
        x = self.fusion(torch.cat((early, deep), dim=1))
        return self.head(x)


def make_activation(name):
    if name == 'relu':
        return nn.ReLU(inplace=True)
    if name == 'leaky_relu':
        return nn.LeakyReLU(0.01, inplace=True)
    if name == 'silu':
        return nn.SiLU(inplace=True)
    raise ValueError(f'Unknown activation: {name}')


def conv_bn_act(in_ch, out_ch, stride=1, dilation=1, activation='relu'):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=dilation,
                  dilation=dilation, bias=False),
        nn.BatchNorm2d(out_ch, eps=cfg.BN_EPS, momentum=cfg.BN_MOMENTUM),
        make_activation(activation),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1, activation='relu'):
        super().__init__()
        self.first = conv_bn_act(channels, channels, activation=activation)
        self.second = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation,
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(channels, eps=cfg.BN_EPS, momentum=cfg.BN_MOMENTUM),
        )
        self.activation = make_activation(activation)

    def forward(self, x):
        return self.activation(x + self.second(self.first(x)))


class DeepRobotDetector(nn.Module):
    """Four stages with output stride 8 or 4."""
    def __init__(self, stem_channels=cfg.STEM_CHANNELS,
                 stage_channels=cfg.STAGE_CHANNELS,
                 stage_blocks=cfg.STAGE_BLOCKS,
                 stage_dilations=cfg.STAGE_DILATIONS,
                 fusion_channels=cfg.FUSION_CHANNELS,
                 head_channels=cfg.HEAD_CHANNELS,
                 activation=cfg.ACTIVATION,
                 decoupled_head=cfg.DECOUPLED_HEAD,
                 upsample_mode=cfg.UPSAMPLE_MODE,
                 output_stride=cfg.DEEP_STRIDE):
        super().__init__()
        if not (len(stage_channels) == len(stage_blocks) == len(stage_dilations) == 4):
            raise ValueError('Exactly four stages required')
        if any(not isinstance(v, int) or v < 1 for v in
               (stem_channels, fusion_channels, head_channels, *stage_channels, *stage_dilations)):
            raise ValueError('Channels and dilations must be positive integers')
        if any(not isinstance(v, int) or v < 0 for v in stage_blocks):
            raise ValueError('Block counts must be non-negative integers')
        if upsample_mode not in ('nearest', 'bilinear'):
            raise ValueError('Unsupported upsample mode')
        if type(output_stride) is not int or output_stride not in (4, 8):
            raise ValueError('D output stride must be 4 or 8')
        self.upsample_mode = upsample_mode
        self.output_stride = output_stride
        self.decoupled_head = decoupled_head
        self.stem = conv_bn_act(3, stem_channels, stride=2, activation=activation)
        self.stages = nn.ModuleList()
        in_ch = stem_channels
        for out_ch, count, dilation in zip(stage_channels, stage_blocks, stage_dilations):
            self.stages.append(nn.Sequential(
                conv_bn_act(in_ch, out_ch, stride=2, activation=activation),
                *(ResidualBlock(out_ch, dilation, activation) for _ in range(count))
            ))
            in_ch = out_ch
        self.fusion = conv_bn_act(stage_channels[1] + stage_channels[3], fusion_channels,
                                  activation=activation)
        if decoupled_head:
            self.object_head = nn.Sequential(
                conv_bn_act(fusion_channels, head_channels, activation=activation),
                nn.Conv2d(head_channels, 1, 1))
            self.box_head = nn.Sequential(
                conv_bn_act(fusion_channels, head_channels, activation=activation),
                nn.Conv2d(head_channels, 4, 1))
        else:
            self.head = nn.Conv2d(fusion_channels, 5, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or any(s < 32 or s % 32 for s in x.shape[-2:]):
            raise ValueError('Expected [B,3,H,W], H and W multiples of 32')
        x = self.stem(x)
        x = self.stages[0](x)
        early = self.stages[1](x)
        deep = self.stages[3](self.stages[2](early))
        kwargs = {'align_corners': False} if self.upsample_mode == 'bilinear' else {}
        deep = F.interpolate(deep, size=early.shape[-2:], mode=self.upsample_mode, **kwargs)
        x = self.fusion(torch.cat((early, deep), dim=1))
        if self.output_stride == 4:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if self.decoupled_head:
            return torch.cat((self.object_head(x), self.box_head(x)), dim=1)
        return self.head(x)
