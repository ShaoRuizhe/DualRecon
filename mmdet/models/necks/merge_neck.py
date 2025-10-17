# encoding:utf-8
# 一个用于merge两个feature的neck 网络结构，其收入的这两个feature都是五层的feature，feature形状分别是（b,256,256,256）,（b,256,128,128）,（b,256,64,64）,（b,256,32,32）,（b,256,16,16）
# 这个merge将两个feature的channel 连接在一起，在通过一个卷积层降低通道数，最后输出的feature形状是与输入一致，也是（b,256,128,128）,（b,256,64,64）,（b,256,32,32）,（b,256,16,16）
import torch
import torch.nn as nn

from ..builder import NECKS


@NECKS.register_module()
class MergeNeck(nn.Module):
    def __init__(self, merge_conv_cfg=dict(kernel_size=1, stride=1, padding=0)):
        super().__init__()
        # 合并卷积配置，默认使用1x1卷积降维
        self.merge_convs = nn.ModuleList([
            nn.Conv2d(512, 256, **merge_conv_cfg)
            for _ in range(5)  # 五个特征层对应五个卷积
        ])

    def forward(self, x1, x2):
        """处理两个五层特征金字塔
        Args:
            x1 (list[Tensor]): 第一个特征金字塔，每层形状为(b,256,*size)
            x2 (list[Tensor]): 第二个特征金字塔，每层形状为(b,256,*size)

        Returns:
            list[Tensor]: 合并后的特征金字塔，保持原始形状
        """
        assert len(x1) == 5 and len(x2) == 5

        merged_features = []
        for feat1, feat2, conv in zip(x1, x2, self.merge_convs):
            # 在通道维度拼接特征 (b,256+256=512,*size)
            combined = torch.cat([feat1, feat2], dim=1)
            # 通过卷积降维到256通道
            merged = conv(combined)
            merged_features.append(merged)

        return merged_features

    def init_weights(self,**kwargs):
        pass