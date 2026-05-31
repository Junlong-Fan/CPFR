"""
U-TAE Implementation
Author: Vivien Sainte Fare Garnot (github/VSainteuf)
License: MIT
"""
import torch
import torch.nn as nn

from .convlstm import ConvLSTM, BConvLSTM
from .ltae import LTAE2d
import torch.nn.functional as F
from .wConv import wConv2d


# class GroupConvSegHead(nn.Module):
#     """
#     输入:  feat_dec [B, K, C, H, W] (C=32)
#     输出:  logits   [B, K, H, W]
#     机制:  将 K 个类的特征按通道拼接 -> groups=K 的 1×1 卷积 => 每类一套头
#     """
#
#     def __init__(self, num_classes: int, in_ch: int = 32):
#         super().__init__()
#         self.num_classes = num_classes
#         self.head = nn.Conv2d(num_classes * in_ch, num_classes,
#                               kernel_size=1, groups=num_classes, bias=True)
#
#     def forward(self, feat_dec: torch.Tensor) -> torch.Tensor:
#         B, K, C, H, W = feat_dec.shape
#         x = feat_dec.view(B, K * C, H, W)  # [B, K*C, H, W]
#         logits = self.head(x)  # [B, K, H, W]
#         return logits


class UTAE(nn.Module):
    def __init__(
            self,
            input_dim,  # 10
            encoder_widths=[64, 64, 64, 128],  # 编码器中每一层的通道数，从浅层到深层
            decoder_widths=[32, 32, 64, 128],  # 解码器中每一层的通道数，默认与encoder对应
            out_conv=[32, 20],  # 输出卷积部分的层数及通道设置（通常用于分类头）
            num_classes=20,
            str_conv_k=4,
            str_conv_s=2,
            str_conv_p=1,
            agg_mode="att_group",
            encoder_norm="group",
            n_head=16,
            d_model=256,
            d_k=4,
            encoder=False,  # 模型最终输出的是分类结果，还是中间特征图（特征表示）。
            return_maps=False,  # 控制forward()是否输出每一阶段的中间特征图
            pad_value=0,
            padding_mode="reflect",
            use_attention=[False, False, False],  # 新增参数：控制每个解码层是否使用注意力
            decoder_conv_type="weighted",  # 新增参数
    ):
        """
        U-TAE architecture for spatio-temporal encoding of satellite image time series.
        Args:
            input_dim (int): Number of channels in the input images.
            encoder_widths (List[int]): List giving the number of channels of the successive encoder_widths of the convolutional encoder.
            This argument also defines the number of encoder_widths (i.e. the number of downsampling steps +1)
            in the architecture.
            The number of channels are given from top to bottom, i.e. from the highest to the lowest resolution.
            decoder_widths (List[int], optional): Same as encoder_widths but for the decoder. The order in which the number of
            channels should be given is also from top to bottom. If this argument is not specified the decoder
            will have the same configuration as the encoder.
            out_conv (List[int]): Number of channels of the successive convolutions for the
            str_conv_k (int): Kernel size of the strided up and down convolutions.
            str_conv_s (int): Stride of the strided up and down convolutions.
            str_conv_p (int): Padding of the strided up and down convolutions.
            agg_mode (str): Aggregation mode for the skip connections. Can either be:
                - att_group (default) : Attention weighted temporal average, using the same
                channel grouping strategy as in the LTAE. The attention masks are bilinearly
                resampled to the resolution of the skipped feature maps.
                - att_mean : Attention weighted temporal average,
                 using the average attention scores across heads for each date.
                - mean : Temporal average excluding padded dates.
            encoder_norm (str): Type of normalisation layer to use in the encoding branch. Can either be:
                - group : GroupNorm (default)
                - batch : BatchNorm
                - instance : InstanceNorm
            n_head (int): Number of heads in LTAE.
            d_model (int): Parameter of LTAE
            d_k (int): Key-Query space dimension
            encoder (bool): If true, the feature maps instead of the class scores are returned (default False)
            return_maps (bool): If true, the feature maps instead of the class scores are returned (default False)
            pad_value (float): Value used by the dataloader for temporal padding.
            padding_mode (str): Spatial padding strategy for convolutional layers (passed to nn.Conv2d).
        """
        super(UTAE, self).__init__()
        self.n_stages = len(encoder_widths)
        self.return_maps = return_maps
        self.encoder_widths = encoder_widths
        self.decoder_widths = decoder_widths
        self.num_classes = num_classes
        self.enc_dim = (
            decoder_widths[0] if decoder_widths is not None else encoder_widths[0]
        )  # enc_dim 是最顶层（最浅层）解码器输出的通道数
        self.stack_dim = (
            sum(decoder_widths) if decoder_widths is not None else sum(encoder_widths)
        )  # 似乎是设计用于某些特征堆叠时的通道总数
        self.pad_value = pad_value
        self.encoder = encoder
        if encoder:
            self.return_maps = True

        if decoder_widths is not None:
            assert len(encoder_widths) == len(decoder_widths)
            assert encoder_widths[-1] == decoder_widths[-1]
        else:
            decoder_widths = encoder_widths

        # --- 新增：瓶颈融合，把 [B,K,C,H,W] -> [B,C,H,W] ---
        self.bottleneck_fuse = nn.Sequential(
            nn.Conv2d(num_classes * decoder_widths[-1], decoder_widths[-1], kernel_size=1, bias=True),
            nn.GroupNorm(num_groups=4, num_channels=decoder_widths[-1]),  # 替换BatchNorm
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)  # 添加Dropout
        )
        # --- 新增：各尺度跳连融合，把 [B,K,C_skip,H,W] -> [B,C_skip,H,W] ---
        self.skip_fuse = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_classes * encoder_widths[i - 1], encoder_widths[i - 1], kernel_size=1, bias=True),
                nn.GroupNorm(num_groups=4, num_channels=encoder_widths[i - 1]),  # 替换BatchNorm
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1)  # 添加Dropout
            )
            for i in range(self.n_stages - 1, 0, -1)  # 与 up_blocks 顺序一致
        ])
        # --- 新分割头：共享 1×1（C -> K） ---
        self.seg_head = nn.Conv2d(decoder_widths[0], self.num_classes, kernel_size=1, bias=True)
        self.in_conv = ConvBlock(  # 输入预处理卷积层
            nkernels=[input_dim] + [encoder_widths[0], encoder_widths[0]],  # [10,64,64]
            pad_value=pad_value,
            norm=encoder_norm,  # 默认方式是group
            padding_mode=padding_mode,  # "reflect"镜像填充
        )  # 构建了两个卷积层
        self.down_blocks = nn.ModuleList(
            DownConvBlock(  # 一个下采样层+俩个卷积层
                d_in=encoder_widths[i],
                d_out=encoder_widths[i + 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                pad_value=pad_value,
                norm=encoder_norm,
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1)  # 总共三个DownConvBlock块
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(
                d_in=decoder_widths[i],
                d_out=decoder_widths[i - 1],
                d_skip=encoder_widths[i - 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                norm="batch",
                padding_mode=padding_mode,
                use_attention=use_attention[i - 1],  # 传入注意力控制参数
                conv_type=decoder_conv_type,  # 传递参数
            )
            for i in range(self.n_stages - 1, 0, -1)  # [3,2,1]总共三个UpConvBlock块
        )
        self.temporal_encoder = LTAE2d(
            in_channels=encoder_widths[-1],  # 128
            d_model=d_model,  # 中间隐藏层变量256
            n_head=n_head,  # 16
            mlp=[d_model, encoder_widths[-1]],  # [256,128]
            return_att=True,
            d_k=d_k,  # 4
        )
        self.temporal_aggregator = Temporal_Aggregator(mode=agg_mode)  # 返回的是[B,C,H,W]
        # self.out_conv = ConvBlock(nkernels=[decoder_widths[0]] + out_conv, padding_mode=padding_mode)  # [32,32,20]
        # # 新的分割头 - 确保输出形状为 [B, K, H, W]
        # self.segmentation_head = nn.Sequential(
        #     nn.Conv2d(decoder_widths[0], out_conv[0], kernel_size=3, padding=1),
        #     nn.BatchNorm2d(out_conv[0]),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(out_conv[0], 1, kernel_size=1)  # 输出通道数为1，因为每个类别已经独立
        # )
        # self.seg_head = GroupConvSegHead(num_classes=self.num_classes, in_ch=32)
        # 在 UTAE.__init__ 里（seg_head 后面加一层 1x1 conv 做类间混合）
        self.class_coupler = nn.Conv2d(num_classes, num_classes, kernel_size=1, bias=False)
        nn.init.eye_(self.class_coupler.weight.squeeze())  # 初始化成接近恒等（K×K）

    def forward(self, input, batch_positions=None, return_att=False):  # [B,T,C,H,W],dates:[T]
        pad_mask = (
            (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
        )  # BxT pad mask
        out = self.in_conv.smart_forward(input)  # [B,T,64,H,W]
        feature_maps = [out]
        # SPATIAL ENCODER
        for i in range(self.n_stages - 1):
            out = self.down_blocks[i].smart_forward(feature_maps[-1])
            feature_maps.append(out)  # [B,T,64,H/2,W/2],[B,T,64,H/4,W/4],[B,T,128,H/8,W/8]
        # TEMPORAL ENCODER
        out, att = self.temporal_encoder(
            feature_maps[-1], batch_positions=batch_positions, pad_mask=pad_mask
        )  # out为[B, num_classes, 128, H/8, W/8],[n_head, B, K, T, H/8, W/8]
        # SPATIAL DECODER
        if self.return_maps:
            maps = [out]
        # 保存原始批次大小和类别数
        t_b, t_k, t_c, t_h, t_w = out.shape
        # --- 瓶颈融合: [B,K,C,H,W] -> [B,C,H,W] ---
        bottleneck = out.reshape(t_b, t_k * t_c, t_h, t_w)  # 拼到通道维
        out = self.bottleneck_fuse(bottleneck)  # [B, C, H, W]
        for i in range(self.n_stages - 1):
            skip = self.temporal_aggregator(
                feature_maps[-(i + 2)], pad_mask=pad_mask, attn_mask=att  # 即编码器中相应阶段的输出特征图,[B,C,H,W]对应形式。
            )
            # 跳连融合到 [B, C_skip, H, W]
            B_s, K_s, C_s, H_s, W_s = skip.shape
            skip = self.skip_fuse[i](skip.view(B_s, K_s * C_s, H_s, W_s))
            out = self.up_blocks[i](out, skip)
            if self.return_maps:
                maps.append(out)

        if self.encoder:
            return out, maps  # 返回的是编码后的特征图（out）以及中间特征图（maps）
        else:
            out = self.seg_head(out)  # [B, K, H, W]
            if return_att:
                return out, att
            if self.return_maps:
                return out, maps
            else:
                return out


class Mask2FormerAttention(nn.Module):

    def __init__(self, channels, size, temperature=0.5, hard=True):
        super(Mask2FormerAttention, self).__init__()
        self.channels = channels
        self.size = size
        # 可学习的变换
        # self.training = True  # 二值开关
        self.hard = hard
        self.temperature = temperature

        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)

        # 可学习的语义掩码生成器
        self.mask_generator = nn.Sequential(
            nn.Conv2d(channels, max(32, channels // 4), kernel_size=3, padding=1),  # 3x3卷积+填充保持尺寸
            nn.GELU(),
            nn.Conv2d(max(32, channels // 4), 1, kernel_size=3, padding=1),  # 保持3x3
            nn.Sigmoid()
        )

        # 归一化层
        self.norm = nn.LayerNorm(channels)

    def gumbel_sigmoid(self, logits):
        """Gumbel-Sigmoid采样"""
        # 生成Gumbel噪声
        uniform = torch.rand_like(logits)
        gumbel_noise = -torch.log(-torch.log(uniform + 1e-10) + 1e-10)

        # 应用Gumbel噪声
        noisy_logits = (logits + gumbel_noise) / self.temperature

        # Sigmoid得到概率
        probs = torch.sigmoid(noisy_logits)

        if self.hard and self.training:
            # 直通估计器 (STE)
            binary = (probs > 0.5).float()
            return binary + (probs - probs.detach())
        return probs

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        if channels != self.channels:
            raise ValueError("Input channel size does not match initialized channel size.")

        # 1. 生成语义感知掩码
        mask_logits = self.mask_generator(x)  # [b, 1, h, w]

        # 2. Gumbel-Sigmoid采样
        mask_probs = self.gumbel_sigmoid(mask_logits)  # [B, 1, H, W]

        # 2. STE技巧解决梯度问题
        # binary_mask = (mask_probs > 0.5).float().detach()
        # soft_mask = mask_probs + (binary_mask - mask_probs).detach()  # 梯度回传问题

        # 3. 准备注意力计算
        x_flat = x.view(batch_size, channels, height * width).permute(0, 2, 1)  # [b, h*w, c]

        # 4. 计算QKV
        Q = self.query(x_flat)
        K = self.key(x_flat)
        V = self.value(x_flat)

        # 5. 掩码应用
        mask_flat = mask_probs.view(batch_size, 1, height * width)
        mask_matrix = torch.where(mask_flat > 0.5, torch.tensor(0.0, device=x.device)
                                  , torch.tensor(-float('inf'), device=x.device)).expand(-1, height * width, -1)

        # 6. 注意力机制
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.channels ** 0.5)
        scores = scores + mask_matrix
        attention_weights = F.softmax(scores, dim=-1)

        # 7. 输出与残差
        out = torch.matmul(attention_weights, V) + x_flat
        out = self.norm(out)
        out = out.permute(0, 2, 1).contiguous()
        return out.view(batch_size, channels, height, width)


'''
上面是动态的   下面是静态的
'''


# class Mask2FormerAttention(nn.Module):
#     def __init__(self, channels, size):
#         super(Mask2FormerAttention, self).__init__()
#         self.channels = channels
#         self.size = size
#         self.query = nn.Linear(channels, channels)
#         self.key = nn.Linear(channels, channels)
#         self.value = nn.Linear(channels, channels)
#         self.mask = None
#         self.norm = nn.LayerNorm([channels])
#
#     def forward(self, x):
#         batch_size, channels, height, width = x.size()
#         if channels != self.channels:
#             raise ValueError("Input channel size does not match initialized channel size.")
#
#         x = x.view(batch_size, channels, height * width).permute(0, 2, 1)
#
#         Q = self.query(x)
#         K = self.key(x)
#         V = self.value(x)
#
#         scores = torch.matmul(Q, K.transpose(-2, -1))
#         scores = scores / (self.channels ** 0.5)
#
#         if self.mask is None or self.mask.size(-1) != height * width:
#             binary_mask = torch.randint(0, 2, (batch_size, height, width), device=x.device)
#             binary_mask = binary_mask.view(batch_size, -1)
#             processed_mask = torch.where(binary_mask > 0.5, torch.tensor(0.0, device=x.device),
#                                          torch.tensor(-float('inf'), device=x.device))
#             self.mask = processed_mask.unsqueeze(1).expand(-1, height * width, -1)
#
#         scores = scores + self.mask
#
#         attention_weights = F.softmax(scores, dim=-1)
#         attention_output = torch.matmul(attention_weights, V)
#         attention_output = attention_output + x
#         attention_output = self.norm(attention_output)
#         attention_output = attention_output.permute(0, 2, 1).contiguous()
#
#         return attention_output.view(batch_size, channels, height, width)


class TemporallySharedBlock(nn.Module):
    """
    Helper module for convolutional encoding blocks that are shared across a sequence.
    This module adds the self.smart_forward() method the the block.
    smart_forward will combine the batch and temporal dimension of an input tensor
    if it is 5-D and apply the shared convolutions to all the (batch x temp) positions.
    """

    def __init__(self, pad_value=None):
        super(TemporallySharedBlock, self).__init__()
        self.out_shape = None  # 记录输出的形状，用于构造填充值时保持一致
        self.pad_value = pad_value

    def smart_forward(self, input):
        if len(input.shape) == 4:
            return self.forward(input)
        else:
            b, t, c, h, w = input.shape

            if self.pad_value is not None:  # 构造空输出时可以用这个shape复制填充值。
                dummy = torch.zeros(input.shape, device=input.device).float()
                self.out_shape = self.forward(dummy.view(b * t, c, h, w)).shape

            out = input.view(b * t, c, h, w)
            if self.pad_value is not None:
                pad_mask = (out == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)  # pad_mask是一个长度为B×T的布尔张量。
                if pad_mask.any():  # 判断是否存在至少一帧是padding
                    temp = (
                            torch.ones(
                                self.out_shape, device=input.device, requires_grad=False
                            )
                            * self.pad_value
                    )
                    temp[~pad_mask] = self.forward(out[~pad_mask])  # 所有“非 padding”的帧（即真正需要处理的），padding帧直接为0
                    out = temp
                else:
                    out = self.forward(out)
            else:
                out = self.forward(out)
            _, c, h, w = out.shape
            out = out.view(b, t, c, h, w)
            return out


class ConvLayer(nn.Module):
    def __init__(
            self,
            nkernels,
            norm="batch",
            k=3,
            s=1,
            p=1,
            n_groups=4,  # GroupNorm的组数（如果使用group）
            last_relu=True,
            padding_mode="reflect",
    ):
        super(ConvLayer, self).__init__()
        layers = []  # 初始化一个空列表，用于依次存储构建的卷积、归一化、激活等模块
        if norm == "batch":
            nl = nn.BatchNorm2d
        elif norm == "instance":
            nl = nn.InstanceNorm2d
        elif norm == "group":
            nl = lambda num_feats: nn.GroupNorm(  # 创建一个延迟初始化的GroupNorm构造函数
                num_channels=num_feats,
                num_groups=n_groups,
            )
        else:
            nl = None
        for i in range(len(nkernels) - 1):
            layers.append(
                nn.Conv2d(
                    in_channels=nkernels[i],
                    out_channels=nkernels[i + 1],
                    kernel_size=k,
                    padding=p,
                    stride=s,
                    padding_mode=padding_mode,
                )
            )
            if nl is not None:
                layers.append(nl(nkernels[i + 1]))

            if last_relu:
                layers.append(nn.ReLU())
            elif i < len(nkernels) - 2:
                layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)

    def forward(self, input):
        return self.conv(input)


class ConvBlock(TemporallySharedBlock):  # 空间卷积层序列的标准模块
    def __init__(
            self,
            nkernels,
            pad_value=None,
            norm="batch",
            last_relu=True,  # 控制是否在最后一层卷积后加ReLU
            padding_mode="reflect",
    ):
        super(ConvBlock, self).__init__(pad_value=pad_value)
        self.conv = ConvLayer(
            nkernels=nkernels,
            norm=norm,
            last_relu=last_relu,
            padding_mode=padding_mode,
        )

    def forward(self, input):
        return self.conv(input)


class DownConvBlock(TemporallySharedBlock):
    def __init__(
            self,
            d_in,
            d_out,
            k,
            s,
            p,
            pad_value=None,
            norm="batch",
            padding_mode="reflect",
    ):
        super(DownConvBlock, self).__init__(pad_value=pad_value)
        self.down = ConvLayer(
            nkernels=[d_in, d_in],
            norm=norm,
            k=k,
            s=s,
            p=p,
            padding_mode=padding_mode,
        )  # 通道不变的一个下采样卷积层，分辨率减半
        self.conv1 = ConvLayer(
            nkernels=[d_in, d_out],
            norm=norm,
            padding_mode=padding_mode,
        )  # 通道变化，分辨率不变
        self.conv2 = ConvLayer(
            nkernels=[d_out, d_out],
            norm=norm,
            padding_mode=padding_mode,
        )

    def forward(self, input):
        out = self.down(input)  # 下采样
        out = self.conv1(out)  # 提取特征
        out = out + self.conv2(out)  # 残差连接
        return out


class UpConvBlock(nn.Module):
    def __init__(
            self, d_in, d_out, k, s, p, norm="batch", d_skip=None, padding_mode="reflect", use_attention=False,
            conv_type="weighted"  # 新增参数控制卷积类型
    ):
        super(UpConvBlock, self).__init__()
        d = d_out if d_skip is None else d_skip  # encoder提供的skip connection的通道数，如果为None则设为d_out
        # 动态选择卷积类型
        ConvLayer = wConv2d if conv_type == "weighted" else nn.Conv2d
        # Skip connection卷积
        self.skip_conv = nn.Sequential(
            nn.Conv2d(d, d, kernel_size=1),  # 使用标准1x1卷积
            nn.BatchNorm2d(d),
            nn.ReLU()
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(  # 转置卷积上采样两倍
                in_channels=d_in, out_channels=d_out, kernel_size=k, stride=s, padding=p
            ),
            nn.BatchNorm2d(d_out),
            nn.ReLU(),
        )
        # 特征提取卷积
        conv_kwargs = {
            'kernel_size': 3,
            'padding': 1,
            'den': [0.75]  # 论文推荐值
        } if conv_type == "weighted" else {
            'kernel_size': 3,
            'padding': 1
        }
        self.conv1 = nn.Sequential(
            ConvLayer(d_out + d, d_out, **conv_kwargs),
            nn.BatchNorm2d(d_out),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            ConvLayer(d_out, d_out, **conv_kwargs),
            nn.BatchNorm2d(d_out),
            nn.ReLU()
        )
        # 添加注意力模块
        if use_attention:
            self.attention = Mask2FormerAttention(channels=d_out, size=128)
            # 固定Dropout率为0.3
            self.dropout = nn.Dropout2d(0.3)
        else:
            self.attention = None
            self.dropout = None

    def forward(self, input, skip):
        out = self.up(input)
        out = torch.cat([out, self.skip_conv(skip)], dim=1)
        out = self.conv1(out)
        # 应用注意力
        if self.attention is not None:
            out = self.attention(out)
            # 在注意力后添加Dropout
            out = self.dropout(out)
        out = out + self.conv2(out)
        return out


class Temporal_Aggregator(nn.Module):
    def __init__(self, mode="mean"):
        super(Temporal_Aggregator, self).__init__()
        self.mode = mode

    def forward(self, x, pad_mask=None, attn_mask=None):
        # [B, T, C, H, W]，[B, T]，[n_heads, b, k, t, h, w]
        if pad_mask is not None and pad_mask.any():
            if self.mode == "att_group":
                n_heads, b, k, t, h, w = attn_mask.shape
                attn = attn_mask.view(n_heads * b * k, t, h, w)  # 变换维度与后续上采样等操作适配

                if x.shape[-2] > h or x.shape[-1] > w:
                    attn = nn.Upsample(  # 用双线性插值方式将注意力图resize到[H, W]
                        size=x.shape[-2:], mode="bilinear", align_corners=False
                    )(attn)
                else:
                    attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)  # 使用平均池化将attention压缩到更小空间
                # 变化后，attn和x分辨率一样。[n_heads * b * k, t, H, W]
                H = x.shape[-2]
                W = x.shape[-1]

                attn = attn.view(n_heads, b, k, t, *x.shape[-2:])  # [n_head, B, K, T, H, W]
                # attn = attn * (~pad_mask).float()[None, :, :, None, None]

                out = torch.stack(x.chunk(n_heads, dim=2))  # n_headsxBxTxC/h_headsxHxW,将通道分组

                attn = attn.permute(0, 1, 4, 5, 2, 3).reshape(-1, k, t)

                out = out.permute(0, 1, 4, 5, 2, 3).reshape(n_heads * b * H * W, t, -1)

                out = torch.matmul(attn, out)  # (n_heads * b * H * W, k, c//n_head)

                out = out.reshape((n_heads, b, *x.shape[-2:], k, -1)).permute(1, 4, 0, 5, 2, 3)
                out = out.reshape(b, k, -1, H, W)
                return out
            elif self.mode == "att_mean":
                attn = attn_mask.mean(dim=0)  # average over heads -> BxTxHxW
                attn = nn.Upsample(
                    size=x.shape[-2:], mode="bilinear", align_corners=False
                )(attn)
                attn = attn * (~pad_mask).float()[:, :, None, None]
                out = (x * attn[:, :, None, :, :]).sum(dim=1)
                return out
            elif self.mode == "mean":
                out = x * (~pad_mask).float()[:, :, None, None, None]
                out = out.sum(dim=1) / (~pad_mask).sum(dim=1)[:, None, None, None]
                return out
        else:
            if self.mode == "att_group":
                n_heads, b, k, t, h, w = attn_mask.shape
                attn = attn_mask.view(n_heads * b * k, t, h, w)  # 变换维度与后续上采样等操作适配

                if x.shape[-2] > h or x.shape[-1] > w:
                    attn = nn.Upsample(  # 用双线性插值方式将注意力图resize到[H, W]
                        size=x.shape[-2:], mode="bilinear", align_corners=False
                    )(attn)
                else:
                    attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)  # 使用平均池化将attention压缩到更小空间
                # 变化后，attn和x分辨率一样。[n_heads * b * k, t, H, W]
                H = x.shape[-2]
                W = x.shape[-1]

                attn = attn.view(n_heads, b, k, t, *x.shape[-2:])  # [n_head, B, K, T, H, W]

                out = torch.stack(x.chunk(n_heads, dim=2))  # n_headsxBxTxC/h_headsxHxW,将通道分组

                attn = attn.permute(0, 1, 4, 5, 2, 3).reshape(-1, k, t)

                out = out.permute(0, 1, 4, 5, 2, 3).reshape(n_heads * b * H * W, t, -1)

                out = torch.matmul(attn, out)  # (n_heads * b * H * W, k, c//n_head)

                out = out.reshape((n_heads, b, *x.shape[-2:], k, -1)).permute(1, 4, 0, 5, 2, 3)
                out = out.reshape(b, k, -1, H, W)
                return out
            elif self.mode == "att_mean":
                attn = attn_mask.mean(dim=0)  # average over heads -> BxTxHxW
                attn = nn.Upsample(
                    size=x.shape[-2:], mode="bilinear", align_corners=False
                )(attn)
                out = (x * attn[:, :, None, :, :]).sum(dim=1)
                return out
            elif self.mode == "mean":
                return x.mean(dim=1)


class RecUNet(nn.Module):
    """Recurrent U-Net architecture. Similar to the U-TAE architecture but
    the L-TAE is replaced by a recurrent network
    and temporal averages are computed for the skip connections."""

    def __init__(
            self,
            input_dim,
            encoder_widths=[64, 64, 64, 128],
            decoder_widths=[32, 32, 64, 128],
            out_conv=[32, 20],
            str_conv_k=4,
            str_conv_s=2,
            str_conv_p=1,
            temporal="lstm",
            input_size=128,
            encoder_norm="group",
            hidden_dim=128,
            encoder=False,
            padding_mode="reflect",
            pad_value=0,
    ):
        super(RecUNet, self).__init__()
        self.n_stages = len(encoder_widths)
        self.temporal = temporal
        self.encoder_widths = encoder_widths
        self.decoder_widths = decoder_widths
        self.enc_dim = (  # 最顶层（最浅层）解码器的输出通道数
            decoder_widths[0] if decoder_widths is not None else encoder_widths[0]
        )
        self.stack_dim = (  # 解码器或编码器所有阶段通道数的总和
            sum(decoder_widths) if decoder_widths is not None else sum(encoder_widths)
        )
        self.pad_value = pad_value

        self.encoder = encoder
        if encoder:
            self.return_maps = True
        else:
            self.return_maps = False

        if decoder_widths is not None:
            assert len(encoder_widths) == len(decoder_widths)
            assert encoder_widths[-1] == decoder_widths[-1]
        else:
            decoder_widths = encoder_widths

        self.in_conv = ConvBlock(
            nkernels=[input_dim] + [encoder_widths[0], encoder_widths[0]],  # [10,64,64],俩个标准卷积
            pad_value=pad_value,
            norm=encoder_norm,
        )

        self.down_blocks = nn.ModuleList(
            DownConvBlock(
                d_in=encoder_widths[i],
                d_out=encoder_widths[i + 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                pad_value=pad_value,
                norm=encoder_norm,
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1)
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(
                d_in=decoder_widths[i],
                d_out=decoder_widths[i - 1],
                d_skip=encoder_widths[i - 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                norm=encoder_norm,
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_aggregator = Temporal_Aggregator(mode="mean")

        if temporal == "mean":
            self.temporal_encoder = Temporal_Aggregator(mode="mean")
        elif temporal == "lstm":
            size = int(input_size / str_conv_s ** (self.n_stages - 1))  # 根据卷积步幅和层数来计算经过编码器阶段后输入图像的尺寸大小
            self.temporal_encoder = ConvLSTM(
                input_dim=encoder_widths[-1],
                input_size=(size, size),
                hidden_dim=hidden_dim,
                kernel_size=(3, 3),
            )
            self.out_convlstm = nn.Conv2d(  # 将ConvLSTM的输出映射回原始的编码器通道数
                in_channels=hidden_dim,
                out_channels=encoder_widths[-1],
                kernel_size=3,
                padding=1,
            )
        elif temporal == "blstm":
            size = int(input_size / str_conv_s ** (self.n_stages - 1))
            self.temporal_encoder = BConvLSTM(
                input_dim=encoder_widths[-1],
                input_size=(size, size),
                hidden_dim=hidden_dim,
                kernel_size=(3, 3),
            )
            self.out_convlstm = nn.Conv2d(
                in_channels=2 * hidden_dim,
                out_channels=encoder_widths[-1],
                kernel_size=3,
                padding=1,
            )
        elif temporal == "mono":
            self.temporal_encoder = None
        self.out_conv = ConvBlock(nkernels=[decoder_widths[0]] + out_conv, padding_mode=padding_mode)

    def forward(self, input, batch_positions=None):
        pad_mask = (
            (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
        )  # BxT pad mask

        out = self.in_conv.smart_forward(input)

        feature_maps = [out]
        # ENCODER
        for i in range(self.n_stages - 1):
            out = self.down_blocks[i].smart_forward(feature_maps[-1])
            feature_maps.append(out)

        # Temporal encoder
        if self.temporal == "mean":
            out = self.temporal_encoder(feature_maps[-1], pad_mask=pad_mask)
        elif self.temporal == "lstm":
            _, out = self.temporal_encoder(feature_maps[-1], pad_mask=pad_mask)
            out = out[0][1]  # take last cell state as embedding
            out = self.out_convlstm(out)
        elif self.temporal == "blstm":
            out = self.temporal_encoder(feature_maps[-1], pad_mask=pad_mask)
            out = self.out_convlstm(out)
        elif self.temporal == "mono":
            out = feature_maps[-1]

        if self.return_maps:
            maps = [out]
        for i in range(self.n_stages - 1):
            if self.temporal != "mono":
                skip = self.temporal_aggregator(
                    feature_maps[-(i + 2)], pad_mask=pad_mask
                )
            else:
                skip = feature_maps[-(i + 2)]
            out = self.up_blocks[i](out, skip)
            if self.return_maps:
                maps.append(out)

        if self.encoder:
            return out, maps
        else:
            out = self.out_conv(out)
            if self.return_maps:
                return out, maps
            else:
                return out
