import torch
import torch.nn as nn
import torch.nn.functional as F

from pangaea.decoders.base import Decoder
from pangaea.encoders.base import Encoder


class SegLinear(Decoder):
    """Linear segmentation head: a single 1x1 convolution on the encoder's last feature map, bilinearly
    upsampled to the target size. Lowest-capacity counterpart to SegUPerNet, used to vary only the decoder
    within one task (decoder-capacity experiment). Same encoder gating (`finetune`) and I/O contract as SegUPerNet.
    """

    def __init__(
        self,
        encoder: Encoder,
        num_classes: int,
        finetune: bool,
        feature_multiplier: int = 1,
        in_channels: list[int] | None = None,
    ):
        super().__init__(
            encoder=encoder,
            num_classes=num_classes,
            finetune=finetune,
        )

        self.model_name = "SegLinear"
        self.encoder = encoder
        self.finetune = finetune
        self.num_classes = num_classes

        if not self.finetune:
            for param in self.encoder.parameters():
                param.requires_grad = False

        dims = in_channels if in_channels is not None else self.encoder.output_dim
        self.in_channels = dims[-1] * feature_multiplier
        self.conv_seg = nn.Conv2d(self.in_channels, self.num_classes, kernel_size=1)

    def forward(
        self, img: dict[str, torch.Tensor], output_shape: torch.Size | None = None
    ) -> torch.Tensor:
        """img[modality]: (B C T=1 H W) -> logits (B, num_classes, H', W') with (H', W') = output_shape."""
        if not self.finetune:
            with torch.no_grad():
                feat = self.encoder({k: v[:, :, 0, :, :] for k, v in img.items()})
        else:
            feat = self.encoder({k: v[:, :, 0, :, :] for k, v in img.items()})

        output = self.conv_seg(feat[-1])

        if output_shape is None:
            output_shape = img[list(img.keys())[0]].shape[-2:]
        return F.interpolate(output, size=output_shape, mode="bilinear")
