import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from typing import List, Optional


class RFEModule(nn.Module):
    """
    Reference-guided Feature Enhancement (RFE) module as described in OmniTracker.

    Args:
        num_channels (List[int]): Channel dimensions of the input feature pyramid levels.
        strides: Strides for each level (unused, kept for interface).
        nhead (int): Number of attention heads.
        dropout (float): Dropout probability.
        roi_output_size (int): Output size for RoIAlign / downsample, default 7.
    """

    def __init__(self,
                 num_channels: List[int],
                 strides: Optional[List[int]],
                 nhead: int = 8,
                 dropout: float = 0.1,
                 roi_output_size: int = 7):
        super().__init__()
        self.num_levels = len(num_channels)
        self.strides = strides
        self.roi_output_size = roi_output_size

        # Cross-attention + MLP blocks per level
        self.cross_attn_layers = nn.ModuleList()
        self.mlp_layers = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.norms2 = nn.ModuleList()

        for dim in num_channels:
            self.cross_attn_layers.append(
                nn.MultiheadAttention(embed_dim=dim, num_heads=nhead, dropout=dropout, batch_first=True)
            )
            self.norms1.append(nn.LayerNorm(dim))

            mlp = nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim * 4, dim),
                nn.Dropout(dropout)
            )
            self.mlp_layers.append(mlp)
            self.norms2.append(nn.LayerNorm(dim))

    def forward(self,
                feat_pyramid: List[torch.Tensor],
                ref_boxes: Optional[List[torch.Tensor]] = None,
                mode: str = 'instance') -> List[torch.Tensor]:
        """
        Args:
            feat_pyramid: Multi-scale features from current frame.
                Each tensor shape: (B, C_i, H_i, W_i)
            ref_boxes: List of bounding boxes for instance mode. Length = B.
                Each tensor shape: (1, 4) in (x1, y1, x2, y2) format.
                If None and mode='instance', no enhancement is applied.
            mode: str 'instance' or 'category'
        Returns:
            List[Tensor]: Enhanced feature pyramid with same shapes as input.
        """
        assert len(feat_pyramid) == self.num_levels
        assert len(self.ref_feat_pyramid) == self.num_levels

        assert mode in ['instance', 'category'], f"Mode must be 'instance' or 'category', got {mode}"
        self.mode = mode

        enhanced_feats = []

        for i, (feat_curr, feat_ref) in enumerate(zip(feat_pyramid, self.ref_feat_pyramid)):
            B, C, H_curr, W_curr = feat_curr.shape

            # Step 1: Generate reference tokens hi_{t-1} according to Eq.(1)
            if self.mode == 'instance':
                if ref_boxes is None:
                    # No boxes provided, skip enhancement
                    enhanced_feats.append(feat_curr)
                    continue

                # Apply RoIAlign
                roi_feats = roi_align(
                    feat_ref,  # (B, C, H, W)
                    ref_boxes,  # (B, 5)
                    output_size=self.roi_output_size,
                    spatial_scale=1.0 / self.strides[i],  # boxes are in feature map coordinates
                    aligned=True  # use aligned version for better accuracy
                )  # shape: (B, C, roi_output_size, roi_output_size)

                ref_tokens = roi_feats.flatten(2).transpose(1, 2)

            else:  # category mode
                assert self.mode == 'category'
                # Downsample reference feature map to 7x7 (as specified in paper)
                ref_down = F.interpolate(feat_ref, size=(self.roi_output_size, self.roi_output_size),
                                         mode='bilinear', align_corners=False)
                # Shape: (B, C, 7, 7)
                # Flatten spatial to tokens: (B, 49, C)
                ref_tokens = ref_down.flatten(2).transpose(1, 2)

            # Step 2: Cross-attention with current frame features
            # Prepare query: flatten current feature
            query = feat_curr.flatten(2).transpose(1, 2)  # (B, H_curr*W_curr, C)

            # Pre-norm
            attn_out, _ = self.cross_attn_layers[i](
                query=query,
                key=ref_tokens,
                value=ref_tokens
            )

            # Residual + MLP
            query = query + attn_out
            query = self.norms1[i](query)

            mlp_out = self.mlp_layers[i](query)
            query = query + mlp_out
            query = self.norms2[i](query)

            # Reshape back to original spatial size
            enhanced_feat = query.transpose(1, 2).view(B, C, H_curr, W_curr)
            enhanced_feats.append(enhanced_feat)

        return enhanced_feats

# Example usage
if __name__ == "__main__":
    # Swin-T feature dimensions
    num_channels = [192, 384, 768]
    strides = [8, 16, 32]

    rfe = RFEModule(num_channels, strides, nhead=8).to('cuda:0')

    B = 4
    # Current frame features
    feat_pyramid = [
        torch.randn(B, 192, 64, 80).to('cuda:0'),
        torch.randn(B, 384, 32, 40).to('cuda:0'),
        torch.randn(B, 768, 16, 20).to('cuda:0')
    ]

    

    # Reference frame features (e.g., from previous frame)
    rfe.ref_feat_pyramid = [
        torch.randn(B, 192, 64, 80).to('cuda:0'),
        torch.randn(B, 384, 32, 40).to('cuda:0'),
        torch.randn(B, 768, 16, 20).to('cuda:0')
    ]

    # Instance mode boxes: one box per image, coordinates in feature map pixel space
    # Example: for level 0 (56x56), a box in the center region
    ref_boxes = [
        torch.tensor([[20.0, 20.0, 30.0, 30.0]]).to('cuda:0'),  # image 0
        torch.tensor([[25.0, 25.0, 35.0, 35.0]]).to('cuda:0'),  # image 1
        torch.tensor([[30.0, 30.0, 40.0, 40.0]]).to('cuda:0'),  # image 2
        torch.tensor([[35.0, 35.0, 45.0, 45.0]]).to('cuda:0')  # image 3
    ]

    enhanced = rfe(feat_pyramid, ref_boxes)
    for e in enhanced:
        print(e.shape)

    # Category mode example
    enhanced = rfe(feat_pyramid, mode='category')
    for e in enhanced:
        print(e.shape)

