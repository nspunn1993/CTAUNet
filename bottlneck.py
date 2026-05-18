import torch
import torch.nn as nn

class TransformerBottleneck(nn.Module):
    def __init__(self, channels, num_heads=8, num_layers=2):
        super(TransformerBottleneck, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels, 
            nhead=num_heads, 
            dim_feedforward=channels * 4, 
            dropout=0.1, 
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).permute(0, 2, 1) 
        t_out = self.transformer(x_flat)
        out = t_out.permute(0, 2, 1).view(b, c, h, w)
        return out