import torch
import torch.nn as nn
import timm
from attention import ChannelAttention
from blocks import ConvBlock, UpConv
from bottleneck import TransformerBottleneck

class CTAUNet(nn.Module):
    def __init__(self, num_classes=1):
        super(CTAUNet, self).__init__()
        
        self.encoder = timm.create_model('efficientnet_b2', pretrained=True, features_only=True)
        
        self.channels = [16, 24, 48, 120, 352]
        
        self.bottleneck = TransformerBottleneck(self.channels[4])
        
        self.up4 = UpConv(self.channels[4], self.channels[3])
        self.att4 = ChannelAttention(self.channels[3])
        self.dec4 = ConvBlock(self.channels[3] * 2, self.channels[3])
        
        self.up3 = UpConv(self.channels[3], self.channels[2])
        self.att3 = ChannelAttention(self.channels[2])
        self.dec3 = ConvBlock(self.channels[2] * 2, self.channels[2])
        
        self.up2 = UpConv(self.channels[2], self.channels[1])
        self.att2 = ChannelAttention(self.channels[1])
        self.dec2 = ConvBlock(self.channels[1] * 2, self.channels[1])
        
        self.up1 = UpConv(self.channels[1], self.channels[0])
        self.att1 = ChannelAttention(self.channels[0])
        self.dec1 = ConvBlock(self.channels[0] * 2, self.channels[0])
        
        self.final_up = UpConv(self.channels[0], self.channels[0])
        self.final_conv = nn.Conv2d(self.channels[0], num_classes, kernel_size=1)
        
    def forward(self, x):
        features = self.encoder(x)
        
        e1 = features[0] 
        e2 = features[1] 
        e3 = features[2] 
        e4 = features[3] 
        e5 = features[4] 
        
        b = self.bottleneck(e5)
        
        d4 = self.up4(b)
        if d4.shape != e4.shape:
            d4 = nn.functional.interpolate(d4, size=e4.shape[2:], mode='bilinear', align_corners=True)
        a4 = self.att4(e4)
        out4 = self.dec4(torch.cat([a4, d4], dim=1))
        
        d3 = self.up3(out4)
        if d3.shape != e3.shape:
            d3 = nn.functional.interpolate(d3, size=e3.shape[2:], mode='bilinear', align_corners=True)
        a3 = self.att3(e3)
        out3 = self.dec3(torch.cat([a3, d3], dim=1))
        
        d2 = self.up2(out3)
        if d2.shape != e2.shape:
            d2 = nn.functional.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=True)
        a2 = self.att2(e2)
        out2 = self.dec2(torch.cat([a2, d2], dim=1))
        
        d1 = self.up1(out2)
        if d1.shape != e1.shape:
            d1 = nn.functional.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=True)
        a1 = self.att1(e1)
        out1 = self.dec1(torch.cat([a1, d1], dim=1))
        
        out = self.final_up(out1)
        
        if out.shape != x.shape:
            out = nn.functional.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=True)
            
        return self.final_conv(out)