import torch
import torch.nn as nn
import timm


def pool_features(feat, num_features):
    if feat.dim() == 4:
        if feat.shape[1] == num_features:
            return feat.mean(dim=(2, 3))
        B, H, W, C = feat.shape
        return feat.reshape(B, H * W, C).mean(dim=1)
    if feat.dim() == 3:
        return feat.mean(dim=1)
    return feat


class PatchClassifier(nn.Module):
    """Per-patch classifier f: any timm backbone followed by LayerNorm, dropout and a linear head."""

    def __init__(self, model_name='swinv2_tiny_window16_256', num_classes=4,
                 img_size=256, drop_rate=0.2, pretrained=True):
        super().__init__()
        try:
            self.backbone = timm.create_model(model_name, pretrained=pretrained,
                                              num_classes=0, img_size=img_size)
        except TypeError:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.num_features = self.backbone.num_features
        self.cls_head = nn.Sequential(
            nn.LayerNorm(self.num_features),
            nn.Dropout(drop_rate),
            nn.Linear(self.num_features, num_classes),
        )

    def forward(self, x):
        feat = self.backbone.forward_features(x)
        return self.cls_head(pool_features(feat, self.num_features))


def load_model(checkpoint, model_name, num_classes, img_size, device):
    model = PatchClassifier(model_name, num_classes, img_size=img_size, pretrained=False)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    return model.to(device).eval()
