from __future__ import annotations

import warnings

import torch
from torch import nn
from torchvision import models


class TinyCNN(nn.Module):
    output_dim = 128

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images).flatten(1)


def make_image_encoder(backbone: str, pretrained: bool, freeze: bool) -> tuple[nn.Module, int]:
    if backbone == "tiny_cnn":
        encoder: nn.Module = TinyCNN()
        output_dim = TinyCNN.output_dim
    elif backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            encoder = models.resnet18(weights=weights)
        except Exception as exc:  # pragma: no cover - depends on network/cache
            warnings.warn(
                f"Could not load pretrained ResNet-18 weights ({exc}); using random initialization.",
                stacklevel=2,
            )
            encoder = models.resnet18(weights=None)
        output_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        try:
            encoder = models.resnet50(weights=weights)
        except Exception as exc:  # pragma: no cover
            warnings.warn(
                f"Could not load pretrained ResNet-50 weights ({exc}); using random initialization.",
                stacklevel=2,
            )
            encoder = models.resnet50(weights=None)
        output_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()
    else:
        raise ValueError("image_backbone must be tiny_cnn, resnet18, or resnet50")

    if freeze:
        for parameter in encoder.parameters():
            parameter.requires_grad = False
    return encoder, output_dim


class TabularEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.output_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class MultiModalClassifier(nn.Module):
    def __init__(self, num_tabular_features: int, config: dict) -> None:
        super().__init__()
        self.model_type = config.get("type", "fusion")
        dropout = float(config.get("dropout", 0.25))
        tab_hidden = int(config.get("tabular_hidden", 64))
        fusion_hidden = int(config.get("fusion_hidden", 128))
        embedding_dims: list[int] = []

        self.image_encoder: nn.Module | None = None
        if self.model_type in {"image", "fusion"}:
            self.image_encoder, image_dim = make_image_encoder(
                config.get("image_backbone", "resnet18"),
                bool(config.get("pretrained", False)),
                bool(config.get("freeze_backbone", False)),
            )
            embedding_dims.append(image_dim)

        self.tabular_encoder: nn.Module | None = None
        if self.model_type in {"tabular", "fusion"}:
            self.tabular_encoder = TabularEncoder(num_tabular_features, tab_hidden, dropout)
            embedding_dims.append(tab_hidden)

        if not embedding_dims:
            raise ValueError("model.type must be tabular, image, fusion, or temporal_fusion")

        self.head = nn.Sequential(
            nn.Linear(sum(embedding_dims), fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 1),
        )

    def forward(
        self,
        image: torch.Tensor | None = None,
        tabular: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeddings: list[torch.Tensor] = []
        if self.image_encoder is not None:
            if image is None:
                raise ValueError("Image input is required for this model.")
            embeddings.append(self.image_encoder(image))
        if self.tabular_encoder is not None:
            if tabular is None:
                raise ValueError("Tabular input is required for this model.")
            embeddings.append(self.tabular_encoder(tabular))
        return self.head(torch.cat(embeddings, dim=1)).squeeze(1)


class TemporalAttentionClassifier(nn.Module):
    def __init__(self, num_tabular_features: int, config: dict) -> None:
        super().__init__()
        dropout = float(config.get("dropout", 0.25))
        tab_hidden = int(config.get("tabular_hidden", 64))
        lstm_hidden = int(config.get("lstm_hidden", 128))
        self.image_encoder, image_dim = make_image_encoder(
            config.get("image_backbone", "resnet18"),
            bool(config.get("pretrained", False)),
            bool(config.get("freeze_backbone", False)),
        )
        self.tabular_step = nn.Sequential(
            nn.Linear(num_tabular_features, tab_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=image_dim + tab_hidden,
            hidden_size=lstm_hidden,
            batch_first=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.Tanh(),
            nn.Linear(lstm_hidden, 1),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 1),
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = image.shape
        image_features = self.image_encoder(
            image.reshape(batch * steps, channels, height, width)
        ).reshape(batch, steps, -1)
        tabular_features = self.tabular_step(
            tabular.reshape(batch * steps, -1)
        ).reshape(batch, steps, -1)
        sequence = torch.cat([image_features, tabular_features], dim=2)
        outputs, _ = self.lstm(sequence)
        weights = torch.softmax(self.attention(outputs).squeeze(-1), dim=1)
        context = torch.sum(outputs * weights.unsqueeze(-1), dim=1)
        return self.head(context).squeeze(1)


def build_model(num_tabular_features: int, config: dict) -> nn.Module:
    if config.get("type", "fusion") == "temporal_fusion":
        return TemporalAttentionClassifier(num_tabular_features, config)
    return MultiModalClassifier(num_tabular_features, config)
