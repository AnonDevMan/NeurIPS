import torch
import torch.nn as nn


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def finalize_model(model: nn.Module) -> nn.Module:
    model.device = resolve_device()
    print(f"Using device: {model.device}")
    model.to(model.device)
    return model


class SimpleLSTMRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()

        lstm_dropout = dropout if num_layers > 1 else 0.0
        head_size = max(hidden_size // 2, 32)

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, head_size),
            nn.ReLU(),
            nn.Linear(head_size, 1),
        )

        finalize_model(self)

    def forward(self, x):
        _, (hidden_state, _) = self.lstm(x)
        x = hidden_state[-1]
        x = self.regressor(x)
        return x.squeeze(-1)


class SimpleTransformerRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 256,
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")

        head_size = max(d_model, 32)
        self.max_seq_len = max_seq_len
        self.input_projection = nn.Linear(input_size, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.regressor = nn.Sequential(
            nn.Linear(d_model, head_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_size, 1),
        )

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        finalize_model(self)

    def forward(self, x):
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}."
            )

        x = self.input_projection(x)
        x = x + self.position_embedding[:, :seq_len, :]
        x = self.encoder(x)
        x = self.norm(x)
        x = x[:, -1, :]
        x = self.regressor(x)
        return x.squeeze(-1)


class SimpleMultiLayerCNNRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        channels=(64, 128, 128, 64),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = kernel_size // 2
        blocks = []
        in_channels = input_size
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
                    nn.ReLU(),
                ]
            )
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_channels = out_channels

        head_size = max(in_channels // 2, 32)
        self.feature_extractor = nn.Sequential(*blocks)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Sequential(
            nn.Linear(in_channels, head_size),
            nn.ReLU(),
            nn.Linear(head_size, 1),
        )

        finalize_model(self)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.feature_extractor(x)
        x = self.global_avg_pool(x).squeeze(-1)
        x = self.regressor(x)
        return x.squeeze(-1)


def build_model(backbone_name: str, input_size: int, **model_kwargs) -> nn.Module:
    backbone_name = backbone_name.lower()

    if backbone_name == "lstm":
        return SimpleLSTMRegressor(input_size=input_size, **model_kwargs)
    if backbone_name in ("transformer", "deeptransformer"):
        return SimpleTransformerRegressor(input_size=input_size, **model_kwargs)
    if backbone_name == "multicnn":
        return SimpleMultiLayerCNNRegressor(input_size=input_size, **model_kwargs)

    raise ValueError(f"Unsupported backbone: {backbone_name}")


def model_info_lines(backbone_name: str, model_kwargs: dict) -> list[str]:
    lines = [f"model_type: {backbone_name}"]
    for key, value in sorted(model_kwargs.items()):
        lines.append(f"{key}: {value}")
    return lines
