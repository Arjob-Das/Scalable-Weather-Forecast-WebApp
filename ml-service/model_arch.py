import os
import torch
import torch.nn as nn


def get_dynamic_model_config(quiet=True):
    hidden_dim = 128
    num_layers = 3
    dropout = 0.3
    bidirectional = True

    if torch.cuda.is_available():
        try:
            free_mem, _ = torch.cuda.mem_get_info(0)
            free_vram_gb = free_mem / (1024 ** 3)

            if free_vram_gb > 20:
                hidden_dim = 512
                num_layers = 8
                dropout = 0.25
            elif free_vram_gb > 10:
                hidden_dim = 512
                num_layers = 6
                dropout = 0.25
            elif free_vram_gb > 6.2:
                hidden_dim = 384
                num_layers = 5
                dropout = 0.25
            elif free_vram_gb > 3.0:
                hidden_dim = 192
                num_layers = 3
                dropout = 0.20
            else:
                hidden_dim = 128
                num_layers = 3
                dropout = 0.15

            if not quiet:
                print(
                    f"CUDA Free VRAM: {free_vram_gb:.2f} GB. Selected: hidden_dim={hidden_dim}, num_layers={num_layers}, dropout={dropout}, bidirectional={bidirectional}")
        except Exception:
            hidden_dim = 256
            num_layers = 3
            dropout = 0.3
            if not quiet:
                print(
                    "CUDA available but query failed. Selected fallback: hidden_dim=256, num_layers=3")
    else:
        # CPU resource detection
        cpu_count = os.cpu_count() or 4

        # Safely query system memory
        system_ram_gb = 16.0  # standard default
        try:
            import psutil
            system_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            system_ram_gb = cpu_count * 2.0  # fallback estimation

        if cpu_count <= 4 or system_ram_gb <= 8.0:
            hidden_dim = 96
            num_layers = 2
            dropout = 0.15
            bidirectional = False
            env_type = "Low-Resource CPU"
        elif cpu_count > 8 and system_ram_gb > 16.0:
            hidden_dim = 256
            num_layers = 4
            dropout = 0.25
            bidirectional = True
            env_type = "High-Resource CPU"
        else:
            hidden_dim = 128
            num_layers = 3
            dropout = 0.20
            bidirectional = True
            env_type = "Medium-Resource CPU"

        if not quiet:
            print(f"CUDA not available. Detected CPU cores: {cpu_count}, Est. RAM: {system_ram_gb:.1f} GB. "
                  f"Selected {env_type} config: hidden_dim={hidden_dim}, num_layers={num_layers}, "
                  f"dropout={dropout}, bidirectional={bidirectional}")

    return {
        "input_dim": 17,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "output_len": 7,
        "output_dim": 12,
        "dropout": dropout,
        "seq_len": 30,
        "bidirectional": bidirectional,
    }


# Pure static BiLSTM defaults so importing model_arch NEVER invokes torch.cuda.*
# (avoids pinning a ~350-450 MiB CUDA context before gpu_scheduler runs).
# Host pre-training scripts (train_local.py) call get_dynamic_model_config() explicitly.
_DEFAULT_CONFIG = {
    "input_dim": 17,
    "hidden_dim": 128,
    "num_layers": 3,
    "output_len": 7,
    "output_dim": 12,
    "dropout": 0.3,
    "seq_len": 30,
    "bidirectional": True,
}


class WeatherLSTM(nn.Module):
    """
    Multi-layer LSTM for multi-step weather forecasting.
    Instantiated with parameters read from model_config.json so it always
    matches the architecture used by train_local.py.
    """

    def __init__(
        self,
        input_dim: int = _DEFAULT_CONFIG["input_dim"],
        hidden_dim: int = _DEFAULT_CONFIG["hidden_dim"],
        num_layers: int = _DEFAULT_CONFIG["num_layers"],
        output_len: int = _DEFAULT_CONFIG["output_len"],
        output_dim: int = _DEFAULT_CONFIG["output_dim"],
        dropout: float = _DEFAULT_CONFIG["dropout"],
        bidirectional: bool = _DEFAULT_CONFIG.get("bidirectional", True),
        **kwargs
    ):
        super(WeatherLSTM, self).__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Upgrade output projection head to ingest concatenated boundary states and global poolings
        self.fc1 = nn.Linear(lstm_out_dim * 4, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_len * output_dim)

        self.output_len = output_len
        self.output_dim = output_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        
        # Aggregate boundary states and sequence poolings
        last_out = out[:, -1, :]
        first_out = out[:, 0, :]
        mean_out = torch.mean(out, dim=1)
        max_out = torch.max(out, dim=1)[0]
        
        h = torch.cat([last_out, first_out, mean_out, max_out], dim=-1)

        h = self.fc1(h)
        h = self.norm1(h)
        h = self.act1(h)
        h = self.drop1(h)

        out_proj = self.fc2(h)   # [batch, output_len * output_dim]
        out_proj = out_proj.view(-1, self.output_len, self.output_dim)
        
        # Residual skip connection from the last day of input sequence (first 12 variables)
        last_day_weather = x[:, -1, :12].unsqueeze(1)  # [batch, 1, 12]
        out_final = out_proj + last_day_weather
        
        return out_final


class WeightedMSELoss(nn.Module):
    """
    Weighted Mean Squared Error Loss to prioritize key variables (e.g. precipitation, wind)
    and handle daily temperature ranges.
    """
    def __init__(self, weights=None):
        super(WeightedMSELoss, self).__init__()
        if weights is None:
            # Weights for 12 weather variables:
            # 0: temp_mean, 1: temp_max, 2: temp_min, 3: humidity_mean, 
            # 4: precipitation, 5: wind_speed, 6: shortwave_radiation,
            # 7: dew_point, 8: snowfall, 9: wind_gusts, 10: soil_temp, 11: soil_moisture
            weights = [1.0, 1.5, 1.5, 1.0, 2.5, 2.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0]
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.mse = nn.MSELoss(reduction="none")

    def forward(self, pred, target):
        loss = self.mse(pred, target)
        weighted_loss = loss * self.weights.to(target.device).view(1, 1, -1)
        return weighted_loss.mean()
