import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFloodLoss(nn.Module):
    """
    Severity- and channel-weighted loss designed for sparse, zero-inflated urban
    flooding multivariate datasets (e.g., Hanoi 50-street flooding + weather).

    - Applies severity weights only on flood depth channels (flood_*), keeping
      meteorological driver channels at unit severity weight.
    - Converts scaled targets back to physical units (cm) via dataset scaler
      metadata so warning thresholds (10, 25, 40 cm) remain exact regardless of
      feature normalization.
    - Supports optional asymmetric penalty for under-predicting active floods.
    """

    def __init__(
        self,
        loss_type: str = 'mse',
        weight_mode: str = 'tier',
        w_zero: float = 1.0,
        w_light: float = 5.0,
        w_warning: float = 15.0,
        w_severe: float = 30.0,
        w_extreme: float = 50.0,
        alpha: float = 1.0,
        flood_channel_weight: float = 2.0,
        underpred_penalty: float = 1.5,
        huber_delta: float = 1.0,
        flood_indices=None,
        scaler_mean=None,
        scaler_scale=None,
        features: str = 'M',
    ):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.weight_mode = weight_mode.lower()
        self.w_zero = float(w_zero)
        self.w_light = float(w_light)
        self.w_warning = float(w_warning)
        self.w_severe = float(w_severe)
        self.w_extreme = float(w_extreme)
        self.alpha = float(alpha)
        self.flood_channel_weight = float(flood_channel_weight)
        self.underpred_penalty = float(underpred_penalty)
        self.huber_delta = float(huber_delta)
        self.features = features
        self.flood_indices = list(flood_indices) if flood_indices is not None else []

        if scaler_mean is not None and scaler_scale is not None:
            mean_t = torch.as_tensor(scaler_mean, dtype=torch.float32)
            scale_t = torch.as_tensor(scaler_scale, dtype=torch.float32)
            if features == 'MS' and mean_t.numel() > 1:
                mean_t = mean_t[-1:]
                scale_t = scale_t[-1:]
            self.register_buffer('scaler_mean', mean_t)
            self.register_buffer('scaler_scale', scale_t)
        else:
            self.scaler_mean = None
            self.scaler_scale = None

        self._cached_num_channels = None
        self._cached_flood_mask = None

    def _get_flood_mask(self, num_channels: int, device: torch.device) -> torch.Tensor:
        if (
            self._cached_flood_mask is not None
            and self._cached_num_channels == num_channels
            and self._cached_flood_mask.device == device
        ):
            return self._cached_flood_mask

        if len(self.flood_indices) > 0:
            mask = torch.zeros(num_channels, dtype=torch.bool, device=device)
            if self.features == 'MS' and num_channels == 1:
                # In MS mode, only the last channel is predicted; treat as flood if last index is a flood channel
                max_idx = max(self.flood_indices)
                total_len = self.scaler_mean.numel() if self.scaler_mean is not None else (max_idx + 1)
                if max_idx == total_len - 1 or 0 in self.flood_indices:
                    mask[0] = True
            else:
                valid = [idx for idx in self.flood_indices if 0 <= idx < num_channels]
                if valid:
                    mask[valid] = True
        else:
            # Generic multivariate dataset without flood_* prefix: weight all channels uniformly
            mask = torch.ones(num_channels, dtype=torch.bool, device=device)

        self._cached_num_channels = num_channels
        self._cached_flood_mask = mask.view(1, 1, num_channels)
        return self._cached_flood_mask

    def to_physical_cm(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.scaler_mean is not None and self.scaler_scale is not None:
            n_ch = tensor.shape[-1]
            mean = self.scaler_mean.to(device=tensor.device, dtype=tensor.dtype)
            scale = self.scaler_scale.to(device=tensor.device, dtype=tensor.dtype)
            if mean.numel() == n_ch:
                return tensor * scale.view(1, 1, n_ch) + mean.view(1, 1, n_ch)
        return tensor

    def _compute_severity_weights(self, target_cm: torch.Tensor) -> torch.Tensor:
        if self.weight_mode == 'tier':
            w = torch.full_like(target_cm, self.w_zero)
            w = torch.where((target_cm > 0.0) & (target_cm < 10.0), self.w_light, w)
            w = torch.where((target_cm >= 10.0) & (target_cm < 25.0), self.w_warning, w)
            w = torch.where((target_cm >= 25.0) & (target_cm < 40.0), self.w_severe, w)
            w = torch.where(target_cm >= 40.0, self.w_extreme, w)
            return w
        elif self.weight_mode == 'linear':
            return self.w_zero + self.alpha * torch.clamp(target_cm, min=0.0)
        elif self.weight_mode == 'exp':
            exponent = torch.clamp(self.alpha * torch.clamp(target_cm, min=0.0), max=4.5)
            return self.w_zero * torch.exp(exponent)
        elif self.weight_mode == 'binary':
            return torch.where(target_cm > 0.0, self.w_warning, self.w_zero)
        else:
            raise ValueError(f"Unsupported weight_mode: {self.weight_mode}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == 'mse':
            base_loss = F.mse_loss(pred, target, reduction='none')
        elif self.loss_type == 'l1':
            base_loss = F.l1_loss(pred, target, reduction='none')
        elif self.loss_type == 'huber':
            base_loss = F.smooth_l1_loss(pred, target, reduction='none', beta=self.huber_delta)
        else:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")

        num_channels = target.shape[-1]
        flood_mask = self._get_flood_mask(num_channels, target.device)
        target_cm = self.to_physical_cm(target)

        severity_w = self._compute_severity_weights(target_cm)
        # Keep non-flood (meteorological) channels at unit weight
        weights = torch.where(flood_mask, severity_w * self.flood_channel_weight, torch.ones_like(severity_w))

        if self.underpred_penalty > 1.0:
            underpred_mask = flood_mask & (target_cm > 0.0) & (pred < target)
            weights = torch.where(underpred_mask, weights * self.underpred_penalty, weights)

        return (base_loss * weights).mean()
