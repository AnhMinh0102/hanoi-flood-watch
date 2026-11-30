import math
import os

os.environ.setdefault("USE_TF", "0")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
from transformers.models.dinov3_vit.modeling_dinov3_vit import (
    DINOv3ViTModel,
    get_patches_center_coordinates,
)

from layers.Embed import DataEmbedding_inverted
from layers.Transformer_EncDec import Encoder, EncoderLayer


class STAR(nn.Module):
    def __init__(self, d_series, d_core):
        super(STAR, self).__init__()
        """
        STar Aggregate-Redistribute Module
        """

        self.gen1 = nn.Linear(d_series, d_series)
        self.gen2 = nn.Linear(d_series, d_core)
        self.gen3 = nn.Linear(d_series + d_core, d_series)
        self.gen4 = nn.Linear(d_series, d_series)

    def forward(self, input, *args, **kwargs):
        batch_size, channels, d_series = input.shape

        # set FFN
        combined_mean = F.gelu(self.gen1(input))
        combined_mean = self.gen2(combined_mean)

        # stochastic pooling
        if self.training:
            ratio = F.softmax(combined_mean, dim=1)
            ratio = ratio.permute(0, 2, 1)
            ratio = ratio.reshape(-1, channels)
            indices = torch.multinomial(ratio, 1)
            indices = indices.view(batch_size, -1, 1).permute(0, 2, 1)
            combined_mean = torch.gather(combined_mean, 1, indices)
            combined_mean = combined_mean.repeat(1, channels, 1)
        else:
            weight = F.softmax(combined_mean, dim=1)
            combined_mean = torch.sum(combined_mean * weight, dim=1, keepdim=True).repeat(1, channels, 1)

        # mlp fusion
        combined_mean_cat = torch.cat([input, combined_mean], -1)
        combined_mean_cat = F.gelu(self.gen3(combined_mean_cat))
        combined_mean_cat = self.gen4(combined_mean_cat)
        output = combined_mean_cat

        return output, None


class DINOv3Decoder(nn.Module):
    """
    DINOv3 ViT-based Decoder replacing SOFTS's linear projection decoder.

    Adapts Meta AI's DINOv3 Vision Transformer blocks (with [CLS] token, learnable
    register tokens, LayerScale, and axial RoPE embeddings) to decode encoded
    multivariate series tokens into multi-horizon predictions.
    """

    def __init__(self, configs):
        super().__init__()
        pretrained = getattr(configs, "dinov3_pretrained", "")
        freeze_dinov3 = bool(getattr(configs, "freeze_dinov3", False))

        if pretrained:
            self.backbone = DINOv3ViTModel.from_pretrained(pretrained)
        else:
            hidden_size = getattr(configs, "dinov3_hidden_size", 0)
            if not hidden_size or hidden_size <= 0:
                hidden_size = configs.d_model
            num_heads = getattr(configs, "dinov3_heads", 8)
            if hidden_size % num_heads != 0 or (hidden_size // num_heads) % 4 != 0:
                raise ValueError(
                    f"DINOv3 RoPE requires hidden_size ({hidden_size}) divisible by "
                    f"dinov3_heads ({num_heads}) and head_dim ({hidden_size // num_heads}) divisible by 4."
                )

            num_layers = getattr(configs, "d_layers", 2)
            num_register_tokens = getattr(configs, "dinov3_register_tokens", 4)
            intermediate_size = getattr(configs, "d_ff", hidden_size * 4)
            use_gated_mlp = bool(getattr(configs, "dinov3_use_gated_mlp", False))
            drop_path_rate = float(getattr(configs, "dinov3_drop_path", 0.0))

            dino_config = DINOv3ViTConfig(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_layers,
                num_attention_heads=num_heads,
                num_register_tokens=num_register_tokens,
                hidden_act=configs.activation if configs.activation in ("gelu", "relu", "silu") else "gelu",
                attention_dropout=configs.dropout,
                drop_path_rate=drop_path_rate,
                use_gated_mlp=use_gated_mlp,
            )
            self.backbone = DINOv3ViTModel(dino_config)

        # Vision patch_embeddings & mask_token are unused in 1D multivariate decoding
        self.backbone.embeddings.patch_embeddings.requires_grad_(False)
        self.backbone.embeddings.mask_token.requires_grad_(False)

        if freeze_dinov3:
            for param in self.backbone.parameters():
                param.requires_grad = False

        dino_hidden = self.backbone.config.hidden_size
        self.num_register_tokens = self.backbone.config.num_register_tokens
        self.in_proj = nn.Linear(configs.d_model, dino_hidden) if configs.d_model != dino_hidden else nn.Identity()
        self.cls_proj = nn.Linear(dino_hidden, dino_hidden)
        self.out_proj = nn.Linear(dino_hidden, configs.pred_len, bias=True)

    def _compute_rope_embeddings(self, num_tokens: int, device: torch.device, dtype: torch.dtype):
        device_type = device.type if isinstance(device.type, str) and device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            coords = get_patches_center_coordinates(1, num_tokens, dtype=torch.float32, device=device)
            inv_freq = self.backbone.rope_embeddings.inv_freq.to(device=device, dtype=torch.float32)
            angles = 2 * math.pi * coords[:, :, None] * inv_freq[None, None, :]
            angles = angles.flatten(1, 2).tile(2)
            cos = torch.cos(angles)
            sin = torch.sin(angles)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:
        # enc_out: [B, C_total, d_model]
        x = self.in_proj(enc_out)
        batch_size, num_tokens, _ = x.shape

        cls_token = self.backbone.embeddings.cls_token.expand(batch_size, -1, -1).to(dtype=x.dtype)
        tokens = [cls_token]
        if self.num_register_tokens > 0:
            reg_tokens = self.backbone.embeddings.register_tokens.expand(batch_size, -1, -1).to(dtype=x.dtype)
            tokens.append(reg_tokens)
        tokens.append(x)
        hidden_states = torch.cat(tokens, dim=1)

        position_embeddings = self._compute_rope_embeddings(num_tokens, x.device, x.dtype)

        for layer_module in self.backbone.layer:
            hidden_states = layer_module(
                hidden_states,
                attention_mask=None,
                position_embeddings=position_embeddings,
            )

        sequence_output = self.backbone.norm(hidden_states)
        cls_out = sequence_output[:, 0, :]
        num_prefix = 1 + self.num_register_tokens
        variate_out = sequence_output[:, num_prefix:, :]
        variate_out = variate_out + self.cls_proj(cls_out).unsqueeze(1)
        return self.out_proj(variate_out)


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.dropout)
        self.use_norm = configs.use_norm
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    STAR(configs.d_model, configs.d_core),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for l in range(configs.e_layers)
            ],
        )

        # Decoder: replaced with DINOv3 ViT Decoder
        self.decoder = DINOv3Decoder(configs)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.decoder(enc_out).permute(0, 2, 1)[:, :, :N]

        # De-Normalization from Non-stationary Transformer
        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
