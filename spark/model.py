
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SSRNetConfig:
    nir_dim: int = 125
    xrf_dim: int = 768
    token_dim: int = 64
    hidden_dim: int = 128
    num_heads: int = 4
    dropout: float = 0.05
    rank_projection_dim: int = 16
    basis_count: int = 6
    max_tokens: int = 128
    relation_blocks: int = 2
    relation_kernels: tuple[int, ...] = (3, 5, 7)
    pooling: str = "triple"

    def __post_init__(self):
        if self.num_heads < 1 or 16 % self.num_heads or self.token_dim % self.num_heads:
            raise ValueError("num_heads must be positive and divide both 16 and token_dim.")
        kernels = tuple(self.relation_kernels)
        if not kernels or any(not isinstance(k, int) or k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError("relation_kernels must contain at least one positive odd kernel size.")
        object.__setattr__(self, "relation_kernels", kernels)


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class SpatialRecalibration(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, 1, 1, bias=False)
        self.norm = nn.Sigmoid()

    def forward(self, x):
        return x * self.norm(self.conv(x))


class ChannelRecalibration(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.relu = Mish()
        self.Conv_Squeeze = nn.Conv1d(channels, channels // 2, 1, bias=False)
        self.norm = nn.Sigmoid()
        self.Conv_Excitation = nn.Conv1d(channels // 2, channels, 1, bias=False)

    def forward(self, x):
        z = self.relu(self.Conv_Squeeze(self.avgpool(x)))
        z = self.norm(self.Conv_Excitation(z))
        return x * z.expand_as(x)


class SpatialChannelSE(nn.Module):
    """Sum the spatially and channel-wise recalibrated features."""

    def __init__(self, channels):
        super().__init__()
        self.cSE = ChannelRecalibration(channels)
        self.sSE = SpatialRecalibration(channels)

    def forward(self, x):
        return self.cSE(x) + self.sSE(x)


class MultiscaleResidualBlock(nn.Module):
    """Sum four two-layer convolution branches with kernel sizes 1, 3, 5, and 7."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Keep registration and initialization order compatible with existing checkpoints.
        self.conv0 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.conv1 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, out_channels, 5, padding=2)
        self.conv3 = nn.Conv1d(out_channels, out_channels, 5, padding=2)
        self.conv4 = nn.Conv1d(in_channels, out_channels, 7, padding=3)
        self.conv5 = nn.Conv1d(out_channels, out_channels, 7, padding=3)
        self.conv6 = nn.Conv1d(in_channels, out_channels, 1)
        self.conv7 = nn.Conv1d(out_channels, out_channels, 1)
        # The unused conv9/bn9 pair preserves checkpoint keys, parameter count, and initialization order.
        self.conv9 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        for index in (*range(8), 9):
            setattr(self, f"bn{index}", nn.BatchNorm1d(out_channels))
        self.relu = Mish()

    def _branch(self, x, first, second):
        x = self.relu(getattr(self, f"bn{first}")(getattr(self, f"conv{first}")(x)))
        return self.relu(getattr(self, f"bn{second}")(getattr(self, f"conv{second}")(x)))

    def forward(self, x):
        k1 = self._branch(x, 6, 7)
        k3 = self._branch(x, 0, 1)
        k5 = self._branch(x, 2, 3)
        k7 = self._branch(x, 4, 5)
        return k1 + k3 + k5 + k7


class SpectralEncoderStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_channels)
        self.multikernel_residual = MultiscaleResidualBlock(in_channels, out_channels)
        self.downsample = nn.AvgPool1d(2)

    def forward(self, x):
        return self.downsample(self.multikernel_residual(self.input_norm(x)))


class SpectralEncoder(nn.Module):
    """Project to 2 channels, then use stages with 4, 8, and 16 output channels."""

    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(1, 2)
        self.encoder1 = SpectralEncoderStage(2, 4)
        self.scse1 = SpatialChannelSE(4)
        self.encoder2 = SpectralEncoderStage(4, 8)
        self.scse2 = SpatialChannelSE(8)
        self.encoder3 = SpectralEncoderStage(8, 16)
        self.scse3 = SpatialChannelSE(16)

    def forward(self, spectrum):
        x = self.input_projection(spectrum.unsqueeze(-1)).transpose(1, 2)
        x = self.scse1(self.encoder1(x))
        x = self.scse2(self.encoder2(x))
        x = self.scse3(self.encoder3(x))
        return x.transpose(1, 2)


class RBFKANLinear(nn.Module):
    """Combine a SiLU branch with learned weights over fixed Gaussian RBFs."""

    def __init__(self, in_features, out_features, basis_count=6):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        centers = torch.linspace(-3.0, 3.0, basis_count)
        bandwidth = 6.0 / (basis_count - 1)
        self.register_buffer("kernel_centers", centers.expand(in_features, -1).contiguous())
        self.register_buffer("kernel_bandwidth", torch.full((in_features, 1), bandwidth))
        self.base_weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.kernel_weight = nn.Parameter(torch.zeros(out_features, in_features, basis_count))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        normalized = (flat.unsqueeze(-1) - self.kernel_centers.unsqueeze(0))
        normalized = normalized / self.kernel_bandwidth.unsqueeze(0)
        bases = torch.exp(-0.5 * normalized.square()).reshape(flat.shape[0], -1)
        output = F.linear(F.silu(flat), self.base_weight)
        output = output + F.linear(bases, self.kernel_weight.reshape(self.out_features, -1), self.bias)
        return output.reshape(*x.shape[:-1], self.out_features)


class SelectiveCrossAttention(nn.Module):

    def __init__(self, token_dim, num_heads, dropout, basis_count):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.query_projection = nn.Linear(token_dim, token_dim)
        self.key_projection = nn.Linear(token_dim, token_dim)
        self.value_projection = nn.Linear(token_dim, token_dim)
        self.query_gate_norm = nn.LayerNorm(token_dim)
        self.key_gate_norm = nn.LayerNorm(token_dim)
        self.query_kan_gate = RBFKANLinear(token_dim, token_dim, basis_count)
        self.key_kan_gate = RBFKANLinear(token_dim, token_dim, basis_count)
        self.output_projection = nn.Linear(token_dim, token_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.context_norm = nn.LayerNorm(token_dim * 2)
        self.context_gate = nn.Linear(token_dim * 2, token_dim)
        self.output_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(token_dim * 2, token_dim), nn.Dropout(dropout),
        )
        nn.init.zeros_(self.context_gate.weight)
        nn.init.zeros_(self.context_gate.bias)

    def _split_heads(self, tokens):
        batch, count, _ = tokens.shape
        return tokens.reshape(batch, count, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, tokens):
        batch, _, count, _ = tokens.shape
        return tokens.transpose(1, 2).contiguous().reshape(batch, count, -1)

    def forward(self, query_tokens, source_tokens):
        query = self.query_projection(query_tokens)
        key = self.key_projection(source_tokens)
        value = self.value_projection(source_tokens)
        # Zero KAN output gives an initial Q/K multiplier of 2 * sigmoid(0) = 1.
        query_gate = 2.0 * torch.sigmoid(self.query_kan_gate(self.query_gate_norm(query)))
        key_gate = 2.0 * torch.sigmoid(self.key_kan_gate(self.key_gate_norm(key)))
        q = self._split_heads(query * query_gate)
        k = self._split_heads(key * key_gate)
        v = self._split_heads(value)
        attention = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        context = torch.matmul(self.attention_dropout(attention), v)
        context = self.output_projection(self._merge_heads(context))
        # CCI uses the receiving state before Q projection, with no differences or summary statistics.
        gate_input = self.context_norm(torch.cat([query_tokens, context], dim=-1))
        gate = torch.sigmoid(self.context_gate(gate_input))
        updated = self.output_norm(query_tokens + gate * context)
        output = updated + self.ffn(updated)
        return output, {"query_gate": query_gate, "key_gate": key_gate,
                        "attention": attention, "attended": context, "context_gate": gate}


class MultiScaleRelationBlock(nn.Module):

    def __init__(self, channels, dropout, kernels=(3, 5, 7)):
        super().__init__()
        kernels = tuple(kernels)
        self.norm = nn.GroupNorm(1, channels)
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels)
            for k in kernels
        ])
        self.fusion = nn.Sequential(
            nn.Conv1d(channels * len(kernels), channels, 1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, features):
        normalized = self.norm(features)
        return features + self.fusion(torch.cat([branch(normalized) for branch in self.branches], dim=1))


class RelationStreamEncoder(nn.Module):

    def __init__(self, relation_dim, hidden_dim, descriptor_dim, num_heads, dropout, max_tokens,
                 relation_blocks=2, relation_kernels=(3, 5, 7), pooling="triple"):
        super().__init__()
        self.pooling = pooling
        self.input_norm = nn.LayerNorm(relation_dim)
        self.input_projection = nn.Conv1d(relation_dim, hidden_dim, 1)
        self.position_embedding = nn.Parameter(torch.zeros(1, max_tokens, hidden_dim))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        self.local_blocks = nn.Sequential(
            *[MultiScaleRelationBlock(hidden_dim, dropout, relation_kernels) for _ in range(relation_blocks)]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.pool_score = nn.Linear(hidden_dim, 1)
        pooled_dim = hidden_dim * 3 if pooling == "triple" else hidden_dim
        self.descriptor = nn.Sequential(
            nn.LayerNorm(pooled_dim), nn.Linear(pooled_dim, descriptor_dim),
            nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, tokens):
        count = tokens.shape[1]
        features = self.input_projection(self.input_norm(tokens).transpose(1, 2))
        features = self.local_blocks(features).transpose(1, 2)
        features = features + self.position_embedding[:, :count]
        features = self.output_norm(self.global_encoder(features))
        weight = torch.softmax(self.pool_score(features), dim=1)
        attentive = (weight * features).sum(dim=1)
        if self.pooling == "triple":
            pooled = torch.cat([attentive, features.mean(dim=1), features.amax(dim=1)], dim=-1)
        else:
            pooled = attentive
        return self.descriptor(pooled), {"encoded_tokens": features, "pool_weight": weight}


class SelectiveSpectralBackbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.nir_encoder = SpectralEncoder()
        self.xrf_encoder = SpectralEncoder()
        self.nir_receives_xrf = SelectiveCrossAttention(16, cfg.num_heads, cfg.dropout, cfg.basis_count)
        self.xrf_receives_nir = SelectiveCrossAttention(16, cfg.num_heads, cfg.dropout, cfg.basis_count)
        relation_options = dict(relation_blocks=cfg.relation_blocks, relation_kernels=cfg.relation_kernels, pooling=cfg.pooling)
        self.nir_relation_encoder = RelationStreamEncoder(16, cfg.token_dim, cfg.hidden_dim, cfg.num_heads, cfg.dropout, cfg.max_tokens, **relation_options)
        self.xrf_relation_encoder = RelationStreamEncoder(16, cfg.token_dim, cfg.hidden_dim, cfg.num_heads, cfg.dropout, cfg.max_tokens, **relation_options)
        self.regressor = nn.Sequential(
            nn.BatchNorm1d(cfg.hidden_dim * 2), nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden_dim // 2, 1),
        )

    def forward(self, nir, xrf):
        zn, zx = self.nir_encoder(nir), self.xrf_encoder(xrf)
        # Both directions read the original encoded states, not the other direction's update.
        un, ns = self.nir_receives_xrf(zn, zx)
        ux, xs = self.xrf_receives_nir(zx, zn)
        hn, nr = self.nir_relation_encoder(un)
        hx, xr = self.xrf_relation_encoder(ux)
        h = torch.cat([hn, hx], dim=-1)
        return {"prediction": self.regressor(h), "joint_descriptor": h,
                "nir_tokens": zn, "xrf_tokens": zx, "updated_nir_tokens": un,
                "updated_xrf_tokens": ux, "nir_relation": un, "xrf_relation": ux,
                "nir_descriptor": hn, "xrf_descriptor": hx, "nir_pcag": ns,
                "xrf_pcag": xs, "nir_relation_stats": nr, "xrf_relation_stats": xr}


class SSRNet(nn.Module):
    """Full model with a training-only ordering projection."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or SSRNetConfig()
        self.backbone = SelectiveSpectralBackbone(self.config)
        # Initialize the ordering head without changing the random stream used for shuffling and dropout.
        with torch.random.fork_rng(devices=[]):
            self.order_projection = nn.Linear(self.config.hidden_dim * 2, self.config.rank_projection_dim)

    def forward(self, nir, xrf, return_features=False):
        for name, x, dim in (("NIR", nir, self.config.nir_dim), ("XRF", xrf, self.config.xrf_dim)):
            if x.ndim != 2 or x.shape[1] != dim:
                raise ValueError(f"{name} input must have shape [B, {dim}], got {tuple(x.shape)}.")
        outputs = self.backbone(nir, xrf)
        if not return_features:
            return outputs["prediction"]
        outputs["order_projection"] = self.order_projection(outputs["joint_descriptor"])
        return outputs
