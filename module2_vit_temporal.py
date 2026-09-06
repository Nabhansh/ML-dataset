import torch
import torch.nn as nn


# ============================================================
# PATCH EMBEDDING
# ============================================================

class PatchEmbedding(nn.Module):

    def __init__(
        self,
        in_channels,
        embed_dim,
        patch_size=1
    ):
        super().__init__()

        self.patch_size = patch_size

        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        """
        Input:
            (B, C, H, W)

        Output:
            (B, N, D)

        B = batch
        C = channels
        H,W = spatial dimensions
        N = number of patches
        D = embedding dimension
        """

        x = self.projection(x)

        # (B, D, H', W')
        B, D, H, W = x.shape

        x = x.flatten(
            2
        )

        # (B, D, N)
        x = x.transpose(
            1,
            2
        )

        # (B, N, D)

        return x


# ============================================================
# TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        heads,
        mlp_ratio=4.0,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(dim)

        hidden_dim = int(
            dim * mlp_ratio
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                dim
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        # Self attention
        residual = x

        x_norm = self.norm1(x)

        attention_output, _ = (
            self.attention(
                x_norm,
                x_norm,
                x_norm
            )
        )

        x = residual + attention_output

        # Feed-forward network
        x = x + self.mlp(
            self.norm2(x)
        )

        return x


# ============================================================
# SPATIAL VISION TRANSFORMER
# ============================================================

class SpatialViT(nn.Module):

    def __init__(
        self,
        in_channels,
        embed_dim=256,
        patch_size=1,
        depth=6,
        heads=8,
        grid_size=41
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            patch_size=patch_size
        )

        # Number of spatial patches
        patches_per_side = (
            grid_size // patch_size
        )

        num_patches = (
            patches_per_side
            * patches_per_side
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                num_patches,
                embed_dim
            )
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    heads=heads
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(
            embed_dim
        )

    def forward(self, x):

        x = self.patch_embedding(x)

        x = (
            x
            + self.position_embedding
        )

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Global spatial representation
        x = x.mean(
            dim=1
        )

        return x


# ============================================================
# TEMPORAL TRANSFORMER
# ============================================================

class TemporalTransformer(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        depth=4,
        heads=8,
        max_timesteps=16
    ):
        super().__init__()

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                max_timesteps,
                embed_dim
            )
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    heads=heads
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(
            embed_dim
        )

    def forward(self, x):

        """
        Input:
            (B, T, D)

        Output:
            (B, D)
        """

        B, T, D = x.shape

        if T > self.position_embedding.shape[1]:

            raise RuntimeError(
                f"Temporal length {T} exceeds "
                f"maximum supported length "
                f"{self.position_embedding.shape[1]}"
            )

        x = (
            x
            + self.position_embedding[
                :, :T, :
            ]
        )

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Use final timestep representation
        context = x[:, -1, :]

        return context


# ============================================================
# WEATHER TRANSFORMER
# ============================================================

class WeatherTransformer(nn.Module):

    def __init__(
        self,
        in_channels=5,
        out_channels=5,
        grid_size=41,
        patch_size=1,
        spatial_dim=256,
        temporal_dim=256,
        spatial_depth=6,
        temporal_depth=4,
        spatial_heads=8,
        temporal_heads=8
    ):
        super().__init__()

        # ----------------------------------------------------
        # Spatial Vision Transformer
        # ----------------------------------------------------

        self.spatial_encoder = SpatialViT(
            in_channels=in_channels,
            embed_dim=spatial_dim,
            patch_size=patch_size,
            depth=spatial_depth,
            heads=spatial_heads,
            grid_size=grid_size
        )

        # ----------------------------------------------------
        # Convert spatial representation to
        # temporal representation
        # ----------------------------------------------------

        if spatial_dim != temporal_dim:

            self.spatial_to_temporal = nn.Linear(
                spatial_dim,
                temporal_dim
            )

        else:

            self.spatial_to_temporal = nn.Identity()

        # ----------------------------------------------------
        # Temporal Transformer
        # ----------------------------------------------------

        self.temporal_encoder = (
            TemporalTransformer(
                embed_dim=temporal_dim,
                depth=temporal_depth,
                heads=temporal_heads
            )
        )

        # ----------------------------------------------------
        # Decoder
        # ----------------------------------------------------

        self.decoder = nn.Sequential(

            nn.Linear(
                temporal_dim,
                temporal_dim
            ),

            nn.GELU(),

            nn.Linear(
                temporal_dim,
                out_channels * grid_size * grid_size
            )
        )

        self.out_channels = out_channels
        self.grid_size = grid_size

    def forward(self, x):

        """
        Input:
            x = (B, T, C, H, W)

        Output:
            y = (B, C_out, H, W)
        """

        B, T, C, H, W = x.shape

        # ----------------------------------------------------
        # Encode every timestep spatially
        # ----------------------------------------------------

        spatial_features = []

        for t in range(T):

            frame = x[:, t]

            z_t = self.spatial_encoder(
                frame
            )

            z_t = self.spatial_to_temporal(
                z_t
            )

            spatial_features.append(
                z_t
            )

        # ----------------------------------------------------
        # Stack temporal features
        # ----------------------------------------------------

        temporal_input = torch.stack(
            spatial_features,
            dim=1
        )

        # Shape:
        # (B, T, D)

        # ----------------------------------------------------
        # Temporal Transformer
        # ----------------------------------------------------

        context = self.temporal_encoder(
            temporal_input
        )

        # ----------------------------------------------------
        # Decode spatial weather state
        # ----------------------------------------------------

        output = self.decoder(
            context
        )

        output = output.view(
            B,
            self.out_channels,
            self.grid_size,
            self.grid_size
        )

        return output


# ============================================================
# QUICK TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("MODULE 2 - VIT + TEMPORAL TRANSFORMER")
    print("=" * 65)

    # Test the exact fused configuration
    model = WeatherTransformer(
        in_channels=6,
        out_channels=6,
        grid_size=41,
        patch_size=1,
        spatial_dim=256,
        temporal_dim=256,
        spatial_depth=6,
        temporal_depth=4,
        spatial_heads=8,
        temporal_heads=8
    )

    # Same shape as your fused training data
    x = torch.randn(
        2,
        3,
        6,
        41,
        41
    )

    print()
    print("Input:", tuple(x.shape))

    with torch.no_grad():

        y = model(x)

    print(
        "Output:",
        tuple(y.shape)
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Parameters:",
        parameters
    )

    print()
    print("MODEL TEST: SUCCESS")
    print("=" * 65)