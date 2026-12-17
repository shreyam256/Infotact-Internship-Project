
import torch
import torch.nn as nn
import math

class TimeEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, timesteps):

        half_dim = self.mlp[0].in_features // 2

        frequencies = torch.exp(
            -math.log(10000) *
            torch.arange(
                half_dim,
                device=timesteps.device
            ).float() / max(half_dim - 1, 1)
        )

        angles = (
            timesteps.float().unsqueeze(1)
            * frequencies.unsqueeze(0)
        )

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )

        if embedding.shape[1] < self.mlp[0].in_features:
            embedding = nn.functional.pad(
                embedding,
                (0, self.mlp[0].in_features - embedding.shape[1])
            )

        return self.mlp(embedding)

class ActionConditionedDiT(nn.Module):

    def __init__(
        self,
        latent_dim,
        action_dim,
        hidden_dim=128,
        num_heads=4,
        num_layers=4
    ):
        super().__init__()

        self.latent_projection = nn.Linear(
            latent_dim, hidden_dim
        )

        self.action_projection = nn.Linear(
            action_dim, hidden_dim
        )

        self.time_embedding = TimeEmbedding(hidden_dim)

        self.position_embedding = nn.Parameter(
            torch.randn(1, 4, hidden_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(
        self,
        noisy_latent,
        context_latents,
        action,
        timesteps
    ):

        # Project previous latent frames
        context_tokens = self.latent_projection(
            context_latents
        )

        # Add positional information
        context_tokens = (
            context_tokens + self.position_embedding
        )

        # Project action
        action_token = self.action_projection(action).unsqueeze(1)

        # Embed diffusion timestep
        time_token = self.time_embedding(
            timesteps
        ).unsqueeze(1)

        # Project noisy target latent
        noisy_token = self.latent_projection(
            noisy_latent
        ).unsqueeze(1)

        # Combine all tokens
        tokens = torch.cat(
            [
                context_tokens,
                action_token,
                time_token,
                noisy_token
            ],
            dim=1
        )

        # Transformer
        output = self.transformer(tokens)

        # Predict noise from noisy target token
        predicted_noise = self.output_layer(
            output[:, -1, :]
        )

        return predicted_noise