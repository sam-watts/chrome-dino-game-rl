import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distributions
from typing import Tuple, Optional


class VAEEncoder(nn.Module):
    """
    Variational Autoencoder Encoder that compresses grayscale frames into latent vectors.

    Takes input frames of shape (batch_size, channels, height, width) and outputs
    latent mean and log variance for the VAE latent space.
    """

    def __init__(self, input_channels: int = 1, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim

        # Convolutional layers for feature extraction
        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv2d(
                input_channels, 32, kernel_size=4, stride=2, padding=1
            ),  # 1024x512 -> 512x256
            nn.ReLU(),
            # Second conv block
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 512x256 -> 256x128
            nn.ReLU(),
            # Third conv block
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 256x128 -> 128x64
            nn.ReLU(),
            # Fourth conv block
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 128x64 -> 64x32
            nn.ReLU(),
            # Fifth conv block
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),  # 64x32 -> 32x16
            nn.ReLU(),
            # Sixth conv block
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),  # 32x16 -> 16x8
            nn.ReLU(),
        )

        # Calculate the flattened size after conv layers
        # For input size (1024, 512), this should be 512 * 16 * 8 = 65536
        self.flattened_size = 512 * 16 * 8

        # Fully connected layers for latent parameters
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flattened_size, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor of shape (batch_size, channels, height, width)

        Returns:
            mu: Mean of latent distribution (batch_size, latent_dim)
            logvar: Log variance of latent distribution (batch_size, latent_dim)
        """
        # Apply convolutional layers
        h = self.conv_layers(x)

        # Flatten
        h = h.view(h.size(0), -1)

        # Get latent parameters
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar


class VAEDecoder(nn.Module):
    """
    Variational Autoencoder Decoder that reconstructs grayscale frames from latent vectors.
    """

    def __init__(self, latent_dim: int = 32, output_channels: int = 1):
        super().__init__()
        self.latent_dim = latent_dim

        # Project latent to feature map
        self.fc = nn.Linear(latent_dim, 512 * 16 * 8)

        # Transposed convolutional layers for upsampling
        self.deconv_layers = nn.Sequential(
            # First deconv block: 16x8 -> 32x16
            nn.ConvTranspose2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # Second deconv block: 32x16 -> 64x32
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # Third deconv block: 64x32 -> 128x64
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # Fourth deconv block: 128x64 -> 256x128
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # Fifth deconv block: 256x128 -> 512x256
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # Sixth deconv block: 512x256 -> 1024x512
            nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Output pixel values in [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through decoder.

        Args:
            z: Latent tensor of shape (batch_size, latent_dim)

        Returns:
            Reconstructed image of shape (batch_size, channels, height, width)
        """
        # Project to feature map
        h = self.fc(z)
        h = h.view(h.size(0), 512, 16, 8)

        # Apply transposed convolutions
        return self.deconv_layers(h)


class RNNWorldModel(nn.Module):
    """
    RNN-based world model that predicts next latent state given current latent and action.
    """

    def __init__(
        self, latent_dim: int = 32, action_dim: int = 3, hidden_dim: int = 256
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Output layers for next latent prediction
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through RNN world model.

        Args:
            latent: Current latent state (batch_size, seq_len, latent_dim)
            action: Action taken (batch_size, seq_len, action_dim)
            hidden: LSTM hidden state tuple

        Returns:
            mu: Predicted next latent mean (batch_size, seq_len, latent_dim)
            logvar: Predicted next latent log variance (batch_size, seq_len, latent_dim)
            new_hidden: Updated LSTM hidden state
        """
        # Concatenate latent and action
        x = torch.cat([latent, action], dim=-1)

        # Pass through LSTM
        lstm_out, new_hidden = self.lstm(x, hidden)

        # Predict next latent parameters
        mu = self.fc_mu(lstm_out)
        logvar = self.fc_logvar(lstm_out)

        return mu, logvar, new_hidden


class WorldModel(nn.Module):
    """
    Complete World Model combining VAE and RNN for frame prediction.

    Architecture:
    1. VAE Encoder: Frame -> Latent
    2. RNN: (Latent, Action) -> Next Latent
    3. VAE Decoder: Next Latent -> Next Frame
    """

    def __init__(
        self,
        input_channels: int = 1,
        latent_dim: int = 32,
        action_dim: int = 3,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim

        # VAE components
        self.encoder = VAEEncoder(input_channels, latent_dim)
        self.decoder = VAEDecoder(latent_dim, input_channels)

        # RNN world model
        self.rnn = RNNWorldModel(latent_dim, action_dim, hidden_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode frame to latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to frame."""
        return self.decoder(z)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def predict_next_latent(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Predict next latent state given current latent and action."""
        return self.rnn(latent, action, hidden)

    def forward(
        self, frames: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Complete forward pass: encode current frames, predict next latents, decode to next frames.

        Args:
            frames: Input frames (batch_size, seq_len, channels, height, width)
            actions: Actions taken (batch_size, seq_len, action_dim)

        Returns:
            reconstructed_frames: Reconstructed current frames
            predicted_frames: Predicted next frames
            mu_enc: Encoder latent means
            logvar_enc: Encoder latent log variances
            predicted_latents: Predicted next latents
        """
        batch_size, seq_len = frames.shape[:2]

        # Reshape for encoding: (batch_size * seq_len, channels, height, width)
        frames_flat = frames.view(-1, *frames.shape[2:])

        # Encode all frames
        mu_enc, logvar_enc = self.encode(frames_flat)
        latents = self.reparameterize(mu_enc, logvar_enc)

        # Reshape back to sequences
        mu_enc = mu_enc.view(batch_size, seq_len, -1)
        logvar_enc = logvar_enc.view(batch_size, seq_len, -1)
        latents = latents.view(batch_size, seq_len, -1)

        # Reconstruct current frames
        reconstructed_frames = self.decode(latents.view(-1, self.latent_dim))
        reconstructed_frames = reconstructed_frames.view(
            batch_size, seq_len, *frames.shape[2:]
        )

        # Predict next latents using RNN
        # Use all but last latent and action to predict next latents
        if seq_len > 1:
            input_latents = latents[:, :-1]  # (batch_size, seq_len-1, latent_dim)
            input_actions = actions[:, :-1]  # (batch_size, seq_len-1, action_dim)

            mu_pred, logvar_pred, _ = self.predict_next_latent(
                input_latents, input_actions
            )
            predicted_latents = self.reparameterize(mu_pred, logvar_pred)

            # Decode predicted latents to frames
            predicted_frames = self.decode(predicted_latents.view(-1, self.latent_dim))
            predicted_frames = predicted_frames.view(
                batch_size, seq_len - 1, *frames.shape[2:]
            )
        else:
            predicted_frames = torch.zeros_like(frames[:, :0])  # Empty tensor
            predicted_latents = torch.zeros_like(latents[:, :0])

        return (
            reconstructed_frames,
            predicted_frames,
            mu_enc,
            logvar_enc,
            predicted_latents,
        )


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE loss function with reconstruction and KL divergence terms.

    Args:
        recon_x: Reconstructed frames
        x: Original frames
        mu: Latent means
        logvar: Latent log variances
        beta: Weight for KL divergence term

    Returns:
        total_loss: Combined VAE loss
        recon_loss: Reconstruction loss
        kl_loss: KL divergence loss
    """
    # Reconstruction loss (binary cross entropy)
    recon_loss = F.mse_loss(recon_x, x, reduction="sum") / x.size(0)

    # KL divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    # Total VAE loss
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


def world_model_loss(
    predicted_frames: torch.Tensor,
    target_frames: torch.Tensor,
    predicted_latents: torch.Tensor,
    target_latents: torch.Tensor,
    lambda_latent: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    World model prediction loss combining frame and latent prediction losses.

    Args:
        predicted_frames: Predicted next frames
        target_frames: Actual next frames
        predicted_latents: Predicted next latents
        target_latents: Actual next latents
        lambda_latent: Weight for latent prediction loss

    Returns:
        total_loss: Combined prediction loss
        frame_loss: Frame prediction loss
        latent_loss: Latent prediction loss
    """
    # Frame prediction loss
    frame_loss = F.mse_loss(predicted_frames, target_frames, reduction="mean")

    # Latent prediction loss
    latent_loss = F.mse_loss(predicted_latents, target_latents, reduction="mean")

    # Total prediction loss
    total_loss = frame_loss + lambda_latent * latent_loss

    return total_loss, frame_loss, latent_loss


# Example usage and utility functions
def create_world_model(
    input_size: Tuple[int, int] = (1024, 512),
    latent_dim: int = 32,
    action_dim: int = 3,
    hidden_dim: int = 256,
) -> WorldModel:
    """
    Factory function to create a world model with reasonable defaults.

    Args:
        input_size: (width, height) of input frames
        latent_dim: Dimension of latent space
        action_dim: Number of possible actions
        hidden_dim: Hidden dimension of RNN

    Returns:
        WorldModel instance
    """
    return WorldModel(
        input_channels=1,  # Grayscale
        latent_dim=latent_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
    )


def preprocess_frame(frame: torch.Tensor) -> torch.Tensor:
    """
    Preprocess frame for world model input.

    Args:
        frame: Input frame tensor

    Returns:
        Preprocessed frame normalized to [0, 1]
    """
    # Normalize to [0, 1] if not already
    if frame.max() > 1.0:
        frame = frame.float() / 255.0

    return frame


def action_to_onehot(action: int, num_actions: int = 3) -> torch.Tensor:
    """
    Convert action index to one-hot encoding.

    Args:
        action: Action index
        num_actions: Total number of actions

    Returns:
        One-hot encoded action
    """
    onehot = torch.zeros(num_actions)
    onehot[action] = 1.0
    return onehot
