"""
World Model for Chrome Dino Game

A PyTorch implementation of a World Model inspired by Ha & Schmidhuber 2018,
designed to predict future frames in the Chrome Dino game.

The model consists of:
1. VAE Encoder: Compresses frames to latent vectors
2. RNN (LSTM): Predicts next latent state given current latent + action
3. VAE Decoder: Reconstructs frames from latent vectors

Usage:
    from world_model.model import WorldModel, create_world_model
    from world_model.train import train_world_model
    from world_model.visualize import visualize_predictions

    # Create model
    model = create_world_model(latent_dim=32, action_dim=3)

    # Train model
    trained_model, losses = train_world_model(
        data_dir="data",
        save_dir="world_model/checkpoints"
    )

    # Visualize predictions
    visualize_predictions(episode_data, trained_model)
"""

from .model import (
    WorldModel,
    VAEEncoder,
    VAEDecoder,
    RNNWorldModel,
    create_world_model,
    vae_loss,
    world_model_loss,
    preprocess_frame,
    action_to_onehot,
)

__version__ = "0.1.0"
__author__ = "Chrome Dino RL Project"

__all__ = [
    "WorldModel",
    "VAEEncoder",
    "VAEDecoder",
    "RNNWorldModel",
    "create_world_model",
    "vae_loss",
    "world_model_loss",
    "preprocess_frame",
    "action_to_onehot",
]
