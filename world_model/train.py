import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from functools import lru_cache

from model import (
    WorldModel,
    vae_loss,
    world_model_loss,
    preprocess_frame,
    action_to_onehot,
)


class DinoEpisodeDataset(Dataset):
    """
    Dataset for Chrome Dino game episodes.

    Loads episode metadata and loads episode data on-demand to handle large files.
    Uses a simple cache to avoid reloading the same episode multiple times.
    """

    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 8,
        frame_skip: int = 1,
        max_episodes: Optional[int] = None,
        cache_size: int = 10,
    ):
        """
        Initialize dataset.

        Args:
            data_dir: Directory containing episode pickle files
            sequence_length: Length of sequences to extract from episodes
            frame_skip: Skip frames to reduce temporal correlation
            max_episodes: Maximum number of episodes to load (for debugging)
            cache_size: Number of episodes to keep in memory cache
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.frame_skip = frame_skip
        self.cache_size = cache_size

        # Simple LRU cache for episodes
        self._episode_cache: Dict[int, Dict[str, Any]] = {}
        self._cache_order: List[int] = []

        # Get episode file paths and metadata (but don't load the full data)
        self.episode_files, self.episode_metadata = self._scan_episodes(max_episodes)

        # Create sequence indices based on metadata
        self.sequences = self._create_sequences()

        print(
            f"Found {len(self.episode_files)} episodes with {len(self.sequences)} sequences"
        )

    def _scan_episodes(
        self, max_episodes: Optional[int] = None
    ) -> Tuple[List[Path], List[Dict[str, Any]]]:
        """Scan episode files and extract metadata without loading full data."""
        episode_files = []
        episode_metadata = []
        pickle_files = list(self.data_dir.glob("episode_data_*.pkl"))

        if max_episodes:
            pickle_files = pickle_files[:max_episodes]

        for pkl_file in tqdm(pickle_files, desc="Scanning episodes"):
            try:
                with open(pkl_file, "rb") as f:
                    episode_data = pickle.load(f)

                # Extract only the metadata we need for sequence creation
                metadata = {
                    "num_frames": len(episode_data["frames"]),
                    "num_actions": len(episode_data["actions"]),
                    "episode_id": episode_data.get("episode_id", pkl_file.stem),
                }

                # Filter episodes that are long enough
                min_frames_needed = self.sequence_length * self.frame_skip
                if metadata["num_frames"] >= min_frames_needed:
                    episode_files.append(pkl_file)
                    episode_metadata.append(metadata)

            except Exception as e:
                print(f"Error scanning {pkl_file}: {e}")
                continue

        return episode_files, episode_metadata

    def _load_episode(self, ep_idx: int) -> Dict[str, Any]:
        """Load a specific episode on-demand with caching."""
        # Check if episode is in cache
        if ep_idx in self._episode_cache:
            # Move to end of cache order (most recently used)
            self._cache_order.remove(ep_idx)
            self._cache_order.append(ep_idx)
            return self._episode_cache[ep_idx]

        # Load episode from disk
        pkl_file = self.episode_files[ep_idx]
        with open(pkl_file, "rb") as f:
            episode_data = pickle.load(f)

        # Add to cache
        self._episode_cache[ep_idx] = episode_data
        self._cache_order.append(ep_idx)

        # Remove oldest if cache is full
        if len(self._episode_cache) > self.cache_size:
            oldest_ep = self._cache_order.pop(0)
            del self._episode_cache[oldest_ep]

        return episode_data

    def _create_sequences(self) -> List[Tuple[int, int]]:
        """Create (episode_idx, start_frame_idx) pairs for all valid sequences.

        Takes into account that actions are repeated every 4 frames in the wrapper.
        """
        sequences = []
        k_frames_per_action = 4  # From the Wrapper class in envs.py

        for ep_idx, metadata in enumerate(self.episode_metadata):
            num_frames = metadata["num_frames"]
            num_actions = metadata["num_actions"]

            # Calculate the effective episode length considering action repetition
            # We need at least sequence_length frames and enough actions to cover them
            min_frames_needed = self.sequence_length * self.frame_skip
            min_actions_needed = (
                min_frames_needed + k_frames_per_action - 1
            ) // k_frames_per_action

            if num_frames < min_frames_needed or num_actions < min_actions_needed:
                continue

            # Create sequences, ensuring we don't go beyond available frames/actions
            max_start_frame = num_frames - min_frames_needed
            max_start_action = num_actions - min_actions_needed
            max_start_frame_from_actions = max_start_action * k_frames_per_action

            max_start = min(max_start_frame, max_start_frame_from_actions)

            if max_start < 0:
                continue

            # Create sequences with some overlap for more training data
            step_size = max(1, (self.sequence_length * self.frame_skip) // 2)
            for start_idx in range(0, max_start + 1, step_size):
                sequences.append((ep_idx, start_idx))

        return sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sequence of frames and actions.

        The environment wrapper repeats each action for k=4 frames, so we need to:
        1. Map frame indices to the correct action indices
        2. Handle cases where episodes terminate mid-action sequence

        Returns:
            frames: Tensor of shape (sequence_length, 1, height, width) - grayscale
            actions: Tensor of shape (sequence_length, 3) (one-hot encoded)
        """
        ep_idx, start_idx = self.sequences[idx]

        # Load episode on-demand
        episode = self._load_episode(ep_idx)

        # The wrapper uses k=4 frames per action (from envs.py Wrapper class)
        k_frames_per_action = 4

        # Extract frame sequence
        frame_indices = range(
            start_idx,
            start_idx + self.sequence_length * self.frame_skip,
            self.frame_skip,
        )
        frames = []
        actions = []

        for i, frame_idx in enumerate(frame_indices):
            # Get frame and preprocess
            if frame_idx >= len(episode["frames"]):
                # If we run out of frames, use the last available frame
                frame = episode["frames"][-1]
            else:
                frame = episode["frames"][frame_idx]

            frame = torch.from_numpy(frame).float().permute(2, 0, 1)  # (3, H, W)
            frame = preprocess_frame(frame)  # Normalize to [0, 1]

            # Convert to grayscale to reduce memory usage (3x reduction)
            # Use RGB to grayscale conversion: 0.299*R + 0.587*G + 0.114*B
            if frame.shape[0] == 3:  # If RGB
                frame = 0.299 * frame[0] + 0.587 * frame[1] + 0.114 * frame[2]
                frame = frame.unsqueeze(0)  # Add channel dimension back (1, H, W)

            frames.append(frame)

            # Map frame index to action index
            # Each action is repeated for k_frames_per_action frames
            action_idx_in_episode = frame_idx // k_frames_per_action

            # Get action (if not the last frame in sequence)
            if i < len(frame_indices) - 1:
                if action_idx_in_episode < len(episode["actions"]):
                    action_value = episode["actions"][action_idx_in_episode]
                else:
                    # If we run out of actions, use the last action or default to STAND
                    action_value = episode["actions"][-1] if episode["actions"] else 0

                action_onehot = action_to_onehot(action_value, num_actions=3)
                actions.append(action_onehot)

        # Add dummy action for last frame (won't be used in training)
        actions.append(torch.zeros(3))

        frames = torch.stack(frames)  # (sequence_length, 1, H, W)
        actions = torch.stack(actions)  # (sequence_length, 3)

        return frames, actions


def train_world_model(
    data_dir: str,
    save_dir: str = "./checkpoints",
    sequence_length: int = 8,
    batch_size: int = 64,
    num_epochs: int = 100,
    learning_rate: float = 1e-3,
    latent_dim: int = 32,
    hidden_dim: int = 256,
    beta: float = 1.0,
    lambda_latent: float = 1.0,
    device: str = "auto",
    max_episodes: Optional[int] = None,
):
    """
    Train the world model on Chrome Dino episode data.

    Args:
        data_dir: Directory containing episode pickle files
        save_dir: Directory to save model checkpoints
        sequence_length: Length of training sequences
        batch_size: Training batch size
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        latent_dim: Dimension of latent space
        hidden_dim: Hidden dimension of RNN
        beta: Weight for VAE KL divergence loss
        lambda_latent: Weight for latent prediction loss
        device: Device to train on ("auto", "cpu", "cuda", "mps")
        max_episodes: Maximum number of episodes to load (for debugging)
    """

    # Setup device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    torch_device = torch.device(device)
    print(f"Training on device: {torch_device}")

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Create dataset and dataloader
    dataset = DinoEpisodeDataset(
        data_dir=data_dir, sequence_length=sequence_length, max_episodes=max_episodes
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=10,  # Set to 0 to avoid multiprocessing issues with pickle
    )

    # Create model
    model = WorldModel(
        input_channels=1,  # Grayscale instead of RGB
        latent_dim=latent_dim,
        action_dim=3,
        hidden_dim=hidden_dim,
    ).to(torch_device)

    print(
        f"Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    model.train()
    losses = []

    for epoch in range(num_epochs):
        epoch_losses = {
            "total": 0.0,
            "vae": 0.0,
            "recon": 0.0,
            "kl": 0.0,
            "prediction": 0.0,
            "frame_pred": 0.0,
            "latent_pred": 0.0,
        }

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for batch_idx, (frames, actions) in enumerate(pbar):
            frames = frames.to(
                torch_device
            )  # (batch_size, seq_len, 1, H, W) - grayscale
            actions = actions.to(torch_device)  # (batch_size, seq_len, 3)

            optimizer.zero_grad()

            # Forward pass
            recon_frames, pred_frames, mu_enc, logvar_enc, pred_latents = model(
                frames, actions
            )

            # VAE loss for reconstruction
            vae_total_loss, recon_loss, kl_loss = vae_loss(
                recon_frames, frames, mu_enc, logvar_enc, beta=beta
            )

            # World model prediction loss
            if pred_frames.size(1) > 0:  # Check if we have predictions
                target_frames = frames[:, 1:]  # Next frames

                # Get target latents by encoding next frames
                with torch.no_grad():
                    target_frames_flat = target_frames.reshape(
                        -1, *target_frames.shape[2:]
                    )
                    mu_target, _ = model.encode(target_frames_flat)
                    target_latents = mu_target.reshape(
                        target_frames.size(0), target_frames.size(1), -1
                    )

                pred_total_loss, frame_pred_loss, latent_pred_loss = world_model_loss(
                    pred_frames,
                    target_frames,
                    pred_latents,
                    target_latents,
                    lambda_latent=lambda_latent,
                )
            else:
                pred_total_loss = torch.tensor(0.0, device=torch_device)
                frame_pred_loss = torch.tensor(0.0, device=torch_device)
                latent_pred_loss = torch.tensor(0.0, device=torch_device)

            # Total loss
            total_loss = vae_total_loss + pred_total_loss

            # Backward pass
            total_loss.backward()
            optimizer.step()

            # Track losses
            epoch_losses["total"] += total_loss.item()
            epoch_losses["vae"] += vae_total_loss.item()
            epoch_losses["recon"] += recon_loss.item()
            epoch_losses["kl"] += kl_loss.item()
            epoch_losses["prediction"] += pred_total_loss.item()
            epoch_losses["frame_pred"] += frame_pred_loss.item()
            epoch_losses["latent_pred"] += latent_pred_loss.item()

            # Update progress bar
            if batch_idx % 10 == 0:
                pbar.set_postfix(
                    {
                        "Loss": f"{total_loss.item():.4f}",
                        "VAE": f"{vae_total_loss.item():.4f}",
                        "Pred": f"{pred_total_loss.item():.4f}",
                    }
                )

        # Average losses for epoch
        num_batches = len(dataloader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        losses.append(epoch_losses)

        print(
            f"Epoch {epoch+1}/{num_epochs} - "
            f"Total Loss: {epoch_losses['total']:.4f}, "
            f"VAE Loss: {epoch_losses['vae']:.4f}, "
            f"Pred Loss: {epoch_losses['prediction']:.4f}"
        )

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(save_dir, f"world_model_v2_epoch_{epoch+1}.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "losses": losses,
                    "hyperparams": {
                        "latent_dim": latent_dim,
                        "hidden_dim": hidden_dim,
                        "sequence_length": sequence_length,
                        "beta": beta,
                        "lambda_latent": lambda_latent,
                    },
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}")

    # Save final model
    final_path = os.path.join(save_dir, "world_model_final.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "losses": losses,
            "hyperparams": {
                "latent_dim": latent_dim,
                "hidden_dim": hidden_dim,
                "sequence_length": sequence_length,
                "beta": beta,
                "lambda_latent": lambda_latent,
            },
        },
        final_path,
    )

    print(f"Training completed. Final model saved: {final_path}")

    # Plot training losses
    plot_training_losses(losses, save_dir)

    return model, losses


def plot_training_losses(losses: List[Dict[str, float]], save_dir: str):
    """Plot and save training loss curves."""
    epochs = range(1, len(losses) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("World Model Training Losses")

    # Total loss
    axes[0, 0].plot(epochs, [l["total"] for l in losses])
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")

    # VAE components
    axes[0, 1].plot(epochs, [l["recon"] for l in losses], label="Reconstruction")
    axes[0, 1].plot(epochs, [l["kl"] for l in losses], label="KL Divergence")
    axes[0, 1].set_title("VAE Losses")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()

    # Prediction components
    axes[1, 0].plot(epochs, [l["frame_pred"] for l in losses], label="Frame Prediction")
    axes[1, 0].plot(
        epochs, [l["latent_pred"] for l in losses], label="Latent Prediction"
    )
    axes[1, 0].set_title("Prediction Losses")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()

    # Combined view
    axes[1, 1].plot(epochs, [l["vae"] for l in losses], label="VAE Total")
    axes[1, 1].plot(epochs, [l["prediction"] for l in losses], label="Prediction Total")
    axes[1, 1].set_title("Loss Components")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].legend()

    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(save_dir, "training_losses.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Loss plot saved: {plot_path}")

    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train World Model for Chrome Dino Game"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../data",
        help="Directory containing episode data",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="world_model/checkpoints",
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Training batch size"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--latent_dim", type=int, default=32, help="Dimension of latent space"
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=256, help="Hidden dimension of RNN"
    )
    parser.add_argument(
        "--sequence_length", type=int, default=8, help="Length of training sequences"
    )
    parser.add_argument(
        "--beta", type=float, default=1.0, help="Weight for VAE KL divergence loss"
    )
    parser.add_argument(
        "--lambda_latent",
        type=float,
        default=1.0,
        help="Weight for latent prediction loss",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to train on",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to load (for debugging)",
    )

    args = parser.parse_args()

    # Train the model
    model, losses = train_world_model(
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        beta=args.beta,
        lambda_latent=args.lambda_latent,
        device=args.device,
        max_episodes=args.max_episodes,
    )
