import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from typing import List, Tuple, Optional
import argparse

from model import WorldModel, preprocess_frame, action_to_onehot


def load_trained_model(checkpoint_path: str, device: str = "auto") -> WorldModel:
    """
    Load a trained world model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on

    Returns:
        Loaded WorldModel
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    torch_device = torch.device(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=torch_device)

    # Get hyperparameters
    hyperparams = checkpoint.get("hyperparams", {})
    latent_dim = hyperparams.get("latent_dim", 32)
    hidden_dim = hyperparams.get("hidden_dim", 256)

    # Create model
    model = WorldModel(
        input_channels=1,  # Grayscale instead of RGB
        latent_dim=latent_dim, 
        action_dim=3, 
        hidden_dim=hidden_dim
    ).to(torch_device)

    # Load state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"Model parameters: latent_dim={latent_dim}, hidden_dim={hidden_dim}")

    return model


def load_episode_data(data_dir: str, episode_id: Optional[str] = None) -> dict:
    """
    Load episode data from pickle file.

    Args:
        data_dir: Directory containing episode data
        episode_id: Specific episode ID to load (if None, loads first available)

    Returns:
        Episode data dictionary
    """
    data_path = Path(data_dir)

    if episode_id:
        pkl_file = data_path / f"episode_data_{episode_id}.pkl"
    else:
        # Get first available episode
        pkl_files = list(data_path.glob("episode_data_*.pkl"))
        if not pkl_files:
            raise ValueError(f"No episode data found in {data_dir}")
        pkl_file = pkl_files[0]
        episode_id = pkl_file.stem.replace("episode_data_", "")

    with open(pkl_file, "rb") as f:
        episode_data = pickle.load(f)

    print(f"Loaded episode {episode_id} with {len(episode_data['frames'])} frames")
    return episode_data


def predict_future_frames(
    model: WorldModel,
    initial_frames: torch.Tensor,
    actions: torch.Tensor,
    num_predictions: int = 10,
    device: str = "cpu",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Predict future frames using the world model.

    Args:
        model: Trained world model
        initial_frames: Initial sequence of frames (seq_len, 3, H, W)
        actions: Sequence of actions to take (num_predictions, 3)
        num_predictions: Number of future frames to predict
        device: Device to run predictions on

    Returns:
        predicted_frames: List of predicted frames
        predicted_latents: List of predicted latents
    """
    model.eval()
    torch_device = torch.device(device)

    with torch.no_grad():
        # Encode initial frames to get latent sequence
        initial_frames = initial_frames.to(torch_device)
        actions = actions.to(torch_device)

        # Get initial latent sequence
        frames_flat = initial_frames.view(-1, *initial_frames.shape[1:])
        mu, logvar = model.encode(frames_flat)
        current_latent = (
            mu[-1].unsqueeze(0).unsqueeze(0)
        )  # Last latent as starting point

        predicted_frames = []
        predicted_latents = []

        # Initialize RNN hidden state
        hidden = None

        for i in range(num_predictions):
            # Get action for this step
            action = actions[i].unsqueeze(0).unsqueeze(0)  # (1, 1, 3)

            # Predict next latent
            mu_pred, logvar_pred, hidden = model.predict_next_latent(
                current_latent, action, hidden
            )
            next_latent = model.reparameterize(mu_pred, logvar_pred)

            # Decode latent to frame
            predicted_frame = model.decode(next_latent.squeeze(0))

            predicted_frames.append(predicted_frame.squeeze(0))
            predicted_latents.append(next_latent.squeeze(0).squeeze(0))

            # Update current latent for next prediction
            current_latent = next_latent

    return predicted_frames, predicted_latents


def visualize_predictions(
    episode_data: dict,
    model: WorldModel,
    start_frame: int = 0,
    sequence_length: int = 5,
    num_predictions: int = 10,
    device: str = "cpu",
    save_path: Optional[str] = None,
):
    """
    Visualize world model predictions against ground truth.

    Args:
        episode_data: Episode data dictionary
        model: Trained world model
        start_frame: Starting frame index
        sequence_length: Length of initial sequence
        num_predictions: Number of frames to predict
        device: Device to run on
        save_path: Path to save visualization (if None, shows plot)
    """
    # Prepare data
    frames = episode_data["frames"]
    actions = episode_data["actions"]

    # Extract initial sequence
    initial_frames = []
    for i in range(start_frame, start_frame + sequence_length):
        frame = torch.from_numpy(frames[i]).float().permute(2, 0, 1)  # (3, H, W)
        frame = preprocess_frame(frame)
        
        # Convert to grayscale to match training
        if frame.shape[0] == 3:  # If RGB
            frame = 0.299 * frame[0] + 0.587 * frame[1] + 0.114 * frame[2]
            frame = frame.unsqueeze(0)  # Add channel dimension back (1, H, W)
        
        initial_frames.append(frame)

    initial_frames = torch.stack(initial_frames)  # (seq_len, 1, H, W)

    # Prepare future actions
    # Account for the fact that each action is repeated for 4 frames in the wrapper
    k_frames_per_action = 4
    future_actions = []
    for i in range(
        start_frame + sequence_length, start_frame + sequence_length + num_predictions
    ):
        # Map frame index to action index
        action_idx_in_episode = i // k_frames_per_action

        if action_idx_in_episode < len(actions):
            action_onehot = action_to_onehot(
                actions[action_idx_in_episode], num_actions=3
            )
        else:
            action_onehot = torch.zeros(3)  # Default to no action
        future_actions.append(action_onehot)

    future_actions = torch.stack(future_actions)  # (num_predictions, 3)

    # Get ground truth frames
    gt_frames = []
    for i in range(
        start_frame + sequence_length, start_frame + sequence_length + num_predictions
    ):
        if i < len(frames):
            frame = torch.from_numpy(frames[i]).float().permute(2, 0, 1)
            frame = preprocess_frame(frame)
            
            # Convert to grayscale to match training
            if frame.shape[0] == 3:  # If RGB
                frame = 0.299 * frame[0] + 0.587 * frame[1] + 0.114 * frame[2]
                frame = frame.unsqueeze(0)  # Add channel dimension back (1, H, W)
            
            gt_frames.append(frame)

    # Make predictions
    predicted_frames, predicted_latents = predict_future_frames(
        model, initial_frames, future_actions, num_predictions, device
    )

    # Create visualization
    fig, axes = plt.subplots(3, min(num_predictions, 8), figsize=(16, 8))
    if num_predictions == 1:
        axes = axes.reshape(-1, 1)

    for i in range(min(num_predictions, 8)):
        # Predicted frame
        pred_frame = predicted_frames[i].cpu()
        if pred_frame.shape[0] == 1:  # Grayscale
            pred_frame = pred_frame.squeeze(0).numpy()  # Remove channel dimension
        else:  # RGB
            pred_frame = pred_frame.permute(1, 2, 0).numpy()
        pred_frame = np.clip(pred_frame, 0, 1)
        axes[0, i].imshow(pred_frame, cmap='gray' if len(pred_frame.shape) == 2 else None)
        axes[0, i].set_title(f"Predicted {i+1}")
        axes[0, i].axis("off")

        # Ground truth frame (if available)
        gt_frame = None
        if i < len(gt_frames):
            gt_frame_tensor = gt_frames[i].cpu()
            if gt_frame_tensor.shape[0] == 1:  # Grayscale
                gt_frame = gt_frame_tensor.squeeze(0).numpy()  # Remove channel dimension
            else:  # RGB
                gt_frame = gt_frame_tensor.permute(1, 2, 0).numpy()
            gt_frame = np.clip(gt_frame, 0, 1)
            axes[1, i].imshow(gt_frame, cmap='gray' if len(gt_frame.shape) == 2 else None)
            axes[1, i].set_title(f"Ground Truth {i+1}")
        else:
            axes[1, i].set_title("No GT Available")
        axes[1, i].axis("off")

        # Difference (if GT available)
        if gt_frame is not None:
            diff = np.abs(pred_frame - gt_frame)
            axes[2, i].imshow(diff, cmap="hot")
            axes[2, i].set_title(f"Difference {i+1}")
        else:
            axes[2, i].set_title("No Diff Available")
        axes[2, i].axis("off")

    plt.tight_layout()
    plt.suptitle(f"World Model Predictions (Starting from frame {start_frame})", y=1.02)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved: {save_path}")
    else:
        plt.show()

    # Calculate and print metrics
    if gt_frames:
        mse_scores = []
        for i in range(min(len(predicted_frames), len(gt_frames))):
            pred = predicted_frames[i].cpu()
            gt = gt_frames[i].cpu()
            mse = F.mse_loss(pred, gt).item()
            mse_scores.append(mse)

        print(f"\nPrediction MSE scores:")
        for i, mse in enumerate(mse_scores):
            print(f"Frame {i+1}: {mse:.6f}")
        print(f"Average MSE: {np.mean(mse_scores):.6f}")


def compare_reconstructions(
    episode_data: dict,
    model: WorldModel,
    start_frame: int = 0,
    num_frames: int = 8,
    device: str = "cpu",
    save_path: Optional[str] = None,
):
    """
    Compare original frames with VAE reconstructions.

    Args:
        episode_data: Episode data dictionary
        model: Trained world model
        start_frame: Starting frame index
        num_frames: Number of frames to compare
        device: Device to run on
        save_path: Path to save visualization
    """
    model.eval()
    torch_device = torch.device(device)

    frames = episode_data["frames"]

    # Prepare frames
    original_frames = []
    for i in range(start_frame, start_frame + num_frames):
        frame = torch.from_numpy(frames[i]).float().permute(2, 0, 1)
        frame = preprocess_frame(frame)
        
        # Convert to grayscale to match training
        if frame.shape[0] == 3:  # If RGB
            frame = 0.299 * frame[0] + 0.587 * frame[1] + 0.114 * frame[2]
            frame = frame.unsqueeze(0)  # Add channel dimension back (1, H, W)
        
        original_frames.append(frame)

    original_frames = torch.stack(original_frames).to(
        torch_device
    )  # (num_frames, 3, H, W)

    # Get reconstructions
    with torch.no_grad():
        mu, logvar = model.encode(original_frames)
        latents = model.reparameterize(mu, logvar)
        reconstructed_frames = model.decode(latents)

    # Visualize
    fig, axes = plt.subplots(3, num_frames, figsize=(2 * num_frames, 6))
    if num_frames == 1:
        axes = axes.reshape(-1, 1)

    for i in range(num_frames):
        # Original
        orig_tensor = original_frames[i].cpu()
        if orig_tensor.shape[0] == 1:  # Grayscale
            orig = orig_tensor.squeeze(0).numpy()  # Remove channel dimension
        else:  # RGB
            orig = orig_tensor.permute(1, 2, 0).numpy()
        orig = np.clip(orig, 0, 1)
        axes[0, i].imshow(orig, cmap='gray' if len(orig.shape) == 2 else None)
        axes[0, i].set_title(f"Original {i+1}")
        axes[0, i].axis("off")

        # Reconstruction
        recon_tensor = reconstructed_frames[i].cpu()
        if recon_tensor.shape[0] == 1:  # Grayscale
            recon = recon_tensor.squeeze(0).numpy()  # Remove channel dimension
        else:  # RGB
            recon = recon_tensor.permute(1, 2, 0).numpy()
        recon = np.clip(recon, 0, 1)
        axes[1, i].imshow(recon, cmap='gray' if len(recon.shape) == 2 else None)
        axes[1, i].set_title(f"Reconstructed {i+1}")
        axes[1, i].axis("off")

        # Difference
        diff = np.abs(orig - recon)
        axes[2, i].imshow(diff, cmap="hot")
        axes[2, i].set_title(f"Difference {i+1}")
        axes[2, i].axis("off")

    plt.tight_layout()
    plt.suptitle("VAE Reconstructions", y=1.02)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Reconstruction comparison saved: {save_path}")
    else:
        plt.show()

    # Calculate reconstruction quality
    mse = F.mse_loss(original_frames, reconstructed_frames).item()
    print(f"Reconstruction MSE: {mse:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Visualize World Model Predictions")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data_dir", type=str, default="data", help="Directory containing episode data"
    )
    parser.add_argument(
        "--episode_id", type=str, default=None, help="Specific episode ID to visualize"
    )
    parser.add_argument(
        "--start_frame", type=int, default=0, help="Starting frame index"
    )
    parser.add_argument(
        "--sequence_length", type=int, default=5, help="Length of initial sequence"
    )
    parser.add_argument(
        "--num_predictions", type=int, default=10, help="Number of frames to predict"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to run on",
    )
    parser.add_argument(
        "--save_dir", type=str, default=None, help="Directory to save visualizations"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="predictions",
        choices=["predictions", "reconstructions", "both"],
        help="What to visualize",
    )

    args = parser.parse_args()

    # Load model and data
    model = load_trained_model(args.checkpoint, args.device)
    episode_data = load_episode_data(args.data_dir, args.episode_id)

    # Setup save paths
    save_pred_path = None
    save_recon_path = None
    if args.save_dir:
        import os

        os.makedirs(args.save_dir, exist_ok=True)
        episode_id = episode_data.get("episode_id", "unknown")
        save_pred_path = os.path.join(
            args.save_dir, f"predictions_{episode_id}_{args.start_frame}.png"
        )
        save_recon_path = os.path.join(
            args.save_dir, f"reconstructions_{episode_id}_{args.start_frame}.png"
        )

    # Generate visualizations
    if args.mode in ["predictions", "both"]:
        print("Generating prediction visualizations...")
        visualize_predictions(
            episode_data,
            model,
            args.start_frame,
            args.sequence_length,
            args.num_predictions,
            args.device,
            save_pred_path,
        )

    if args.mode in ["reconstructions", "both"]:
        print("Generating reconstruction visualizations...")
        compare_reconstructions(
            episode_data,
            model,
            args.start_frame,
            args.sequence_length,
            args.device,
            save_recon_path,
        )


if __name__ == "__main__":
    main()
