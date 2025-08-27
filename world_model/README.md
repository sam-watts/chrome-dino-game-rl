# World Model for Chrome Dino Game

This directory contains a PyTorch implementation of a World Model inspired by [Ha & Schmidhuber 2018](https://arxiv.org/abs/1803.10122), specifically designed to predict future frames in the Chrome Dino game.

## Architecture

The World Model consists of three main components:

### 1. VAE Encoder
- **Purpose**: Compresses RGB frames into compact latent vectors
- **Architecture**: 4-layer CNN followed by linear layers
- **Input**: RGB frames (3 × 64 × 128)
- **Output**: Latent mean and log variance (32-dimensional by default)

### 2. RNN World Model (LSTM)
- **Purpose**: Predicts next latent state given current latent + action
- **Architecture**: Single-layer LSTM with 256 hidden units (by default)
- **Input**: Concatenated latent vector and one-hot action
- **Output**: Predicted next latent mean and log variance

### 3. VAE Decoder
- **Purpose**: Reconstructs RGB frames from latent vectors
- **Architecture**: Linear layer followed by 4-layer transposed CNN
- **Input**: Latent vector (32-dimensional)
- **Output**: Reconstructed RGB frame (3 × 64 × 128)

## Files

- `model.py`: Core model definitions (VAE components, RNN, World Model)
- `train.py`: Training script with dataset loading and training loop
- `visualize.py`: Visualization tools for predictions and reconstructions
- `__init__.py`: Package initialization

## Usage

### Training

Train the world model on your episode data:

```bash
cd /path/to/chrome-dino-game-rl
python world_model/train.py --data_dir data --epochs 100 --batch_size 16
```

Training parameters:
- `--data_dir`: Directory containing episode pickle files
- `--save_dir`: Directory to save checkpoints (default: `world_model/checkpoints`)
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Training batch size (default: 16)
- `--lr`: Learning rate (default: 1e-3)
- `--latent_dim`: Latent space dimension (default: 32)
- `--hidden_dim`: RNN hidden dimension (default: 256)
- `--sequence_length`: Training sequence length (default: 8)
- `--beta`: VAE KL divergence weight (default: 1.0)
- `--lambda_latent`: Latent prediction loss weight (default: 1.0)
- `--device`: Training device (auto/cpu/cuda/mps)
- `--max_episodes`: Limit episodes for debugging

### Visualization

Visualize model predictions and reconstructions:

```bash
python world_model/visualize.py --checkpoint world_model/checkpoints/world_model_final.pth --data_dir data
```

Visualization parameters:
- `--checkpoint`: Path to trained model checkpoint
- `--data_dir`: Directory containing episode data
- `--episode_id`: Specific episode to visualize (optional)
- `--start_frame`: Starting frame index (default: 0)
- `--sequence_length`: Initial sequence length (default: 5)
- `--num_predictions`: Number of frames to predict (default: 10)
- `--mode`: What to visualize (predictions/reconstructions/both)
- `--save_dir`: Directory to save visualizations

### Python API

Use the world model in your own code:

```python
from world_model import WorldModel, create_world_model
import torch

# Create model
model = create_world_model(latent_dim=32, action_dim=3)

# Forward pass for training
frames = torch.randn(4, 8, 3, 64, 128)  # batch_size=4, seq_len=8
actions = torch.randn(4, 8, 3)  # one-hot actions

recon_frames, pred_frames, mu, logvar, pred_latents = model(frames, actions)

# Individual components
mu, logvar = model.encode(frames.view(-1, 3, 64, 128))
latents = model.reparameterize(mu, logvar)
reconstructed = model.decode(latents)

# Multi-step prediction
pred_mu, pred_logvar, hidden = model.predict_next_latent(
    latents.view(4, 8, -1), 
    actions
)
```

## Data Format

The training script expects episode data in pickle format with the following structure:

```python
episode_data = {
    'episode_id': str,           # Unique episode identifier
    'timestamp': str,            # ISO timestamp
    'frames': np.ndarray,        # Shape: (T, H, W, 3), RGB frames
    'actions': List[int],        # List of action indices (0=STAND, 1=JUMP, 2=DUCK)
    'rewards': List[float],      # List of rewards
    'total_reward': float,       # Total episode reward
    'episode_length': int        # Number of steps
}
```

## Loss Functions

### VAE Loss
- **Reconstruction Loss**: MSE between original and reconstructed frames
- **KL Divergence**: Regularizes latent space to be close to standard normal
- **Total VAE Loss**: `reconstruction_loss + β × kl_divergence`

### World Model Loss
- **Frame Prediction Loss**: MSE between predicted and actual next frames
- **Latent Prediction Loss**: MSE between predicted and actual next latents
- **Total Prediction Loss**: `frame_loss + λ × latent_loss`

### Combined Loss
`Total Loss = VAE Loss + Prediction Loss`

## Model Architecture Details

### Encoder CNN
```
Input: (3, 64, 128)
Conv2d(3→32, 4×4, stride=2) + ReLU  → (32, 32, 64)
Conv2d(32→64, 4×4, stride=2) + ReLU → (64, 16, 32)
Conv2d(64→128, 4×4, stride=2) + ReLU → (128, 8, 16)
Conv2d(128→256, 4×4, stride=2) + ReLU → (256, 4, 8)
Flatten → (8192,)
Linear(8192 → latent_dim) → μ, log σ²
```

### Decoder CNN
```
Input: (latent_dim,)
Linear(latent_dim → 8192) → (256, 4, 8)
ConvTranspose2d(256→128, 4×4, stride=2) + ReLU → (128, 8, 16)
ConvTranspose2d(128→64, 4×4, stride=2) + ReLU → (64, 16, 32)
ConvTranspose2d(64→32, 4×4, stride=2) + ReLU → (32, 32, 64)
ConvTranspose2d(32→3, 4×4, stride=2) + Sigmoid → (3, 64, 128)
```

### RNN
```
Input: (latent_dim + action_dim,)
LSTM(input_size=latent_dim+action_dim, hidden_size=hidden_dim) 
Linear(hidden_dim → latent_dim) → μ_next, log σ²_next
```

## Training Tips

1. **Start with VAE pretraining**: Train only the VAE components first to ensure good reconstructions
2. **Sequence length**: Start with shorter sequences (4-8 frames) and increase gradually
3. **Learning rate**: Use lower learning rates (1e-4) for more stable training
4. **Beta scheduling**: Start with β=0.1 and gradually increase to 1.0 for better VAE training
5. **Data augmentation**: Consider adding noise or transformations for better generalization

## Hyperparameter Recommendations

- **Latent dimension**: 32-64 for good compression vs. expressiveness trade-off
- **Hidden dimension**: 256-512 for RNN to capture temporal dependencies
- **Sequence length**: 8-16 frames for meaningful temporal modeling
- **Batch size**: 8-32 depending on GPU memory
- **Learning rate**: 1e-3 to 1e-4
- **Beta (KL weight)**: 0.1-1.0, use beta scheduling
- **Lambda (latent weight)**: 0.1-1.0

## Expected Performance

After successful training, you should see:
- **Reconstruction MSE**: < 0.01 for good frame reconstructions
- **Prediction accuracy**: Reasonable next-frame predictions for 5-10 steps
- **Latent space**: Smooth interpolations between similar game states
- **Temporal consistency**: Predicted sequences that follow game physics

The model should be able to predict reasonable next frames for short horizons (3-5 frames) and capture the general dynamics of the game (dino movement, obstacle motion, background scrolling).
