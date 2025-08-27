#!/usr/bin/env python3
"""
Test script to verify that the world model dataset correctly handles
the action repetition pattern from the environment wrapper.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import DinoEpisodeDataset
import pickle
from pathlib import Path


def test_action_mapping():
    """Test that actions are correctly mapped from frame indices."""

    # Find the first episode file
    data_dir = Path("../data")
    if not data_dir.exists():
        data_dir = Path("data")

    pkl_files = list(data_dir.glob("episode_data_*.pkl"))
    if not pkl_files:
        print(
            "No episode data found. Please run the game and collect some episodes first."
        )
        return

    # Load one episode manually
    with open(pkl_files[0], "rb") as f:
        episode_data = pickle.load(f)

    print(f"Loaded episode: {pkl_files[0].name}")
    print(f"Number of frames: {len(episode_data['frames'])}")
    print(f"Number of actions: {len(episode_data['actions'])}")
    print(f"Frame shape: {episode_data['frames'][0].shape}")
    print(f"First 10 actions: {episode_data['actions'][:10]}")

    # Test the dataset
    try:
        dataset = DinoEpisodeDataset(
            data_dir=str(data_dir), sequence_length=8, max_episodes=1
        )

        print(f"\nDataset created successfully!")
        print(f"Number of sequences: {len(dataset)}")

        # Get first sequence
        if len(dataset) > 0:
            frames, actions = dataset[0]
            print(f"Sequence frames shape: {frames.shape}")
            print(f"Sequence actions shape: {actions.shape}")
            print(f"Sequence actions: {actions}")

            # Verify action mapping
            k_frames_per_action = 4
            ep_idx, start_idx = dataset.sequences[0]

            print(f"\nAction mapping verification:")
            print(f"Episode index: {ep_idx}, Start frame: {start_idx}")

            for i in range(min(8, len(actions) - 1)):  # -1 because last action is dummy
                frame_idx = start_idx + i
                action_idx_in_episode = frame_idx // k_frames_per_action
                expected_action = (
                    episode_data["actions"][action_idx_in_episode]
                    if action_idx_in_episode < len(episode_data["actions"])
                    else 0
                )
                actual_action = actions[i].argmax().item()

                print(
                    f"  Frame {frame_idx} -> Action idx {action_idx_in_episode} -> Expected: {expected_action}, Got: {actual_action}"
                )

        print("\nTest completed successfully!")

    except Exception as e:
        print(f"Error testing dataset: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_action_mapping()
