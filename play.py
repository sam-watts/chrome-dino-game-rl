from datetime import datetime
import pickle
from uuid import uuid4
import gymnasium as gym
import pygame
import torch
import envs
import argparse
import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange

from model import DQN


def human_play():
    env = gym.make("Env-v0", render_mode="human")
    obs, _ = env.reset()

    total_reward = 0.0
    n_frames = 0
    while True:
        n_frames += 1
        userInput = pygame.key.get_pressed()
        action = envs.Action.STAND
        if userInput[pygame.K_UP] or userInput[pygame.K_SPACE]:
            action = envs.Action.JUMP
        elif userInput[pygame.K_DOWN]:
            action = envs.Action.DUCK

        obs, reward, terminated, _, _ = env.step(action)

        total_reward += float(reward)
        if terminated:
            break

    print(f"Total reward: {total_reward}, number of frames: {n_frames}")

    env.close()

    # Show image of the last frame
    plt.imshow(obs)
    plt.show()


def play_record_with_model(
    env: envs.Wrapper,
    policy_net: DQN,
    device: torch.device,
    seed: int | None = None,
    N: int = 1,
):
    for _ in trange(N):
        if seed is not None:
            state, _ = env.reset(seed=seed)
        else:
            state, _ = env.reset()

        episode_id = str(uuid4())
        episode_data = {
            "episode_id": episode_id,
            "timestamp": datetime.now().isoformat(),
            "frames": [],
            "actions": [],
            "rewards": [],
            "total_reward": 0.0,
            "episode_length": 0,
        }

        state = torch.tensor(state, device=device)

        total_reward = 0.0
        while True:
            action = policy_net(state.unsqueeze(0)).max(dim=1)[1][0]

            episode_data["actions"].append(int(action))

            state, reward, terminated, _, _ = env.step(action)
            
            episode_data["rewards"].append(float(reward))
            episode_data["total_reward"] += float(reward)
            episode_data["episode_length"] += 1
            state = torch.tensor(state, device=device)

            total_reward += float(reward)
            if terminated:
                break

        episode_data["frames"] = np.stack(env.frames)

        with open(f"data/episode_data_{episode_id}.pkl", "wb") as f:
            pickle.dump(episode_data, f)

    return total_reward


def play_with_model(
    env: envs.Wrapper,
    policy_net: DQN,
    device: torch.device,
    seed: int | None = None,
) -> float:
    if seed is not None:
        state, _ = env.reset(seed=seed)
    else:
        state, _ = env.reset()

    state = torch.tensor(state, device=device)

    total_reward = 0.0
    while True:
        action = policy_net(state.unsqueeze(0)).max(dim=1)[1][0]

        state, reward, terminated, _, _ = env.step(action)
        state = torch.tensor(state, device=device)

        total_reward += float(reward)
        if terminated:
            break

    return total_reward


def ai_play(model_path: str, record: bool = False, N: int = 1):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")  # type: ignore

    policy_net = torch.load(model_path, map_location=device)
    policy_net.eval()

    env = gym.make("Env-v0", render_mode="rgb_array")
    env = envs.Wrapper(env)

    if record:
        total_reward = play_record_with_model(env, policy_net, device, N=N)
    else:
        total_reward = play_with_model(env, policy_net, device)

    print(f"Total reward: {total_reward}, number of frames: {len(env.frames)}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("type", choices=["human", "ai", "ai_record"])
    parser.add_argument("-m", "--model_path")
    parser.add_argument("-r", "--record", action="store_true")
    parser.add_argument("-n", "--num_episodes", type=int, default=1)

    args = parser.parse_args()
    if args.type == "human":
        human_play()
    else:
        ai_play(args.model_path, record=args.record, N=args.num_episodes)
