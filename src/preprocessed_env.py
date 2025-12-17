import gymnasium as gym
import ale_py
from gymnasium.wrappers import (
    AtariPreprocessing,
    FrameStackObservation,
)

gym.register_envs(ale_py)

# Create environment with preprocessing wrappers
env = gym.make('ALE/Pong-v5', frameskip=1)  # Disable built-in frameskip

env = AtariPreprocessing(
    env,
    screen_size=84,
    grayscale_obs=True,
    frame_skip=4,  # Repeat each action 4 times
    noop_max=30,  # Randomly no-ops at the start
)
env = FrameStackObservation(env, stack_size=4)  # Stack 4 frames for motion

# Check the new observation space
observation, info = env.reset()
print("Preprocessed observation shape:", observation.shape)
print("This should be (4, 84, 84) - 4 stacked grayscale frames")

env.close()
