import gymnasium as gym
import ale_py
import time

# Register Atari environments
gym.register_envs(ale_py)

# Create the Pong environment
env = gym.make('ALE/Pong-v5', render_mode='human')

observation, info = env.reset()

# Play 1000 steps with random actions
for step in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    
    if reward != 0:
        print(f"Step {step}: Action {action}, Reward: {reward}")

    if terminated or truncated:
        print("Episode ended! Resetting...")
        observation, info = env.reset()

    # time.sleep(0.01) # Slow down to make it easier to watch

# Close environment
env.close()