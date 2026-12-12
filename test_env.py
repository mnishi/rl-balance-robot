from balance_env import BalanceEnv
import numpy as np

env = BalanceEnv()

obs, info = env.reset()

print("Observation shape:", obs.shape)
print("Initial observation:", obs)

for i in range(1000):

    action = env.action_space.sample()
    
    obs, reward, terminated, truncated, info = env.step(action)

    if i < 20 or i % 50 == 0:
      values = info["measurements"]
      print(
          f"step={env.steps}, "
          f"reward={reward:.3f}, "
          f"com=({values['cp_x']:.4f}, {values['cp_y']:.4f}), "
          f"pitch={values['pp']:.3f}, "
          f"roll={values['rp']:.3f}"
      )

    if terminated or truncated:
        print("Episode ended:", i)
        obs, info = env.reset()

print("Test completed")
