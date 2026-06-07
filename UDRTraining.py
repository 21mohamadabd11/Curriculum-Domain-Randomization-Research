import os
import numpy as np
import gymnasium as gym
from env.custom_hopper import *
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy


class UDRWrapper(gym.Wrapper):
    def __init__(self, env, mass_ranges):
        super().__init__(env)
        self.mass_ranges = mass_ranges

    def reset(self, **kwargs):
        for body_index, (min_mass, max_mass) in self.mass_ranges.items():
            self.env.unwrapped.model.body_mass[body_index] = np.random.uniform(min_mass, max_mass)
        return self.env.reset(**kwargs)


def make_udr_env():
    env = gym.make('CustomHopper-source-v0')
    mass_ranges = {
        2: (3.0, 5.0),
        3: (2.0, 3.5),
        4: (4.0, 6.5),
    }
    return UDRWrapper(env, mass_ranges)


def main():
    train_env = make_udr_env()
    print('UDR Training starting...')

    model = SAC(
        'MlpPolicy',
        train_env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef='auto',
    )

    model.learn(total_timesteps=500_000)

    os.makedirs('models', exist_ok=True)
    model.save('models/SAC_UDR')
    print('\nModel saved to models/SAC_UDR')

    source_env = gym.make('CustomHopper-source-v0')
    mean_src, std_src = evaluate_policy(model, source_env, n_eval_episodes=50)
    print(f'UDR->source: {mean_src:.2f} +/- {std_src:.2f}')
    source_env.close()

    target_env = gym.make('CustomHopper-target-v0')
    mean_tgt, std_tgt = evaluate_policy(model, target_env, n_eval_episodes=50)
    print(f'UDR->target: {mean_tgt:.2f} +/- {std_tgt:.2f}')
    target_env.close()

    train_env.close()


if __name__ == '__main__':
    main()