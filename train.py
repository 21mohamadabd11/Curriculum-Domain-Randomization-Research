"""Script used to train the hopper environment using SAC """

import os
import argparse
import gymnasium as gym
from env.custom_hopper import *
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy

def train(train_env_id, total_timesteps=500_000):
    env = gym.make(train_env_id)
    
    model= SAC(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef='auto',
    )

    model.learn(total_timesteps=total_timesteps)
    env.close()
    return model

def test(model, test_env_id, n_episodes=50):
    env = gym.make(test_env_id)
    mean_reward, std_reward = evaluate_policy(model, env,n_eval_episodes=n_episodes)
    env.close()
    return mean_reward, std_reward

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-env', default='source', choices=['source', 'target'], help='Environment to train on: Source or Target')
    parser.add_argument('--timesteps', type=int, default=500_000,help='Total Training Timesteps')
    args = parser.parse_args()

    train_env_id = f'CustomHopper-{args.train_env}-v0'

    print(f'\nTraining on: {train_env_id}')
    model = train(train_env_id, total_timesteps=args.timesteps)

    os.makedirs('models', exist_ok=True)
    model.save(f'models/SAC_{args.train_env}')
    print(f'\nModel saved to models/SAC_{args.train_env}')

    mean_src, std_src = test(model, 'CustomHopper-source-v0')
    print(f'\n{args.train_env} where source: {mean_src:.2f} +/- {std_src:.2f}')

    mean_tgt, std_tgt = test(model, 'CustomHopper-target-v0')
    print(f'{args.train_env} where target: {mean_tgt:.2f} +/- {std_tgt:.2f}')

if __name__ == '__main__':
    main()