"""Практика 2. Запускать из корня ap-physicalai-1 с config.py и inference.py."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

RUNS = {
    'baseline': (1001, {}),
    'max_iters_500': (500, {}),
    'box_target_strong': (1001, {'box_target': 40.0}),
    'qpos_strong': (1001, {'robot_target_qpos': 30.0}),
    'floor_strong': (1001, {'no_floor_collision': 2.5}),
}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf8')


def experiment(name, mode):
    import jax
    import torch
    from mujoco_playground import registry, wrapper_torch
    from rsl_rl.runners import OnPolicyRunner
    from config import ENV_NAME, build_runner_cfg

    jax.config.update('jax_default_matmul_precision', 'highest')
    steps, weights = RUNS[name]
    folder = Path('logs') / name
    training = mode == 'train'
    if training:
        folder.mkdir(parents=True, exist_ok=False)
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = 'jax'
    if training:
        for key, value in weights.items():
            cfg.reward_config.scales[key] = value
    env = registry.load(ENV_NAME, config=cfg)
    vec = wrapper_torch.RSLRLBraxWrapper(
        env, num_actors=4096 if training else 1, seed=1,
        episode_length=cfg.episode_length, action_repeat=1, device_rank=0)
    vec.cfg = {}
    params = build_runner_cfg(env.observation_size)
    params.update(seed=1, max_iterations=steps, save_interval=50)
    if training:
        save_json(folder / 'config.json', params)
    runner = OnPolicyRunner(vec, params, str(folder) if training else None, device='cuda:0')
    if training:
        start = time.monotonic()
        runner.learn(num_learning_iterations=steps, init_at_random_ep_len=False)
        save_json(folder / 'done.json', dict(seconds=time.monotonic()-start, weights=weights))
        return

    from inference import rollout_single_episode
    checkpoint = folder / f'model_{steps-1}.pt'
    runner.load(str(checkpoint), map_location='cuda:0')
    policy = runner.get_inference_policy(device='cuda:0')
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    for seed in range(42, 52):
        _, reward, grasp, success, distance = rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        rows.append(dict(seed=seed, reward=float(reward), grasp=bool(grasp),
                         success=bool(success), distance_m=float(distance)))
        print(name, rows[-1], flush=True)
    save_json(folder / 'episodes.json', rows)
    print('SR', sum(row['success'] for row in rows), '/10')


def report():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    results = []
    for name, (steps, _) in RUNS.items():
        folder = Path('logs') / name
        if not (folder / 'episodes.json').exists():
            continue
        rows = json.loads((folder / 'episodes.json').read_text())
        assert len(rows) == 10
        events = EventAccumulator(str(folder), size_guidance={'scalars': 0}).Reload()
        key = next(k for k in events.Tags()['scalars'] if k.lower().endswith('/mean_reward'))
        curve = events.Scalars(key)
        with (folder / 'curve.csv').open('w', newline='') as f:
            csv.writer(f).writerows([('step', 'mean_reward'), *((v.step, v.value) for v in curve)])
        reward = curve[-1].value
        sr = sum(r['success'] for r in rows)
        if name == 'baseline':
            base_reward, base_sr = reward, sr
        elif not results:
            raise RuntimeError('Сначала оцените baseline')
        results.append([name, steps, reward, sr, reward-base_reward, sr-base_sr,
                        sum(r['grasp'] for r in rows)])
    if not results:
        raise RuntimeError('Нет оценённых моделей')
    with open('results.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['run','iterations','mean_reward','successes_10',
                                  'delta_reward','delta_successes','grasps_10'], *results])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'evaluate', 'report'])
    parser.add_argument('name', nargs='?', choices=RUNS)
    args = parser.parse_args()
    if args.mode == 'report':
        report()
    elif args.name:
        experiment(args.name, args.mode)
    else:
        parser.error('Укажите название эксперимента')
