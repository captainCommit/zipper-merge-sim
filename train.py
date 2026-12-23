"""Train one learning driver among scripted traffic."""
import argparse
import multiprocessing as mp
import os

# PyTorch is imported inside main() on purpose. Windows re-imports this file in every
# worker process, and loading PyTorch there costs about 800 MB each.
from learning import env_worker


def make_vec_env(count, seed):
    import numpy as np
    from stable_baselines3.common.vec_env import VecEnv, VecMonitor

    from learning import MergeEnv

    class WorkerEnvs(VecEnv):
        """One lightweight process per environment."""

        def __init__(self):
            space = MergeEnv()
            super().__init__(count, space.observation_space, space.action_space)
            ctx = mp.get_context("spawn")
            self.pipes, self.workers = [], []
            for i in range(count):
                here, there = ctx.Pipe()
                worker = ctx.Process(target=env_worker, args=(there, seed * 1000 + i), daemon=True)
                worker.start()
                there.close()
                self.pipes.append(here)
                self.workers.append(worker)

        def reset(self):
            for pipe in self.pipes:
                pipe.send(None)
            return np.stack([pipe.recv() for pipe in self.pipes])

        def step_async(self, actions):
            for pipe, action in zip(self.pipes, actions):
                pipe.send(action)

        def step_wait(self):
            obs, rewards, dones, infos = zip(*(pipe.recv() for pipe in self.pipes))
            return np.stack(obs), np.array(rewards, np.float32), np.array(dones), list(infos)

        def close(self):
            for pipe in self.pipes:
                pipe.close()    # workers exit when their pipe closes
            for worker in self.workers:
                worker.join(5)

        def get_attr(self, name, indices=None):
            return [None for _ in self._get_indices(indices)]

        def set_attr(self, name, value, indices=None):
            raise NotImplementedError

        def env_method(self, name, *args, indices=None, **kwargs):
            raise NotImplementedError

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False for _ in self._get_indices(indices)]

    return VecMonitor(WorkerEnvs())


def export(model, path):
    """Save just the decision network, readable without PyTorch."""
    import numpy as np
    policy = model.policy
    layers = [m for m in policy.mlp_extractor.policy_net if hasattr(m, "weight")]
    arrays = {}
    for i, layer in enumerate([*layers, policy.action_net]):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1_000_000, help="driving decisions to learn from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=4, help="traffic simulations run side by side")
    p.add_argument("--out", default=None, help="default: models/driver_seed<seed>")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    a = p.parse_args()
    out = a.out or f"models/driver_seed{a.seed}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"    # keeps each worker's memory small

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    checkpoint = out + "_checkpoint.zip"

    class Checkpoint(BaseCallback):
        """Save after every batch of driving. Replacing the file is all or nothing."""

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            self.model.save(out + "_partial.zip")
            os.replace(out + "_partial.zip", checkpoint)

    if a.resume and os.path.exists(checkpoint):
        done = PPO.load(checkpoint, device="cpu").num_timesteps
        # Different traffic from the first part, rather than a repeat of it.
        env = make_vec_env(a.envs, a.seed + 1000 + done)
        model = PPO.load(checkpoint, env=env, device="cpu")
        print(f"Resuming after {done} steps")
    else:
        env = make_vec_env(a.envs, a.seed)
        model = PPO("MlpPolicy", env, seed=a.seed, device="cpu", verbose=1,
                    n_steps=max(64, 6144 // a.envs), batch_size=512, n_epochs=8,
                    gamma=0.999,  # a decision half a second long can matter minutes later
                    gae_lambda=0.97, ent_coef=0.005, target_kl=0.03)
    model.learn(max(0, a.steps - model.num_timesteps), log_interval=5,
                callback=Checkpoint(), reset_num_timesteps=False)
    model.save(out + ".zip")
    export(model, out + ".npz")
    env.close()
    if os.path.exists(checkpoint):
        os.remove(checkpoint)
    print(f"Saved {out}.zip and {out}.npz")


if __name__ == "__main__":
    main()
