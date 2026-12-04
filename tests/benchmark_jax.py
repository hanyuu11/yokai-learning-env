"""Measure native, pybind11 and JAX graph rollouts on the same fixed deal."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from compare_jax import make_corrected_reference


def measure(episodes, steps, batch, rollout):
    samples = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(episodes):
            rollout()
        samples.append(perf_counter() - start)
    return episodes * steps * batch / median(samples)


def native_throughput(executable, variant, players, colors, hints, actions):
    episodes = 8000
    fixture = [variant, players, episodes, len(actions), *colors, *hints, *actions]
    fixture_input = " ".join(map(str, fixture))
    times = [
        float(subprocess.run(
            [str(executable), "--replay"], input=fixture_input,
            check=True, capture_output=True, text=True,
        ).stdout)
        for _ in range(3)
    ]
    return episodes * len(actions) / median(times)


def trajectory(initial, rng):
    actions = []
    actors = []
    state = initial.clone()
    while not state.done:
        candidates = []
        for action_id in state.legal_actions():
            action = state.decode_action(action_id)
            if action.type.name == "END":
                continue
            if action.type.name == "MOVE" and not (
                0 < action.row < state.grid_size - 1
                and 0 < action.col < state.grid_size - 1
            ):
                continue
            candidates.append(action_id)
        action_id = int(rng.choice(candidates))
        actors.append(state.apply_action(action_id).actor)
        actions.append(action_id)
    return actions, actors


def benchmark_jax(ref, key, initial, actions, actors, batch, episodes):
    import jax
    import jax.numpy as jnp

    def step(state, joint_action):
        obs, next_state, rewards, dones, info = ref.step_env(key, state, joint_action)
        masks = jax.tree.map(
            lambda mask: jnp.where(dones["__all__"], 0, mask),
            ref.get_legal_moves(next_state),
        )
        return next_state, obs, masks, rewards, dones, info

    joint_actions = [
        {name: jnp.asarray(action if i == actor else 0, dtype=jnp.int32)
         for i, name in enumerate(ref.agents)}
        for action, actor in zip(actions, actors)
    ]
    if batch > 1:
        step = jax.vmap(step)
        initial = jax.tree.map(lambda x: jnp.broadcast_to(x, (batch,) + jnp.shape(x)), initial)
        joint_actions = [
            jax.tree.map(lambda x: jnp.broadcast_to(x, (batch,)), joint)
            for joint in joint_actions
        ]
    compiled_step = jax.jit(step)
    jax.block_until_ready((initial, joint_actions))
    start = perf_counter()
    jax.block_until_ready(compiled_step(initial, joint_actions[0]))
    first_call = perf_counter() - start

    def rollout():
        state = initial
        for joint_action in joint_actions:
            state, *_ = jax.block_until_ready(compiled_step(state, joint_action))

    rollout()
    return measure(episodes, len(actions), batch, rollout), first_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("executable", type=Path, help="Release yokai_rollout executable")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(args.reference.resolve()))

    import jax
    import numpy as np
    from jaxmarl.environments.yokai.yokai_grid import YokaiGrid9, YokaiGrid16
    from yokai_learning_env import State, GraphEncoder

    jax.config.update("jax_platforms", "cpu")
    print(f"JAX {jax.__version__}; {jax.devices()}", flush=True)
    players = 3
    key = jax.random.PRNGKey(42)
    for variant, reference_type in [(9, YokaiGrid9), (16, YokaiGrid16)]:
        ref = make_corrected_reference(reference_type, num_agents=players)
        _, jax_initial = ref.reset(key)
        colors = np.asarray(jax_initial.colors).tolist()
        hints = (np.asarray(jax_initial.hints) @ (1 << np.arange(ref.num_colors))).tolist()
        initial = State(variant, players)
        initial.reset_deal(colors, hints)
        actions, actors = trajectory(initial, np.random.default_rng(variant))

        encoder = GraphEncoder()

        def wrapper_rollout():
            state = initial.clone()
            for action in actions:
                state.apply_action(action)
                for player in range(players):
                    snapshot = state.observe(player)
                    encoder.encode(snapshot)
                    snapshot.action_mask

        print(f"{variant} cards; {len(actions)} actions per episode", flush=True)
        native = native_throughput(args.executable.resolve(), variant, players, colors, hints, actions)
        print(f"  C++ native: {native:,.0f} steps/s", flush=True)
        wrapper_rollout()
        wrapper = measure(500, len(actions), 1, wrapper_rollout)
        print(f"  Python pybind11: {wrapper:,.0f} steps/s", flush=True)
        configurations = [(1, 10)]
        if args.batch_size > 1:
            configurations.append((args.batch_size, 2))
        for batch, episodes in configurations:
            throughput, first_call = benchmark_jax(ref, key, jax_initial, actions, actors,
                                                   batch, episodes)
            print(f"  JAX batch={batch}: {throughput:,.0f} steps/s "
                  f"(first call {first_call:.3f}s)", flush=True)


if __name__ == "__main__":
    main()
