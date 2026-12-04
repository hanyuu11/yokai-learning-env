"""Compare explicit-deal rollouts with the supplied JAX environment."""

import argparse
from functools import partial
from pathlib import Path
import sys


def load_reference(path):
    """Load only upstream Yokai; skip registries importing unrelated simulators.

    Package shells alter import routing only. The original Yokai, constants,
    spaces and MultiAgentEnv source files are imported without modifications.
    """
    import importlib
    import types
    root = Path(path).resolve()
    for name, folder in (("jaxmarl", root / "jaxmarl"),
                         ("jaxmarl.environments", root / "jaxmarl/environments"),
                         ("jaxmarl.environments.yokai", root / "jaxmarl/environments/yokai")):
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    module = importlib.import_module("jaxmarl.environments.yokai.yokai_grid")
    return module.YokaiGrid9, module.YokaiGrid16


def make_corrected_reference(reference_type, **kwargs):
    import jax
    import jax.numpy as jnp

    class Reference(reference_type):
        def _is_connected(self, adjacency):
            matrix = jnp.fill_diagonal(adjacency, 1, inplace=False)
            return jnp.all(jnp.linalg.matrix_power(matrix.astype(jnp.float32),
                                                   self.deck_size) > 0)

        @partial(jax.jit, static_argnums=0)
        def _is_color_connected(self, colors, adjacency, color):
            ids = jnp.where(colors == color, size=self.num_colors)[0]
            return self._is_connected(adjacency[ids[:, None], ids[None, :]])

    return Reference(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="path containing the reference jaxmarl")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(args.reference.resolve()))

    import jax
    import jax.numpy as jnp
    import numpy as np
    YokaiGrid9, YokaiGrid16 = load_reference(args.reference)
    from yokai_learning_env import State, make_encoder, ActionEncoder

    key = jax.random.PRNGKey(42)
    for variant, reference_type in [(9, YokaiGrid9), (16, YokaiGrid16)]:
        ref = make_corrected_reference(reference_type, num_agents=3, past_colors_revealed=True)
        raw = reference_type(num_agents=3)
        raw_obs, raw_state = raw.reset(key)
        del raw_obs
        raw_move = raw.get_legal_moves(raw_state.replace(substep=2))["agent_0"]
        stable_move = ref.get_legal_moves(raw_state.replace(substep=2))["agent_0"]
        differences = int(np.count_nonzero(np.asarray(raw_move) != np.asarray(stable_move)))
        print(f"{variant} cards: {differences} initial move mask differences from uint8 matrix powers")

        observations, state = ref.reset(key)
        native = State(variant, 3)
        hints = np.asarray(state.hints) @ (1 << np.arange(ref.num_colors))
        native.reset_deal(np.asarray(state.colors), hints)
        rng = np.random.default_rng(variant)
        observation_envs = {
            kind: type(ref)(num_agents=3, past_colors_revealed=True, obs_kind=kind)
            for kind in ("graph_global", "graph_featurised", "image", "linear")
        }
        checked = 0
        while True:
            status = native
            assert status.current_player == int(jnp.argmax(state.cur_player_idx))
            assert status.substep == int(state.substep)
            for kind, reference_obs in [
                ("graph", observations),
                *((kind, env.get_obs(state)) for kind, env in observation_envs.items()),
            ]:
                for player, name in enumerate(ref.agents):
                    actual_obs = make_encoder(kind).encode(native.observe(player, past_colors_revealed=True))
                    for field, expected in reference_obs[name].items():
                        actual = np.asarray(actual_obs[field])
                        np.testing.assert_array_equal(
                            actual.reshape(expected.shape), expected,
                            err_msg=f"{variant} cards, step {status.steps}, {kind}.{field}",
                        )
            expected_action = ref.get_action_obs(state, state.current_active_action)
            np.testing.assert_array_equal(ActionEncoder().encode(native.observe())["action_obs"], expected_action)
            if status.done:
                break

            masks = ref.get_legal_moves(state)
            for player, name in enumerate(ref.agents):
                np.testing.assert_array_equal(native.observe(player, past_colors_revealed=True).action_mask, masks[name])
            legal = native.legal_actions()
            # Keep cards away from edges here so this comparison isolates the
            # transition and connectivity rules from JAX's scatter indexing.
            candidates = []
            for action_id in legal:
                action = native.decode_action(action_id)
                if action.type.name == "END":
                    continue
                if action.type.name == "MOVE" and not (
                    0 < action.row < native.grid_size - 1
                    and 0 < action.col < native.grid_size - 1
                ):
                    continue
                candidates.append(action_id)
            action_id = int(rng.choice(candidates))
            result = native.apply_action(action_id)
            actions = dict.fromkeys(ref.agents, 0)
            actor = ref.agents[result.actor]
            actions[actor] = action_id
            observations, state, rewards, dones, info = ref.step_env(key, state, actions)
            assert result.reward == int(rewards[actor])
            assert result.done == bool(dones["__all__"])
            assert result.success == bool(info["success"])
            assert result.clusters_at_end == int(info["num_clustered_at_end"])
            np.testing.assert_allclose(result.dense_reward, info["reward_dense"][actor])
            checked += 1
        print(f"{variant} cards: compared {checked} transitions, five observation modes and action masks")


if __name__ == "__main__":
    main()
