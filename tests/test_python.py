import copy
from math import prod
import random
import unittest

from yokai_learning_env import Action, ActionType, Env, State


class YokaiTest(unittest.TestCase):
    def test_text_render(self):
        for variant in (9, 16):
            state = State(variant)
            text = str(state)
            self.assertEqual(text, state.to_string())
            self.assertTrue(text.startswith(f"Yokai {variant} | step 0"))
            self.assertEqual(text.count("] hidden"), state.num_hints)

    def test_observations(self):
        state = State()
        state.reset_deal([0, 0, 0, 1, 1, 1, 2, 2, 2], [1, 3, 5, 6])
        state.apply_action(state.encode_action(Action(ActionType.OBSERVE, 0)))
        self.assertEqual(state.observation(0)["node_features"][0], 1)
        self.assertEqual(state.observation(1)["node_features"][0], 0)
        self.assertEqual(state.action_observation()[4], 1)
        for kind in ("graph", "graph_global", "graph_featurised", "image", "linear"):
            shapes = state.observation_shapes(kind)
            obs = state.observation(kind=kind)
            self.assertEqual(set(obs), set(shapes))
            for key in obs:
                self.assertEqual(len(obs[key]), prod(shapes[key]))

    def test_native_state_and_episode(self):
        rng = random.Random(42)
        for variant in (9, 16):
            env = Env(variant, 3, observation="image", encode_actions=True)
            obs = env.reset(123)
            original = env.state.status
            with self.assertRaises(ValueError):
                env.step(0)
            self.assertEqual(env.state.status, original)
            branch = copy.deepcopy(env.state)
            branch.apply_action(branch.num_actions - 1)
            self.assertTrue(branch.status.done)
            self.assertEqual(env.state.status, original)
            done, steps = False, 0
            mask_buffer = bytearray(env.state.num_actions)
            while not done:
                legal = env.state.legal_actions()
                self.assertIs(env.state.legal_mask(out=mask_buffer), mask_buffer)
                self.assertEqual([i for i, flag in enumerate(mask_buffer) if flag], legal)
                self.assertEqual(list(obs["action_mask"]), list(mask_buffer))
                action = rng.choice([a for a in legal if a != env.state.num_actions - 1])
                obs, reward, done, info = env.step(action)
                self.assertEqual(info.reward, reward)
                self.assertEqual(info.done, done)
                steps += 1
            self.assertEqual(steps, 8 * env.state.num_hints)
            self.assertFalse(any(obs["action_mask"]))


if __name__ == "__main__":
    unittest.main()
