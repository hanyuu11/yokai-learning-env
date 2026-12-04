import copy
import random
import unittest

import numpy as np
from yokai_learning_env import Action, ActionType, Env, State, make_encoder


class YokaiTest(unittest.TestCase):
    def test_native_exports(self):
        self.assertTrue(State.__module__.endswith('_yokai'))
        self.assertFalse(hasattr(State(), '_handle'))
        for variant in (9, 16):
            state = State(variant)
            self.assertTrue(str(state).startswith(f'Yokai {variant} | step 0'))
            self.assertEqual(str(state).count('] hidden'), state.num_hints)

    def test_observations(self):
        state = State()
        state.reset_deal([0, 0, 0, 1, 1, 1, 2, 2, 2], [1, 3, 5, 6])
        state.apply_action(state.encode_action(Action(ActionType.OBSERVE, 0)))
        encoder = make_encoder()
        self.assertEqual(encoder.encode(state.observe(0))['node_features'][0, 0], 1)
        self.assertEqual(encoder.encode(state.observe(1))['node_features'][0, 0], 0)
        for kind in ('graph', 'graph_global', 'graph_featurised', 'image', 'linear'):
            env = Env(observation=kind, encode_actions=True)
            obs = env.reset()
            for key, shape in env.observation_shapes.items():
                self.assertEqual(obs[key].shape, shape)
                self.assertEqual(obs[key].dtype, np.int16)
        with self.assertRaises(ValueError):
            Env(observation='unknown')

    def test_episode(self):
        rng = random.Random(42)
        for variant in (9, 16):
            env = Env(variant, 3, observation='image', encode_actions=True)
            obs = env.reset(123)
            original = str(env.state)
            with self.assertRaises(ValueError):
                env.step(0)
            self.assertEqual(str(env.state), original)
            branch = copy.deepcopy(env.state)
            branch.apply_action(branch.num_actions - 1)
            self.assertTrue(branch.done)
            self.assertEqual(str(env.state), original)
            done, steps = False, 0
            while not done:
                legal = env.state.legal_actions()
                self.assertEqual(np.flatnonzero(obs['action_mask']).tolist(), legal)
                action = rng.choice([a for a in legal if a != env.state.num_actions - 1])
                obs, reward, done, info = env.step(action)
                self.assertEqual(info.reward, reward)
                self.assertEqual(info.done, done)
                steps += 1
            self.assertEqual(steps, 8 * env.state.num_hints)
            self.assertFalse(obs['action_mask'].any())


if __name__ == '__main__':
    unittest.main()
