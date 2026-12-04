import copy
import gc
import random
import unittest

import numpy as np
import yokai_learning_env as y


class PybindTest(unittest.TestCase):
    def test_validation_and_copy(self):
        for args in ((10, 2), (9, 1), (16, 5)):
            with self.assertRaises(ValueError):
                y.State(*args)
        s = y.State()
        for player in (-1, 2):
            with self.assertRaises(ValueError):
                s.observe(player)
            with self.assertRaises(ValueError):
                s.legal_actions(player)
        for action in (-1, 0, s.num_actions):
            with self.assertRaises(ValueError):
                s.apply_action(action)
        self.assertEqual(s.steps, 0)
        s.reset_deal([0]*3 + [1]*3 + [2]*3, [1, 3, 5, 6])
        for colors, hints in (([0]*9, [1, 3, 5, 6]),
                              ([0]*9, [256, 3, 5, 6])):
            with self.assertRaises(ValueError):
                s.reset_deal(colors, hints)
        branch = copy.deepcopy(s)
        result = branch.apply_action(branch.num_actions - 1)
        self.assertTrue(result.done and result.success)
        self.assertEqual(result.reward, 20)
        self.assertFalse(s.done)
        a = y.Action(y.ActionType.MOVE, 0, 2, 4)
        decoded = s.decode_action(s.encode_action(a))
        self.assertEqual((decoded.type, decoded.index, decoded.row, decoded.col),
                         (a.type, a.index, a.row, a.col))

    def test_rollouts_and_snapshot(self):
        encoders = [y.GraphEncoder(), y.GlobalGraphEncoder(),
                    y.FeaturisedGraphEncoder(), y.LinearEncoder(),
                    y.ImageEncoder(), y.ActionEncoder()]
        rng = random.Random(13)
        for variant in (9, 16):
            for players in (2, 3, 4):
                s = y.State(variant, players, 17)
                initial = s.observe()
                snapshot = encoders[0].encode(initial)
                self.assertTrue(all(c.color == -1 for c in initial.cards))
                self.assertTrue(all(h.colors == 0 for h in initial.hints))
                while True:
                    obs = s.observe()
                    self.assertEqual(np.flatnonzero(obs.action_mask).tolist(),
                                     obs.legal_actions)
                    for encoder in encoders:
                        data = encoder.encode(obs)
                        specs = encoder.fields(obs)
                        self.assertEqual(list(data), [f.name for f in specs])
                        for field in specs:
                            self.assertEqual(data[field.name].shape, tuple(field.shape))
                            self.assertEqual(data[field.name].dtype, np.int16)
                            self.assertTrue(data[field.name].flags.c_contiguous)
                    if s.done:
                        self.assertFalse(obs.action_mask.any())
                        break
                    inactive = s.observe((s.current_player + 1) % players)
                    self.assertEqual(inactive.legal_actions, [0])
                    legal = [a for a in s.legal_actions() if a != s.num_actions - 1]
                    s.apply_action(rng.choice(legal))
                self.assertEqual(s.steps, 8 * s.num_hints)
                for key, value in encoders[0].encode(initial).items():
                    np.testing.assert_array_equal(value, snapshot[key])
                del s, initial
                gc.collect()
                # NumPy buffers own their storage after both source objects die.
                self.assertGreater(snapshot['node_features'].size, 0)


if __name__ == '__main__':
    unittest.main()
