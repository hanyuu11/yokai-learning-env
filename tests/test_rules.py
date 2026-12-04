"""Rule oracle based on coordinates/BFS, independent of native move generation."""
import json
from pathlib import Path
import unittest

import numpy as np
import yokai_learning_env as y


def connected(points):
    remaining = set(points)
    if not remaining:
        return False
    todo = [remaining.pop()]
    while todo:
        r, c = todo.pop()
        for neighbor in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
            if neighbor in remaining:
                remaining.remove(neighbor)
                todo.append(neighbor)
    return not remaining


class RuleOracle:
    """Explicit deal plus public action history; no calls into native code."""
    def __init__(self, case):
        self.colors, self.hints = case['colors'], case['hints']
        self.n, self.players = case['variant'], case['players']
        self.side = 3 if self.n == 9 else 4
        self.grid = 9 if self.n == 9 else 10
        offset = self.grid//2 - self.side//2
        self.positions = [(offset+i//self.side, offset+i%self.side) for i in range(self.n)]
        self.seen = [set() for _ in range(self.players)]
        self.opened, self.locked, self.revealed = set(), set(), set()
        self.targets = {}
        self.player = self.phase = self.steps = 0
        self.done = False
        self.last = -1
        self.cells = self.grid**2
        self.move_start = 1 + self.n
        self.reveal_start = self.move_start + self.n*self.cells
        self.place_start = self.reveal_start + len(self.hints)
        self.end = self.place_start + len(self.hints)*self.cells

    def action_id(self, action):
        kind, index, row, col = action
        if kind == 'observe': return 1 + index
        if kind == 'move': return self.move_start + index*self.cells + row*self.grid + col
        if kind == 'reveal': return self.reveal_start + index
        if kind == 'place': return self.place_start + index*self.cells + row*self.grid + col
        if kind == 'end': return self.end
        raise ValueError(kind)

    def clusters(self):
        # Count fully connected COLORS, not the number of connected components.
        return sum(connected(p for i, p in enumerate(self.positions) if self.colors[i] == c)
                   for c in range(self.side))

    def legal(self):
        if self.done: return []
        if self.phase < 2:
            result = [1+i for i in range(self.n) if i not in self.opened | self.locked]
            return result + ([self.end] if self.phase == 0 else [])
        if self.phase == 2:
            result = []
            occupied = set(self.positions)
            for card in range(self.n):
                if card in self.locked: continue
                for r in range(self.grid):
                    for c in range(self.grid):
                        if (r, c) in occupied: continue
                        moved = self.positions.copy()
                        moved[card] = (r, c)
                        if connected(moved):
                            result.append(self.action_id(['move', card, r, c]))
            return result
        result = [self.action_id(['reveal', h, -1, -1])
                  for h in range(len(self.hints)) if h not in self.revealed]
        for hint in sorted(self.revealed - self.targets.keys()):
            for card, (r, c) in enumerate(self.positions):
                if card not in self.locked:
                    result.append(self.action_id(['place', hint, r, c]))
        return sorted(result)

    def step(self, action):
        kind, index, row, col = action
        actor, dense = self.player, 0
        if kind == 'observe':
            dense = (index not in self.seen[actor]) / self.n
            self.seen[actor].add(index)
            self.opened.add(index)
        elif kind == 'move':
            previous = self.clusters()
            self.positions[index] = (row, col)
            dense = self.clusters() - previous
        elif kind == 'reveal':
            self.revealed.add(index)
        elif kind == 'place':
            target = self.positions.index((row, col))
            self.targets[index] = target
            self.locked.add(target)
            dense = 1 if self.hints[index] & (1 << self.colors[target]) else -1
            self.done = len(self.targets) == len(self.hints)
        elif kind == 'end':
            self.done = True
        clusters = self.clusters()
        success = clusters == self.side
        correct = sum(bool(self.hints[h] & (1 << self.colors[c])) for h, c in self.targets.items())
        incorrect = len(self.targets) - correct
        reward = 0
        if self.done:
            if success:
                reward = 5*(len(self.hints)-len(self.revealed)) + 2*(len(self.revealed)-len(self.targets)) + correct - incorrect
            else:
                dense -= self.side - clusters + incorrect + (kind == 'end')
        self.steps += 1
        self.last = self.action_id(action)
        self.phase = (self.phase + 1) % 4
        if self.phase == 0:
            self.player = (actor + 1) % self.players
            self.opened.clear()
        return actor, reward, dense, self.done, success, clusters if self.done else 0


class RuleRegressionTest(unittest.TestCase):
    def check_state(self, native, oracle):
        self.assertEqual((native.current_player, native.substep, native.steps, native.done, native.last_action),
                         (oracle.player, oracle.phase, oracle.steps, oracle.done, oracle.last))
        self.assertEqual(native.num_actions, oracle.end + 1)
        legal = oracle.legal()
        self.assertEqual(native.legal_actions(), legal)
        for player in range(oracle.players):
            expected = [] if oracle.done else legal if player == oracle.player else [0]
            self.assertEqual(native.legal_actions(player), expected)
            for past in (False, True):
                obs = native.observe(player, past_colors_revealed=past)
                self.assertEqual(np.flatnonzero(obs.action_mask).tolist(), expected)
                for i, card in enumerate(obs.cards):
                    visible = player == oracle.player and (i in oracle.opened or (past and i in oracle.seen[player]))
                    self.assertEqual(card.color, oracle.colors[i] if visible else -1)
                    self.assertEqual(divmod(card.cell, oracle.grid), oracle.positions[i])
                    self.assertEqual(card.locked, i in oracle.locked)
                for i, card in enumerate(obs.cards):
                    expected_seen = (sum(i in history for j, history in enumerate(oracle.seen) if j != player)
                                     if past else int(player != oracle.player and i in oracle.opened))
                    self.assertEqual(card.previously_seen_by_others, expected_seen)
                for i, hint in enumerate(obs.hints):
                    self.assertEqual(hint.colors, oracle.hints[i] if i in oracle.revealed else 0)
                    self.assertEqual(hint.target, oracle.targets.get(i, -1))
        graph = y.GraphEncoder().encode(native.observe())['adjacency_matrix']
        adjacency = np.eye(oracle.n + len(oracle.hints), dtype=np.int16)
        for i, (r, c) in enumerate(oracle.positions):
            for j, (rr, cc) in enumerate(oracle.positions):
                if abs(r-rr) + abs(c-cc) == 1:
                    adjacency[i, j] = 1
        for hint, card in oracle.targets.items():
            adjacency[card, oracle.n+hint] = adjacency[oracle.n+hint, card] = 1
        np.testing.assert_array_equal(graph, adjacency)
        # Rejection must preserve private history as well as public state.
        before = (str(native), [y.GraphEncoder().encode(native.observe(p, past_colors_revealed=True))['node_features'].tobytes()
                               for p in range(oracle.players)])
        illegal = next((i for i in range(1, oracle.end+1) if i not in legal), 0)
        for action in (-1, 0, illegal, oracle.end+1):
            with self.assertRaises(ValueError): native.apply_action(action)
        self.assertEqual(native.steps, oracle.steps)
        after = (str(native), [y.GraphEncoder().encode(native.observe(p, past_colors_revealed=True))['node_features'].tobytes()
                              for p in range(oracle.players)])
        self.assertEqual(before, after)

    def test_fixed_trajectories(self):
        fixture = json.loads((Path(__file__).parent/'fixtures'/'rules.json').read_text())
        self.assertEqual(fixture['format_version'], 1)
        mapping = {'observe': y.ActionType.OBSERVE, 'move': y.ActionType.MOVE,
                   'reveal': y.ActionType.REVEAL_HINT, 'place': y.ActionType.PLACE_HINT,
                   'end': y.ActionType.END}
        for case in fixture['cases']:
            with self.subTest(case=case['name']):
                native = y.State(case['variant'], case['players'])
                native.reset_deal(case['colors'], case['hints'])
                oracle = RuleOracle(case)
                self.check_state(native, oracle)
                for step, action in enumerate(case['actions']):
                    with self.subTest(step=step, action=action):
                        action_id = oracle.action_id(action)
                        self.assertIn(action_id, oracle.legal())
                        self.assertEqual(native.encode_action(y.Action(mapping[action[0]], *action[1:])), action_id)
                        result = native.apply_action(action_id)
                        expected = oracle.step(action)
                        self.assertEqual((result.actor, result.reward, result.done, result.success, result.clusters_at_end),
                                         (expected[0], expected[1], *expected[3:]))
                        self.assertAlmostEqual(result.dense_reward, expected[2], places=6)
                        self.check_state(native, oracle)
                final = case['expected_terminal']
                self.assertTrue(result.done)
                self.assertEqual(result.reward, final['reward'])
                self.assertAlmostEqual(result.dense_reward, final['dense_reward'], places=6)
                self.assertEqual(result.clusters_at_end, final['clusters'])


if __name__ == '__main__':
    unittest.main()
