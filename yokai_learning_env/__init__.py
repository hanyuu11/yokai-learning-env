"""Turn-based Yokai environment backed by the C++ rules engine."""

import ctypes as _ct
from enum import IntEnum
from functools import lru_cache
from math import prod
from operator import index as _index
import os
from pathlib import Path
import sys
from typing import NamedTuple


class ActionType(IntEnum):
    SKIP = 0
    OBSERVE = 1
    MOVE = 2
    REVEAL_HINT = 3
    PLACE_HINT = 4
    END = 5


class Action(NamedTuple):
    type: ActionType
    index: int = -1
    row: int = -1
    col: int = -1


class Status(NamedTuple):
    current_player: int
    substep: int
    steps: int
    done: bool
    last_action: int


class StepResult(NamedTuple):
    actor: int
    reward: int
    dense_reward: float
    done: bool
    success: bool
    clusters_at_end: int


_I = _ct.c_int
_U8 = _ct.c_uint8
_I16 = _ct.c_int16
_U64 = _ct.c_uint64
_F = _ct.c_float
_HANDLE = _ct.c_void_p
_ptr = _ct.POINTER


@lru_cache(maxsize=1)
def _library():
    filename = ("yokai_native.dll" if sys.platform == "win32" else
                "libyokai_native.dylib" if sys.platform == "darwin" else
                "libyokai_native.so")
    root = Path(__file__).resolve().parent.parent
    override = os.environ.get("YOKAI_NATIVE_LIBRARY")
    candidates = ([Path(override)] if override else [
        Path(__file__).parent / filename,
        root / "build-release" / filename,
        root / "build" / "Release" / filename,
        root / "build" / filename,
        root / "build" / "Debug" / filename,
    ])
    for candidate in candidates:
        if candidate.is_file():
            lib = _ct.CDLL(str(candidate.resolve()))
            break
    else:
        raise ImportError("Build yokai_native with CMake or set YOKAI_NATIVE_LIBRARY")

    def bind(name, result, *args):
        function = getattr(lib, "yokai_" + name)
        function.restype = result
        function.argtypes = args

    bind("error", _ct.c_char_p)
    bind("create", _HANDLE, _I, _I, _U64, _I)
    bind("clone", _HANDLE, _HANDLE)
    bind("destroy", None, _HANDLE)
    bind("reset", None, _HANDLE, _U64)
    bind("reset_deal", _I, _HANDLE, _ptr(_U8), _ptr(_U8))
    bind("status", None, _HANDLE, _ptr(_I))
    bind("encode", _I, _HANDLE, _I, _I, _I, _I)
    bind("decode", _I, _HANDLE, _I, _ptr(_I))
    bind("actions", _I, _HANDLE, _I, _ptr(_I))
    bind("mask", _I, _HANDLE, _I, _ptr(_U8))
    bind("step", _I, _HANDLE, _I, _ptr(_I), _ptr(_F))
    bind("observe", _I, _HANDLE, _I, _I, _ptr(_I16))
    bind("action_observation", None, _HANDLE, _ptr(_I16))
    bind("to_string", _ct.c_size_t, _HANDLE, _ptr(_ct.c_char), _ct.c_size_t)
    return lib


def _bounded(value, lower, upper):
    value = _index(value)
    if not lower <= value <= upper:
        raise ValueError(f"expected integer in [{lower}, {upper}], got {value}")
    return value


class State:
    """Copyable privileged simulator with player-specific observation methods."""

    _handle = None

    def __init__(self, variant=9, players=2, seed=0, *, past_colors_revealed=False):
        variant = _index(variant)
        if variant not in (9, 16):
            raise ValueError("variant must be 9 or 16")
        self._players = _bounded(players, 2, 4)
        self._variant = variant
        self._lib = _library()
        self._handle = self._lib.yokai_create(
            variant, self.players, _bounded(seed, 0, 2**64 - 1), bool(past_colors_revealed)
        )
        if self._handle is None:
            self._raise_native()

    def __del__(self):
        if self._handle is not None:
            self._lib.yokai_destroy(self._handle)

    def _raise_native(self):
        raise ValueError(self._lib.yokai_error().decode("utf-8"))

    def _check(self, result):
        if result < 0:
            self._raise_native()
        return result

    @property
    def players(self):
        return self._players

    @property
    def num_cards(self):
        return self._variant

    @property
    def num_colors(self):
        return 3 if self.num_cards == 9 else 4

    @property
    def grid_size(self):
        return 9 if self.num_cards == 9 else 10

    @property
    def num_hints(self):
        return self.players + 2 if self.num_cards == 9 else 7

    @property
    def num_actions(self):
        return 2 + (self.num_cards + self.num_hints) * (1 + self.grid_size**2)

    @property
    def num_features(self):
        return 2 * self.num_colors + 7

    @property
    def status(self):
        out = (_I * 5)()
        self._lib.yokai_status(self._handle, out)
        return Status(out[0], out[1], out[2], bool(out[3]), out[4])

    def clone(self):
        clone = object.__new__(State)
        clone._lib, clone._variant, clone._players = self._lib, self._variant, self._players
        clone._handle = self._lib.yokai_clone(self._handle)
        if clone._handle is None:
            clone._raise_native()
        return clone

    def __copy__(self):
        return self.clone()

    def __deepcopy__(self, memo):
        clone = self.clone()
        memo[id(self)] = clone
        return clone

    def reset(self, seed=0):
        self._lib.yokai_reset(self._handle, _bounded(seed, 0, 2**64 - 1))

    def reset_deal(self, colors, hints):
        """Set an explicit deal. Each hint integer is a bitmask of color IDs."""
        colors = bytes(_bounded(value, 0, self.num_colors - 1) for value in colors)
        hints = bytes(_bounded(value, 1, (1 << self.num_colors) - 1) for value in hints)
        if len(colors) != self.num_cards or len(hints) != self.num_hints:
            raise ValueError("wrong number of cards or hints")
        self._check(self._lib.yokai_reset_deal(
            self._handle, (_U8 * len(colors)).from_buffer_copy(colors),
            (_U8 * len(hints)).from_buffer_copy(hints)
        ))

    def encode_action(self, action):
        values = [_bounded(value, -2**31, 2**31 - 1) for value in action]
        return self._check(self._lib.yokai_encode(self._handle, *values))

    def decode_action(self, action):
        out = (_I * 4)()
        self._check(self._lib.yokai_decode(
            self._handle, _bounded(action, 0, self.num_actions - 1), out
        ))
        return Action(ActionType(out[0]), *out[1:])

    def _player(self, player):
        return self.status.current_player if player is None else _bounded(
            player, 0, self.players - 1
        )

    def legal_actions(self, player=None):
        out = (_I * self.num_actions)()
        count = self._check(self._lib.yokai_actions(self._handle, self._player(player), out))
        return out[:count]

    def legal_mask(self, player=None, *, out=None):
        """Return a uint8 mask or fill a supplied writable contiguous buffer."""
        array_type = _U8 * self.num_actions
        array = array_type() if out is None else array_type.from_buffer(out)
        self._check(self._lib.yokai_mask(self._handle, self._player(player), array))
        return array if out is None else out

    def apply_action(self, action):
        out, dense = (_I * 5)(), _F()
        self._check(self._lib.yokai_step(
            self._handle, _bounded(action, 0, self.num_actions - 1), out, _ct.byref(dense)
        ))
        return StepResult(out[0], out[1], dense.value, bool(out[2]), bool(out[3]), out[4])

    def observation_shapes(self, kind="graph"):
        cards, hints, features = self.num_cards, self.num_hints, self.num_features
        nodes = cards + hints
        if kind == "graph":
            return {"node_features": (nodes, features), "adjacency_matrix": (nodes, nodes),
                    "positions": (cards, 2)}
        if kind == "graph_global":
            cells = self.grid_size * (self.grid_size + 1)
            return {"node_features": (cells, features), "adjacency_matrix": (cells, cells)}
        if kind == "graph_featurised":
            return {"adjacency_matrix": (nodes, nodes), "color": (nodes, self.num_colors),
                    "positions": (nodes, 2), "card_locked": (nodes, 1),
                    "previously_seen_by_others": (nodes, 1), "card_id": (nodes, 1),
                    "is_current_player": (nodes,), "substep": (nodes,)}
        if kind == "linear":
            return {"linear": (cards * cards + nodes * features,)}
        if kind == "image":
            return {"image": (self.grid_size, self.grid_size + 1, features)}
        raise ValueError(f"unknown observation encoding {kind!r}")

    def _observe_buffer(self, player, code, size):
        out = (_I16 * size)()
        self._check(self._lib.yokai_observe(self._handle, player, code, out))
        return out

    def observation(self, player=None, kind="graph"):
        """Return a dict of flat, row-major int16 buffers."""
        player = self._player(player)
        shapes = self.observation_shapes(kind)
        codes = {"node_features": 0, "adjacency_matrix": 1, "linear": 2,
                 "image": 3, "positions": 4}
        if kind == "graph_global":
            codes = {"node_features": 5, "adjacency_matrix": 6}
        if kind != "graph_featurised":
            return {name: self._observe_buffer(player, codes[name], prod(shape))
                    for name, shape in shapes.items()}

        nodes = self.num_cards + self.num_hints
        features, colors = self.num_features, self.num_colors
        data = self._observe_buffer(player, 0, nodes * features)
        result = {"adjacency_matrix": self._observe_buffer(player, 1, nodes * nodes)}
        fields = {"positions": 0, "card_locked": 2, "previously_seen_by_others": 3,
                  "is_current_player": 4, "substep": 5, "card_id": 6}
        for name, offset in fields.items():
            width = 2 if name == "positions" else 1
            start = 2 * colors + offset
            result[name] = (_I16 * prod(shapes[name]))(*(
                data[node * features + start + col]
                for node in range(nodes) for col in range(width)
            ))
        result["color"] = (_I16 * (nodes * colors))(*(
            data[node * features + (0 if node < self.num_cards else colors) + col]
            for node in range(nodes) for col in range(colors)
        ))
        return result

    def action_observation(self):
        out = (_I16 * (7 + self.num_cards + self.num_hints))()
        self._lib.yokai_action_observation(self._handle, out)
        return out

    def to_string(self):
        """Render the full state for debugging, including hidden colors."""
        required = self._lib.yokai_to_string(self._handle, None, 0)
        out = _ct.create_string_buffer(required)
        self._lib.yokai_to_string(self._handle, out, required)
        return out.value.decode("ascii")

    __str__ = to_string


class Env:
    """RL convenience API for the acting player with explicit episode resets."""

    def __init__(self, variant=9, players=2, seed=0, *, observation="graph",
                 past_colors_revealed=False, encode_actions=False):
        self.state = State(variant, players, seed, past_colors_revealed=past_colors_revealed)
        self.observation_kind = observation
        self.encode_actions = encode_actions
        self.observation_shapes = self.state.observation_shapes(observation)
        if encode_actions:
            size = 7 + self.state.num_cards + self.state.num_hints
            self.observation_shapes["action_obs"] = (size,)

    def observe(self, player=None):
        if player is None:
            player = self.state.status.current_player
        observation = self.state.observation(player, self.observation_kind)
        observation["action_mask"] = self.state.legal_mask(player)
        observation["player"] = player
        if self.encode_actions:
            observation["action_obs"] = self.state.action_observation()
        return observation

    def reset(self, seed=0):
        self.state.reset(seed)
        return self.observe()

    def step(self, action):
        result = self.state.apply_action(action)
        return self.observe(), result.reward, result.done, result
