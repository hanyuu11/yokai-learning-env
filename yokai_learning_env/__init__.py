"""Yokai simulator, observation snapshots and encoders backed by pybind11."""

from importlib import import_module
from pkgutil import extend_path

# Source checkouts can precede the built package on sys.path (e.g. when running
# from the repo root). Also search the package directory supplied by PYTHONPATH.
__path__ = extend_path(__path__, __name__)
_yokai = import_module("._yokai", __name__)

Action = _yokai.Action
ActionType = _yokai.ActionType
State = _yokai.State
StepResult = _yokai.StepResult
Observation = _yokai.Observation
ObservationEncoder = _yokai.ObservationEncoder
GraphEncoder = _yokai.GraphEncoder
GlobalGraphEncoder = _yokai.GlobalGraphEncoder
FeaturisedGraphEncoder = _yokai.FeaturisedGraphEncoder
LinearEncoder = _yokai.LinearEncoder
ImageEncoder = _yokai.ImageEncoder
ActionEncoder = _yokai.ActionEncoder
TensorSpec = _yokai.TensorSpec

_ENCODERS = {
    "graph": GraphEncoder,
    "graph_global": GlobalGraphEncoder,
    "graph_featurised": FeaturisedGraphEncoder,
    "linear": LinearEncoder,
    "image": ImageEncoder,
}


def make_encoder(kind="graph"):
    """Create the native encoder for an observation format."""
    try:
        return _ENCODERS[kind]()
    except KeyError:
        raise ValueError(f"unknown observation encoding {kind!r}") from None


class Env:
    """RL interface; all observation encoding is implemented in C++."""

    def __init__(self, variant=9, players=2, seed=0, *, observation="graph",
                 past_colors_revealed=False, encode_actions=False):
        self.encoder = make_encoder(observation)
        self.state = State(variant, players, seed)
        self.past_colors_revealed = past_colors_revealed
        self.action_encoder = ActionEncoder() if encode_actions else None
        snapshot = self.state.observe(past_colors_revealed=self.past_colors_revealed)
        self.observation_shapes = {
            field.name: tuple(field.shape) for field in self.encoder.fields(snapshot)
        }
        if self.action_encoder is not None:
            self.observation_shapes.update({
                field.name: tuple(field.shape)
                for field in self.action_encoder.fields(snapshot)
            })

    def observe(self, player=None):
        snapshot = self.state.observe(
            player, past_colors_revealed=self.past_colors_revealed
        )
        observation = self.encoder.encode(snapshot)
        observation["action_mask"] = snapshot.action_mask
        observation["player"] = snapshot.player
        if self.action_encoder is not None:
            observation.update(self.action_encoder.encode(snapshot))
        return observation

    def reset(self, seed=0):
        self.state.reset(seed)
        return self.observe()

    def step(self, action):
        result = self.state.apply_action(action)
        return self.observe(), result.reward, result.done, result
