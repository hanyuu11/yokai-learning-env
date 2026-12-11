"""Public package types; native declarations are in _yokai.pyi."""
from typing import Dict, Optional, SupportsInt, Tuple, TypedDict

import numpy as np
import numpy.typing as npt

from ._yokai import (
    Action as Action,
    ActionEncoder as ActionEncoder,
    ActionType as ActionType,
    FeaturisedGraphEncoder as FeaturisedGraphEncoder,
    GlobalGraphEncoder as GlobalGraphEncoder,
    GraphEncoder as GraphEncoder,
    ImageEncoder as ImageEncoder,
    LinearEncoder as LinearEncoder,
    Observation as Observation,
    ObservationEncoder as ObservationEncoder,
    State as State,
    StepResult as StepResult,
    TensorSpec as TensorSpec,
)

class _ObservationMetadata(TypedDict):
    player: int
    action_mask: npt.NDArray[np.uint8]

class _EncodedObservation(_ObservationMetadata, total=False):
    """Fields depend on the selected encoder and encode_actions option."""
    node_features: npt.NDArray[np.int16]
    adjacency_matrix: npt.NDArray[np.int16]
    positions: npt.NDArray[np.int16]
    color: npt.NDArray[np.int16]
    card_locked: npt.NDArray[np.int16]
    previously_seen_by_others: npt.NDArray[np.int16]
    card_id: npt.NDArray[np.int16]
    is_current_player: npt.NDArray[np.int16]
    substep: npt.NDArray[np.int16]
    linear: npt.NDArray[np.int16]
    image: npt.NDArray[np.int16]
    action_obs: npt.NDArray[np.int16]

def make_encoder(kind: str = "graph") -> ObservationEncoder: ...

class Env:
    encoder: ObservationEncoder
    state: State
    past_colors_revealed: bool
    action_encoder: Optional[ActionEncoder]
    observation_shapes: Dict[str, Tuple[int, ...]]
    def __init__(
        self,
        variant: SupportsInt = 9,
        players: SupportsInt = 2,
        seed: SupportsInt = 0,
        *,
        observation: str = "graph",
        past_colors_revealed: bool = False,
        encode_actions: bool = False,
    ) -> None: ...
    def observe(self, player: Optional[SupportsInt] = None) -> _EncodedObservation: ...
    def reset(self, seed: SupportsInt = 0) -> _EncodedObservation: ...
    def step(self, action: SupportsInt) -> Tuple[_EncodedObservation, int, bool, StepResult]: ...
