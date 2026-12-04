#include <algorithm>
#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
namespace {
void WriteAction(const Observation& obs, std::int16_t* out) {
  std::fill_n(out, (7 + obs.NumCards() + obs.NumHints()), std::int16_t{0});
  if (obs.LastActionId() < 0) {
    return;
  }
  const Action action = obs.LastAction();
  out[(obs.Substep() + 3) % 4] = 1;
  if (action.type == ActionType::kEnd) {
    out[(7 + obs.NumCards() + obs.NumHints()) - 1] = 1;
    return;
  }
  auto* card = out + 4;
  auto* position = card + obs.NumCards();
  auto* hint = position + 2;
  position[0] = action.row;
  position[1] = action.col;
  if (action.type == ActionType::kObserve || action.type == ActionType::kMove) {
    card[action.index] = 1;
  }
  if (action.type == ActionType::kRevealHint ||
      action.type == ActionType::kPlaceHint) {
    hint[action.index] = 1;
  }
  if (action.type == ActionType::kPlaceHint) {
    card[obs.Hints()[action.index].target] = 1;
  }
}
}  // namespace

std::vector<TensorSpec> ActionEncoder::Fields(const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  return {{"action_obs", {7 + nodes}}};
}
void ActionEncoder::WriteField(const Observation& obs, const std::string& name,
                               std::int16_t* out) const {
  if (name == "action_obs") {
    WriteAction(obs, out);
    return;
  }
  throw std::invalid_argument("unknown action_encoder field: " + name);
}
}  // namespace yokai
