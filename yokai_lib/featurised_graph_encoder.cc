#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
std::vector<TensorSpec> FeaturisedGraphEncoder::Fields(
    const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  return {{"adjacency_matrix", {nodes, nodes}},
          {"color", {nodes, obs.NumColors()}},
          {"positions", {nodes, 2}},
          {"card_locked", {nodes, 1}},
          {"previously_seen_by_others", {nodes, 1}},
          {"card_id", {nodes, 1}},
          {"is_current_player", {nodes}},
          {"substep", {nodes}}};
}
void FeaturisedGraphEncoder::WriteField(const Observation& obs,
                                        const std::string& name,
                                        std::int16_t* out) const {
  if (name == "adjacency_matrix") {
    internal::WriteGraphAdjacency(obs, out);
    return;
  }
  int offset = 0;
  int width = 1;
  if (name == "color") {
    width = obs.NumColors();
  } else if (name == "positions") {
    width = 2;
  } else if (name == "card_locked") {
    offset = 2;
  } else if (name == "previously_seen_by_others") {
    offset = 3;
  } else if (name == "is_current_player") {
    offset = 4;
  } else if (name == "substep") {
    offset = 5;
  } else if (name == "card_id") {
    offset = 6;
  } else {
    throw std::invalid_argument("unknown featurised graph field: " + name);
  }
  const int colors = obs.NumColors();
  const int features = 2 * colors + 7;
  std::array<std::int16_t, (kMaxCards + kMaxHints) * 15> data;
  internal::BuildFeatures(obs, data.data());
  for (int i = 0; i < obs.NumCards() + obs.NumHints(); ++i) {
    const int start = name == "color" ? (i < obs.NumCards() ? 0 : colors)
                                      : 2 * colors + offset;
    for (int j = 0; j < width; ++j) {
      *out++ = data[i * features + start + j];
    }
  }
}
}  // namespace yokai
