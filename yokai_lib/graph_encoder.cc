#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
std::vector<TensorSpec> GraphEncoder::Fields(const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  return {{"node_features", {nodes, features}},
          {"adjacency_matrix", {nodes, nodes}},
          {"positions", {obs.NumCards(), 2}}};
}
void GraphEncoder::WriteField(const Observation& obs, const std::string& name,
                              std::int16_t* out) const {
  if (name == "node_features") {
    internal::BuildFeatures(obs, out);
    return;
  }
  if (name == "adjacency_matrix") {
    internal::WriteGraphAdjacency(obs, out);
    return;
  }
  if (name == "positions") {
    internal::WritePositions(obs, out);
    return;
  }
  throw std::invalid_argument("unknown graph_encoder field: " + name);
}
}  // namespace yokai
