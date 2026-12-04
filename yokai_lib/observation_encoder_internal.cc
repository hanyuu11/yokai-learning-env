#include "observation_encoder_internal.h"

#include <algorithm>

namespace yokai {
namespace internal {
constexpr std::uint32_t Bit(int index) { return std::uint32_t{1} << index; }
void BuildFeatures(const Observation& obs, std::int16_t* out) {
  const int colors = obs.NumColors();
  const int features = 2 * colors + 7;
  for (int i = 0; i < obs.NumCards() + obs.NumHints(); ++i, out += features) {
    std::fill_n(out, features, std::int16_t{0});
    auto* details = out + 2 * colors;
    details[4] = obs.Player() == obs.CurrentPlayer();
    details[5] = obs.Substep();
    if (i < obs.NumCards()) {
      const auto& card = obs.Cards()[i];
      if (card.color >= 0) {
        out[card.color] = 1;
      }
      details[0] = card.cell / obs.GridSize();
      details[1] = card.cell % obs.GridSize();
      details[2] = card.locked;
      details[3] = card.previously_seen_by_others;
      details[6] = i;
    } else {
      const int index = i - obs.NumCards();
      const auto& hint = obs.Hints()[index];
      for (int c = 0; c < colors; ++c) {
        out[colors + c] = (hint.colors >> c) & 1;
      }
      details[0] = hint.target < 0
                       ? index
                       : obs.Cards()[hint.target].cell / obs.GridSize();
      details[1] =
          hint.target < 0 ? -1 : obs.Cards()[hint.target].cell % obs.GridSize();
      details[2] = hint.target >= 0;
      details[6] = -1 - index;
    }
  }
}

void WriteGraphAdjacency(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  std::fill_n(out, nodes * nodes, std::int16_t{0});
  for (int i = 0; i < nodes; ++i) {
    out[i * nodes + i] = 1;
  }
  for (int i = 0; i < cards; ++i) {
    for (int j = 0; j < cards; ++j) {
      if (obs.Adjacency()[i] & Bit(j)) {
        out[i * nodes + j] = 1;
      }
    }
  }
  for (int hint = 0; hint < obs.NumHints(); ++hint) {
    const int card = obs.Hints()[hint].target;
    const int node = cards + hint;
    if (card >= 0) {
      out[card * nodes + node] = out[node * nodes + card] = 1;
    }
  }
  return;
}

void WritePositions(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  for (int i = 0; i < cards; ++i) {
    *out++ = obs.Cards()[i].cell / obs.GridSize();
    *out++ = obs.Cards()[i].cell % obs.GridSize();
  }
  return;
}

}  // namespace internal
}  // namespace yokai
