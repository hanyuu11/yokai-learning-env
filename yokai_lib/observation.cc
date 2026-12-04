#include "observation.h"

#include <algorithm>

#include "utils.h"

namespace yokai {
Observation::Observation(const State& state, int player,
                         bool past_colors_revealed)
    : cards_count_(state.NumCards()),
      hints_count_(state.NumHints()),
      colors_count_(state.NumColors()),
      grid_(state.GridSize()),
      actions_count_(state.NumActions()),
      player_(player),
      current_player_(state.CurrentPlayer()),
      substep_(state.Substep()),
      last_action_id_(state.LastAction()),
      terminal_(state.IsTerminal()),
      last_action_(state.DecodeAction(state.LastAction())) {
  CHECK(state.IsPlayer(player));
  const bool active = player == current_player_;
  const auto visible =
      active ? state.opened_ | (past_colors_revealed ? state.seen_[player] : 0)
             : 0;
  for (int i = 0; i < cards_count_; ++i) {
    auto& card = cards_[i];
    if (visible & (1u << i)) {
      card.color = state.deal_.colors[i];
    }
    card.cell = state.positions_[i];
    card.locked = (state.locked_ & (1u << i)) != 0;
    if (past_colors_revealed) {
      for (int other = 0; other < state.NumPlayers(); ++other) {
        if (other != player && (state.seen_[other] & (1u << i))) {
          ++card.previously_seen_by_others;
        }
      }
    } else {
      card.previously_seen_by_others = !active && (state.opened_ & (1u << i));
    }
    adjacency_[i] = state.adjacency_[i];
  }
  for (int i = 0; i < hints_count_; ++i) {
    if (state.revealed_hints_ & (1u << i)) {
      hints_[i].colors = state.deal_.hints[i];
    }
    hints_[i].target = state.hint_targets_[i];
  }
  legal_count_ = state.LegalActions(player, legal_actions_.data());
}

void Observation::WriteLegalMask(std::uint8_t* out) const {
  std::fill_n(out, actions_count_, std::uint8_t{0});
  for (int i = 0; i < legal_count_; ++i) {
    out[legal_actions_[i]] = 1;
  }
}
}  // namespace yokai
