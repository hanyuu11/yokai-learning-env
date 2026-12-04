#ifndef YOKAI_LIB_OBSERVATION_H_
#define YOKAI_LIB_OBSERVATION_H_

#include "yokai.h"

namespace yokai {

struct ObservedCard {
  int color = -1;  // Unknown colors are never copied from the state.
  int cell = 0;
  bool locked = false;
  int previously_seen_by_others = 0;
};

struct ObservedHint {
  std::uint8_t colors = 0;  // Zero until publicly revealed.
  int target = -1;
};

// Owning player-view snapshot; remains valid after the source state changes.
class Observation {
 public:
  // Visibility is a view option, independent of game state and rewards.
  Observation(const State& state, int player,
              bool past_colors_revealed = false);
  int NumCards() const { return cards_count_; }
  int NumHints() const { return hints_count_; }
  int NumColors() const { return colors_count_; }
  int GridSize() const { return grid_; }
  int NumActions() const { return actions_count_; }
  int Player() const { return player_; }
  int CurrentPlayer() const { return current_player_; }
  int Substep() const { return substep_; }
  bool IsTerminal() const { return terminal_; }
  int LastActionId() const { return last_action_id_; }
  Action LastAction() const { return last_action_; }
  const auto& Cards() const { return cards_; }
  const auto& Hints() const { return hints_; }
  const auto& Adjacency() const { return adjacency_; }
  int NumLegalActions() const { return legal_count_; }
  const int* LegalActions() const { return legal_actions_.data(); }
  void WriteLegalMask(std::uint8_t* out) const;

 private:
  int cards_count_, hints_count_, colors_count_, grid_, actions_count_;
  int player_, current_player_, substep_, last_action_id_;
  bool terminal_;
  Action last_action_;
  std::array<ObservedCard, kMaxCards> cards_{};
  std::array<ObservedHint, kMaxHints> hints_{};
  std::array<std::uint16_t, kMaxCards> adjacency_{};
  std::array<int, kMaxActions> legal_actions_{};
  int legal_count_;
};

}  // namespace yokai
#endif  // YOKAI_LIB_OBSERVATION_H_
