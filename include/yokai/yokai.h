#ifndef INCLUDE_YOKAI_YOKAI_H_
#define INCLUDE_YOKAI_YOKAI_H_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace yokai {

inline constexpr int kMaxCards = 16;
inline constexpr int kMaxHints = 7;
inline constexpr int kMaxPlayers = 4;
inline constexpr int kMaxActions = 2325;

enum class Variant { kGrid9 = 9, kGrid16 = 16 };
enum class ActionType {
  kSkip,
  kObserve,
  kMove,
  kRevealHint,
  kPlaceHint,
  kEnd,
  kInvalid
};
enum class Encoding {
  kGraphFeatures,
  kGraphAdjacency,
  kLinear,
  kImage,
  kPositions,
  kGlobalFeatures,
  kGlobalAdjacency
};

struct Action {
  ActionType type;
  int index = -1;
  int row = -1;
  int col = -1;
};

struct Deal {
  std::array<std::uint8_t, kMaxCards> colors{};
  // Bit c means that the hint includes color c.
  std::array<std::uint8_t, kMaxHints> hints{};
};

struct StepResult {
  int actor;
  int reward;
  float dense_reward;
  bool done;
  bool success;
  int clusters_at_end;
};

// Value state for a single episode, including its hidden deal.
class State {
 public:
  // The variant must be supported and the player count must be in [2, 4].
  explicit State(Variant variant = Variant::kGrid9, int players = 2,
                 std::uint64_t seed = 0, bool past_colors_revealed = false);
  void Reset(std::uint64_t seed);
  // Returns false for an invalid deal and leaves this state unchanged.
  [[nodiscard]] bool Reset(const Deal& deal);

  int NumPlayers() const { return players_; }
  int NumColors() const { return side_; }
  int NumCards() const { return side_ * side_; }
  int NumHints() const { return hints_; }
  int GridSize() const { return grid_; }
  int NumActions() const;
  int CurrentPlayer() const { return player_; }
  int Substep() const { return substep_; }
  int Steps() const { return steps_; }
  int LastAction() const { return last_action_; }
  bool IsTerminal() const { return terminal_; }
  // Renders the full state for debugging, including hidden colors.
  std::string ToString() const;

  // Invalid parameters return -1 or ActionType::kInvalid, respectively.
  int EncodeAction(Action action) const;
  Action DecodeAction(int id) const;
  bool IsLegal(int id) const;
  std::vector<int> LegalActions(int player) const;
  // Caller supplies NumActions() slots for either output.
  int LegalActions(int player, int* out) const;
  void LegalMask(int player, std::uint8_t* out) const;
  // Returns std::nullopt for an illegal action and leaves this state unchanged.
  [[nodiscard]] std::optional<StepResult> ApplyAction(int id);

  // Player-specific JAX observation encodings. The caller supplies
  // ObservationSize(kind) signed entries. Linear entries are in [0, 255].
  int ObservationSize(Encoding kind) const;
  void WriteObservation(int player, Encoding kind, std::int16_t* out) const;
  int ActionObservationSize() const { return 7 + NumCards() + NumHints(); }
  void WriteActionObservation(std::int16_t* out) const;

 private:
  using Bits = std::uint16_t;
  int Cells() const { return grid_ * grid_; }
  int MoveStart() const { return 1 + NumCards(); }
  int RevealStart() const { return MoveStart() + NumCards() * Cells(); }
  int PlaceStart() const { return RevealStart() + NumHints(); }
  int EndId() const { return PlaceStart() + NumHints() * Cells(); }
  Bits AllCards() const { return static_cast<Bits>((1u << NumCards()) - 1); }
  bool IsPlayer(int player) const { return player >= 0 && player < players_; }
  int CardAt(int cell) const;
  Bits NeighborsAt(int cell) const;
  Bits Component(Bits start, Bits allowed) const;
  bool CanMove(int card, int cell) const;
  int CountClusters() const;
  void BuildFeatures(int player, std::int16_t* out) const;

  Deal deal_;
  std::array<std::uint8_t, kMaxCards> positions_{};
  std::array<Bits, kMaxCards> adjacency_{};
  std::array<Bits, kMaxPlayers> seen_{};
  std::array<std::int8_t, kMaxHints> hint_targets_{};
  Bits opened_ = 0;
  Bits locked_ = 0;
  std::uint8_t revealed_hints_ = 0;
  std::uint8_t placed_hints_ = 0;
  std::uint8_t correct_hints_ = 0;
  std::uint8_t incorrect_hints_ = 0;
  std::uint8_t clusters_ = 0;
  std::uint8_t side_;
  std::uint8_t grid_;
  std::uint8_t players_;
  std::uint8_t hints_;
  std::uint8_t player_ = 0;
  std::uint8_t substep_ = 0;
  std::uint8_t steps_ = 0;
  std::int16_t last_action_ = -1;
  bool terminal_ = false;
  bool past_colors_revealed_;
};

}  // namespace yokai

#endif  // INCLUDE_YOKAI_YOKAI_H_
