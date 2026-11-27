#include "yokai/yokai.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "utils.h"

namespace yokai {
namespace {

constexpr int kMaxCells = 100;
constexpr int kMaxFeatures = 15;

constexpr std::uint32_t Bit(int index) { return std::uint32_t{1} << index; }

constexpr std::array<int, 256> BuildFirstBitTable() {
  std::array<int, 256> first_bit{};
  // Odd bytes start with a set bit. Each trailing zero adds one right shift.
  for (int byte = 1; byte < static_cast<int>(first_bit.size()); ++byte) {
    first_bit[byte] = (byte & 1) ? 0 : 1 + first_bit[byte >> 1];
  }
  return first_bit;
}

constexpr auto kFirstBitByByte = BuildFirstBitTable();

// The caller supplies a nonzero card mask.
int FirstSetBit(std::uint16_t mask) {
  const int low_byte = mask & 0xff;
  return low_byte != 0 ? kFirstBitByByte[low_byte]
                       : 8 + kFirstBitByByte[mask >> 8];
}

int CountSetBits(std::uint32_t mask) {
  int count = 0;
  for (; mask != 0; mask &= mask - 1) {
    ++count;
  }
  return count;
}

bool Adjacent(int a, int b, int width) {
  return std::abs(a / width - b / width) + std::abs(a % width - b % width) == 1;
}

template <typename T>
void Shuffle(T* data, int size, std::mt19937_64& rng) {
  for (std::uint64_t bound = size; bound > 1; --bound) {
    // Rejection avoids modulo bias and makes the seeded deal portable.
    const std::uint64_t threshold = (std::uint64_t{0} - bound) % bound;
    std::uint64_t value;
    do {
      value = rng();
    } while (value < threshold);
    std::swap(data[bound - 1], data[value % bound]);
  }
}

int HintsOfRank(int colors, int players, int rank) {
  if (rank == 1) {
    return colors == 3 ? players - 1 : 2;
  }
  if (rank == 2) {
    return 3;
  }
  return colors == 4 ? 2 : 0;
}

}  // namespace

State::State(Variant variant, int players, std::uint64_t seed,
             bool past_colors_revealed)
    : past_colors_revealed_(past_colors_revealed) {
  CHECK(variant == Variant::kGrid9 || variant == Variant::kGrid16);
  CHECK(players >= 2 && players <= kMaxPlayers);
  side_ = variant == Variant::kGrid9 ? 3 : 4;
  grid_ = side_ == 3 ? 9 : 10;
  players_ = players;
  hints_ = side_ == 3 ? players + 2 : 7;
  Reset(seed);
}

void State::Reset(std::uint64_t seed) {
  Deal deal;
  std::mt19937_64 rng(seed);
  for (int i = 0; i < NumCards(); ++i) {
    deal.colors[i] = i % side_;
  }
  Shuffle(deal.colors.data(), NumCards(), rng);

  int hint = 0;
  for (int rank = 1; rank < side_; ++rank) {
    std::array<std::uint8_t, 6> pool{};
    int size = 0;
    for (std::uint32_t mask = 1; mask < Bit(side_); ++mask) {
      if (CountSetBits(mask) == rank) {
        pool[size++] = mask;
      }
    }
    Shuffle(pool.data(), size, rng);
    const int take = HintsOfRank(side_, players_, rank);
    std::copy_n(pool.begin(), take, deal.hints.begin() + hint);
    hint += take;
  }
  CHECK(Reset(deal));
}

bool State::Reset(const Deal& deal) {
  std::array<int, 4> counts{};
  for (int i = 0; i < NumCards(); ++i) {
    const int color = deal.colors[i];
    if (color >= side_) {
      return false;
    }
    ++counts[color];
  }
  for (int color = 0; color < side_; ++color) {
    if (counts[color] != side_) {
      return false;
    }
  }
  int hint = 0;
  std::uint32_t used = 0;
  for (int rank = 1; rank < side_; ++rank) {
    const int end = hint + HintsOfRank(side_, players_, rank);
    for (; hint < end; ++hint) {
      const std::uint32_t mask = deal.hints[hint];
      if (mask >= Bit(side_) || CountSetBits(mask) != rank ||
          (used & Bit(mask))) {
        return false;
      }
      used |= Bit(mask);
    }
  }

  deal_ = deal;
  const int offset = grid_ / 2 - side_ / 2;
  for (int i = 0; i < NumCards(); ++i) {
    positions_[i] = (offset + i / side_) * grid_ + offset + i % side_;
  }
  for (int i = 0; i < NumCards(); ++i) {
    adjacency_[i] = NeighborsAt(positions_[i]);
  }
  seen_.fill(0);
  hint_targets_.fill(-1);
  opened_ = locked_ = 0;
  revealed_hints_ = placed_hints_ = correct_hints_ = incorrect_hints_ = 0;
  clusters_ = CountClusters();
  player_ = substep_ = steps_ = 0;
  last_action_ = -1;
  terminal_ = false;
  return true;
}

int State::NumActions() const { return EndId() + 1; }

std::string State::ToString() const {
  constexpr char kColorCodes[] = "RGBP";
  constexpr std::array<const char*, 4> kSubsteps{"first peek", "second peek",
                                                 "move", "hint"};

  std::ostringstream out;
  out << "Yokai " << NumCards() << " | step " << Steps() << " | ";
  if (IsTerminal()) {
    out << "terminal";
  } else {
    out << "player " << CurrentPlayer() << " | " << kSubsteps[Substep()];
  }
  out << " | clusters " << static_cast<int>(clusters_) << '/' << NumColors()
      << "\nFull state (hidden colors shown): + opened, * locked\n\n  ";

  for (int col = 0; col < GridSize(); ++col) {
    out << "  " << col << "  ";
  }
  out << '\n';
  for (int row = 0; row < GridSize(); ++row) {
    out << ' ' << row;
    for (int col = 0; col < GridSize(); ++col) {
      const int card = CardAt(row * GridSize() + col);
      if (card < 0) {
        out << "  .  ";
        continue;
      }
      char marker = ' ';
      if (locked_ & Bit(card)) {
        marker = '*';
      } else if (opened_ & Bit(card)) {
        marker = '+';
      }
      out << ' ' << std::setfill('0') << std::setw(2) << card
          << kColorCodes[deal_.colors[card]] << marker;
    }
    out << '\n';
  }

  out << "\nHints:\n";
  for (int hint = 0; hint < NumHints(); ++hint) {
    out << "  " << hint << " [";
    for (int color = 0; color < NumColors(); ++color) {
      if (deal_.hints[hint] & Bit(color)) {
        out << kColorCodes[color];
      }
    }
    const int card = hint_targets_[hint];
    if (card >= 0) {
      const int cell = positions_[card];
      out << "] placed on card " << card << " at (" << cell / GridSize() << ", "
          << cell % GridSize() << ')';
    } else {
      out << ((revealed_hints_ & Bit(hint)) ? "] revealed" : "] hidden");
    }
    out << '\n';
  }
  return out.str();
}

int State::EncodeAction(Action action) const {
  const bool valid_cell = action.row >= 0 && action.row < grid_ &&
                          action.col >= 0 && action.col < grid_;
  const bool card = action.index >= 0 && action.index < NumCards();
  const bool hint = action.index >= 0 && action.index < NumHints();
  switch (action.type) {
    case ActionType::kSkip:
      return 0;
    case ActionType::kObserve:
      if (card) {
        return 1 + action.index;
      }
      break;
    case ActionType::kMove:
      if (card && valid_cell) {
        return MoveStart() + action.index * Cells() + action.row * grid_ +
               action.col;
      }
      break;
    case ActionType::kRevealHint:
      if (hint) {
        return RevealStart() + action.index;
      }
      break;
    case ActionType::kPlaceHint:
      if (hint && valid_cell) {
        return PlaceStart() + action.index * Cells() + action.row * grid_ +
               action.col;
      }
      break;
    case ActionType::kEnd:
      return EndId();
    case ActionType::kInvalid:
      break;
  }
  return -1;
}

Action State::DecodeAction(int id) const {
  if (id < 0 || id > EndId()) {
    return {ActionType::kInvalid};
  }
  if (id == 0) {
    return {ActionType::kSkip};
  }
  if (id < MoveStart()) {
    return {ActionType::kObserve, id - 1};
  }
  if (id == EndId()) {
    return {ActionType::kEnd};
  }
  if (id >= RevealStart() && id < PlaceStart()) {
    return {ActionType::kRevealHint, id - RevealStart()};
  }
  const bool move = id < RevealStart();
  const int offset = id - (move ? MoveStart() : PlaceStart());
  return {move ? ActionType::kMove : ActionType::kPlaceHint, offset / Cells(),
          (offset % Cells()) / grid_, offset % grid_};
}

int State::CardAt(int cell) const {
  for (int card = 0; card < NumCards(); ++card) {
    if (positions_[card] == cell) {
      return card;
    }
  }
  return -1;
}

State::Bits State::NeighborsAt(int cell) const {
  Bits neighbors = 0;
  for (int card = 0; card < NumCards(); ++card) {
    if (Adjacent(positions_[card], cell, grid_)) {
      neighbors |= Bit(card);
    }
  }
  return neighbors;
}

State::Bits State::Component(Bits frontier, Bits allowed) const {
  Bits visited = 0;
  while (frontier) {
    const int card = FirstSetBit(frontier);
    visited |= Bit(card);
    frontier = (frontier | adjacency_[card]) & allowed & ~visited;
  }
  return static_cast<Bits>(visited);
}

bool State::CanMove(int card, int cell) const {
  if ((locked_ & Bit(card)) || CardAt(cell) >= 0) {
    return false;
  }
  const Bits remaining = AllCards() & ~Bit(card);
  const Bits neighbors = NeighborsAt(cell) & remaining;
  return Component(neighbors, remaining) == remaining;
}

bool State::IsLegal(int id) const {
  if (terminal_ || id <= 0 || id >= NumActions()) {
    return false;
  }
  const Action action = DecodeAction(id);
  const int cell = action.row * grid_ + action.col;
  switch (action.type) {
    case ActionType::kSkip:
      return false;
    case ActionType::kObserve:
      return substep_ < 2 && !((opened_ | locked_) & Bit(action.index));
    case ActionType::kMove:
      return substep_ == 2 && CanMove(action.index, cell);
    case ActionType::kRevealHint:
      return substep_ == 3 && !(revealed_hints_ & Bit(action.index));
    case ActionType::kPlaceHint: {
      if (substep_ != 3 ||
          !((revealed_hints_ & ~placed_hints_) & Bit(action.index))) {
        return false;
      }
      const int card = CardAt(cell);
      return card >= 0 && !(locked_ & Bit(card));
    }
    case ActionType::kEnd:
      return substep_ == 0;
    case ActionType::kInvalid:
      return false;
  }
  return false;
}

std::vector<int> State::LegalActions(int player) const {
  std::array<int, kMaxActions> actions;
  const int count = LegalActions(player, actions.data());
  return std::vector<int>(actions.begin(), actions.begin() + count);
}

int State::LegalActions(int player, int* out) const {
  CHECK(IsPlayer(player));
  if (terminal_) {
    return 0;
  }
  int size = 0;
  if (player != player_) {
    out[size++] = 0;
  } else if (substep_ < 2) {
    for (int card = 0; card < NumCards(); ++card) {
      if (!((locked_ | opened_) & Bit(card))) {
        out[size++] = 1 + card;
      }
    }
    if (substep_ == 0) {
      out[size++] = EndId();
    }
  } else if (substep_ == 2) {
    std::array<bool, kMaxCells> occupied{};
    for (int card = 0; card < NumCards(); ++card) {
      occupied[positions_[card]] = true;
    }
    std::array<Bits, kMaxCells> frontier{};
    for (int card = 0; card < NumCards(); ++card) {
      const int cell = positions_[card];
      auto add = [&](int target) {
        if (!occupied[target]) {
          frontier[target] |= Bit(card);
        }
      };
      if (cell >= grid_) {
        add(cell - grid_);
      }
      if (cell + grid_ < Cells()) {
        add(cell + grid_);
      }
      if (cell % grid_ > 0) {
        add(cell - 1);
      }
      if (cell % grid_ < grid_ - 1) {
        add(cell + 1);
      }
    }
    std::array<int, kMaxCells> cells;
    int count = 0;
    for (int cell = 0; cell < Cells(); ++cell) {
      if (frontier[cell]) {
        cells[count++] = cell;
      }
    }
    for (int card = 0; card < NumCards(); ++card) {
      if (locked_ & Bit(card)) {
        continue;
      }
      // Removing a grid vertex leaves at most four components. Its new
      // position must touch each of them for the board to stay connected.
      std::array<Bits, 4> components;
      int num_components = 0;
      Bits remaining = AllCards() & ~Bit(card);
      while (remaining) {
        const Bits start = remaining & (0u - remaining);
        const Bits component = Component(start, remaining);
        components[num_components++] = component;
        remaining &= ~component;
      }
      const int base = MoveStart() + card * Cells();
      for (int i = 0; i < count; ++i) {
        const int cell = cells[i];
        const Bits neighbors = frontier[cell];
        int j = 0;
        while (j < num_components && (neighbors & components[j])) {
          ++j;
        }
        if (j == num_components) {
          out[size++] = base + cell;
        }
      }
    }
  } else {
    for (int hint = 0; hint < hints_; ++hint) {
      if (!(revealed_hints_ & Bit(hint))) {
        out[size++] = RevealStart() + hint;
      }
    }
    for (int hint = 0; hint < hints_; ++hint) {
      if (!((revealed_hints_ & ~placed_hints_) & Bit(hint))) {
        continue;
      }
      const int base = PlaceStart() + hint * Cells();
      const int start = size;
      for (int card = 0; card < NumCards(); ++card) {
        if (!(locked_ & Bit(card))) {
          out[size++] = base + positions_[card];
        }
      }
      std::sort(out + start, out + size);
    }
  }
  return size;
}

void State::LegalMask(int player, std::uint8_t* out) const {
  std::array<int, kMaxActions> actions;
  const int count = LegalActions(player, actions.data());
  std::fill_n(out, NumActions(), std::uint8_t{0});
  for (int i = 0; i < count; ++i) {
    out[actions[i]] = 1;
  }
}

int State::CountClusters() const {
  std::array<Bits, 4> groups{};
  for (int card = 0; card < NumCards(); ++card) {
    groups[deal_.colors[card]] |= Bit(card);
  }
  int count = 0;
  for (int color = 0; color < side_; ++color) {
    const Bits group = groups[color];
    const Bits start = group & (0u - group);
    count += Component(start, group) == group;
  }
  return count;
}

std::optional<StepResult> State::ApplyAction(int id) {
  if (!IsLegal(id)) {
    return std::nullopt;
  }
  const Action action = DecodeAction(id);
  StepResult result{player_, 0, 0.0f, false, false, 0};
  switch (action.type) {
    case ActionType::kObserve:
      if (!(seen_[player_] & Bit(action.index))) {
        result.dense_reward = 1.0f / NumCards();
      }
      seen_[player_] |= Bit(action.index);
      opened_ |= Bit(action.index);
      break;
    case ActionType::kMove: {
      const int cell = action.row * grid_ + action.col;
      const Bits neighbors = NeighborsAt(cell) & ~Bit(action.index);
      positions_[action.index] = cell;
      adjacency_[action.index] = neighbors;
      for (int i = 0; i < NumCards(); ++i) {
        adjacency_[i] &= ~Bit(action.index);
        if (neighbors & Bit(i)) {
          adjacency_[i] |= Bit(action.index);
        }
      }
      const int count = CountClusters();
      result.dense_reward = static_cast<float>(count - clusters_);
      clusters_ = count;
      break;
    }
    case ActionType::kRevealHint:
      revealed_hints_ |= Bit(action.index);
      break;
    case ActionType::kPlaceHint: {
      const int card = CardAt(action.row * grid_ + action.col);
      locked_ |= Bit(card);
      hint_targets_[action.index] = card;
      placed_hints_ |= Bit(action.index);
      if (deal_.hints[action.index] & Bit(deal_.colors[card])) {
        ++correct_hints_;
        result.dense_reward = 1;
      } else {
        ++incorrect_hints_;
        result.dense_reward = -1;
      }
      terminal_ = placed_hints_ == Bit(hints_) - 1;
      break;
    }
    case ActionType::kEnd:
      terminal_ = true;
      break;
    case ActionType::kSkip:
    case ActionType::kInvalid:
      break;
  }
  result.done = terminal_;
  result.success = clusters_ == side_;
  if (terminal_) {
    result.clusters_at_end = clusters_;
    if (result.success) {
      const int revealed = CountSetBits(revealed_hints_);
      result.reward = 5 * (hints_ - revealed) +
                      2 * (revealed - CountSetBits(placed_hints_)) +
                      correct_hints_ - incorrect_hints_;
    } else {
      result.dense_reward -= side_ - clusters_ + incorrect_hints_ +
                             (action.type == ActionType::kEnd);
    }
  }
  last_action_ = id;
  ++steps_;
  substep_ = (substep_ + 1) % 4;
  if (substep_ == 0) {
    player_ = (player_ + 1) % players_;
    opened_ = 0;
  }
  return result;
}

int State::ObservationSize(Encoding kind) const {
  const int nodes = NumCards() + NumHints();
  const int features = 2 * side_ + 7;
  switch (kind) {
    case Encoding::kGraphFeatures:
      return nodes * features;
    case Encoding::kGraphAdjacency:
      return nodes * nodes;
    case Encoding::kLinear:
      return NumCards() * NumCards() + nodes * features;
    case Encoding::kImage:
      return grid_ * (grid_ + 1) * features;
    case Encoding::kPositions:
      return 2 * NumCards();
    case Encoding::kGlobalFeatures:
      return grid_ * (grid_ + 1) * features;
    case Encoding::kGlobalAdjacency: {
      const int cells = grid_ * (grid_ + 1);
      return cells * cells;
    }
  }
  return 0;
}

void State::BuildFeatures(int player, std::int16_t* out) const {
  const int features = 2 * side_ + 7;
  const bool active = player == player_;
  const Bits visible =
      active ? opened_ | (past_colors_revealed_ ? seen_[player] : 0) : 0;
  for (int i = 0; i < NumCards() + NumHints(); ++i, out += features) {
    std::fill_n(out, features, std::int16_t{0});
    auto* details = out + 2 * side_;
    details[4] = active;
    details[5] = substep_;
    if (i < NumCards()) {
      if (visible & Bit(i)) {
        out[deal_.colors[i]] = 1;
      }
      details[0] = positions_[i] / grid_;
      details[1] = positions_[i] % grid_;
      details[2] = (locked_ & Bit(i)) != 0;
      if (past_colors_revealed_) {
        for (int other = 0; other < players_; ++other) {
          if (other != player && (seen_[other] & Bit(i))) {
            ++details[3];
          }
        }
      } else {
        details[3] = !active && (opened_ & Bit(i));
      }
      details[6] = i;
    } else {
      const int hint = i - NumCards();
      if (revealed_hints_ & Bit(hint)) {
        for (int color = 0; color < side_; ++color) {
          out[side_ + color] = (deal_.hints[hint] & Bit(color)) != 0;
        }
      }
      const int target = hint_targets_[hint];
      details[0] = target < 0 ? hint : positions_[target] / grid_;
      details[1] = target < 0 ? -1 : positions_[target] % grid_;
      details[2] = target >= 0;
      details[6] = -1 - hint;
    }
  }
}

void State::WriteObservation(int player, Encoding kind,
                             std::int16_t* out) const {
  CHECK(IsPlayer(player));
  const int cards = NumCards();
  const int nodes = cards + NumHints();
  const int features = 2 * side_ + 7;
  switch (kind) {
    case Encoding::kGraphFeatures:
      BuildFeatures(player, out);
      return;
    case Encoding::kGraphAdjacency:
      std::fill_n(out, nodes * nodes, std::int16_t{0});
      for (int i = 0; i < nodes; ++i) {
        out[i * nodes + i] = 1;
      }
      for (int i = 0; i < cards; ++i) {
        for (int j = 0; j < cards; ++j) {
          if (adjacency_[i] & Bit(j)) {
            out[i * nodes + j] = 1;
          }
        }
      }
      for (int hint = 0; hint < hints_; ++hint) {
        const int card = hint_targets_[hint];
        const int node = cards + hint;
        if (card >= 0) {
          out[card * nodes + node] = out[node * nodes + card] = 1;
        }
      }
      return;
    case Encoding::kLinear:
      for (int i = 0; i < cards; ++i) {
        for (int j = 0; j < cards; ++j) {
          *out++ = (adjacency_[i] & Bit(j)) != 0;
        }
      }
      BuildFeatures(player, out);
      // The JAX linear encoder combines floating-point features before
      // converting to uint8, so negative hint IDs and columns become zero.
      for (int i = 0; i < nodes * features; ++i) {
        out[i] = std::max<int>(out[i], 0);
      }
      return;
    case Encoding::kImage: {
      std::array<std::int16_t, (kMaxCards + kMaxHints) * kMaxFeatures> data;
      BuildFeatures(player, data.data());
      std::fill_n(out, ObservationSize(kind), std::int16_t{0});
      for (int i = nodes - 1; i >= 0; --i) {
        const auto* source = data.data() + i * features;
        const int row = source[2 * side_];
        const int col =
            source[2 * side_ + 1] < 0 ? grid_ : source[2 * side_ + 1];
        auto* target = out + (row * (grid_ + 1) + col) * features;
        for (int j = 0; j < features; ++j) {
          if (source[j]) {
            target[j] = source[j];
          }
        }
      }
      return;
    }
    case Encoding::kPositions:
      for (int i = 0; i < cards; ++i) {
        *out++ = positions_[i] / grid_;
        *out++ = positions_[i] % grid_;
      }
      return;
    case Encoding::kGlobalFeatures: {
      std::array<std::int16_t, (kMaxCards + kMaxHints) * kMaxFeatures> data;
      BuildFeatures(player, data.data());
      const int width = grid_ + 1;
      const int cells = grid_ * width;
      std::fill_n(out, cells * features, std::int16_t{0});
      for (int i = 0; i < nodes; ++i) {
        const auto* source = data.data() + i * features;
        int cell = source[2 * side_] * width + source[2 * side_ + 1];
        // JAX flattens positions before indexing this encoding.
        if (cell < 0) {
          cell += cells;
        }
        std::copy_n(source, features, out + cell * features);
      }
      return;
    }
    case Encoding::kGlobalAdjacency: {
      const int width = grid_ + 1;
      const int cells = grid_ * width;
      std::fill_n(out, cells * cells, std::int16_t{0});
      for (int i = 0; i < cells; ++i) {
        auto* row = out + i * cells;
        if (i >= width) {
          row[i - width] = 1;
        }
        if (i + width < cells) {
          row[i + width] = 1;
        }
        if (i % width > 0) {
          row[i - 1] = 1;
        }
        if (i % width < width - 1) {
          row[i + 1] = 1;
        }
      }
      return;
    }
  }
  CHECK(false);
}

void State::WriteActionObservation(std::int16_t* out) const {
  std::fill_n(out, ActionObservationSize(), std::int16_t{0});
  if (last_action_ < 0) {
    return;
  }
  const Action action = DecodeAction(last_action_);
  out[(substep_ + 3) % 4] = 1;
  if (action.type == ActionType::kEnd) {
    out[ActionObservationSize() - 1] = 1;
    return;
  }
  auto* card = out + 4;
  auto* position = card + NumCards();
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
    card[hint_targets_[action.index]] = 1;
  }
}

}  // namespace yokai
