// Copyright 2026 The Thud-on-OpenSpiel authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THUD_AZ_THUD_FEATURES_H_
#define THUD_AZ_THUD_FEATURES_H_

// Input planes from the rules (thud/PLAN.md, the input planes, as decided — with the user,
// 2026-10-11): facts the rules decide at once, given to the network beside the board so
// that it need not compute them (as AlphaGo's "capture size" and "liberties" planes do).
// They are computed from Thud's 6-plane observation alone (thud.h: the dwarf, troll and
// empty planes describe the whole board; the Thudstone and the cut-off corners are in
// none) — so that they can be built for any stored position, the replay buffer keeping
// only the observation, and for a turned board after symmetry augmentation. Every plane
// is kBoardSize x kBoardSize and states what would happen "if that side moved now",
// for both sides at once, whoever is to move: the network sees the mover's captures
// and the opponent's threats together, and the observation's trolls-to-move plane says
// whose turn it is. All values are 0 or positive. 50 planes:
//
// 48 MOVE PLANES, MovePlane(d, k): direction d (thud.h's order N, NE, E, SE, S, SW, W,
// NW) and distance k, 1..7 for the straight directions and 1..5 for the diagonals
// (MaxCaptureDistance(d)). Each is set at the MOVING PIECE'S square — where the
// convolutional policy head scores the move (square, d, k) — and describes that move:
//   - on a dwarf: 1 if hurling it k squares in direction d captures a troll — a line of
//     at least k dwarfs behind it (it counting), k - 1 empty squares, and a troll on
//     the k-th. A hurl lands on the first piece in its path, so a dwarf has at most
//     one nonzero distance a direction;
//   - on a troll: the number of dwarfs its move of k squares in direction d takes, over
//     8 — k = 1 a capturing step, k >= 2 a shove (a line of at least k trolls behind it,
//     an empty path, a dwarf next to the landing square). A troll may have several
//     nonzero distances a direction.
// The planes are shared by both sides: a square holds one piece, and the observation's
// dwarf and troll planes, at the same square, say which (AlphaZero separates the
// players' pieces because both players own the same kinds; in Thud the kind says
// whose). Elsewhere they are 0.
//
// WHY 7, AND 5 ON THE DIAGONALS: a capture of k squares needs 2k squares in a straight
// line — k pieces, k - 1 empty squares, and the target (a hurl) or the landing square (a
// troll's move). The board's longest straight lines (rows and columns 5, 6, 8, 9) hold 15
// squares, so k <= 7; its longest diagonals hold 10 (such as (5,0) to (14,9); the cut-off
// corners shorten every diagonal, and the Thudstone cuts the central ones), so k <= 5.
// Other pieces only take squares away. So a diagonal capture of 6 or 7 squares is
// impossible in every position, and its 8 planes (4 diagonals x 2 distances), which would
// always be zero, are left out (the user, 2026-10-11; features_test, part 5, finds room
// on the board for every other kind, direction and distance, and for none of these).
//
// 2 MAPS, at the AFFECTED squares:
//   kTrollLandsNear  1 on a dwarf or an empty square next to a square some troll could
//                    land on — a step, or a shove along an empty path with a line of
//                    trolls behind it as long as the shove — whether or not that move
//                    captures now. On a dwarf: a troll move would take it now. On an
//                    empty square: a dwarf moving there would be taken (judged on the
//                    board as it is, the moving dwarf blocking no path).
//   kHurlLands       1 on a troll or an empty square a hurl could land on (along a dwarf
//                    line's direction, within its length, up to the first piece). On a
//                    troll: a hurl would take it now. On an empty square: a troll moving
//                    there could be hurled onto.
// (Each map is one fact read on two kinds of square: "takeable" is the map on the
// pieces, "danger" the map on the empty squares; the network separates them with the
// observation's piece planes.)
//
// THE TACTICAL PLANES (2026-12-02; thud/PLAN.md #plan-new-planes — the user decided which
// facts on 2026-11-27, -29 and -30, each probed in R8's trunk first by az_feature_probe):
// 12 more planes after the 50, for a network whose input has them (62 planes from the
// rules: VPNetModel reads which from the network's input size). Facts two moves deep,
// about the dwarfs' danger, each the probe's map exactly (az_feature_probe planes_test=1)
// but read on the board alone — the quiet-turn counter and the turn limit, which can end
// the game first, ignored (the probe's maps differ only where those bind). 0 or 1:
//   kCaptureSafeLands    1 on the landing square of a troll capture on offer (the
//   kCaptureCostlyLands  trolls' captures if they moved now) after which no hurl can
//                        land on that troll at once (safe), or where every capture
//                        landing there can be hurled back at once (costly): the
//                        probe's exchange map, one-hot (the trolls choose safe
//                        attacks, 81-87% of the dwarfs' losses; no other plane tells
//                        them from costly ones).
//   LongUnsafePlane(d)   8 planes, one a direction (thud.h's order): 1 on a dwarf whose
//                        longest quiet move in direction d, of kLongMove squares or
//                        more, lands where a troll capture takes it at once — at the
//                        dwarf's square, where the policy head scores the move. The
//                        probe's long-move map, its unsafe value alone: where the move
//                        is legal, 0 says safe, and the policy weighs legal moves only.
//   kThreatNext          1 on a dwarf no troll capture takes now that some quiet troll
//                        step (a step capturing nothing) leaves to a capture on offer.
//   kForkNext            1 on such a dwarf when the step newly threatens two or more
//                        dwarfs that no one capture takes together (a fork).

#include <algorithm>
#include <array>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/games/thud/thud.h"

namespace open_spiel {
namespace thud_az {

// The longest capture in direction d (see WHY 7, AND 5 ON THE DIAGONALS above): 7 for N,
// E, S, W (thud.h's even directions), 5 for the diagonals.
inline constexpr int kMaxCaptureDistance = 7;
inline constexpr int kMaxDiagonalCaptureDistance = 5;
constexpr int MaxCaptureDistance(int d) {
  return d % 2 == 0 ? kMaxCaptureDistance : kMaxDiagonalCaptureDistance;
}
inline constexpr int kNumMovePlanes = 4 * kMaxCaptureDistance +
                                      4 * kMaxDiagonalCaptureDistance;  // 48
// The move plane of direction d and distance k (1..MaxCaptureDistance(d)): the planes of
// N, NE, E, SE, S, SW, W, NW in turn, each direction's distances in order.
constexpr int MovePlane(int d, int k) {
  return (d / 2) * (kMaxCaptureDistance + kMaxDiagonalCaptureDistance) +
         (d % 2) * kMaxCaptureDistance + (k - 1);
}
// The direction and distance of move plane p (0..kNumMovePlanes - 1).
struct PlaneMove {
  int d, k;
};
constexpr PlaneMove MoveOfPlane(int p) {
  const int pair = p / (kMaxCaptureDistance + kMaxDiagonalCaptureDistance);
  const int rest = p % (kMaxCaptureDistance + kMaxDiagonalCaptureDistance);
  return rest < kMaxCaptureDistance ? PlaneMove{2 * pair, rest + 1}
                                    : PlaneMove{2 * pair + 1, rest - kMaxCaptureDistance + 1};
}
inline constexpr int kTrollLandsNear = kNumMovePlanes;        // 48
inline constexpr int kHurlLands = kNumMovePlanes + 1;         // 49
inline constexpr int kNumFeaturePlanes = kNumMovePlanes + 2;  // 50
// The tactical planes, after the 50 (see THE TACTICAL PLANES above).
inline constexpr int kCaptureSafeLands = kNumFeaturePlanes;        // 50
inline constexpr int kCaptureCostlyLands = kNumFeaturePlanes + 1;  // 51
constexpr int LongUnsafePlane(int d) { return kNumFeaturePlanes + 2 + d; }  // 52-59
inline constexpr int kThreatNext = kNumFeaturePlanes + 10;  // 60
inline constexpr int kForkNext = kNumFeaturePlanes + 11;    // 61
inline constexpr int kNumTacticalPlanes = 12;
inline constexpr int kNumFeaturePlanesWithTactics = kNumFeaturePlanes + kNumTacticalPlanes;
// A long move: a dwarf's quiet move of this many squares or more (as az_feature_probe's, from
// the dwarfs' losses, thud/PLAN.md #plan-new-planes, step (a): 2.2-2.7x more often taken).
inline constexpr int kLongMove = 5;

namespace features_internal {

enum class Square { kBlocked, kEmpty, kDwarf, kTroll };

class Board {
 public:
  explicit Board(absl::Span<const float> observation) {
    constexpr int n = thud::kBoardSize;
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        auto at = [&](int plane) { return observation[(plane * n + r) * n + c] > 0.5f; };
        squares_[r * n + c] = at(thud::kDwarfPlane)   ? Square::kDwarf
                              : at(thud::kTrollPlane) ? Square::kTroll
                              : at(thud::kEmptyPlane) ? Square::kEmpty
                                                      : Square::kBlocked;
      }
    }
  }
  Square At(int r, int c) const {
    if (r < 0 || c < 0 || r >= thud::kBoardSize || c >= thud::kBoardSize) {
      return Square::kBlocked;
    }
    return squares_[r * thud::kBoardSize + c];
  }
  // A square on the board (not blocked) set to `piece` (the tactical planes' moves).
  void Set(int r, int c, Square piece) { squares_[r * thud::kBoardSize + c] = piece; }
  // The unbroken line of pieces like the one at (r, c), from it in direction d,
  // counting it.
  int Line(int r, int c, int d) const {
    const Square kind = At(r, c);
    int n = 0;
    while (At(r, c) == kind) {
      ++n;
      r += thud::kRowStep[d];
      c += thud::kColStep[d];
    }
    return n;
  }

 private:
  std::array<Square, thud::kBoardSize * thud::kBoardSize> squares_;
};

// The tactical planes' moves on a Board (see THE TACTICAL PLANES), as thud.cc makes them.
// A square is row * kBoardSize + col.
inline int SquareOf(int r, int c) { return r * thud::kBoardSize + c; }

// The dwarfs next to (r, c), appended to `out` (squares); returns how many.
inline int DwarfsNextTo(const Board& b, int r, int c, std::vector<int>* out) {
  int n = 0;
  for (int e = 0; e < thud::kNumDirections; ++e) {
    const int nr = r + thud::kRowStep[e], nc = c + thud::kColStep[e];
    if (b.At(nr, nc) == Square::kDwarf) {
      if (out != nullptr) out->push_back(SquareOf(nr, nc));
      ++n;
    }
  }
  return n;
}

// A troll capture on offer: the troll's square, its landing square, and the dwarfs it takes
// (every dwarf next to the landing square), stored in a shared list from `first`, `count`.
struct TrollCapture {
  int from, to, first, count;
};

// The troll captures on offer if the trolls moved now (thud.cc's AddTrollMoves, the moves
// that capture): a step onto an empty square next to a dwarf, and a shove of 2 up to the
// troll's line's length over and onto empty squares, landing next to a dwarf. Their taken
// dwarfs go to `taken`.
// The captures of the troll at (r, c), appended.
inline void TrollCapturesOf(const Board& b, int r, int c, std::vector<TrollCapture>* captures,
                            std::vector<int>* taken) {
  for (int d = 0; d < thud::kNumDirections; ++d) {
    const int behind = (d + thud::kNumDirections / 2) % thud::kNumDirections;
    const int line = b.Line(r, c, behind);
    for (int k = 1; k <= line; ++k) {
      const int tr = r + k * thud::kRowStep[d], tc = c + k * thud::kColStep[d];
      if (b.At(tr, tc) != Square::kEmpty) break;
      const int first = static_cast<int>(taken->size());
      const int count = DwarfsNextTo(b, tr, tc, taken);
      if (count > 0) captures->push_back({SquareOf(r, c), SquareOf(tr, tc), first, count});
    }
  }
}
inline void TrollCaptures(const Board& b, std::vector<TrollCapture>* captures,
                          std::vector<int>* taken) {
  captures->clear();
  taken->clear();
  constexpr int n = thud::kBoardSize;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      if (b.At(r, c) == Square::kTroll) TrollCapturesOf(b, r, c, captures, taken);
    }
  }
}

// Whether squares a and b share a row, a column or a diagonal.
inline bool InLine(int a, int b) {
  constexpr int n = thud::kBoardSize;
  const int ar = a / n, ac = a % n, br = b / n, bc = b % n;
  return ar == br || ac == bc || ar - ac == br - bc || ar + ac == br + bc;
}

// Whether a troll could land on the empty square (r, c) if the trolls moved now: a troll next
// to it (a step), or one along a line through it, beyond an empty path of k - 1 squares, with a
// line of at least k trolls behind it (a shove of k).
inline bool TrollCanLand(const Board& b, int r, int c) {
  for (int e = 0; e < thud::kNumDirections; ++e) {
    const int dr = thud::kRowStep[e], dc = thud::kColStep[e];
    int k = 1;
    while (b.At(r + k * dr, c + k * dc) == Square::kEmpty) ++k;
    if (b.At(r + k * dr, c + k * dc) != Square::kTroll) continue;
    if (k == 1 || b.Line(r + k * dr, c + k * dc, e) >= k) return true;
  }
  return false;
}

// Whether a hurl could land on (r, c) if the dwarfs moved now (thud.cc's DwarfsCanHurlOnto):
// along each line from it, the empty path to the first piece; a dwarf there at distance k
// hurls onto (r, c) if its line behind it, away from (r, c), holds at least k dwarfs.
inline bool HurlOnto(const Board& b, int r, int c) {
  for (int e = 0; e < thud::kNumDirections; ++e) {
    const int dr = thud::kRowStep[e], dc = thud::kColStep[e];
    int k = 1;
    while (b.At(r + k * dr, c + k * dc) == Square::kEmpty) ++k;
    if (b.At(r + k * dr, c + k * dc) == Square::kDwarf &&
        b.Line(r + k * dr, c + k * dc, e) >= k) {
      return true;
    }
  }
  return false;
}

}  // namespace features_internal

namespace features_internal {

// The tactical planes in three parts (see THE TACTICAL PLANES), each written through `at`; the
// captures on offer and the dwarfs they take (`takeable`) shared.
struct OnOffer {
  std::vector<TrollCapture> captures;
  std::vector<int> taken;
  std::array<bool, thud::kBoardSize * thud::kBoardSize> takeable{};
};
inline void FindOnOffer(const Board& board, OnOffer* on_offer) {
  TrollCaptures(board, &on_offer->captures, &on_offer->taken);
  on_offer->takeable.fill(false);
  for (int square : on_offer->taken) on_offer->takeable[square] = true;
}

template <typename At>
void ExchangePlanes(const Board& board, const OnOffer& on_offer, At&& at) {
  constexpr int n = thud::kBoardSize;
  const std::vector<int>& taken = on_offer.taken;
  // The exchange map: per landing square -1 (none), 1 (every capture landing there costly), 0.
  std::array<int, n * n> exchange;
  exchange.fill(-1);
  for (const TrollCapture& capture : on_offer.captures) {
    Board after = board;
    after.Set(capture.from / n, capture.from % n, Square::kEmpty);
    after.Set(capture.to / n, capture.to % n, Square::kTroll);
    for (int i = capture.first; i < capture.first + capture.count; ++i) {
      after.Set(taken[i] / n, taken[i] % n, Square::kEmpty);
    }
    const int costly = HurlOnto(after, capture.to / n, capture.to % n) ? 1 : 0;
    int& e = exchange[capture.to];
    e = e == -1 ? costly : (e & costly);
  }
  for (int square = 0; square < n * n; ++square) {
    if (exchange[square] == 0) at(kCaptureSafeLands, square / n, square % n) = 1;
    if (exchange[square] == 1) at(kCaptureCostlyLands, square / n, square % n) = 1;
  }
}

template <typename At>
void LongMovePlanes(const Board& board, At&& at) {
  constexpr int n = thud::kBoardSize;
  // The long moves: each dwarf's longest quiet move a direction, if kLongMove or more, made,
  // and whether a troll could then land next to its landing square (a capture takes every
  // dwarf next to where it lands).
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      if (board.At(r, c) != Square::kDwarf) continue;
      for (int d = 0; d < thud::kNumDirections; ++d) {
        const int dr = thud::kRowStep[d], dc = thud::kColStep[d];
        int k = 0;
        while (board.At(r + (k + 1) * dr, c + (k + 1) * dc) == Square::kEmpty) ++k;
        if (k < kLongMove) continue;
        const int lr = r + k * dr, lc = c + k * dc;
        Board after = board;
        after.Set(r, c, Square::kEmpty);
        after.Set(lr, lc, Square::kDwarf);
        bool unsafe = false;
        for (int e = 0; e < thud::kNumDirections && !unsafe; ++e) {
          const int nr = lr + thud::kRowStep[e], nc = lc + thud::kColStep[e];
          unsafe = after.At(nr, nc) == Square::kEmpty && TrollCanLand(after, nr, nc);
        }
        if (unsafe) at(LongUnsafePlane(d), r, c) = 1;
      }
    }
  }
}

template <typename At>
void ThreatPlanes(const Board& board, const OnOffer& on_offer, At&& at) {
  constexpr int n = thud::kBoardSize;
  const std::array<bool, n * n>& takeable = on_offer.takeable;
  thread_local std::vector<TrollCapture> again;
  thread_local std::vector<int> taken_again, fresh;
  // Threats a move ahead: each quiet troll step made, the captures then on offer, the dwarfs
  // they take that none takes now. Only a troll in line with the step's two squares can have
  // other captures after it (a troll's captures depend on its lines alone, and on the dwarfs,
  // which a troll step leaves as they are), and the others' take dwarfs taken now, which are
  // never new: so only those trolls' captures are found (exact; az_feature_probe planes_test).
  thread_local std::vector<int> trolls;
  trolls.clear();
  for (int square = 0; square < n * n; ++square) {
    if (board.At(square / n, square % n) == Square::kTroll) trolls.push_back(square);
  }
  std::array<bool, n * n> fresh_mark{};
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      if (board.At(r, c) != Square::kTroll) continue;
      for (int d = 0; d < thud::kNumDirections; ++d) {
        const int tr = r + thud::kRowStep[d], tc = c + thud::kColStep[d];
        if (board.At(tr, tc) != Square::kEmpty) continue;
        Board after = board;
        after.Set(r, c, Square::kEmpty);
        after.Set(tr, tc, Square::kTroll);
        again.clear();
        taken_again.clear();
        const int from = SquareOf(r, c), to = SquareOf(tr, tc);
        for (int troll : trolls) {
          const int at_square = troll == from ? to : troll;
          if (troll == from || InLine(troll, from) || InLine(troll, to)) {
            TrollCapturesOf(after, at_square / n, at_square % n, &again, &taken_again);
          }
        }
        fresh.clear();
        for (int square : taken_again) {
          if (takeable[square] || fresh_mark[square]) continue;
          fresh_mark[square] = true;
          fresh.push_back(square);
        }
        for (int square : fresh) at(kThreatNext, square / n, square % n) = 1;
        if (fresh.size() >= 2) {
          bool one = false;  // One capture takes every dwarf the step newly threatens.
          for (const TrollCapture& capture : again) {
            int covered = 0;
            for (int i = capture.first; i < capture.first + capture.count; ++i) {
              covered += fresh_mark[taken_again[i]];
            }
            if (covered == static_cast<int>(fresh.size())) one = true;
          }
          if (!one) {
            for (int square : fresh) at(kForkNext, square / n, square % n) = 1;
          }
        }
        for (int square : fresh) fresh_mark[square] = false;
      }
    }
  }
}

}  // namespace features_internal

// The tactical planes of `board` (see THE TACTICAL PLANES), written through `at`.
template <typename At>
void TacticalPlanes(const features_internal::Board& board, At&& at) {
  thread_local features_internal::OnOffer on_offer;
  features_internal::FindOnOffer(board, &on_offer);
  features_internal::ExchangePlanes(board, on_offer, at);
  features_internal::LongMovePlanes(board, at);
  features_internal::ThreatPlanes(board, on_offer, at);
}

// The kNumFeaturePlanes planes of `observation` (thud::kNumObservationPlanes planes of
// kBoardSize x kBoardSize), each kBoardSize x kBoardSize, row by row, appended to
// `out` (plane-major, as the observation); with `tactics`, the kNumTacticalPlanes after them
// (2026-12-02: kNumFeaturePlanesWithTactics in all).
inline void AppendFeaturePlanes(absl::Span<const float> observation,
                                std::vector<float>* out, bool tactics = false) {
  using features_internal::Board;
  using features_internal::Square;
  constexpr int n = thud::kBoardSize;
  const Board board(observation);
  const size_t base = out->size();
  out->resize(base + (tactics ? kNumFeaturePlanesWithTactics : kNumFeaturePlanes) * n * n,
              0.0f);
  auto at = [&](int plane, int r, int c) -> float& {
    return (*out)[base + (plane * n + r) * n + c];
  };
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      const Square piece = board.At(r, c);
      if (piece != Square::kDwarf && piece != Square::kTroll) continue;
      for (int d = 0; d < thud::kNumDirections; ++d) {
        const int dr = thud::kRowStep[d], dc = thud::kColStep[d];
        const int behind = (d + thud::kNumDirections / 2) % thud::kNumDirections;
        const int line = board.Line(r, c, behind);
        // The board allows nothing longer (see WHY 7, AND 5 ON THE DIAGONALS).
        const int longest = MaxCaptureDistance(d);
        if (piece == Square::kDwarf) {
          // A hurl lands on the first piece in its path, within the line's length.
          for (int k = 1; k <= std::min(line, longest); ++k) {
            const int tr = r + k * dr, tc = c + k * dc;
            const Square target = board.At(tr, tc);
            if (target == Square::kEmpty) {
              at(kHurlLands, tr, tc) = 1;
              continue;
            }
            if (target == Square::kTroll) {
              at(MovePlane(d, k), r, c) = 1;
              at(kHurlLands, tr, tc) = 1;
            }
            break;
          }
        } else {
          // A step, then shoves of 2 up to the line's length, along an empty path.
          for (int k = 1; k <= std::min(std::max(1, line), longest); ++k) {
            const int tr = r + k * dr, tc = c + k * dc;
            if (board.At(tr, tc) != Square::kEmpty) break;
            int taken = 0;
            for (int e = 0; e < thud::kNumDirections; ++e) {
              const int nr = tr + thud::kRowStep[e], nc = tc + thud::kColStep[e];
              const Square next = board.At(nr, nc);
              if (next == Square::kDwarf) ++taken;
              if (next == Square::kDwarf || next == Square::kEmpty) {
                at(kTrollLandsNear, nr, nc) = 1;
              }
            }
            if (taken > 0) at(MovePlane(d, k), r, c) = static_cast<float>(taken) / 8;
          }
        }
      }
    }
  }
  if (tactics) TacticalPlanes(board, at);
}

}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_THUD_FEATURES_H_
