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

#ifndef OPEN_SPIEL_GAMES_THUD_THUD_H_
#define OPEN_SPIEL_GAMES_THUD_THUD_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/optional.h"
#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

// Thud: an asymmetric two-player battle between 32 dwarfs and 8 trolls on an
// octagonal board, with an immovable stone in the centre.
//
// Summary (the precise ruleset this implements, including the readings chosen
// where published rules are ambiguous, is thud/THUD_RULES.md in this fork):
//   - Dwarfs (player 0) move first. A dwarf slides any distance in a straight
//     line, or, as the front piece of a straight line of dwarfs, is thrown up
//     to that many squares to land on, and capture, a troll ("hurl").
//   - A troll steps one square, or, as the end piece of a straight line of
//     trolls, is pushed two up to that many squares ("shove"). A troll that
//     lands next to dwarfs captures all of them; after a one-square step it
//     may instead capture none. A shove must capture.
//   - The battle ends when the side to move has no move, or after a number of
//     turns without a capture, or after a total number of turns. Each dwarf is
//     worth 1 and each troll 4; the return is the margin divided by 32.
//
// Parameters:
//   "max_turns_without_capture"  int  consecutive turns without any capture
//                                     that end the battle (default 200)
//   "max_turns"                  int  turns that end the battle (default 800)
//
// Positions as text, written by ToString() and read by PositionFromText() and
// ThudGame::NewInitialState(const std::string&): fifteen rows of fifteen
// characters, row 0 (north) first, then a status line:
//
//   '-' not part of the board (a cut-off corner)   '.' empty square
//   'd' dwarf   'T' troll   'O' the Thudstone (always at row 7, column 7)
//
//   to_move=dwarfs turns=0 turns_without_capture=0
//
// The cut-off corners are '-' rather than '#' because OpenSpiel's saved-game
// files treat a line starting with '#' as a comment (see Serialize() below).
//
// When reading, the status line and each of its fields are optional (the
// defaults are those shown), the fields may come in any order, and blank lines
// and spaces around a row are ignored. Reading fails on malformed text (a row
// of the wrong length, the wrong number of rows, an unknown character, an
// unknown status field or value, a negative count) and on impossible
// positions: '-' anywhere but exactly the cut-off corners, anything but the
// Thudstone at row 7, column 7, a second Thudstone, or more than 32 dwarfs or
// 8 trolls. PositionFromText() then returns nullopt, and NewInitialState()
// stops with a fatal error, as chess does for an invalid FEN.
//
// Saved games (Serialize()): the actions played, one per line, as OpenSpiel
// saves by default. A game that started from a position other than the opening
// first saves that position, in the text format above, and then its actions,
// much as chess saves its starting FEN; DeserializeState() tells the two
// apart by the first character.
//
// Actions as text (ActionToString), squares written (row,col), with a trailing
// "x" for a move that captures:
//   "(r,c)-(r,c)"   a dwarf move, or a troll step that captures nothing
//   "(r,c)-(r,c)x"  a hurl, which captures the troll on the landing square; a
//                   troll step that captures all adjacent dwarfs; or a shove

namespace open_spiel {
namespace thud {

// Players.
inline constexpr int kNumPlayers = 2;
inline constexpr Player kDwarfPlayer = 0;
inline constexpr Player kTrollPlayer = 1;

// Board geometry: a 15x15 grid minus a 15-square triangle at each corner.
inline constexpr int kBoardSize = 15;
inline constexpr int kNumSquares = 165;  // Includes the Thudstone's square.
inline constexpr int kThudstoneRow = 7;
inline constexpr int kThudstoneCol = 7;

// The eight directions, in the order used by the action encoding.
enum Direction : int {
  kNorth = 0,
  kNorthEast,
  kEast,
  kSouthEast,
  kSouth,
  kSouthWest,
  kWest,
  kNorthWest,
};
inline constexpr int kNumDirections = 8;
inline constexpr std::array<int, kNumDirections> kRowStep = {-1, -1, 0, 1,
                                                             1,  1,  0, -1};
inline constexpr std::array<int, kNumDirections> kColStep = {0, 1,  1,  1,
                                                             0, -1, -1, -1};

// Action encoding (THUD_RULES.md section 8).
inline constexpr int kMaxDistance = 14;
inline constexpr int kNumLineActions =
    kNumSquares * kNumDirections * kMaxDistance;  // 18,480
inline constexpr int kNumCaptureStepActions =
    kNumSquares * kNumDirections;  // 1,320
inline constexpr int kNumDistinctActions =
    kNumLineActions + kNumCaptureStepActions;  // 19,800

// Material and scoring.
inline constexpr int kNumDwarfs = 32;
inline constexpr int kNumTrolls = 8;
inline constexpr int kDwarfValue = 1;
inline constexpr int kTrollValue = 4;
inline constexpr int kMaxMargin = 32;

// Default end-of-battle limits (THUD_RULES.md section 6).
inline constexpr int kDefaultMaxTurnsWithoutCapture = 200;
inline constexpr int kDefaultMaxTurns = 800;

// Observation tensor: kNumObservationPlanes planes of kBoardSize x kBoardSize,
// the same for both players. Planes 0-2 describe each square:
//
//   dwarf  troll  empty
//     1      0      0    a dwarf
//     0      1      0    a troll
//     0      0      1    an empty square, which a piece could move to
//     0      0      0    a hole, which no piece can ever enter: one of the
//                        cut-off corners, or the Thudstone's square
//
// So the empty plane is what tells a square a piece could move to from a hole;
// without it, the two would look the same. (By the rules the Thudstone is just
// a hole, so it needs no plane of its own.) Planes 3-5 hold one value repeated
// over the whole plane.
inline constexpr int kDwarfPlane = 0;
inline constexpr int kTrollPlane = 1;
inline constexpr int kEmptyPlane = 2;
// 1 if the trolls are to move; after the battle has ended, if they would have
// moved next.
inline constexpr int kTrollsToMovePlane = 3;
inline constexpr int kNoCaptureCountPlane =
    4;  // turns_without_capture / max_turns_without_capture.
inline constexpr int kTurnCountPlane = 5;  // turns / max_turns.
inline constexpr int kNumObservationPlanes = 6;

// What occupies a square of the board. kOffBoard marks the cells of the
// implementation's padded grid that are not squares (its border and the
// cut-off corners), so that walking a line stops there; CellAt() never returns
// it, and a Position never contains it.
enum class Cell : std::int8_t { kEmpty, kDwarf, kTroll, kThudstone, kOffBoard };

// A square as (row, column) on the 15x15 grid; row 0 is north.
struct Coord {
  int row;
  int col;
};

// True for the 165 squares of the octagonal board.
bool IsOnBoard(int row, int col);

// The squares of the board are numbered 0..164 in row-major order.
int SquareIndex(int row, int col);  // Requires IsOnBoard(row, col).
Coord SquareCoord(int square);      // Requires 0 <= square < kNumSquares.

// An action split into its parts (THUD_RULES.md section 8).
struct DecodedAction {
  int square;          // The moving piece's square, 0..164.
  int direction;       // A Direction.
  int distance;        // 1..kMaxDistance; always 1 for a capture step.
  bool capture_step;   // True for a troll step that captures all.
};

Action EncodeLineAction(int square, int direction, int distance);
Action EncodeCaptureStepAction(int square, int direction);
DecodedAction DecodeAction(Action action);

// A policy laid out as planes over the board, for a convolutional network head:
// one plane of kBoardSize x kBoardSize per kind of move. A line move from a square
// in direction d over distance k is on plane d * kMaxDistance + k - 1; a capture
// step in direction d on plane kNumDirections * kMaxDistance + d; both at the
// moving piece's square. Every action has its own entry, on a board square; the
// cells of the cut-off corners are never used (165 squares x 120 planes = 19,800).
inline constexpr int kNumPolicyPlanes =
    kNumDirections * kMaxDistance + kNumDirections;  // 120
// The entry of `action`: (plane * kBoardSize + row) * kBoardSize + col.
int PolicyPlaneIndex(Action action);

// The board's symmetries: the quarter turns and the mirror images keep the
// octagon and the Thudstone in place. There are 8, not the 16 of a regular
// octagon: Thud's edges alternate between 5 and 4 squares, and a turn by 45
// degrees would not take squares to squares. Symmetry 0 is the identity.
inline constexpr int kNumSymmetries = 8;
// The square as it looks after `symmetry`.
Coord SymmetricCoord(Coord coord, int symmetry);
// The direction as it looks after `symmetry`.
int SymmetricDirection(int direction, int symmetry);
// The action as it looks after `symmetry`: the same move in the transformed
// position. A permutation of the actions for every symmetry.
Action SymmetricAction(Action action, int symmetry);
// An observation tensor (ObservationTensor()'s layout) as it looks after
// `symmetry`: each plane transformed like the board.
std::vector<float> SymmetricObservation(absl::Span<const float> observation,
                                        int symmetry);

// A position: what the text format at the top of this file describes.
struct Position {
  std::array<Cell, kNumSquares> board{};  // Indexed by SquareIndex().
  Player to_move = kDwarfPlayer;
  int turns_played = 0;
  int turns_without_capture = 0;
};

// Reads a position written in the text format at the top of this file.
// Returns nullopt, after printing the reason to std::cerr, if the text is
// malformed or the position impossible.
absl::optional<Position> PositionFromText(const std::string& text);

// State of a battle.
class ThudState : public State {
 public:
  // The starting position.
  explicit ThudState(std::shared_ptr<const Game> game);
  // Any position, such as one read by PositionFromText().
  ThudState(std::shared_ptr<const Game> game, const Position& position);

  ThudState(const ThudState&) = default;
  ThudState& operator=(const ThudState&) = default;

  Player CurrentPlayer() const override;
  std::string ActionToString(Player player, Action action_id) const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  std::vector<double> Returns() const override;
  // The actions played so far (HistoryString()): both players see every move.
  std::string InformationStateString(Player player) const override;
  std::string ObservationString(Player player) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;
  std::unique_ptr<State> Clone() const override;
  std::vector<Action> LegalActions() const override;
  // Takes back the last move, which must be `action` by `player`, restoring everything
  // it changed (for searches that make and unmake moves in place).
  void UndoAction(Player player, Action action) override;
  // See "Saved games" at the top of this file.
  std::string Serialize() const override;

  // What occupies (row, col). Requires IsOnBoard(row, col).
  Cell CellAt(int row, int col) const;
  // Turns played so far, and consecutive turns since the last capture.
  int TurnsPlayed() const { return turns_played_; }
  int TurnsWithoutCapture() const { return turns_without_capture_; }
  // The pieces on the board, kept up to date as moves are made: material without a
  // scan of the board.
  int NumDwarfs() const { return num_dwarfs_; }
  int NumTrolls() const { return num_trolls_; }
  // How many pieces the legal `action` would capture, without applying it: the troll a
  // hurl lands on (1), or the dwarfs next to a troll's landing square after a capture
  // step or a shove; 0 for every other move.
  int Captures(Action action) const;
  // The most pieces one move can capture for the side to move — the largest Captures()
  // over LegalActions() — found without generating the moves; 0 in a battle that is over.
  int BestCapture() const;
  // The same for `player` on the board as it is, as if it were that side's turn: for the
  // side to move BestCapture(); for the other side the threats against the side to move
  // (the teacher's threat term). 0 in a battle that is over.
  int BestCaptureFor(Player player) const;
  // The side to move's capturing moves — hurls, capture steps, shoves — in LegalActions()
  // order, without generating the others; empty in a battle that is over.
  std::vector<Action> CaptureActions() const;
  // LegalActions() and CaptureActions() into `actions` (cleared first), the same moves in the
  // same order — for a search that keeps a buffer a depth instead of a new vector a node
  // (2026-11-27; MaterialSearch).
  void LegalActionsInto(std::vector<Action>* actions) const;
  void CaptureActionsInto(std::vector<Action>* actions) const;
  // Whether `action` is legal here: its piece the side to move's, and the action among that
  // piece's moves as the game's own generator lists them (a search's table move or killer,
  // checked without listing every move).
  bool IsLegalAction(Action action) const;
  // Whether a dwarf could hurl onto `square` (0..kNumSquares) on the board as it is, whoever is
  // to move — a troll standing there being one a hurl takes (a search's capture order, 2026-11-27).
  bool DwarfsCanHurlOnto(int square) const;
  // Whether the side to move has a move that captures nothing (a dwarf moving to an empty
  // square, a troll stepping without capturing); false in a battle that is over.
  bool HasQuietMove() const;
  // How many of `player`'s pieces have at least `min_empty` empty squares next to them,
  // counted up to `cap` (the search stops there); on the board as it is, whoever is to move,
  // 0 in a battle that is over. A piece with an empty square next to it has a quiet move
  // (MaterialSearch's bound one ply above its frontier uses this to know the opponent keeps
  // one after any move).
  int PiecesWithEmptyNeighbors(Player player, int min_empty, int cap) const;
  // A 64-bit Zobrist hash of the board and the side to move — the counters left out —
  // kept up to date as moves are made and taken back (for a search's transposition
  // table). The same position gives the same hash in every run, however it was reached.
  uint64_t BoardHash() const { return hash_; }
  // The same, computed from the board (for tests).
  uint64_t BoardHashFromScratch() const;
  // Whether the sets of squares kept for each side's pieces equal the board (for tests).
  bool PieceSetsMatchBoard() const;

 protected:
  void DoApplyAction(Action action) override;

 private:
  // Sets the board, the side to move and the counters from `position`.
  void SetPosition(const Position& position);
  // The current position, for ToString().
  Position GetPosition() const;

  // Move generation. `cell` is the piece's cell in grid_, `square` its square
  // number for the actions. Each adds the piece's line actions to `actions`
  // in increasing order; a troll's capture steps go to `capture_steps`.
  void AddDwarfMoves(int square, int cell, std::vector<Action>* actions) const;
  void AddTrollMoves(int square, int cell, std::vector<Action>* actions,
                     std::vector<Action>* capture_steps) const;
  // The number of pieces like the one on `cell` in the unbroken line that
  // starts at `cell` and runs by `step`, counting the piece itself.
  int LineLength(int cell, int step) const;
  // The number of dwarfs on the cells next to `cell`.
  int DwarfsNextTo(int cell) const;
  // Whether the side to move has a legal move, decided without generating
  // moves: a dwarf can move while it has an empty or troll neighbour (a move,
  // or a one-square hurl), a troll while it has an empty neighbour.
  bool SideToMoveCanMove() const;
  // Whether the battle is over (THUD_RULES.md section 6); kept in terminal_.
  bool BattleOver() const;

  // The 15x15 grid inside a one-cell border: kGridSize x kGridSize cells, row
  // by row. The border and the cut-off corners hold Cell::kOffBoard, so a line
  // walked by a fixed step per direction stops at the first cell that is not
  // empty, whatever is in the way.
  static constexpr int kGridSize = kBoardSize + 2;
  std::array<Cell, kGridSize * kGridSize> grid_;
  Player to_move_ = kDwarfPlayer;
  int turns_played_ = 0;
  int turns_without_capture_ = 0;
  int num_dwarfs_ = 0;
  int num_trolls_ = 0;
  bool terminal_ = false;  // BattleOver(), updated whenever the board changes.
  uint64_t hash_ = 0;      // BoardHash().
  // Each side's pieces as a set of square numbers, a bit each in three words (2026-10-27, a
  // speed-up: the moves, BestCapture and the end of the battle walk these instead of all 165
  // squares; set bits in increasing order are the squares in their order, so the moves come
  // out in the same order), kept equal to the board by every change to it.
  std::array<uint64_t, 3> dwarf_squares_{};
  std::array<uint64_t, 3> troll_squares_{};
  // What each move in the history took off the board and what it changed that cannot be
  // worked out again, for UndoAction: one record a move.
  struct Undo {
    uint8_t dwarfs_taken;       // A bit per kGridStep direction, around the landing cell.
    bool troll_taken;           // By a hurl, on the landing cell.
    bool terminal;              // terminal_ before the move.
    int turns_without_capture;  // Before the move.
    uint64_t hash;              // hash_ before the move.
  };
  std::vector<Undo> undo_;
  int max_turns_without_capture_;
  int max_turns_;
  // Where the game started, if not from the opening; Serialize() saves it.
  absl::optional<Position> start_;
};

// Game object.
class ThudGame : public Game {
 public:
  explicit ThudGame(const GameParameters& params);

  int NumDistinctActions() const override { return kNumDistinctActions; }
  using Game::NewInitialState;
  std::unique_ptr<State> NewInitialState() const override;
  // A position read from text by PositionFromText(); stops with a fatal error
  // if the text is malformed or the position impossible, as chess does for an
  // invalid FEN.
  std::unique_ptr<State> NewInitialState(
      const std::string& diagram) const override;
  int NumPlayers() const override { return kNumPlayers; }
  double MinUtility() const override { return -1; }
  absl::optional<double> UtilitySum() const override { return 0; }
  double MaxUtility() const override { return 1; }
  std::vector<int> ObservationTensorShape() const override {
    return {kNumObservationPlanes, kBoardSize, kBoardSize};
  }
  // Every turn is exactly one action, so the turn limit bounds the game.
  int MaxGameLength() const override { return max_turns_; }
  // See "Saved games" at the top of this file.
  std::unique_ptr<State> DeserializeState(
      const std::string& str) const override;

  int max_turns_without_capture() const { return max_turns_without_capture_; }
  int max_turns() const { return max_turns_; }

 private:
  const int max_turns_without_capture_;
  const int max_turns_;
};

}  // namespace thud
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_THUD_THUD_H_
