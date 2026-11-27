// Copyright 2021 DeepMind Technologies Limited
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

// Changed by the Thud-on-OpenSpiel authors, 2026: copied from
// open_spiel/algorithms/alpha_zero_torch/alpha_zero.h at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#ifndef THUD_AZ_ALPHA_ZERO_H_
#define THUD_AZ_ALPHA_ZERO_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/utils/circular_buffer.h"
#include "open_spiel/utils/file.h"
#include "open_spiel/utils/json.h"
#include "open_spiel/utils/logger.h"
#include "open_spiel/utils/thread.h"
#include "open_spiel/utils/threaded_queue.h"
#include "thud/az/alphabeta_player.h"
#include "thud/az/mcts.h"
#include "thud/az/network_observation.h"

namespace open_spiel {
namespace thud_az {
namespace torch_az {

struct AlphaZeroConfig {
  std::string game;
  std::string path;
  std::string graph_def;
  std::string nn_model;
  int nn_width;
  int nn_depth;
  std::string devices;

  bool explicit_learning;
  double learning_rate;
  double weight_decay;
  int train_batch_size;
  int inference_batch_size;
  int inference_threads;
  int inference_cache;
  int replay_buffer_size;
  int replay_buffer_reuse;
  // Added: the batches each learning step trains on; 0 is upstream's one pass over the
  // buffer (its size / train_batch_size). Separates how much the network remembers
  // (the buffer) from how much it trains per step (thud/PLAN.md Phase 6, Step 2).
  int learner_batches;
  // Added: train on each sampled position turned or mirrored by a random one of
  // Thud's 8 board symmetries (SymmetricTrainInputs in thud/az/vpnet.h), as AlphaGo
  // Zero did with Go's; false is upstream's behaviour.
  bool symmetry_augmentation;
  // Added: KataGo's forced playouts and policy target pruning in self-play
  // (arXiv 1902.10565, section 3.2; PrunedRootVisits in thud/az/mcts.h), so that
  // the policy target is what the search concluded rather than where root noise
  // sent it; false is upstream's behaviour.
  bool policy_target_pruning;
  // Added: a growing buffer (thud/PLAN.md, runs G and G'): the learner samples only
  // the newest GrowingBufferSize(positions generated, replay_buffer_start_size)
  // positions stored, the buffer growing towards replay_buffer_size; 0 samples
  // every position stored, as upstream.
  int replay_buffer_start_size;
  // Added (thud/PLAN.md, the GPU readiness checklist: a learning-rate schedule): the
  // learning rate of step s is the network's own (vpnet.pb) x LearningRateFactor(s) —
  // a linear warm-up over lr_warmup_steps steps from step lr_warmup_start (its first
  // step at 1 / lr_warmup_steps), times the factor of the last entry of lr_schedule,
  // "STEP:FACTOR,..." (from that step on; AlphaZero's and KataGo's step-wise decay),
  // whose step is at most s. 0 and "": the rate as it is, upstream's behaviour.
  int lr_warmup_steps = 0;
  int lr_warmup_start = 1;
  std::string lr_schedule;
  // Added (thud/DESIGN_dwarf_signal.md, E1): the value loss's weight in a learning
  // step (VPNetModel::SetValueLossWeight); 1 is upstream's.
  double value_loss_weight = 1;
  // Added (thud/PLAN.md, mixed precision; 2026-10-19): the networks' inference precision —
  // "float32" (upstream's), "mixed" (the trunk in bfloat16, the heads in float32) or
  // "bfloat16" (VPNetModel::SetInferencePrecision); learning stays in float32.
  std::string inference_precision = "float32";
  // Added (the inference layout, 2026-11-11; thud/PLAN.md, the speed levers): the inference
  // copy's layout — "plain" (as before), "folded" (the batch norms folded into the
  // convolutions), "channels_last" or "folded_channels_last" (VPNetModel::SetInferenceLayout).
  std::string inference_layout = "plain";
  // Added (the learner's speed, 2026-10-19; thud/PLAN.md, the GPU readiness checklist):
  // the learner's LibTorch thread count; the inference threads keep OMP_NUM_THREADS's
  // (VPNetEvaluator's thread_count). 0: the learner's is OMP_NUM_THREADS's too, as before.
  int learner_threads = 0;
  // Added (thud/PLAN.md, the GPU readiness checklist: playout cap randomisation; KataGo,
  // arXiv 1902.10565, section 3.1): each of the network's moves in self-play is searched
  // in full (max_simulations or the player's, root noise, recorded for training) with
  // probability playout_cap_full_share, else fast (playout_cap_fast_simulations, no
  // noise, no forced playouts, not recorded). 1: every move in full, upstream's.
  double playout_cap_full_share = 1;
  int playout_cap_fast_simulations = 0;
  // Added (2026-11-01): the self-play searches' memory limit in MB, beyond which a search
  // garbage-collects (MCTSBot's max_memory_mb; upstream's InitAZBot fixes 10).
  int max_memory_mb = 10;
  // Added (2026-11-16; the user: tree reuse): self-play's searches start from the subtree the
  // previous search grew under the move played — one tree shared by both sides
  // (PlayGame's tree_reuse); not with gumbel_search. false (the default): a fresh root every
  // move, as before.
  bool tree_reuse = false;
  // Added (2026-11-21; the surprise search, thud/PLAN.md #plan-surprise-search): a share of the
  // network's self-play searches continued to a deeper budget (MCTSBot::ContinueSearch), the
  // move, the recorded target and the root's value then from the deeper tree — deep_search
  // "off" (the default: self-play as before), "surprise" (the searches whose KL(visits ‖ prior)
  // reaches the (1 − share) quantile of the side's latest deep_search_window, SurpriseWindows)
  // or "random"; deep_search_share one value or one a side; deep_search_simulations the
  // deepened search's whole budget, one value or one a side ("800,400"). Not with playout caps
  // or the Gumbel search (DeepSearchSettings).
  std::string deep_search = "off";
  std::string deep_search_share = "0.25";
  std::string deep_search_simulations = "";
  int deep_search_window = 4000;
  // Added (2026-11-23; the user: the moves after temperature_drop sampled too, thud/PLAN.md
  // #plan-late-sampling): from temperature_drop to late_temperature_drop (plies, every move
  // counted as temperature_drop counts them) the move drawn from the root's visits at
  // late_temperature, the recorded target unchanged (the visits at temperature); from
  // late_temperature_drop on the most-visited move. late_temperature 0 (the default): the
  // most-visited move from temperature_drop on, as before (no random number drawn).
  double late_temperature = 0;
  int late_temperature_drop = 0;
  // Added (2026-11-26; thud/PLAN.md #plan-new-planes, the counter): true reads the quiet-turn
  // counter as the game's observation does, over the game's limit (the old reading); false,
  // the default, as the turns left capped at 100 (thud/az/network_observation.h) — in the
  // evaluator and the recorded positions alike; the same, bit for bit, at self-play's limit
  // of 100. Named for the old reading so that its default reads as off to the run scripts.
  bool counter_game_limit = false;
  CounterReading counter_reading() const {
    return counter_game_limit ? CounterReading::kGameLimit : CounterReading::kTurnsLeft;
  }
  int checkpoint_freq;
  int evaluation_window;

  double uct_c;
  int max_simulations;
  double policy_alpha;
  double policy_epsilon;
  std::string untried_move_value;  // Added: see UntriedMoveValue in thud/az/mcts.h.
  double untried_move_reduction;
  // Added (thud/PLAN.md, training the dwarfs): per-player search settings, comma-
  // separated values indexed by player (PerPlayerValues). player_simulations: each
  // self-play search's simulations for the player to move at its root (empty or a
  // missing entry: max_simulations). player_policy_temperature: the policy softmax
  // temperature at nodes of each player (MCTSBot::SetPolicyTemperatures; empty: 1,
  // upstream's search).
  std::string player_simulations;
  std::string player_policy_temperature;
  // Added (thud/DESIGN_dwarf_signal.md, approach C3; 2026-10-13): the root noise per
  // player, comma-separated values indexed by the player to move at the root
  // (PerPlayerValues; player_policy_epsilon "0,0.25": the dwarfs' self-play searches
  // without root noise, the trolls' as before); empty or a missing second entry:
  // policy_alpha / policy_epsilon. A player whose epsilon is 0 gets no noise at all.
  std::string player_policy_alpha;
  std::string player_policy_epsilon;
  // Added (thud/PLAN.md, How we evaluate networks: training against alpha-beta): the
  // share of each actor's recorded positions that come from games against OpenSpiel's
  // alpha-beta search to alphabeta_depth plies (AlphaBetaPlayer,
  // thud/az/alphabeta_player.h), which plays the trolls in every other such game of an
  // actor and the dwarfs in the rest; only the network's positions are recorded, and
  // the learner reports these games apart from self-play. 0: self-play only, upstream's
  // behaviour. alphabeta_depth: its depth in plies per player it plays, comma-separated
  // (PerPlayerValues; "2,1": 2 as player 0, 1 as player 1 — since 2026-10-08), one
  // value for both.
  double alphabeta_share;
  std::string alphabeta_depth;
  // Added (2026-10-26; the user: a training opponent as strong as the teacher): how that
  // opponent plays — "search", OpenSpiel's alpha-beta with random values at its leaves (as
  // since 2026-10-07), or "teacher", kickstarting's teacher as a player (AlphaBetaPlayer::Mode)
  // — per player it plays, comma-separated ("search,teacher": the search as the dwarfs, the
  // teacher as the trolls; the user: level up our dwarfs first), one value for both
  // (AlphaBetaMode below).
  std::string alphabeta_player = "search";
  // Added (2026-11-07; thud/PLAN.md, *The teacher's finer evaluation*): the training opponent
  // with kickstarting's teacher's finer evaluation (ConfigureTeacher: teacher_threat,
  // teacher_threat_weights and, with kickstart_ties=positional, teacher_terms_weights at
  // kickstart_temperature) — its threat term in its search, its move drawn among its best by
  // the positional terms. false, the default: the opponent's plain material search, as before.
  // Needs alphabeta_player=teacher for both sides and the teacher's finer evaluation on
  // (MakeOpponent).
  bool alphabeta_finer = false;
  // Added (thud/PLAN.md, kickstarting; Schmitt et al., "Kickstarting deep
  // reinforcement learning", 2018): every recorded position's policy target becomes
  // (1 - kickstart_weight) x the search's visits + kickstart_weight x a teacher's —
  // the softmax over each legal move's AlphaBetaPlayer::Scores at kickstart_depth,
  // in points over kickstart_temperature points. The move played is still the
  // search's. 0: the visits alone, upstream's behaviour.
  double kickstart_weight;
  int kickstart_depth;
  // Added (2026-10-24; the user: the horizon on a troll move — even depths for the dwarfs,
  // odd for the trolls): the teacher's depth per player to move, comma-separated
  // (PerPlayerValues; "4,5": the dwarfs' positions 4 plies, the trolls' 5); empty:
  // kickstart_depth for both (KickstartDepths below).
  std::string player_kickstart_depth;
  double kickstart_temperature;
  // Added (2026-10-23; thud/DESIGN_dwarf_signal.md §10, the fit test: the dwarfs' targets
  // spread over ~80 moves, mostly the teacher's ties): how the teacher shares a group of
  // moves with the same score — "even" (the softmax's, as before) or "search" (the group's
  // total shared by the search's visits within it; TeacherTiesBySearch).
  std::string kickstart_ties = "even";
  // Added (2026-10-27): the teacher's root window (AlphaBetaPlayer::SetRootMargin): the moves
  // this many points or more below the best scored by a bound at most best - margin, which
  // the softmax gives at most e^(-margin / kickstart_temperature) of a best move's weight; 0
  // (the default): every score exact, as before. 3 (MaterialSearch::kTeacherRootMargin) saved
  // only 1.4% of the dwarfs' nodes at depth 5 (material_search.h), so it is not used.
  int kickstart_root_margin = 0;
  // Added (2026-11-04; thud/PLAN.md, *The teacher's finer evaluation*): kickstarting's
  // teacher's threat term at its search's frontier — "off" (the default, as before), "scan"
  // or "captures" (material_search.h, Threat) — with its weights for the dwarfs and the
  // trolls at the frontier, "WD,WT" or one for both (points per point threatened). The
  // training opponent is not changed by it.
  std::string teacher_threat = "off";
  std::string teacher_threat_weights;
  // Added (2026-11-04): the positional terms' weights for kickstart_ties=positional,
  // "REACH,PAIRS" (teacher_terms.h: points of final margin per square of the dwarfs' hurl
  // reach and per pair of trolls, from the dwarfs' view): each group of moves with equal
  // scores keeps its total, shared inside by the softmax of the terms after each move over
  // kickstart_temperature (TeacherTiesByTerms).
  std::string teacher_terms_weights;
  // Added (2026-10-29; Gumbel targets, part one): the policy target of each recorded position
  // — "visits" (the default: the root's visit counts, upstream's, KataGo's pruning on top if
  // policy_target_pruning) or "completed_q" (CompletedQTarget: Gumbel AlphaZero's completed
  // Q, from the root's values; the move is still chosen from the visits).
  std::string policy_target = "visits";
  // Added (2026-10-29; Gumbel, part two): self-play's searches as Gumbel AlphaZero's
  // (MCTSBot::SetGumbel: sequential halving over gumbel_considered actions sampled with Gumbel
  // noise at gumbel_scale, the deterministic rule below the root, no root noise), the move the
  // halving's winner and the policy target the completed Q (as policy_target=completed_q).
  // Evaluation games keep PUCT. false (the default): as before.
  bool gumbel_search = false;
  int gumbel_considered = 16;
  double gumbel_scale = 1;
  // Added (thud/DESIGN_dwarf_signal.md, approach D1; 2026-10-13): kickstart weights per
  // player, comma-separated values indexed by the player to move (PerPlayerValues;
  // "0.7,0.3": the dwarfs' positions 0.7, the trolls' 0.3); empty or a missing second
  // entry: kickstart_weight (KickstartWeights below). Entries fill from the dwarfs on:
  // to set the trolls' alone, write both.
  std::string player_kickstart_weight;
  double temperature;
  double temperature_drop;
  double cutoff_probability;
  double cutoff_value;

  int actors;
  int evaluators;
  int eval_levels;
  int max_steps;

  json::Object ToJson() const {
    return json::Object({
        {"game", game},
        {"path", path},
        {"graph_def", graph_def},
        {"nn_model", nn_model},
        {"nn_width", nn_width},
        {"nn_depth", nn_depth},
        {"devices", devices},
        {"explicit_learning", explicit_learning},
        {"learning_rate", learning_rate},
        {"weight_decay", weight_decay},
        {"train_batch_size", train_batch_size},
        {"inference_batch_size", inference_batch_size},
        {"inference_threads", inference_threads},
        {"inference_cache", inference_cache},
        {"replay_buffer_size", replay_buffer_size},
        {"replay_buffer_reuse", replay_buffer_reuse},
        {"learner_batches", learner_batches},
        {"symmetry_augmentation", symmetry_augmentation},
        {"policy_target_pruning", policy_target_pruning},
        {"replay_buffer_start_size", replay_buffer_start_size},
        {"lr_warmup_steps", lr_warmup_steps},
        {"lr_warmup_start", lr_warmup_start},
        {"lr_schedule", lr_schedule},
        {"value_loss_weight", value_loss_weight},
        {"inference_precision", inference_precision},
        {"inference_layout", inference_layout},
        {"learner_threads", learner_threads},
        {"playout_cap_full_share", playout_cap_full_share},
        {"playout_cap_fast_simulations", playout_cap_fast_simulations},
        {"max_memory_mb", max_memory_mb},
        {"tree_reuse", tree_reuse},
        {"deep_search", deep_search},
        {"deep_search_share", deep_search_share},
        {"deep_search_simulations", deep_search_simulations},
        {"deep_search_window", deep_search_window},
        {"late_temperature", late_temperature},
        {"late_temperature_drop", late_temperature_drop},
        {"counter_game_limit", counter_game_limit},
        {"checkpoint_freq", checkpoint_freq},
        {"evaluation_window", evaluation_window},
        {"uct_c", uct_c},
        {"max_simulations", max_simulations},
        {"policy_alpha", policy_alpha},
        {"policy_epsilon", policy_epsilon},
        {"untried_move_value", untried_move_value},
        {"untried_move_reduction", untried_move_reduction},
        {"player_simulations", player_simulations},
        {"player_policy_temperature", player_policy_temperature},
        {"player_policy_alpha", player_policy_alpha},
        {"player_policy_epsilon", player_policy_epsilon},
        {"alphabeta_share", alphabeta_share},
        {"alphabeta_depth", alphabeta_depth},
        {"alphabeta_player", alphabeta_player},
        {"alphabeta_finer", alphabeta_finer},
        {"kickstart_weight", kickstart_weight},
        {"player_kickstart_weight", player_kickstart_weight},
        {"kickstart_depth", kickstart_depth},
        {"player_kickstart_depth", player_kickstart_depth},
        {"kickstart_temperature", kickstart_temperature},
        {"kickstart_ties", kickstart_ties},
        {"kickstart_root_margin", kickstart_root_margin},
        {"teacher_threat", teacher_threat},
        {"teacher_threat_weights", teacher_threat_weights},
        {"teacher_terms_weights", teacher_terms_weights},
        {"policy_target", policy_target},
        {"gumbel_search", gumbel_search},
        {"gumbel_considered", gumbel_considered},
        {"gumbel_scale", gumbel_scale},
        {"temperature", temperature},
        {"temperature_drop", temperature_drop},
        {"cutoff_probability", cutoff_probability},
        {"cutoff_value", cutoff_value},
        {"actors", actors},
        {"evaluators", evaluators},
        {"eval_levels", eval_levels},
        {"max_steps", max_steps},
    });
  }

  void FromJson(const json::Object& config_json) {
    game = config_json.at("game").GetString();
    path = config_json.at("path").GetString();
    graph_def = config_json.at("graph_def").GetString();
    nn_model = config_json.at("nn_model").GetString();
    nn_width = config_json.at("nn_width").GetInt();
    nn_depth = config_json.at("nn_depth").GetInt();
    devices = config_json.at("devices").GetString();
    explicit_learning = config_json.at("explicit_learning").GetBool();
    learning_rate = config_json.at("learning_rate").GetDouble();
    weight_decay = config_json.at("weight_decay").GetDouble();
    train_batch_size = config_json.at("train_batch_size").GetInt();
    inference_batch_size = config_json.at("inference_batch_size").GetInt();
    inference_threads = config_json.at("inference_threads").GetInt();
    inference_cache = config_json.at("inference_cache").GetInt();
    replay_buffer_size = config_json.at("replay_buffer_size").GetInt();
    replay_buffer_reuse = config_json.at("replay_buffer_reuse").GetInt();
    // A run from before the setting existed trained as upstream does.
    learner_batches = config_json.count("learner_batches")
                          ? config_json.at("learner_batches").GetInt()
                          : 0;
    // A run from before the setting existed trained without it.
    symmetry_augmentation = config_json.count("symmetry_augmentation") &&
                            config_json.at("symmetry_augmentation").GetBool();
    policy_target_pruning = config_json.count("policy_target_pruning") &&
                            config_json.at("policy_target_pruning").GetBool();
    replay_buffer_start_size = config_json.count("replay_buffer_start_size")
                                   ? config_json.at("replay_buffer_start_size").GetInt()
                                   : 0;
    // A run from before the schedule and the value-loss weight trained without them.
    lr_warmup_steps = config_json.count("lr_warmup_steps")
                          ? config_json.at("lr_warmup_steps").GetInt()
                          : 0;
    lr_warmup_start = config_json.count("lr_warmup_start")
                          ? config_json.at("lr_warmup_start").GetInt()
                          : 1;
    lr_schedule = config_json.count("lr_schedule")
                      ? config_json.at("lr_schedule").GetString()
                      : "";
    value_loss_weight = config_json.count("value_loss_weight")
                            ? config_json.at("value_loss_weight").GetDouble()
                            : 1;
    inference_precision = config_json.count("inference_precision")
                              ? config_json.at("inference_precision").GetString()
                              : "float32";
    inference_layout = config_json.count("inference_layout")
                           ? config_json.at("inference_layout").GetString()
                           : "plain";
    learner_threads = config_json.count("learner_threads")
                          ? config_json.at("learner_threads").GetInt()
                          : 0;
    playout_cap_full_share = config_json.count("playout_cap_full_share")
                                 ? config_json.at("playout_cap_full_share").GetDouble()
                                 : 1;
    playout_cap_fast_simulations =
        config_json.count("playout_cap_fast_simulations")
            ? config_json.at("playout_cap_fast_simulations").GetInt()
            : 0;
    max_memory_mb = config_json.count("max_memory_mb")
                        ? config_json.at("max_memory_mb").GetInt()
                        : 10;
    tree_reuse = config_json.count("tree_reuse") ? config_json.at("tree_reuse").GetBool() : false;
    deep_search = config_json.count("deep_search") ? config_json.at("deep_search").GetString()
                                                   : "off";
    deep_search_share = config_json.count("deep_search_share")
                            ? config_json.at("deep_search_share").GetString()
                            : "0.25";
    deep_search_simulations = config_json.count("deep_search_simulations")
                                  ? config_json.at("deep_search_simulations").GetString()
                                  : "";
    deep_search_window = config_json.count("deep_search_window")
                             ? config_json.at("deep_search_window").GetInt()
                             : 4000;
    late_temperature = config_json.count("late_temperature")
                           ? config_json.at("late_temperature").GetDouble()
                           : 0;
    late_temperature_drop = config_json.count("late_temperature_drop")
                                ? config_json.at("late_temperature_drop").GetInt()
                                : 0;
    counter_game_limit = config_json.count("counter_game_limit")
                             ? config_json.at("counter_game_limit").GetBool()
                             : false;
    checkpoint_freq = config_json.at("checkpoint_freq").GetInt();
    evaluation_window = config_json.at("evaluation_window").GetInt();
    uct_c = config_json.at("uct_c").GetDouble();
    max_simulations = config_json.at("max_simulations").GetInt();
    policy_alpha = config_json.at("policy_alpha").GetDouble();
    policy_epsilon = config_json.at("policy_epsilon").GetDouble();
    // A run from before the setting existed searched as upstream does.
    untried_move_value = config_json.count("untried_move_value")
                             ? config_json.at("untried_move_value").GetString()
                             : "upstream";
    untried_move_reduction =
        config_json.count("untried_move_reduction")
            ? config_json.at("untried_move_reduction").GetDouble()
            : 0.2;
    player_simulations = config_json.count("player_simulations")
                             ? config_json.at("player_simulations").GetString()
                             : "";
    player_policy_temperature =
        config_json.count("player_policy_temperature")
            ? config_json.at("player_policy_temperature").GetString()
            : "";
    // A run from before the per-player root noise used policy_alpha and
    // policy_epsilon for both.
    player_policy_alpha = config_json.count("player_policy_alpha")
                              ? config_json.at("player_policy_alpha").GetString()
                              : "";
    player_policy_epsilon = config_json.count("player_policy_epsilon")
                                ? config_json.at("player_policy_epsilon").GetString()
                                : "";
    // A run from before the setting existed played only against itself.
    alphabeta_share = config_json.count("alphabeta_share")
                          ? config_json.at("alphabeta_share").GetDouble()
                          : 0;
    // Before 2026-10-08 a number, one depth for both sides.
    alphabeta_depth =
        !config_json.count("alphabeta_depth") ? "2"
        : config_json.at("alphabeta_depth").IsInt()
            ? std::to_string(config_json.at("alphabeta_depth").GetInt())
            : config_json.at("alphabeta_depth").GetString();
    alphabeta_player = config_json.count("alphabeta_player")
                           ? config_json.at("alphabeta_player").GetString()
                           : "search";
    alphabeta_finer = config_json.count("alphabeta_finer")
                          ? config_json.at("alphabeta_finer").GetBool()
                          : false;
    // A run from before kickstarting trained on the visits alone.
    kickstart_weight = config_json.count("kickstart_weight")
                           ? config_json.at("kickstart_weight").GetDouble()
                           : 0;
    // A run from before the per-player weights used kickstart_weight for both.
    player_kickstart_weight = config_json.count("player_kickstart_weight")
                                  ? config_json.at("player_kickstart_weight").GetString()
                                  : "";
    kickstart_depth = config_json.count("kickstart_depth")
                          ? config_json.at("kickstart_depth").GetInt()
                          : 2;
    player_kickstart_depth = config_json.count("player_kickstart_depth")
                                 ? config_json.at("player_kickstart_depth").GetString()
                                 : "";
    kickstart_temperature = config_json.count("kickstart_temperature")
                                ? config_json.at("kickstart_temperature").GetDouble()
                                : 1;
    kickstart_ties = config_json.count("kickstart_ties")
                         ? config_json.at("kickstart_ties").GetString()
                         : "even";
    kickstart_root_margin = config_json.count("kickstart_root_margin")
                                ? config_json.at("kickstart_root_margin").GetInt()
                                : 0;
    teacher_threat = config_json.count("teacher_threat")
                         ? config_json.at("teacher_threat").GetString()
                         : "off";
    teacher_threat_weights = config_json.count("teacher_threat_weights")
                                 ? config_json.at("teacher_threat_weights").GetString()
                                 : "";
    teacher_terms_weights = config_json.count("teacher_terms_weights")
                                ? config_json.at("teacher_terms_weights").GetString()
                                : "";
    policy_target = config_json.count("policy_target")
                        ? config_json.at("policy_target").GetString()
                        : "visits";
    gumbel_search = config_json.count("gumbel_search") ? config_json.at("gumbel_search").GetBool()
                                                       : false;
    gumbel_considered = config_json.count("gumbel_considered")
                            ? config_json.at("gumbel_considered").GetInt()
                            : 16;
    gumbel_scale = config_json.count("gumbel_scale") ? config_json.at("gumbel_scale").GetDouble()
                                                     : 1;
    temperature = config_json.at("temperature").GetDouble();
    temperature_drop = config_json.at("temperature_drop").GetDouble();
    cutoff_probability = config_json.at("cutoff_probability").GetDouble();
    cutoff_value = config_json.at("cutoff_value").GetDouble();
    actors = config_json.at("actors").GetInt();
    evaluators = config_json.at("evaluators").GetInt();
    eval_levels = config_json.at("eval_levels").GetInt();
    max_steps = config_json.at("max_steps").GetInt();
  }
};

// Added (thud/PLAN.md, training the dwarfs): a comma-separated list of numbers, one
// per player ("400,100"); empty entries and an empty string give no value for that
// player, which gets the default (here: an empty vector or a shorter one).
std::vector<double> PerPlayerValues(const std::string& list);

// Added (training against alpha-beta): the depth alpha-beta searches when it plays
// `player` — config.alphabeta_depth's entry for that player, or its one value for both.
int AlphaBetaDepth(const AlphaZeroConfig& config, open_spiel::Player player);

// Added (2026-10-26): how alpha-beta plays when it plays `player` — config.alphabeta_player's
// entry for that player, or its one value for both. Stops on more than two entries or one
// other than "search" and "teacher".
AlphaBetaPlayer::Mode AlphaBetaMode(const AlphaZeroConfig& config, open_spiel::Player player);

// Added (2026-11-07): the training opponent that plays `player` — AlphaBetaDepth's depth,
// AlphaBetaMode's mode and, with config.alphabeta_finer, the teacher's finer evaluation
// (ConfigureTeacher). Stops with a fatal error if alphabeta_finer is set but a side's mode is
// not "teacher" (the search mode has no threat term or terms) or the teacher's finer
// evaluation is off (nothing to apply).
std::unique_ptr<AlphaBetaPlayer> MakeOpponent(const AlphaZeroConfig& config,
                                              const open_spiel::Game& game,
                                              open_spiel::Player player);

// The teacher's depth per player to move: config.player_kickstart_depth's entries, or
// config.kickstart_depth for both where it is empty. Stops on more than two entries or a
// depth that is not a whole number from 1 to 15.
std::array<int, 2> KickstartDepths(const AlphaZeroConfig& config);

// Added (kickstarting per player): the teacher's weight in the policy targets of each
// player's positions — config.player_kickstart_weight's entry for that player, or
// config.kickstart_weight where it has none. Stops on a weight outside [0, 1] or more
// than two entries.
std::vector<double> KickstartWeights(const AlphaZeroConfig& config);

// Added (the learning-rate schedule): the factor on the network's learning rate at
// learning step `step` (AlphaZeroConfig: lr_warmup_steps, lr_warmup_start, lr_schedule).
// Stops on a malformed lr_schedule or a factor that is not positive.
double LearningRateFactor(const AlphaZeroConfig& config, int step);
// Whether the config asks for a schedule at all (else the rate is left alone).
bool HasLearningRateSchedule(const AlphaZeroConfig& config);

// A game an actor played, as the learner receives it. Moved here from alpha_zero.cc
// (our change), with PlayGame below, so that tests can play games as the actors do.
struct Trajectory {
  struct State {
    std::vector<float> observation;
    open_spiel::Player current_player;
    std::vector<open_spiel::Action> legal_actions;
    open_spiel::Action action;
    open_spiel::ActionsAndProbs policy;
    double value;
    // Our change (thud/PLAN.md, Instrumentation): how the search moved the
    // network's own prior at the root, if the actor measured it (see PlayGame).
    double prior_entropy = std::numeric_limits<double>::quiet_NaN();
    double prior_kl = std::numeric_limits<double>::quiet_NaN();
    int prior_top_agrees = -1;  // 1 or 0; -1 if not measured.
    // Our change (2026-10-27; the user: when to taper the teacher): with kickstarting, how
    // far that prior is from the teacher's policy — the KL of the teacher's policy from it,
    // and its mass on the teacher's best moves. NaN if not measured.
    double teacher_kl = std::numeric_limits<double>::quiet_NaN();
    double teacher_best_mass = std::numeric_limits<double>::quiet_NaN();
    // Our change (2026-11-01): the search's tree — its most nodes and how often it
    // garbage-collected at the memory limit (MCTSBot::last_search_peak_nodes). -1 if
    // not measured.
    int tree_peak_nodes = -1;
    int tree_collections = -1;
    // Our change (2026-11-16; tree reuse): the visits its search was given by the tree reused
    // from the moves before (MCTSBot::last_search_reused_visits; 0 without reuse) and its
    // root's visits in all.
    int reused_visits = 0;
    int root_visits = -1;
    // Our change (2026-11-21; the surprise search): with deep search on, whether its search was
    // continued to the deep budget (1) or not (0); -1 with it off. With the surprise rule, its
    // surprise at the selection and the threshold it was held against (NaN in the warm-up).
    int deepened = -1;
    double selection_surprise = std::numeric_limits<double>::quiet_NaN();
    double selection_threshold = std::numeric_limits<double>::quiet_NaN();
    // Deepened: how far the continuation moved the visits, whether the top move changed
    // (DeepDecision's change, top_changed); NaN and -1 else.
    double deep_change = std::numeric_limits<double>::quiet_NaN();
    int deep_top_changed = -1;
    // Our change (2026-11-22, the user: how far the deepening's visits carry with tree reuse):
    // deepened, the visits the continuation added at the root (DeepDecision's extra); with tree
    // reuse, how many of them lay under the move played when the next search, the opponent's, was
    // given that subtree (-1 if no search came next: the game ended, or alpha-beta moved), and how
    // many under the reply after it, the subtree the side's own next search was given (-1 if the
    // game ended first). -1 else.
    int deep_extra = -1;
    int deep_reused_next = -1;
    int deep_reused_own = -1;
  };

  std::vector<State> states;
  std::vector<double> returns;
  std::string ending;  // Our change: how the game ended (GameEnding).
  // Our change (training against alpha-beta): the player alpha-beta played, whose
  // moves have no State here; kInvalidPlayer in self-play.
  open_spiel::Player opponent = open_spiel::kInvalidPlayer;
  // Our change (2026-10-27): the game was left unfinished because a stop was requested
  // (PlayGame's `stop`): no returns, nothing to learn from.
  bool abandoned = false;
};

class VPNetEvaluator;

// Added (2026-11-21; the surprise search, thud/PLAN.md #plan-surprise-search): the latest
// surprises a side's searches showed, every actor's — a window of `size` a side, thread-safe —
// and the threshold a share of them reaches.
class SurpriseWindows {
 public:
  explicit SurpriseWindows(int size);
  // The side's (1 − share) quantile: the value at index n − max(1, round(share n)) of its n
  // values sorted, so that about `share` of them reach it; NaN while the window holds fewer
  // than a tenth of its size (the warm-up, at each trainer start).
  double Threshold(int side, double share) const;
  // Adds a surprise to the side's window, replacing its oldest once it is full.
  void Add(int side, double surprise);
  // The values the side's window holds.
  int Count(int side) const;

 private:
  const int size_;
  mutable std::mutex mu_;
  std::array<std::vector<double>, 2> values_;
  std::array<int, 2> next_ = {0, 0};  // The oldest value's index, once full.
};

// The surprise search's settings (DeepSearchSettings) and shared state.
struct DeepSearch {
  enum class Selection { kOff, kSurprise, kRandom };
  Selection selection = Selection::kOff;
  std::array<double, 2> share = {0, 0};      // Per side: the share of searches deepened.
  std::array<int, 2> simulations = {0, 0};   // Per side: the deepened search's whole budget.
  SurpriseWindows* windows = nullptr;        // kSurprise: shared by the actors.
  Evaluator* prior = nullptr;                // kSurprise: the network's prior before noise.
};

// One search's selection: whether it is deepened; with kSurprise its surprise and the
// threshold it was held against (NaN in the warm-up).
struct DeepDecision {
  bool deepened = false;
  double surprise = std::numeric_limits<double>::quiet_NaN();
  double threshold = std::numeric_limits<double>::quiet_NaN();
  // Deepened (MaybeDeepen; 2026-11-21, the user: logged): how far the continuation moved the
  // root's visit distribution over its children (total variation; each normalised by the
  // children's visits) and whether its most visited move (BestChild) changed; NaN and -1 else.
  double change = std::numeric_limits<double>::quiet_NaN();
  int top_changed = -1;
  // Deepened (2026-11-22, the user: how far the deepening's visits carry with tree reuse): the
  // visits the continuation added at the root, and the visits before it of each child and each
  // child's children, by action (DeepCarried); -1 and empty else.
  int extra = -1;
  std::vector<std::pair<open_spiel::Action, int>> before;
  std::vector<std::vector<std::pair<open_spiel::Action, int>>> before_grand;  // By child.
};

// Of a deepened search's continuation (MaybeDeepen's `d`, `root` the deepened root), the visits
// it added under `action`, the move played — the subtree tree reuse gives the next search — and
// under each of that child's children, by action (only those it added to) — the subtree the side's
// own next search is given after that reply. A child re-expanded by the search's garbage
// collection counts from 0, its additions not below 0. next -1 if `d` was not deepened.
struct DeepCarry {
  int next = -1;
  std::vector<std::pair<open_spiel::Action, int>> grand;
};
DeepCarry DeepCarried(const DeepDecision& d, const SearchNode& root, open_spiel::Action action);

// The selection for a search of `player` whose root showed `surprise`: nothing with the
// selection off or the side's share 0 (no number drawn); everything at share 1; kRandom a draw
// from `rng` below the share; kSurprise the surprise at or above the side's threshold
// (SurpriseWindows::Threshold; in the warm-up a draw below the share), the surprise then added
// to the side's window.
DeepDecision SelectDeep(const DeepSearch& deep, int player, double surprise, std::mt19937* rng);

// KL(visits ‖ prior) at `root`: over its visited children, v log(v / prior) with v the child's
// visits over the root's — as PlayGame's instrumentation measures `prior_kl` (the trainer's
// mean_kl_visits_prior, test A's surprise).
double RootSurprise(const SearchNode& root, const open_spiel::ActionsAndProbs& prior);

// After `bot`'s ordinary search of `state` returned `root`: SelectDeep (with kSurprise on the
// root's RootSurprise against deep.prior's prior), and a deepened search continued
// (MCTSBot::ContinueSearch) by the side's deep budget less the bot's own, its movement measured
// (DeepDecision's change and top_changed).
DeepDecision MaybeDeepen(const DeepSearch& deep, MCTSBot* bot, const open_spiel::State& state,
                         SearchNode* root, std::mt19937* rng);

// The config's deep search (deep_search, deep_search_share, deep_search_simulations), its
// windows and prior unset. Stops with a fatal error on an unknown rule, more than two entries,
// a share outside [0, 1], a side with a share whose deep budget is not above its own
// (player_simulations or max_simulations), a window below 10, or with playout caps or the
// Gumbel search.
DeepSearch DeepSearchSettings(const AlphaZeroConfig& config);

// One game as an actor (or, with no root noise in its bots, the evaluator) plays it:
// each player's move by (*bots)[player]'s search — or, our change, `opponent_player`'s
// by `opponent` (training against alpha-beta), recorded only in the logged moves.
// Our change (2026-11-16; the user: tree reuse): with `tree_reuse` one tree serves both
// sides — each search starts from the subtree the previous one grew under the move played
// (MCTSBot::MCTSearch(state, reused)), descended by the opponent's moves too; without, a
// fresh root every move, as before.
// Our change (2026-11-21; the surprise search): with `deep` (and its selection not off) each of
// the network's searches goes through MaybeDeepen before its move and target are taken, so a
// deepened search's tree gives the move, the target, the value and, with reuse, the next
// search's subtree; draws from `rng` only as SelectDeep says. nullptr: as before.
// Our change (2026-11-26; the counter): each recorded position's observation in
// `counter_reading` (NetworkObservation), which should be the evaluator's; kGameLimit, the
// default, the game's own as before.
Trajectory PlayGame(open_spiel::Logger* logger, int game_num, const open_spiel::Game& game,
                    std::vector<std::unique_ptr<MCTSBot>>* bots,
                    std::mt19937* rng, double temperature, int temperature_drop,
                    double cutoff_value, bool verbose = false,
                    VPNetEvaluator* prior_source = nullptr,
                    double pruning_k = 0, double uct_c = 0,
                    const AlphaBetaPlayer* opponent = nullptr,
                    open_spiel::Player opponent_player = open_spiel::kInvalidPlayer,
                    const AlphaBetaPlayer* teacher = nullptr, double teacher_weight = 0,
                    double teacher_temperature = 1,
                    const std::vector<double>& teacher_weights = {},
                    std::vector<std::unique_ptr<MCTSBot>>* fast_bots = nullptr,
                    double full_share = 1, bool teacher_ties_by_search = false,
                    bool completed_q_target = false, const StopToken* stop = nullptr,
                    bool tree_reuse = false, const DeepSearch* deep = nullptr,
                    double late_temperature = 0, int late_temperature_drop = 0,
                    CounterReading counter_reading = CounterReading::kGameLimit);

// Added (2026-10-29; Gumbel targets, part one): the completed-Q policy target of a root
// searched from `state` (CompletedQPolicy, thud/az/mcts.h) — with the network's own prior,
// before root noise and any policy temperature (the search applies both to its children's
// priors, not the evaluator), and its value for the player to move, both from `evaluator`
// (cached since the search's first evaluation of the root). PlayGame's target with
// completed_q_target (the trainer's --policy_target=completed_q).
open_spiel::ActionsAndProbs CompletedQTarget(const SearchNode& root,
                                             const open_spiel::State& state,
                                             VPNetEvaluator* evaluator);

// Added (playout cap randomisation): the fast searches' bots, one per player — the
// trainer's search with playout_cap_fast_simulations, no root noise and no forced
// playouts, the policy temperatures kept; empty if the cap is off.
std::vector<std::unique_ptr<MCTSBot>> FastBots(const AlphaZeroConfig& config,
                                               const open_spiel::Game& game,
                                               std::shared_ptr<Evaluator> evaluator,
                                               std::mt19937* rng = nullptr);

// Added (kickstarting): the teacher's policy over `state`'s legal moves — the softmax
// of teacher.Scores(state) over `temperature` points.
open_spiel::ActionsAndProbs TeacherPolicy(const open_spiel::State& state,
                                          const AlphaBetaPlayer& teacher,
                                          double temperature);

// Added (kickstart_ties=search, 2026-10-23): `teacher` with its ties shared by the search —
// each group of moves the teacher gives exactly the same probability (the same score:
// the softmax of equal numbers) keeps the group's total, shared in proportion to
// `visits` (the search's target, over the same moves) within it, or evenly, as before,
// where the search visited none of them. The groups' totals, so the teacher's verdict
// between scores, are unchanged.
open_spiel::ActionsAndProbs TeacherTiesBySearch(const open_spiel::ActionsAndProbs& teacher,
                                                const open_spiel::ActionsAndProbs& visits);

// Added (kickstart_ties=positional, 2026-11-04; thud/PLAN.md, *The teacher's finer
// evaluation*): `teacher` (TeacherPolicy of `state`, in LegalActions() order) with each group
// of moves of exactly the same probability keeping its total, shared inside by the softmax
// of `player`'s TermsScores over `temperature`. The groups' totals are unchanged.
open_spiel::ActionsAndProbs TeacherTiesByTerms(const open_spiel::ActionsAndProbs& teacher,
                                               const open_spiel::State& state,
                                               const AlphaBetaPlayer& player,
                                               double temperature);

// Added (2026-11-04): kickstarting's teacher set up from `config`: its threat term
// (teacher_threat, teacher_threat_weights) and, with kickstart_ties=positional, its
// positional terms (teacher_terms_weights, at kickstart_temperature). Stops with a fatal
// error on a malformed setting.
void ConfigureTeacher(const AlphaZeroConfig& config, AlphaBetaPlayer* teacher);

// Added (2026-11-06): the teacher's ties shared as the trainer shares them in a target — by
// `visits` (the search's target over the same moves) with kickstart_ties=search
// (`ties_by_search`; TeacherTiesBySearch), by the positional terms with a teacher that
// ConfigureTeacher set up for kickstart_ties=positional (TeacherTiesByTerms), else
// `teacher_policy` as it is (ties even). `teacher_policy` is TeacherPolicy of `state`. The
// trainer and the probes that rebuild its targets (az_teacher_vs_search, az_relabel) use it.
open_spiel::ActionsAndProbs TeacherTies(const open_spiel::ActionsAndProbs& teacher_policy,
                                        const open_spiel::State& state,
                                        const AlphaBetaPlayer& teacher, bool ties_by_search,
                                        const open_spiel::ActionsAndProbs& visits);

// Added: the search the trainer uses — for self-play when player >= 0 (that
// player's simulations and the policy temperatures), for evaluation games when
// evaluation is true (no root noise). `seed` seeds its generator (the root noise,
// the order its moves are tried in); upstream's is 0 for every search.
std::unique_ptr<MCTSBot> InitAZBot(const AlphaZeroConfig& config,
                                   const open_spiel::Game& game,
                                   std::shared_ptr<Evaluator> evaluator,
                                   bool evaluation, int player = -1, int seed = 0);

// Our change (2026-11-04; thud/PROGRESS.md, 2026-11-04, *twin actors*): an actor's
// generator, from the clock's `nanos` and the actor's number `num`. Upstream seeds each
// actor from the clock alone, std::mt19937 rng(absl::ToUnixNanos(absl::Now())), and
// every search with 0: two actors started in the same clock tick drew alike and played
// identical games in lockstep (runs R, R7 and R8: up to 23 games), and every actor's
// first search of a run gave the same target. With the number in the seed, two actors
// started together draw apart; the actor seeds its searches from this generator.
inline std::mt19937 ActorGenerator(int64_t nanos, int num) {
  const uint64_t bits = static_cast<uint64_t>(nanos);
  std::seed_seq seed{static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32),
                     static_cast<uint32_t>(num)};
  return std::mt19937(seed);
}

// A search's seed drawn from `rng` (MCTSBot takes an int).
inline int SearchSeed(std::mt19937* rng) {
  return static_cast<int>((*rng)() & 0x7fffffff);
}

bool AlphaZero(AlphaZeroConfig config, StopToken* stop, bool resuming);

// Our change (2026-10-27; the user: the lighter carry-over): the games a run's learner put
// into the buffer at its last step instead of clearing them (they waited in the queue while
// that step learnt), so that the next start's first step collects that many fewer new
// positions. A line "AFTER_STEP STATES GAMES" in RUN_DIR/carried_games.txt, written under a
// temporary name and renamed; removed once the next start's first step is saved.
struct CarriedGames {
  int64_t after_step = 0, states = 0, games = 0;
};
inline std::string CarriedGamesPath(const std::string& dir) {
  return dir + "/carried_games.txt";
}
inline void WriteCarriedGames(const std::string& dir, const CarriedGames& carried) {
  const std::string path = CarriedGamesPath(dir), part = path + ".part";
  {
    std::ofstream out(part, std::ios::trunc);
    out << carried.after_step << " " << carried.states << " " << carried.games << "\n";
    out.flush();
    if (!out) open_spiel::SpielFatalError("Could not write " + part);
  }
  std::filesystem::rename(part, path);
}
// The note, if there is one and it reads as three counts.
inline std::optional<CarriedGames> ReadCarriedGames(const std::string& dir) {
  std::ifstream in(CarriedGamesPath(dir));
  CarriedGames carried;
  if (!(in >> carried.after_step >> carried.states >> carried.games)) return std::nullopt;
  if (carried.states < 0 || carried.games < 0) return std::nullopt;
  return carried;
}
inline void RemoveCarriedGames(const std::string& dir) {
  std::filesystem::remove(CarriedGamesPath(dir));
}

// Our change (2026-10-27; the user: actors that wait rather than drop their games): pushes
// `item` onto `queue`, trying again every `per_try` while it is full, until it is taken or a
// stop is requested; returns whether it was taken, and counts the tries in `tries`. Upstream's
// actor tried once for 10 seconds and dropped the game; the queue (buffer size / reuse games)
// never filled in our runs, so this changes nothing there — a safeguard.
template <typename T>
bool PushPatiently(ThreadedQueue<T>* queue, const T& item, const StopToken& stop,
                   absl::Duration per_try, int* tries) {
  *tries = 0;
  while (!stop.StopRequested()) {
    ++*tries;
    if (queue->Push(item, per_try)) return true;
  }
  return false;
}

// Our change (thud/PLAN.md, runs G and G'): the size of a growing buffer — KataGo's
// rule (arXiv 1902.10565, section 3 and appendix C; KataGo calls it a "growing moving
// window") with the start size c = `start`: all positions while at most c have been
// generated, then c (1 + 0.4 ((N / c)^0.75 - 1) / 0.75) for N generated. Our small
// runs learnt the dwarfs' policy early only with a small buffer (run C) and kept
// improving later only with a large one (runs E, G').
inline int64_t GrowingBufferSize(int64_t generated, int64_t start) {
  if (generated <= start) return generated;
  const double alpha = 0.75, beta = 0.4;
  return static_cast<int64_t>(
      start * (1 + beta * (std::pow(static_cast<double>(generated) / start, alpha) - 1) /
                       alpha));
}

// Our change: `num` distinct elements drawn uniformly from the newest `newest` that
// `buffer` holds (all it holds if fewer) — as CircularBuffer::Sample over all.
template <typename T>
std::vector<T> SampleNewest(const open_spiel::CircularBuffer<T>& buffer,
                            std::mt19937* rng, int64_t newest, int num) {
  const std::vector<T>& data = buffer.Data();
  const int64_t size = data.size(), added = buffer.TotalAdded();
  newest = std::min(newest, size);
  // Floyd's algorithm: num distinct offsets in [0, newest), each set equally likely.
  std::unordered_set<int64_t> offsets;
  for (int64_t j = newest - std::min<int64_t>(num, newest); j < newest; ++j) {
    const int64_t t = std::uniform_int_distribution<int64_t>(0, j)(*rng);
    offsets.insert(offsets.count(t) ? j : t);
  }
  std::vector<T> out;
  out.reserve(offsets.size());
  // The newest is the element added last, at index (added - 1) % size once full.
  for (int64_t offset : offsets) out.push_back(data[(added - 1 - offset) % size]);
  return out;
}

// Our change (thud/PLAN.md, Instrumentation): how a finished game ended, as the
// trainer logs it — "cutoff" if the trainer cut it off by its value, for Thud one
// of "turn_limit", "no_capture_limit", "dwarfs_gone", "trolls_gone",
// "no_legal_move" (THUD_RULES.md section 6), for other games "terminal".
std::string GameEnding(const open_spiel::State& state, bool cut_off);

}  // namespace torch_az
}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_ALPHA_ZERO_H_
