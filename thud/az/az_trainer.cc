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
// open_spiel/examples/alpha_zero_torch_example.cc at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#include <signal.h>
#include <cstdlib>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/flags/flag.h"
#include "open_spiel/abseil-cpp/absl/flags/parse.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/mcts.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/file.h"
#include "open_spiel/utils/init.h"
#include "open_spiel/utils/json.h"
#include "open_spiel/utils/thread.h"

ABSL_FLAG(std::string, game, "tic_tac_toe", "The name of the game to play.");
ABSL_FLAG(std::string, path, "/tmp/az", "Where to output the logs.");
ABSL_FLAG(std::string, graph_def, "",
          ("Where to get the graph. This could be from export_model.py, or "
           "from a checkpoint. If this is empty it'll create one."));
ABSL_FLAG(std::string, nn_model, "resnet",
          "Model torso type, can be resnet or mlp; or resnet_conv_policy, "
          "the residual model with a convolutional policy head (Thud only).");
ABSL_FLAG(int, nn_width, 128, "Width of the model, passed to export_model.py.");
ABSL_FLAG(int, nn_depth, 10, "Depth of the model, passed to export_model.py.");
ABSL_FLAG(double, uct_c, 2, "UCT exploration constant.");
ABSL_FLAG(double, temperature, 1,
          "Temperature for final move selection for early moves in training.");
ABSL_FLAG(double, temperature_drop, 10,  // Smaller than AZ due to short games.
          "Drop the temperature to 0 after this many moves.");
ABSL_FLAG(double, cutoff_probability, 0.8,
          ("Cut off rollouts early when above the cutoff value with this "
           "probability."));
ABSL_FLAG(double, cutoff_value, 0.95,
          "Cut off rollouts early when above this value.");
ABSL_FLAG(double, learning_rate, 0.0001, "Learning rate.");
ABSL_FLAG(double, weight_decay, 0.0001, "Weight decay.");
ABSL_FLAG(double, policy_alpha, 1, "What dirichlet noise alpha to use.");
ABSL_FLAG(double, policy_epsilon, 0.25, "What dirichlet noise epsilon to use.");
ABSL_FLAG(std::string, untried_move_value, "sibling_mean_minus_reduction",
          "How the search values a move it has not tried yet: upstream (0, an even "
          "game), sibling_mean_minus_reduction (KataGo's rule) or loss (AlphaZero's).");
ABSL_FLAG(double, untried_move_reduction, 0.2,
          "The reduction of sibling_mean_minus_reduction.");
ABSL_FLAG(std::string, player_simulations, "",
          "Per player, comma-separated (\"400,100\"): each self-play search's "
          "simulations for the player to move at its root; empty or a missing "
          "entry: max_simulations.");
ABSL_FLAG(std::string, player_policy_temperature, "",
          "Per player, comma-separated (\"1.5,1\"): Leela Chess Zero's policy "
          "softmax temperature at that player's nodes (above 1 flattens the prior "
          "the search uses); empty: 1, as upstream.");
ABSL_FLAG(double, alphabeta_share, 0,
          "The share of each actor's recorded positions from games against "
          "OpenSpiel's alpha-beta search (material), which plays the trolls in every "
          "other one; only the network's positions are recorded. 0: self-play only, "
          "as upstream.");
ABSL_FLAG(std::string, player_policy_alpha, "",
          "The root noise's Dirichlet alpha per player to move at the root, comma-"
          "separated; empty or a missing second entry: policy_alpha.");
ABSL_FLAG(std::string, player_policy_epsilon, "",
          "The root noise's weight per player to move at the root, comma-separated "
          "(\"0,0.25\": none in the dwarfs' self-play searches); empty or a missing "
          "second entry: policy_epsilon.");
ABSL_FLAG(std::string, alphabeta_depth, "2",
          "The alpha-beta search's depth in plies, per player it plays, comma-"
          "separated (\"2,1\": 2 as the dwarfs, 1 as the trolls); one value for both.");
ABSL_FLAG(std::string, alphabeta_player, "search",
          "How the training opponent plays: \"search\", OpenSpiel's alpha-beta with random "
          "values at its leaves, or \"teacher\", kickstarting's teacher as a player (its fast "
          "search, a move drawn among those it scores best); per player it plays, comma-"
          "separated (\"search,teacher\": the teacher as the trolls), one value for both.");
ABSL_FLAG(bool, alphabeta_finer, false,
          "The training opponent with kickstarting's teacher's finer evaluation (teacher_threat, "
          "teacher_threat_weights, and with kickstart_ties=positional teacher_terms_weights); "
          "needs alphabeta_player=teacher.");
ABSL_FLAG(double, kickstart_weight, 0,
          "Kickstarting: each recorded position's policy target is (1 - w) x the "
          "search's visits + w x a teacher's (alpha-beta's move scores, softmax); 0: "
          "the visits alone, as upstream.");
ABSL_FLAG(std::string, player_kickstart_weight, "",
          "Kickstart weights per player to move, comma-separated (\"0.7,0.3\": the "
          "dwarfs' positions 0.7, the trolls' 0.3); empty or a missing second entry: "
          "kickstart_weight.");
ABSL_FLAG(int, kickstart_depth, 2, "The teacher's alpha-beta depth, in plies.");
ABSL_FLAG(std::string, player_kickstart_depth, "",
          "The teacher's depth per player to move, comma-separated (\"4,5\": the dwarfs' "
          "positions 4 plies, the trolls' 5); empty: kickstart_depth for both.");
ABSL_FLAG(double, kickstart_temperature, 1,
          "The teacher's softmax temperature, in points of material.");
ABSL_FLAG(std::string, kickstart_ties, "even",
          "How the teacher shares moves with the same score: even (the softmax's), search "
          "(by the search's visits within them) or positional (by its positional terms, "
          "teacher_terms_weights).");
ABSL_FLAG(std::string, teacher_threat, "off",
          "The teacher's threat term at its search's frontier: off, scan or captures "
          "(material_search.h; thud/PLAN.md, the teacher's finer evaluation).");
ABSL_FLAG(std::string, teacher_threat_weights, "",
          "The threat term's weights for the dwarfs and the trolls at the frontier, \"WD,WT\" "
          "or one for both, in points per point threatened; empty with teacher_threat=off.");
ABSL_FLAG(std::string, teacher_terms_weights, "",
          "With kickstart_ties=positional, the positional terms' weights \"REACH,PAIRS\" "
          "(thud/az/teacher_terms.h), in points of final margin from the dwarfs' view.");
ABSL_FLAG(int, kickstart_root_margin, 0,
          "The teacher's root window: moves this many points or more below the best get a "
          "bound (at most best - margin) instead of their score; 0: every score exact.");
ABSL_FLAG(std::string, policy_target, "visits",
          "Each recorded position's policy target: visits (the root's visit counts) or "
          "completed_q (Gumbel AlphaZero's completed Q, from the root's values).");
ABSL_FLAG(bool, gumbel_search, false,
          "Self-play's searches as Gumbel AlphaZero's: sequential halving at the root over "
          "--gumbel_considered sampled actions, the move the halving's winner, the completed-Q "
          "policy target.");
ABSL_FLAG(int, gumbel_considered, 16, "Gumbel search: the actions sampled at the root.");
ABSL_FLAG(double, gumbel_scale, 1, "Gumbel search: the Gumbel noise's scale (0: none).");
ABSL_FLAG(int, learner_batches, 0,
          "Batches each learning step trains on; 0: one pass over the replay buffer "
          "(its size / train_batch_size), as upstream.");
ABSL_FLAG(bool, symmetry_augmentation, false,
          "Train on each sampled position turned or mirrored by a random one of "
          "Thud's 8 board symmetries; false as upstream.");
ABSL_FLAG(int, replay_buffer_start_size, 0,
          "A growing buffer: the learner samples only the newest positions stored, "
          "all while at most this many were generated, then more by KataGo's rule "
          "up to replay_buffer_size (thud/az/alpha_zero.h, GrowingBufferSize); 0: "
          "every position stored, as upstream.");
ABSL_FLAG(bool, policy_target_pruning, false,
          "KataGo's forced playouts and policy target pruning in self-play: the "
          "policy target leaves out the playouts root noise forced; false as "
          "upstream.");
// Added (thud/PLAN.md, the GPU readiness checklist): a learning-rate schedule and the
// value-loss weight (AlphaZeroConfig in thud/az/alpha_zero.h).
ABSL_FLAG(int, lr_warmup_steps, 0,
          "Learning-rate warm-up: the rate rises linearly to the network's own over "
          "this many learning steps (0: none).");
ABSL_FLAG(int, lr_warmup_start, 1, "The learning step the warm-up starts at.");
ABSL_FLAG(std::string, lr_schedule, "",
          "Step-wise learning-rate factors, STEP:FACTOR,... (each from its step on, "
          "times the network's rate); empty: none.");
ABSL_FLAG(double, playout_cap_full_share, 1,
          "Playout cap randomisation (KataGo): the share of the network's moves searched "
          "in full and recorded; the rest fast, not recorded (1: all in full).");
ABSL_FLAG(int, playout_cap_fast_simulations, 0,
          "The fast searches' simulations (no root noise), if playout_cap_full_share < 1.");
ABSL_FLAG(bool, tree_reuse, false,
          "Self-play's searches start from the subtree the previous search grew under the "
          "move played (one tree for both sides); false: a fresh root every move.");
ABSL_FLAG(std::string, deep_search, "off",
          "The surprise search (2026-11-21): a share of the network's self-play searches "
          "continued to a deeper budget — off, surprise (those whose KL(visits || prior) "
          "reaches the share's quantile of the side's latest deep_search_window) or random.");
ABSL_FLAG(std::string, deep_search_share, "0.25",
          "The share of the network's searches deepened: one value or one a side (\"0.25\").");
ABSL_FLAG(std::string, deep_search_simulations, "",
          "The deepened search's whole budget: one value or one a side (\"800,400\").");
ABSL_FLAG(int, deep_search_window, 4000,
          "The surprises a side's threshold is taken from: its latest searches, every actor's.");
ABSL_FLAG(double, late_temperature, 0,
          "Late sampling (2026-11-23): from temperature_drop to late_temperature_drop (plies) "
          "the move drawn from the root's visits at this temperature, the target unchanged; "
          "0: the most-visited move from temperature_drop on, as before.");
ABSL_FLAG(int, late_temperature_drop, 0,
          "The ply from which the most-visited move is played again (late_temperature > 0).");
ABSL_FLAG(bool, counter_game_limit, false,
          "The quiet-turn counter (2026-11-26) read as the game's observation gives it, over the "
          "game's limit (the old reading); false: as the turns left, capped at 100 — the same at "
          "self-play's limit of 100 (thud/az/network_observation.h).");
ABSL_FLAG(int, max_memory_mb, 10,
          "The self-play searches' memory limit in MB, beyond which a search garbage-"
          "collects rarely visited subtrees (10: upstream's).");
ABSL_FLAG(double, value_loss_weight, 1,
          "The value loss's weight in each learning step (1: upstream's).");
ABSL_FLAG(std::string, inference_precision, "float32",
          "The networks' inference: float32 (upstream's), mixed (the trunk in bfloat16, "
          "the heads in float32) or bfloat16; learning stays in float32.");
ABSL_FLAG(std::string, inference_layout, "plain",
          "The networks' inference copy: plain (as before), folded (the batch norms folded "
          "into the convolutions), channels_last or folded_channels_last; learning and the "
          "saved networks unchanged.");
ABSL_FLAG(int, learner_threads, 0,
          "The learner's LibTorch threads; the inference threads keep OMP_NUM_THREADS "
          "(0: the learner too, as before). Needs inference threads (batches above 1).");
ABSL_FLAG(int, replay_buffer_size, 1 << 16,
          "How many states to store in the replay buffer.");
ABSL_FLAG(double, replay_buffer_reuse, 3,
          "How many times to reuse each state in the replay buffer.");
ABSL_FLAG(int, checkpoint_freq, 100, "Save a checkpoint every N steps.");
ABSL_FLAG(int, max_simulations, 300, "How many simulations to run.");
ABSL_FLAG(int, train_batch_size, 1 << 10,
          "How many states to learn from per batch.");
ABSL_FLAG(int, inference_batch_size, 1,
          "How many threads to wait for for inference.");
ABSL_FLAG(int, inference_threads, 0, "How many threads to run inference.");
ABSL_FLAG(int, inference_cache, 1 << 18,
          "Whether to cache the results from inference.");
ABSL_FLAG(std::string, devices, "/cpu:0",
          "Comma separated list of devices. The first device listed is used "
          "also as the learner. Allowable device names: cpu, cuda:0, cuda:1, "
          "cuda:2, cuda:3, ... Where cuda:n implies the n'th GPU resource.");
ABSL_FLAG(bool, explicit_learning, false,
          "The way the first device handles learning, either 'false' "
          "(while learning, the first device also takes on inference "
          "requests), or 'true' (while learning, the first device does "
          "not take on inference requests) which can only be used when "
          "multiple devices are available).");
ABSL_FLAG(bool, verbose, false, "Show the MCTS stats of possible moves.");
ABSL_FLAG(int, actors, 4, "How many actors to run.");
ABSL_FLAG(int, evaluators, 2, "How many evaluators to run.");
ABSL_FLAG(int, eval_levels, 7,
          ("Play evaluation games vs MCTS+Solver, with max_simulations*10^(n/2)"
           " simulations for n in range(eval_levels). Default of 7 means "
           "running mcts with up to 1000 times more simulations."));
ABSL_FLAG(int, max_steps, 0, "How many learn steps to run.");
ABSL_FLAG(int, evaluation_window, 100,
          "Number of games to average results over.");

open_spiel::StopToken stop_token;

void signal_handler(int s) {
  if (stop_token.StopRequested()) {
    exit(1);
  } else {
    stop_token.Stop();
  }
}

void signal_installer() {
  struct sigaction sigIntHandler;
  sigIntHandler.sa_handler = signal_handler;
  sigemptyset(&sigIntHandler.sa_mask);
  sigIntHandler.sa_flags = 0;
  sigaction(SIGINT, &sigIntHandler, nullptr);
}

int main(int argc, char** argv) {
  open_spiel::Init("", &argc, &argv, true);

  std::vector<char*> positional_args = absl::ParseCommandLine(argc, argv);
  signal_installer();

  bool resuming;
  open_spiel::thud_az::torch_az::AlphaZeroConfig config;

  if (positional_args.size() > 1) {
    // Resume training from a checkpoint.
    resuming = true;

    if (positional_args.size() > 2) {
      open_spiel::SpielFatalError(
          "Specify only a path to a config.json to resume training.");
    }

    open_spiel::file::File config_file(positional_args[1], "r");
    std::string config_string = config_file.ReadContents();
    open_spiel::json::Object config_json = open_spiel::json::FromString(
        config_string).value().GetObject();

    config.FromJson(config_json);
  } else {
    // Start training from scratch.
    resuming = false;

    config.game = absl::GetFlag(FLAGS_game);
    config.path = absl::GetFlag(FLAGS_path);
    config.graph_def = absl::GetFlag(FLAGS_graph_def);
    config.nn_model = absl::GetFlag(FLAGS_nn_model);
    config.nn_width = absl::GetFlag(FLAGS_nn_width);
    config.nn_depth = absl::GetFlag(FLAGS_nn_depth);
    config.devices = absl::GetFlag(FLAGS_devices);
    config.explicit_learning = absl::GetFlag(FLAGS_explicit_learning);
    config.learning_rate = absl::GetFlag(FLAGS_learning_rate);
    config.weight_decay = absl::GetFlag(FLAGS_weight_decay);
    config.train_batch_size = absl::GetFlag(FLAGS_train_batch_size);
    config.replay_buffer_size = absl::GetFlag(FLAGS_replay_buffer_size);
    config.replay_buffer_reuse = absl::GetFlag(FLAGS_replay_buffer_reuse);
    config.checkpoint_freq = absl::GetFlag(FLAGS_checkpoint_freq);
    config.evaluation_window = absl::GetFlag(FLAGS_evaluation_window);
    config.uct_c = absl::GetFlag(FLAGS_uct_c);
    config.max_simulations = absl::GetFlag(FLAGS_max_simulations);
    config.train_batch_size = absl::GetFlag(FLAGS_train_batch_size);
    config.inference_batch_size = absl::GetFlag(FLAGS_inference_batch_size);
    config.inference_threads = absl::GetFlag(FLAGS_inference_threads);
    config.inference_cache = absl::GetFlag(FLAGS_inference_cache);
    config.policy_alpha = absl::GetFlag(FLAGS_policy_alpha);
    config.policy_epsilon = absl::GetFlag(FLAGS_policy_epsilon);
    config.untried_move_value = absl::GetFlag(FLAGS_untried_move_value);
    config.untried_move_reduction = absl::GetFlag(FLAGS_untried_move_reduction);
    config.player_simulations = absl::GetFlag(FLAGS_player_simulations);
    config.player_policy_temperature = absl::GetFlag(FLAGS_player_policy_temperature);
    config.alphabeta_share = absl::GetFlag(FLAGS_alphabeta_share);
    config.player_policy_alpha = absl::GetFlag(FLAGS_player_policy_alpha);
    config.player_policy_epsilon = absl::GetFlag(FLAGS_player_policy_epsilon);
    config.alphabeta_depth = absl::GetFlag(FLAGS_alphabeta_depth);
    config.alphabeta_player = absl::GetFlag(FLAGS_alphabeta_player);
    config.alphabeta_finer = absl::GetFlag(FLAGS_alphabeta_finer);

    config.kickstart_weight = absl::GetFlag(FLAGS_kickstart_weight);
    config.player_kickstart_weight = absl::GetFlag(FLAGS_player_kickstart_weight);
    config.kickstart_depth = absl::GetFlag(FLAGS_kickstart_depth);
    config.player_kickstart_depth = absl::GetFlag(FLAGS_player_kickstart_depth);
    config.kickstart_temperature = absl::GetFlag(FLAGS_kickstart_temperature);
    config.kickstart_ties = absl::GetFlag(FLAGS_kickstart_ties);
    SPIEL_CHECK_TRUE(config.kickstart_ties == "even" || config.kickstart_ties == "search" ||
                     config.kickstart_ties == "positional");
    config.teacher_threat = absl::GetFlag(FLAGS_teacher_threat);
    config.teacher_threat_weights = absl::GetFlag(FLAGS_teacher_threat_weights);
    config.teacher_terms_weights = absl::GetFlag(FLAGS_teacher_terms_weights);
    config.kickstart_root_margin = absl::GetFlag(FLAGS_kickstart_root_margin);
    config.policy_target = absl::GetFlag(FLAGS_policy_target);
    config.gumbel_search = absl::GetFlag(FLAGS_gumbel_search);
    config.gumbel_considered = absl::GetFlag(FLAGS_gumbel_considered);
    config.gumbel_scale = absl::GetFlag(FLAGS_gumbel_scale);
    SPIEL_CHECK_GE(config.kickstart_root_margin, 0);
    for (int p = 0; p < 2; ++p) {  // Stops here, not in an actor, on a malformed list.
      open_spiel::thud_az::torch_az::AlphaBetaDepth(config, p);
      open_spiel::thud_az::torch_az::AlphaBetaMode(config, p);
    }
    {  // The same for the teacher's finer evaluation (2026-11-04).
      std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
      open_spiel::thud_az::AlphaBetaPlayer check(*game, 1);
      open_spiel::thud_az::torch_az::ConfigureTeacher(config, &check);
    }
    open_spiel::thud_az::torch_az::KickstartDepths(config);  // The same.
    config.learner_batches = absl::GetFlag(FLAGS_learner_batches);
    config.symmetry_augmentation = absl::GetFlag(FLAGS_symmetry_augmentation);
    config.policy_target_pruning = absl::GetFlag(FLAGS_policy_target_pruning);
    config.replay_buffer_start_size = absl::GetFlag(FLAGS_replay_buffer_start_size);
    config.lr_warmup_steps = absl::GetFlag(FLAGS_lr_warmup_steps);
    config.lr_warmup_start = absl::GetFlag(FLAGS_lr_warmup_start);
    config.lr_schedule = absl::GetFlag(FLAGS_lr_schedule);
    config.value_loss_weight = absl::GetFlag(FLAGS_value_loss_weight);
    config.inference_precision = absl::GetFlag(FLAGS_inference_precision);
    config.inference_layout = absl::GetFlag(FLAGS_inference_layout);
    config.learner_threads = absl::GetFlag(FLAGS_learner_threads);
    config.playout_cap_full_share = absl::GetFlag(FLAGS_playout_cap_full_share);
    config.playout_cap_fast_simulations = absl::GetFlag(FLAGS_playout_cap_fast_simulations);
    config.max_memory_mb = absl::GetFlag(FLAGS_max_memory_mb);
    config.tree_reuse = absl::GetFlag(FLAGS_tree_reuse);
    config.deep_search = absl::GetFlag(FLAGS_deep_search);
    config.deep_search_share = absl::GetFlag(FLAGS_deep_search_share);
    config.deep_search_simulations = absl::GetFlag(FLAGS_deep_search_simulations);
    config.deep_search_window = absl::GetFlag(FLAGS_deep_search_window);
    config.late_temperature = absl::GetFlag(FLAGS_late_temperature);
    config.late_temperature_drop = absl::GetFlag(FLAGS_late_temperature_drop);
    config.counter_game_limit = absl::GetFlag(FLAGS_counter_game_limit);
    if (config.playout_cap_full_share < 1) {  // Stops here, not in an actor.
      SPIEL_CHECK_GT(config.playout_cap_full_share, 0);
      SPIEL_CHECK_GT(config.playout_cap_fast_simulations, 0);
    }
    // Stops here, not in the learner after the first games, on a malformed schedule.
    open_spiel::thud_az::torch_az::LearningRateFactor(config, 1);
    open_spiel::thud_az::UntriedMoveValueFromString(
        config.untried_move_value);  // Fails early if unknown.
    config.temperature = absl::GetFlag(FLAGS_temperature);
    config.temperature_drop = absl::GetFlag(FLAGS_temperature_drop);
    config.cutoff_probability = absl::GetFlag(FLAGS_cutoff_probability);
    config.cutoff_value = absl::GetFlag(FLAGS_cutoff_value);
    config.actors = absl::GetFlag(FLAGS_actors);
    config.evaluators = absl::GetFlag(FLAGS_evaluators);
    config.eval_levels = absl::GetFlag(FLAGS_eval_levels);
    config.max_steps = absl::GetFlag(FLAGS_max_steps);
  }
  {  // Our change (2026-11-07): stops here, not in an actor, on a training opponent that
     // cannot be built (alphabeta_finer without the teacher mode or the teacher's finer
     // evaluation) — for a fresh run and for a config.json alike.
    std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
    for (int p = 0; p < 2; ++p) open_spiel::thud_az::torch_az::MakeOpponent(config, *game, p);
  }

  return !AlphaZero(config, &stop_token, resuming);
}
