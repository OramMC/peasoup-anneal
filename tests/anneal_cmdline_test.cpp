#include "utils/cmdline.hpp"
#include <cassert>
#include <string>

int main() {
  const char* input[] = {
      "peasoup", "-i", "data.fil", "--anneal_search",
      "--anneal_n_min", "0.001", "--anneal_n_max", "0.002",
      "--anneal_a1_min", "0.1", "--anneal_a1_max", "1.5",
      "--anneal_chains", "12", "--anneal_iterations", "25",
      "--anneal_seed", "2026", "--anneal_final_temperature_ratio", "0.4",
      "--anneal_cooling_power", "2", "--anneal_init", "stratified",
      "--anneal_step", "0.07", "--anneal_explore_chains", "2",
      "--anneal_refine_chains", "4", "--anneal_explore_step", "0.25",
      "--anneal_refine_step", "0.001", "--anneal_refine_start", "0.6",
      "--anneal_refine_separation_hz", "0.03",
      "--anneal_mode", "jerk", "--anneal_acc_min", "-50",
      "--anneal_acc_max", "50", "--anneal_jerk_min", "-0.1",
      "--anneal_jerk_max", "0.1",
      "--anneal_score_only", "--anneal_profile_steps",
      "--frequency_mask_file", "known_pulsars.txt"};
  char* argv[sizeof(input) / sizeof(input[0])];
  for (std::size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i)
    argv[i] = const_cast<char*>(input[i]);
  CmdLineOptions args;
  assert(read_cmdline_options(args, sizeof(argv) / sizeof(argv[0]), argv));
  assert(args.anneal_search);
  assert(args.anneal_score_only);
  assert(args.anneal_profile_steps);
  assert(args.anneal_n_min == 0.001);
  assert(args.anneal_n_max == 0.002);
  assert(args.anneal_a1_min == 0.1);
  assert(args.anneal_a1_max == 1.5);
  assert(args.anneal_chains == 12);
  assert(args.anneal_iterations == 25);
  assert(args.anneal_seed == 2026);
  assert(args.anneal_final_temperature_ratio == 0.4);
  assert(args.anneal_cooling_power == 2.0);
  assert(args.anneal_step == 0.07 && args.anneal_explore_chains == 2);
  assert(args.anneal_refine_chains == 4 && args.anneal_explore_step == 0.25);
  assert(args.anneal_refine_step == 0.001 && args.anneal_refine_start == 0.6);
  assert(args.anneal_refine_separation_hz == 0.03);
  assert(args.anneal_init == "stratified");
  assert(args.anneal_mode == "jerk");
  assert(args.anneal_acc_min == -50.0 && args.anneal_acc_max == 50.0);
  assert(args.anneal_jerk_min == -0.1 && args.anneal_jerk_max == 0.1);
  assert(args.frequency_mask_file == "known_pulsars.txt");

  const char* regular_input[] = {"peasoup", "-i", "data.fil", "--anneal_search"};
  char* regular_argv[sizeof(regular_input) / sizeof(regular_input[0])];
  for (std::size_t i = 0; i < sizeof(regular_input) / sizeof(regular_input[0]); ++i)
    regular_argv[i] = const_cast<char*>(regular_input[i]);
  CmdLineOptions regular_args;
  assert(read_cmdline_options(regular_args,
                              sizeof(regular_argv) / sizeof(regular_argv[0]),
                              regular_argv));
  assert(!regular_args.anneal_score_only);
  assert(!regular_args.anneal_profile_steps);
  assert(regular_args.anneal_final_temperature_ratio == 0.05);
  assert(regular_args.anneal_cooling_power == 1.0);
  assert(regular_args.anneal_step == 0.05);
  assert(regular_args.anneal_explore_chains == 0);
  assert(regular_args.anneal_refine_chains == 0);
  assert(regular_args.anneal_explore_step == 0.15);
  assert(regular_args.anneal_refine_step == 0.005);
  assert(regular_args.anneal_refine_start == 0.5);
  assert(regular_args.anneal_refine_separation_hz == 0.010);
  assert(regular_args.anneal_init == "random");
  assert(regular_args.anneal_mode == "orbit");
}
