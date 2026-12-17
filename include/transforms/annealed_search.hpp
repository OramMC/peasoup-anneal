#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

struct CircularOrbit {
  double n;
  double a1;
  double phi;
  double acc = 0.0;
  double jerk = 0.0;
};

enum class AnnealMode { Orbit, Acc, Jerk };
enum class AnnealInitialization { Random, Stratified };

struct TemplateScore {
  float snr = -std::numeric_limits<float>::infinity();
  float frequency = 0.0f;
  int nh = -1;

  bool valid() const { return std::isfinite(snr); }
};

struct AnnealBounds {
  double n_min;
  double n_max;
  double a1_min;
  double a1_max;
  double acc_min = 0.0;
  double acc_max = 0.0;
  double jerk_min = 0.0;
  double jerk_max = 0.0;
};

struct AnnealConfig {
  AnnealBounds bounds;
  int chains = 128;
  int iterations = 100;
  std::uint64_t seed = 1;
  double final_temperature_ratio = 0.05;
  AnnealMode mode = AnnealMode::Orbit;
  double cooling_power = 1.0;
  AnnealInitialization initialization = AnnealInitialization::Random;
  // Gaussian standard deviations as fractions of each parameter's full range.
  double step = 0.05;
  int explore_chains = 0;
  int refine_chains = 0;
  double explore_step = 0.15;
  double refine_step = 0.005;
  double refine_start = 0.5;
  double refine_separation_hz = 0.010;

  bool mixed() const { return explore_chains != 0 || refine_chains != 0; }
};

struct AnnealMove {
  enum Kind { Initial = 0, Local = 1, Difference = 2, Explore = 3, Refine = 4 };
  Kind kind;
  double sigma;  // Fractional Gaussian width, or jitter for a difference move.
  std::size_t center;  // Refine uses this chain's previous best, others its current.
};

struct AnnealChain {
  CircularOrbit current;
  TemplateScore current_score;
  CircularOrbit best;
  TemplateScore best_score;
  int best_generation = 0;
};

class AnnealedSearch {
  static constexpr double two_pi = 6.28318530717958647692;
  AnnealConfig config;
  std::mt19937_64 rng;
  std::uniform_real_distribution<double> unit{0.0, 1.0};
  std::normal_distribution<double> normal{0.0, 1.0};
  std::vector<AnnealMove> moves;

  static double reflect(double value, double low, double high) {
    const double width = high - low;
    double offset = std::fmod(value - low, 2.0 * width);
    if (offset < 0.0) offset += 2.0 * width;
    return offset <= width ? low + offset : high - (offset - width);
  }

  static double wrap_phase(double value) {
    value = std::fmod(value, two_pi);
    return value < 0.0 ? value + two_pi : value;
  }

  static double phase_difference(double a, double b) {
    double delta = std::remainder(a - b, two_pi);
    return delta;
  }

  template <typename Coordinate>
  CircularOrbit initial_template(Coordinate coordinate) {
    const auto& b = config.bounds;
    if (config.mode != AnnealMode::Orbit)
      return {0.0, 0.0, 0.0,
              b.acc_min + coordinate(0) * (b.acc_max - b.acc_min),
              config.mode == AnnealMode::Jerk
                  ? b.jerk_min + coordinate(1) * (b.jerk_max - b.jerk_min) : 0.0};
    return {b.n_min + coordinate(0) * (b.n_max - b.n_min),
            b.a1_min + coordinate(1) * (b.a1_max - b.a1_min),
            two_pi * coordinate(2)};
  }

  void initialize(std::vector<AnnealChain>& chains) {
    if (config.initialization == AnnealInitialization::Random) {
      for (auto& chain : chains)
        chain.current = initial_template([&](int) { return unit(rng); });
      return;
    }
    const int dimensions = config.mode == AnnealMode::Orbit ? 3 :
                           config.mode == AnnealMode::Jerk ? 2 : 1;
    std::vector<std::vector<int>> strata(dimensions, std::vector<int>(config.chains));
    for (auto& axis : strata) {
      std::iota(axis.begin(), axis.end(), 0);
      std::shuffle(axis.begin(), axis.end(), rng);
    }
    for (std::size_t i = 0; i < chains.size(); ++i) {
      chains[i].current = initial_template([&](int axis) {
        return (strata[axis][i] + unit(rng)) / config.chains;
      });
    }
  }

  // Choose distinct peaks only from completed generations. Ties favor lower IDs.
  std::vector<std::size_t> refinement_centers(const std::vector<AnnealChain>& chains) const {
    std::vector<std::size_t> ranked, selected;
    for (std::size_t i = 0; i < chains.size(); ++i) {
      const auto& score = chains[i].best_score;
      if (score.valid() && std::isfinite(score.frequency) && score.frequency > 0)
        ranked.push_back(i);
    }
    std::stable_sort(ranked.begin(), ranked.end(), [&](std::size_t i, std::size_t j) {
      return chains[i].best_score.snr > chains[j].best_score.snr;
    });
    std::set<double> frequencies;
    for (auto i : ranked) {
      const double f = chains[i].best_score.frequency;
      auto it = frequencies.lower_bound(f - config.refine_separation_hz);
      if (it != frequencies.end() && *it <= f + config.refine_separation_hz) continue;
      frequencies.insert(f);
      selected.push_back(i);
      if (selected.size() == static_cast<std::size_t>(config.refine_chains)) break;
    }
    return selected;
  }

  CircularOrbit propose(std::size_t index, const std::vector<AnnealChain>& snapshot,
                        bool split, const std::vector<std::size_t>& centers,
                        double fine_sigma) {
    const auto& b = config.bounds;
    const auto first_fine = snapshot.size() - config.refine_chains;
    const bool refine = index >= first_fine && index - first_fine < centers.size();
    const bool explore = split && index < static_cast<std::size_t>(config.explore_chains);
    const auto center = refine ? centers[index - first_fine] : index;
    CircularOrbit proposal = refine ? snapshot[center].best : snapshot[index].current;
    // Unassigned refiners keep exploring with the ordinary kernel.
    if (!refine && snapshot.size() >= 3 && unit(rng) < 0.30) {
      moves[index] = {AnnealMove::Difference, 0.01, index};
      std::uniform_int_distribution<std::size_t> pick(0, snapshot.size() - 1);
      std::size_t first, second;
      do { first = pick(rng); } while (first == index);
      do { second = pick(rng); } while (second == index || second == first);
      const double gamma = 2.38 / std::sqrt(
          config.mode == AnnealMode::Orbit ? 6.0 :
          config.mode == AnnealMode::Acc ? 2.0 : 4.0);
      const auto& a = snapshot[first].current;
      const auto& c = snapshot[second].current;
      if (config.mode == AnnealMode::Orbit) {
        proposal.n += gamma * (a.n - c.n) + 0.01 * (b.n_max - b.n_min) * normal(rng);
        proposal.a1 += gamma * (a.a1 - c.a1) + 0.01 * (b.a1_max - b.a1_min) * normal(rng);
        proposal.phi += gamma * phase_difference(a.phi, c.phi) + 0.01 * two_pi * normal(rng);
      } else {
        proposal.acc += gamma * (a.acc - c.acc) +
            0.01 * (b.acc_max - b.acc_min) * normal(rng);
        if (config.mode == AnnealMode::Jerk)
          proposal.jerk += gamma * (a.jerk - c.jerk) +
              0.01 * (b.jerk_max - b.jerk_min) * normal(rng);
      }
    } else {
      const double sigma = refine ? fine_sigma : explore ? config.explore_step : config.step;
      moves[index] = {refine ? AnnealMove::Refine : explore ? AnnealMove::Explore :
                      AnnealMove::Local, sigma, center};
      if (config.mode == AnnealMode::Orbit) {
        proposal.n += sigma * (b.n_max - b.n_min) * normal(rng);
        proposal.a1 += sigma * (b.a1_max - b.a1_min) * normal(rng);
        proposal.phi += sigma * two_pi * normal(rng);
      } else {
        proposal.acc += sigma * (b.acc_max - b.acc_min) * normal(rng);
        if (config.mode == AnnealMode::Jerk)
          proposal.jerk += sigma * (b.jerk_max - b.jerk_min) * normal(rng);
      }
    }
    if (config.mode == AnnealMode::Orbit) {
      proposal.n = reflect(proposal.n, b.n_min, b.n_max);
      proposal.a1 = reflect(proposal.a1, b.a1_min, b.a1_max);
      proposal.phi = wrap_phase(proposal.phi);
    } else {
      proposal.acc = reflect(proposal.acc, b.acc_min, b.acc_max);
      if (config.mode == AnnealMode::Jerk)
        proposal.jerk = reflect(proposal.jerk, b.jerk_min, b.jerk_max);
    }
    return proposal;
  }

  double initial_temperature(const std::vector<AnnealChain>& chains,
                             const std::vector<TemplateScore>& proposals) {
    std::vector<double> losses;
    for (std::size_t i = 0; i < chains.size(); ++i) {
      if (chains[i].current_score.valid() && proposals[i].valid() &&
          proposals[i].snr < chains[i].current_score.snr) {
        losses.push_back(chains[i].current_score.snr - proposals[i].snr);
      }
    }
    if (losses.empty()) return 1.0;
    const auto middle = losses.begin() + losses.size() / 2;
    std::nth_element(losses.begin(), middle, losses.end());
    return std::max(1e-6, *middle / std::log(2.0));
  }

public:
  const AnnealMove& move(std::size_t index) const { return moves.at(index); }

  explicit AnnealedSearch(AnnealConfig settings)
      : config(settings), rng(settings.seed) {
    const auto& b = config.bounds;
    if (config.chains < 1 || config.explore_chains < 0 || config.refine_chains < 0 ||
        config.explore_chains > config.chains - config.refine_chains)
      throw std::invalid_argument("Mixed chain counts must be nonnegative and fit within --anneal_chains");
    auto width = [](double v) { return v > 0.0 && v <= 1.0; };
    if (!width(config.step) || !width(config.explore_step) || !width(config.refine_step) ||
        (config.explore_chains && config.explore_step < config.step) ||
        (config.refine_chains && config.refine_step > config.step))
      throw std::invalid_argument("Use fractional widths in (0,1] with refine_step <= step <= explore_step for active groups");
    if (!(config.refine_start >= 0 && config.refine_start < 1) ||
        !std::isfinite(config.refine_separation_hz) || config.refine_separation_hz < 0)
      throw std::invalid_argument("Use --anneal_refine_start in [0,1) and finite nonnegative --anneal_refine_separation_hz");
    // Zero update rounds are useful as an equal-budget random-search control.
    if (config.chains < 1 || config.iterations < 0 ||
        !std::isfinite(config.final_temperature_ratio) ||
        config.final_temperature_ratio <= 0.0 ||
        config.final_temperature_ratio > 1.0 ||
        !std::isfinite(config.cooling_power) || config.cooling_power <= 0.0 ||
        (config.mode == AnnealMode::Orbit &&
         (!std::isfinite(b.n_min) || !std::isfinite(b.n_max) ||
          !std::isfinite(b.a1_min) || !std::isfinite(b.a1_max) ||
          b.n_min <= 0.0 || b.n_max <= b.n_min ||
          b.a1_min < 0.0 || b.a1_max <= b.a1_min)) ||
        (config.mode != AnnealMode::Orbit &&
         (!std::isfinite(b.acc_min) || !std::isfinite(b.acc_max) ||
          b.acc_max <= b.acc_min)) ||
        (config.mode == AnnealMode::Jerk &&
         (!std::isfinite(b.jerk_min) || !std::isfinite(b.jerk_max) ||
          b.jerk_max <= b.jerk_min))) {
      throw std::invalid_argument("Invalid annealed-search bounds or chain/iteration count");
    }
  }

  // Evaluations for a generation finish before any chain is updated.
  // record(generation, chain_id, proposal, proposal_score, accepted,
  //        current, current_score, best, best_score, temperature).
  // on_generation(generation, proposal_cpu_seconds, update_cpu_seconds) runs
  // after all records for that generation; CPU timing is optional.
  template <typename Evaluate, typename Record, typename OnGeneration>
  std::vector<AnnealChain> run(Evaluate evaluate, Record record,
                               OnGeneration on_generation, bool profile_cpu) {
    using Clock = std::chrono::steady_clock;
    auto seconds_since = [](Clock::time_point start) {
      return std::chrono::duration<double>(Clock::now() - start).count();
    };
    std::vector<AnnealChain> chains(config.chains);
    moves.resize(chains.size());
    const auto initial_proposal_start = profile_cpu ? Clock::now() : Clock::time_point{};
    initialize(chains);
    const double initial_proposal_seconds = profile_cpu
        ? seconds_since(initial_proposal_start) : 0.0;
    for (auto& chain : chains) {
      chain.current_score = evaluate(chain.current);
      chain.best = chain.current;
      chain.best_score = chain.current_score;
    }
    for (std::size_t i = 0; i < chains.size(); ++i) {
      const auto& c = chains[i];
      moves[i] = {AnnealMove::Initial, 0.0, i};
      record(0, i, c.current, c.current_score, true,
             c.current, c.current_score, c.best, c.best_score, 0.0);
    }
    on_generation(0, initial_proposal_seconds, 0.0);

    double temperature_start = 1.0;
    for (int generation = 1; generation <= config.iterations; ++generation) {
      std::vector<CircularOrbit> proposals(chains.size());
      const auto proposal_start = profile_cpu ? Clock::now() : Clock::time_point{};
      // Keep generation 1 common for paired initial-temperature calibration.
      const double fraction = config.iterations == 1 ? 0.0 :
          static_cast<double>(generation - 1) / (config.iterations - 1);
      std::vector<std::size_t> centers;
      double fine_sigma = config.step;
      if (config.refine_chains && fraction > config.refine_start) {
        centers = refinement_centers(chains);
        const double progress = (fraction - config.refine_start) / (1.0 - config.refine_start);
        fine_sigma = config.step * std::pow(config.refine_step / config.step, progress);
      }
      for (std::size_t i = 0; i < chains.size(); ++i)
        proposals[i] = propose(i, chains, generation > 1, centers, fine_sigma);
      const double proposal_seconds = profile_cpu ? seconds_since(proposal_start) : 0.0;
      std::vector<TemplateScore> scores(chains.size());
      for (std::size_t i = 0; i < chains.size(); ++i)
        scores[i] = evaluate(proposals[i]);

      if (generation == 1) temperature_start = initial_temperature(chains, scores);
      const double temperature = temperature_start *
          std::pow(config.final_temperature_ratio,
                   std::pow(fraction, config.cooling_power));
      double update_seconds = 0.0;
      for (std::size_t i = 0; i < chains.size(); ++i) {
        const auto update_start = profile_cpu ? Clock::now() : Clock::time_point{};
        auto& chain = chains[i];
        bool accept = false;
        if (scores[i].valid()) {
          if (!chain.current_score.valid() || scores[i].snr >= chain.current_score.snr)
            accept = true;
          else
            accept = unit(rng) < std::exp((scores[i].snr - chain.current_score.snr) / temperature);
        } else if (!chain.current_score.valid()) {
          accept = true;
        }
        if (accept) {
          chain.current = proposals[i];
          chain.current_score = scores[i];
        }
        if (chain.current_score.valid() &&
            (!chain.best_score.valid() || chain.current_score.snr > chain.best_score.snr)) {
          chain.best = chain.current;
          chain.best_score = chain.current_score;
          chain.best_generation = generation;
        }
        if (profile_cpu) update_seconds += seconds_since(update_start);
        record(generation, i, proposals[i], scores[i], accept,
               chain.current, chain.current_score, chain.best, chain.best_score,
               temperature);
      }
      on_generation(generation, proposal_seconds, update_seconds);
    }
    return chains;
  }

  template <typename Evaluate, typename Record>
  std::vector<AnnealChain> run(Evaluate evaluate, Record record) {
    return run(evaluate, record, [](int, double, double) {}, false);
  }
};
