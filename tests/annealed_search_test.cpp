#include "transforms/annealed_search.hpp"
#include "transforms/frequency_mask.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

static double phase_distance(double a, double b) {
  return std::remainder(a - b, 6.28318530717958647692);
}

struct RunResult {
  std::vector<AnnealChain> chains;
  int evaluations = 0;
  int records = 0;
  int lower_accepted = 0;
};

static RunResult run(std::uint64_t seed) {
  AnnealConfig config{{0.001, 0.005, 0.2, 1.5}, 24, 50, seed};
  AnnealedSearch search(config);
  RunResult result;
  std::vector<float> previous_best(config.chains, -INFINITY);
  std::vector<float> previous_current(config.chains, -INFINITY);
  auto score = [&](const CircularOrbit& orbit) {
    assert(orbit.n >= config.bounds.n_min && orbit.n <= config.bounds.n_max);
    assert(orbit.a1 >= config.bounds.a1_min && orbit.a1 <= config.bounds.a1_max);
    assert(orbit.phi >= 0.0 && orbit.phi < 6.28318530717958647692);
    ++result.evaluations;
    const double distance = std::pow((orbit.n - 0.0032) / 0.001, 2) +
                            std::pow((orbit.a1 - 1.1) / 0.4, 2) +
                            std::pow(phase_distance(orbit.phi, 0.03) / 1.0, 2);
    const float snr = static_cast<float>(8.0 - distance);
    assert(snr < 9.0f); // The optimizer must work below the normal candidate threshold.
    return TemplateScore{snr, 125.0f, 2};
  };
  auto record = [&](int generation, std::size_t id,
                    const CircularOrbit&, const TemplateScore& proposal,
                    bool accepted, const CircularOrbit&,
                    const TemplateScore& current, const CircularOrbit&,
                    const TemplateScore& best, double) {
    ++result.records;
    assert(best.snr >= previous_best[id]);
    assert(best.snr >= current.snr);
    if (generation > 0 && accepted && proposal.snr < previous_current[id])
      ++result.lower_accepted;
    previous_best[id] = best.snr;
    previous_current[id] = current.snr;
  };
  result.chains = search.run(score, record);
  assert(result.evaluations == config.chains * (config.iterations + 1));
  assert(result.records == result.evaluations);
  return result;
}

static void mixed_search_test() {
  AnnealConfig c{{0.001, 0.002, 0.01, 0.05, -50, 50, -1, 1}, 10, 9, 173};
  c.explore_chains = 2;
  c.refine_chains = 3;
  c.refine_start = 0.5;
  c.step = 0.04;
  c.explore_step = 0.25;
  c.refine_step = 0.001;
  auto reject = [](AnnealConfig bad) {
    try { AnnealedSearch invalid(bad); } catch (const std::invalid_argument&) { return; }
    assert(false);
  };
  auto bad = c; bad.explore_chains = 8; reject(bad);
  bad = c; bad.refine_chains = -1; reject(bad);
  bad = c; bad.step = 0; reject(bad);
  bad = c; bad.explore_step = 0.01; reject(bad);
  bad = c; bad.refine_step = 0.06; reject(bad);
  bad = c; bad.refine_start = 1; reject(bad);
  bad = c; bad.refine_separation_hz = NAN; reject(bad);
  for (auto mode : {AnnealMode::Orbit, AnnealMode::Acc, AnnealMode::Jerk}) {
    c.mode = mode;
    AnnealedSearch search(c);
    int calls = 0, fine = 0, wide = 0;
    const auto chains = search.run([&](const CircularOrbit& p) {
      const int i = calls++;
      if (mode == AnnealMode::Orbit) {
        assert(p.n >= .001 && p.n <= .002 && p.a1 >= .01 && p.a1 <= .05);
        assert(p.phi >= 0 && p.phi < 6.283185307179587);
      } else {
        assert(p.acc >= -50 && p.acc <= 50);
        assert(p.jerk >= -1 && p.jerk <= 1);
        if (mode == AnnealMode::Acc) assert(p.jerk == 0);
      }
      // The two strongest peaks are too close. Only two centers are distinct.
      return TemplateScore{100.f - i, i == 0 ? 10.f : i == 1 ? 10.005f : 20.f, 0};
    }, [&](int g, std::size_t i, const CircularOrbit&, const TemplateScore&, bool,
           const CircularOrbit&, const TemplateScore&, const CircularOrbit&,
           const TemplateScore&, double) {
      const auto& m = search.move(i);
      if (!g) { assert(m.kind == AnnealMove::Initial); return; }
      if (g >= 6 && (i == 7 || i == 8)) {
        ++fine;
        assert(m.kind == AnnealMove::Refine && m.center == (i == 7 ? 0 : 2));
        assert(std::abs(m.sigma - .04 * std::pow(.025, (g - 5) / 4.)) < 1e-12);
      } else if (m.kind == AnnealMove::Explore) {
        ++wide;
        assert(g > 1 && i < 2 && m.sigma == .25);
      } else {
        assert(m.kind == AnnealMove::Difference || (m.kind == AnnealMove::Local && m.sigma == .04));
        assert(m.center == i);
      }
    });
    assert(calls == 100 && fine == 8 && wide > 0);
    for (const auto& chain : chains) assert(chain.best_generation == 0);
  }
}

int main() {
  mixed_search_test();
  // A source at 120 Hz leaks into a four-harmonic spectrum at 40 Hz.
  // With one source harmonic, its physical 240 Hz harmonic is not masked.
  const auto fundamental = make_frequency_mask({{119.9, 120.1, 1}}, 4001, 1.0, 4, 1000.0);
  assert(fundamental[160] && fundamental[240] && fundamental[480]);
  assert(!fundamental[960] && !fundamental[200]);
  const auto strong_source = make_frequency_mask({{119.9, 120.1, 2}}, 4001, 1.0, 4, 1000.0);
  assert(strong_source[960] && strong_source[320]);
  const auto unfolded = make_frequency_mask({{119.9, 120.1, 1}}, 1001, 1.0, 1, 1000.0);
  assert(unfolded[120] && !unfolded[40]);

  AnnealConfig delayed_config{{0, 0, 0, 0, -16, 16}, 16, 3, 2026,
      0.0625, AnnealMode::Acc, 2.0, AnnealInitialization::Stratified};
  AnnealedSearch delayed_search(delayed_config);
  std::vector<bool> occupied(16);
  delayed_search.run(
      [](const CircularOrbit&) { return TemplateScore{1.0f, 100.0f, 0}; },
      [&](int generation, std::size_t, const CircularOrbit& proposal,
          const TemplateScore&, bool, const CircularOrbit&, const TemplateScore&,
          const CircularOrbit&, const TemplateScore&, double temperature) {
        if (generation == 0) {
          const int stratum = static_cast<int>((proposal.acc + 16.0) / 2.0);
          assert(stratum >= 0 && stratum < 16 && !occupied[stratum]);
          occupied[stratum] = true;
        }
        if (generation == 1) assert(std::abs(temperature - 1.0) < 1e-12);
        if (generation == 2) assert(std::abs(temperature - 0.5) < 1e-12);
        if (generation == 3) assert(std::abs(temperature - 0.0625) < 1e-12);
      });

  AnnealConfig profile_config{{0.001, 0.005, 0.2, 1.5}, 4, 2, 2026, 0.4};
  AnnealedSearch profiled_search(profile_config);
  int timed_evaluations = 0;
  int timed_records = 0;
  int timed_generations = 0;
  profiled_search.run(
      [&](const CircularOrbit&) {
        ++timed_evaluations;
        return TemplateScore{1.0f, 100.0f, 0};
      },
      [&](int generation, std::size_t, const CircularOrbit&,
          const TemplateScore&, bool, const CircularOrbit&,
          const TemplateScore&, const CircularOrbit&, const TemplateScore&,
          double temperature) {
        assert(generation == timed_generations);
        if (generation == 1) assert(std::abs(temperature - 1.0) < 1e-12);
        if (generation == 2) assert(std::abs(temperature - 0.4) < 1e-12);
        ++timed_records;
      },
      [&](int generation, double proposal_seconds, double update_seconds) {
        assert(generation == timed_generations);
        assert(proposal_seconds >= 0.0);
        assert(update_seconds >= 0.0);
        assert(generation != 0 || update_seconds == 0.0);
        ++timed_generations;
      }, true);
  assert(timed_evaluations == 12);
  assert(timed_records == 12);
  assert(timed_generations == 3);

  for (double invalid_ratio : {0.0, -0.1, 1.1,
                               std::numeric_limits<double>::infinity()}) {
    bool rejected = false;
    try {
      AnnealConfig invalid{{0.001, 0.005, 0.2, 1.5}, 4, 2, 2026,
                           invalid_ratio};
      AnnealedSearch search(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }

  // Random-search control: initialize 32 chains and perform no updates.
  AnnealConfig random_config{{0.001, 0.005, 0.2, 1.5}, 32, 0, 2026};
  AnnealedSearch random_search(random_config);
  int random_evaluations = 0;
  int random_records = 0;
  const auto random_chains = random_search.run(
      [&](const CircularOrbit&) {
        ++random_evaluations;
        return TemplateScore{1.0f, 100.0f, 0};
      },
      [&](int generation, std::size_t chain_id, const CircularOrbit&,
          const TemplateScore&, bool accepted, const CircularOrbit&,
          const TemplateScore&, const CircularOrbit&, const TemplateScore&,
          double) {
        assert(generation == 0);
        assert(chain_id == static_cast<std::size_t>(random_records));
        assert(accepted);
        ++random_records;
      });
  assert(random_evaluations == 32 && random_records == 32);
  assert(random_chains.size() == 32);

  auto first = run(2026);
  auto second = run(2026);
  for (std::size_t i = 0; i < first.chains.size(); ++i) {
    assert(first.chains[i].best.n == second.chains[i].best.n);
    assert(first.chains[i].best.a1 == second.chains[i].best.a1);
    assert(first.chains[i].best.phi == second.chains[i].best.phi);
    assert(first.chains[i].best_score.snr == second.chains[i].best_score.snr);
  }
  float best = -INFINITY;
  for (const auto& chain : first.chains)
    best = std::max(best, chain.best_score.snr);
  assert(best > 7.7f);
  assert(first.lower_accepted > 0);

  for (AnnealMode mode : {AnnealMode::Acc, AnnealMode::Jerk}) {
    AnnealBounds bounds{0.0, 0.0, 0.0, 0.0, -50.0, 50.0, -0.2, 0.2};
    AnnealConfig polynomial_config{bounds, 8, 20, 2026, 0.3, mode};
    AnnealedSearch polynomial_search(polynomial_config);
    int evaluations = 0;
    const auto chains = polynomial_search.run(
        [&](const CircularOrbit& sample) {
          ++evaluations;
          assert(sample.n == 0.0 && sample.a1 == 0.0 && sample.phi == 0.0);
          assert(sample.acc >= -50.0 && sample.acc <= 50.0);
          if (mode == AnnealMode::Acc) assert(sample.jerk == 0.0);
          else assert(sample.jerk >= -0.2 && sample.jerk <= 0.2);
          return TemplateScore{static_cast<float>(10.0 -
              std::abs(sample.acc - 12.0) / 10.0 -
              std::abs(sample.jerk - 0.04) * 10.0), 100.0f, 0};
        },
        [&](int, std::size_t, const CircularOrbit&, const TemplateScore&,
            bool, const CircularOrbit&, const TemplateScore&,
            const CircularOrbit&, const TemplateScore&, double) {});
    assert(evaluations == 8 * 21);
    assert(chains.size() == 8);
  }
}
