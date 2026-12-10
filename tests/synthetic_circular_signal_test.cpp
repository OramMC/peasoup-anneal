#include "transforms/annealed_search.hpp"
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <vector>

int main() {
  constexpr double two_pi = 6.28318530717958647692;
  constexpr double spin_frequency = 0.347;
  constexpr double true_n = 0.025;
  constexpr double true_a1 = 1.2;
  constexpr double true_phi = 6.2;
  constexpr int samples = 512;
  std::mt19937_64 noise_rng(33);
  std::normal_distribution<double> noise(0.0, 0.5);
  std::vector<double> data(samples);
  for (int t = 0; t < samples; ++t) {
    const double orbital_delay = true_a1 * std::sin(true_n * t - true_phi);
    data[t] = std::cos(two_pi * spin_frequency * (t - orbital_delay)) + noise(noise_rng);
  }

  auto evaluate = [&](const CircularOrbit& orbit) {
    std::complex<double> coherent_sum(0.0, 0.0);
    for (int t = 0; t < samples; ++t) {
      const double orbital_delay = orbit.a1 * std::sin(orbit.n * t - orbit.phi);
      const double phase = -two_pi * spin_frequency * (t - orbital_delay);
      coherent_sum += data[t] * std::complex<double>(std::cos(phase), std::sin(phase));
    }
    return TemplateScore{static_cast<float>(std::abs(coherent_sum)),
                         static_cast<float>(spin_frequency), 0};
  };

  AnnealConfig config{{0.020, 0.030, 0.5, 2.0}, 24, 100, 2026};
  AnnealedSearch search(config);
  const auto chains = search.run(evaluate, [](auto...) {});
  float annealed_best = -INFINITY;
  CircularOrbit recovered{};
  for (const auto& chain : chains) {
    if (chain.best_score.snr > annealed_best) {
      annealed_best = chain.best_score.snr;
      recovered = chain.best;
    }
  }

  // Compare against the same number of independent random template evaluations.
  std::mt19937_64 random_rng(2026);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  float random_best = -INFINITY;
  for (int i = 0; i < config.chains * (config.iterations + 1); ++i) {
    CircularOrbit orbit{config.bounds.n_min + uniform(random_rng) *
                                                 (config.bounds.n_max - config.bounds.n_min),
                        config.bounds.a1_min + uniform(random_rng) *
                                                  (config.bounds.a1_max - config.bounds.a1_min),
                        two_pi * uniform(random_rng)};
    random_best = std::max(random_best, evaluate(orbit).snr);
  }
  std::cout << "Injected signal: annealed best=" << annealed_best
            << ", random best=" << random_best
            << ", recovered n=" << recovered.n
            << ", a1=" << recovered.a1
            << ", phi=" << recovered.phi << '\n';
  assert(annealed_best > random_best);
  assert(std::abs(recovered.n - true_n) < 0.003);
  assert(std::abs(recovered.a1 - true_a1) < 0.3);
  assert(std::abs(std::remainder(recovered.phi - true_phi, two_pi)) < 0.4);

  // A pure-noise pass exposes the scale of the best noise peak for this setup.
  for (double& sample : data) sample = noise(noise_rng);
  AnnealedSearch noise_search(config);
  const auto noise_chains = noise_search.run(evaluate, [](auto...) {});
  float noise_best = -INFINITY;
  for (const auto& chain : noise_chains)
    noise_best = std::max(noise_best, chain.best_score.snr);
  std::cout << "Pure noise: annealed best=" << noise_best << '\n';
  assert(noise_best < annealed_best / 2.0f);
}
