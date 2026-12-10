#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct FrequencyMaskBand {
  double low;
  double high;
  int harmonics = 0;  // Legacy rows expand integer harmonics up to max_freq.
};

inline std::vector<FrequencyMaskBand> read_frequency_mask(const std::string& path) {
  if (path.empty()) return {};
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open frequency mask: " + path);
  std::vector<FrequencyMaskBand> bands;
  std::string line;
  int line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof() || row.peek() == '#') continue;
    const std::string location = path + ":" + std::to_string(line_number);
    double center, half_width;
    if (!(row >> center >> half_width) || !std::isfinite(center) ||
        !std::isfinite(half_width) || half_width < 0.0 ||
        center - half_width <= 0.0 || !std::isfinite(center + half_width))
      throw std::runtime_error("Expected a positive frequency band at " + location);
    int harmonics = 0;
    std::string option;
    if (row >> option && option.rfind("harmonics=", 0) == 0) {
      std::istringstream parsed(option.substr(10));
      if (!(parsed >> harmonics) || !parsed.eof() || harmonics < 1 || harmonics > 1024)
        throw std::runtime_error("Expected harmonics=1..1024 at " + location);
    }
    bands.push_back({center - half_width, center + half_width, harmonics});
  }
  if (bands.empty()) throw std::runtime_error("Frequency mask has no bands: " + path);
  return bands;
}

// A source component at h*f contributes to a folded candidate at h*f/k
// for every integer k from 1 through the number of summed harmonics.
inline std::vector<unsigned char> make_frequency_mask(
    const std::vector<FrequencyMaskBand>& bands, int bins, double base_bin_hz,
    unsigned int fold, double max_frequency) {
  std::vector<unsigned char> mask(bins, 0);
  const double candidate_bin_hz = base_bin_hz / fold;
  for (const auto& band : bands) {
    const double last = band.harmonics ? band.harmonics :
                        std::max(1.0, std::floor(max_frequency / band.low));
    if (last > 10000)
      throw std::runtime_error("Too many mask harmonics; set harmonics=N in the mask file");
    for (int h = 1; h <= last; ++h) {
      for (unsigned int k = 1; k <= fold; ++k) {
        // Folded spectra round the sampled base-spectrum index.
        const double padding = k == fold ? 0.0 : 0.5 * base_bin_hz;
        const double start = std::ceil((h * band.low - padding) / k / candidate_bin_hz);
        const double end = std::floor((h * band.high + padding) / k / candidate_bin_hz);
        if (start >= bins || end < 1.0) continue;
        const int first_bin = static_cast<int>(std::max(1.0, start));
        const int last_bin = static_cast<int>(std::min<double>(bins - 1, end));
        if (first_bin <= last_bin)
          std::fill(mask.begin() + first_bin, mask.begin() + last_bin + 1, 1);
      }
    }
  }
  return mask;
}
