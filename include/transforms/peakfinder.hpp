#pragma once
#include <iostream>
#include "data_types/candidates.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include "transforms/annealed_search.hpp"
#include "transforms/frequency_mask.hpp"
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/copy.h>
#include <thrust/transform_reduce.h>
#include "utils/utils.hpp"
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <utility>
#include <vector>

struct FinitePeak {
  float snr;
  int index;
};

struct ReadFinitePeak {
  const float* data;
  __host__ __device__ FinitePeak operator()(int index) const {
    float value = data[index];
    if (value != value || value > FLT_MAX || value < -FLT_MAX)
      return {-FLT_MAX, -1};
    return {value, index};
  }
};

struct ReadFinitePeakWithMask {
  const float* data;
  const unsigned char* mask;
  __host__ __device__ FinitePeak operator()(int index) const {
    if (mask && mask[index]) return {-FLT_MAX, -1};
    float value = data[index];
    if (value != value || value > FLT_MAX || value < -FLT_MAX)
      return {-FLT_MAX, -1};
    return {value, index};
  }
};

struct ChooseHigherPeak {
  __host__ __device__ FinitePeak operator()(FinitePeak left, FinitePeak right) const {
    if (left.index < 0) return right;
    if (right.index < 0) return left;
    if (right.snr > left.snr || (right.snr == left.snr && right.index < left.index))
      return right;
    return left;
  }
};

class PeakFinder {
private:
  float threshold; //Sigma threshold
  float min_freq;
  float max_freq;
  int min_gap; //The minimum gap between adjacent peaks such that the are considered unique
  unsigned int max_cands; //This value is hardcoded (could cause segfault)
  std::vector<int> idxs;
  std::vector<float> snrs;
  std::vector<int> peakidxs;
  std::vector<float> peaksnrs;
  std::vector<float> peakfreqs;
  thrust::device_vector<int> d_idxs;
  thrust::device_vector<float> d_snrs;
  cached_allocator allocator;
  std::vector<FrequencyMaskBand> excluded_frequencies;
  std::vector<thrust::device_vector<unsigned char>> d_exclusion_masks;
  std::vector<bool> exclusion_mask_initialized;

  const unsigned char* exclusion_mask_for(DevicePowerSpectrum<float>& pspec) {
    if (excluded_frequencies.empty()) return nullptr;
    const unsigned int nh = pspec.get_nh();
    if (nh >= d_exclusion_masks.size())
      throw std::runtime_error("Frequency mask harmonic index is out of range");
    if (d_exclusion_masks[nh].empty())
      d_exclusion_masks[nh].resize(pspec.get_nbins());
    if (!exclusion_mask_initialized[nh]) {
      const auto host_mask = make_frequency_mask(excluded_frequencies,
          pspec.get_nbins(), pspec.get_bin_width(), 1U << nh, max_freq);
      thrust::copy(host_mask.begin(), host_mask.end(),
                   d_exclusion_masks[nh].begin());
      exclusion_mask_initialized[nh] = true;
    }
    return thrust::raw_pointer_cast(d_exclusion_masks[nh].data());
  }

  // Return the half-open bin interval corresponding to the requested
  // physical-frequency band, including the harmonic-folding scale.
  std::pair<int, int> frequency_bin_range(DevicePowerSpectrum<float>& pspec) const {
    const double factor = pspec.get_bin_width() / std::pow(2.0, pspec.get_nh());
    if (!(factor > 0.0)) return {0, 0};
    const double first_bin = std::ceil(min_freq / factor);
    const double last_bin = std::floor(max_freq / factor);
    const int size = static_cast<int>(pspec.get_nbins());
    if (first_bin >= size || last_bin < 1.0) return {0, 0};
    const int start = std::max(1, static_cast<int>(first_bin));
    const int end = last_bin >= size - 1
        ? size : static_cast<int>(last_bin) + 1;
    return end > start ? std::make_pair(start, end) : std::make_pair(0, 0);
  }
  
  int identify_unique_peaks(unsigned int count)
  {
    int ii;
    float cpeak;
    int cpeakidx;
    int lastidx= -1 * min_gap;
    int npeaks=0;
    ii=0;

    while (ii<count){
      cpeak=snrs[ii];
      cpeakidx=idxs[ii];
      lastidx=idxs[ii];
      ii++;

      while (ii<count && (idxs[ii]-lastidx) < min_gap){
        if (snrs[ii]>cpeak)
	  {                                                                                
	    cpeak=snrs[ii];
	    cpeakidx=idxs[ii];
	    lastidx=idxs[ii];
	  }
        ii++;
      }
      peakidxs[npeaks]=cpeakidx;
      peaksnrs[npeaks]=cpeak;
      npeaks++;
    }
    return npeaks;
  }

public:
  PeakFinder(float threshold, float min_freq, float max_freq,
             unsigned int size, int min_gap=30)
    : PeakFinder(threshold, min_freq, max_freq, size, min_gap, {}) {}

  PeakFinder(float threshold, float min_freq, float max_freq,
             unsigned int size, int min_gap,
             const std::vector<FrequencyMaskBand>& excluded)
    :threshold(threshold), min_freq(min_freq), 
     max_freq(max_freq),min_gap(min_gap),max_cands(100000),
     excluded_frequencies(excluded)
  {
    idxs.resize(max_cands);
    snrs.resize(max_cands);
    peakidxs.resize(max_cands);
    peaksnrs.resize(max_cands);
    peakfreqs.resize(max_cands);
    d_idxs.resize(size);
    d_snrs.resize(size);
    d_exclusion_masks.resize(6);
    exclusion_mask_initialized.assign(6, false);
  }

  void find_candidates(HarmonicSums<float>& sums, SpectrumCandidates& cands){
    for (int ii=0;ii<sums.size();ii++)
      find_candidates(*sums[ii],cands);
  }

  TemplateScore find_max(DevicePowerSpectrum<float>& pspec) {
    const double factor = pspec.get_bin_width() / std::pow(2.0, pspec.get_nh());
    const auto range = frequency_bin_range(pspec);
    const int start = range.first;
    const int end = range.second;
    if (end <= start) return {};
    const unsigned char* exclusion_mask = exclusion_mask_for(pspec);
    auto first = thrust::make_counting_iterator(start);
    FinitePeak peak = thrust::transform_reduce(
        thrust::device, first, first + (end - start),
        ReadFinitePeakWithMask{pspec.get_data(), exclusion_mask},
        FinitePeak{-FLT_MAX, -1}, ChooseHigherPeak{});
    if (peak.index < 0) return {};
    return {peak.snr, static_cast<float>(peak.index * factor),
            static_cast<int>(pspec.get_nh())};
  }

  TemplateScore find_max(DevicePowerSpectrum<float>& pspec, HarmonicSums<float>& sums) {
    TemplateScore best = find_max(pspec);
    for (int i = 0; i < static_cast<int>(sums.size()); ++i) {
      TemplateScore trial = find_max(*sums[i]);
      if (trial.valid() && (!best.valid() || trial.snr > best.snr)) best = trial;
    }
    return best;
  }
  
  void find_candidates(DevicePowerSpectrum<float>& pspec, SpectrumCandidates& cands){
    const auto range = frequency_bin_range(pspec);
    if (range.second <= range.first) return;
    int count = device_find_peaks(range.second,
                                  range.first, pspec.get_data(),
                                  threshold, &idxs[0], &snrs[0],
				  d_idxs,d_snrs,allocator,
                                  exclusion_mask_for(pspec));
    int npeaks = identify_unique_peaks(count);
    const float factor = pspec.get_bin_width() /
                         std::pow(2.0f, static_cast<float>(pspec.get_nh()));
    for (int ii = 0; ii < npeaks; ++ii)
      peakfreqs[ii] = peakidxs[ii] * factor;
    cands.append(&peaksnrs[0], &peakfreqs[0], pspec.get_nh(), npeaks);
  }
};

