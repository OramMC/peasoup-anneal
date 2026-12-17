#include <data_types/timeseries.hpp>
#include <data_types/fourierseries.hpp>
#include <data_types/header.hpp>
#include <data_types/candidates.hpp>
#include <data_types/filterbank.hpp>
#include <transforms/dedisperser.hpp>
#include <transforms/resampler.hpp>
#include <transforms/folder.hpp>
#include <transforms/ffter.hpp>
#include <transforms/dereddener.hpp>
#include <transforms/spectrumformer.hpp>
#include <transforms/birdiezapper.hpp>
#include <transforms/peakfinder.hpp>
#include <transforms/annealed_search.hpp>
#include <transforms/distiller.hpp>
#include <transforms/harmonicfolder.hpp>
#include <transforms/scorer.hpp>
#include <transforms/template_bank_reader.hpp>
#include <utils/exceptions.hpp>
#include <utils/utils.hpp>
#include <utils/stats.hpp>
#include <utils/stopwatch.hpp>
#include <utils/cmdline.hpp>
#include <utils/output_stats.hpp>
#include <utils/gpu_uuid.hpp>
#include <utils/progress_monitor.hpp>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdio.h>
#include <unistd.h>
#include "cuda.h"
#include "cufft.h"
#include "pthread.h"
#include <cmath>
#include <experimental/filesystem>
#include <map>
#include <experimental/optional>
#include <iomanip>
#include <chrono>
#include <memory>
#include <cstdlib>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>
#include <thrust/extrema.h>


typedef float DedispOutputType;

AnnealConfig make_anneal_config(const CmdLineOptions& args) {
  AnnealMode mode;
  if (args.anneal_mode == "orbit") mode = AnnealMode::Orbit;
  else if (args.anneal_mode == "acc") mode = AnnealMode::Acc;
  else if (args.anneal_mode == "jerk") mode = AnnealMode::Jerk;
  else throw std::invalid_argument("--anneal_mode must be orbit, acc, or jerk");
  AnnealInitialization initialization;
  if (args.anneal_init == "random") initialization = AnnealInitialization::Random;
  else if (args.anneal_init == "stratified") initialization = AnnealInitialization::Stratified;
  else throw std::invalid_argument("--anneal_init must be random or stratified");
  return {{args.anneal_n_min, args.anneal_n_max,
           args.anneal_a1_min, args.anneal_a1_max,
           args.anneal_acc_min, args.anneal_acc_max,
           args.anneal_jerk_min, args.anneal_jerk_max},
          args.anneal_chains, args.anneal_iterations, args.anneal_seed,
          args.anneal_final_temperature_ratio, mode, args.anneal_cooling_power,
          initialization, args.anneal_step, args.anneal_explore_chains,
          args.anneal_refine_chains, args.anneal_explore_step, args.anneal_refine_step,
          args.anneal_refine_start, args.anneal_refine_separation_hz};
}

struct AnnealStageTiming {
  double resample_cuda_seconds = 0.0;
  double fft_cuda_seconds = 0.0;
  double power_cuda_seconds = 0.0;
  double normalise_cuda_seconds = 0.0;
  double harmonic_cuda_seconds = 0.0;
  double peak_score_wall_seconds = 0.0;
  double evaluate_wall_seconds = 0.0;
  double proposal_cpu_seconds = 0.0;
  double update_cpu_seconds = 0.0;
  double trace_io_wall_seconds = 0.0;
};

// Reuse six events for every template. Synchronize only in profiling mode,
// before the peak reduction, so its CPU wall time excludes earlier GPU work.
class AnnealCudaStageTimer {
  cudaEvent_t events[6] = {};

  static void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
      throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
  }

public:
  AnnealCudaStageTimer() {
    for (auto& event : events) {
      const cudaError_t error = cudaEventCreate(&event);
      if (error != cudaSuccess) {
        for (auto created : events) if (created) cudaEventDestroy(created);
        check(error, "cudaEventCreate for anneal profiling");
      }
    }
  }

  ~AnnealCudaStageTimer() {
    for (auto event : events) if (event) cudaEventDestroy(event);
  }

  void mark(int index) {
    check(cudaEventRecord(events[index]), "cudaEventRecord for anneal profiling");
  }

  void finish_gpu_stages() {
    check(cudaEventSynchronize(events[5]), "cudaEventSynchronize for anneal profiling");
  }

  void accumulate(AnnealStageTiming& timing) {
    double* stages[] = {&timing.resample_cuda_seconds, &timing.fft_cuda_seconds,
                        &timing.power_cuda_seconds, &timing.normalise_cuda_seconds,
                        &timing.harmonic_cuda_seconds};
    for (int i = 0; i < 5; ++i) {
      float milliseconds = 0.0f;
      check(cudaEventElapsedTime(&milliseconds, events[i], events[i + 1]),
            "cudaEventElapsedTime for anneal profiling");
      *stages[i] += static_cast<double>(milliseconds) / 1000.0;
    }
  }
};

class DMDispenser {
private:
  DispersionTrials<DedispOutputType>& trials;
  pthread_mutex_t mutex;
  int dm_idx;
  int count;
  ProgressMonitor* prog;

public:
  DMDispenser(DispersionTrials<DedispOutputType>& trials, ProgressMonitor* pm = nullptr)
    :trials(trials),dm_idx(0), prog(pm){
    count = trials.get_count();
    pthread_mutex_init(&mutex, NULL);
  }

  int get_dm_trial_idx(void){
    pthread_mutex_lock(&mutex);
    int retval;
    if (dm_idx >= trials.get_count()){
      retval =  -1;
    } else {
      retval = dm_idx;
      dm_idx++;
      if (prog) prog->tick_dm();
    }
    pthread_mutex_unlock(&mutex);
    return retval;
  }

  virtual ~DMDispenser(){
    pthread_mutex_destroy(&mutex);
  }
};

class Worker {
private:
  DispersionTrials<DedispOutputType>& trials;
  DMDispenser& manager;
  CmdLineOptions& args;
  AccelerationPlan& acc_plan;
  ProgressMonitor* prog; // nullptr → no progress bar
  unsigned int size;
  int device;
  std::map<std::string,Stopwatch> timers;
  std::experimental::optional<Keplerian_TemplateBank_Reader>& keplerian_tb;
  bool elliptical_orbit_search;
  std::vector<FrequencyMaskBand> frequency_mask;

  void preprocess_time_series(DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim) {
        if (args.verbose) {
            std::cout << "Copying time series to device (DM=" << tim.get_dm() << ")\n";
            std::cout << "Transferring " << tim.get_nsamps() << " samples\n";
        }
        d_tim.copy_from_host(tim);
        if (args.verbose) std::cout << "Copy from host complete\n";
        if (args.verbose) std::cout << "Removing baseline\n";
        d_tim.remove_baseline(std::min(tim.get_nsamps(), d_tim.get_nsamps()));
        if (args.verbose) std::cout << "Baseline removed\n";
        if (size > tim.get_nsamps()) {
            if (args.verbose) std::cout << "Padding with zeros\n";
            d_tim.fill(tim.get_nsamps(), d_tim.get_nsamps(), 0);
        }
        if (args.verbose) std::cout << "Preprocessing done\n";
    }
  // 2) FFT -> rednoise + zap + stats

  void remove_rednoise_and_zap(ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    Dereddener& rednoise,
    Zapper* bzap,
    SpectrumFormer& former,
    float& mean, float& rms, float& std) {

    if (args.verbose) std::cout << "Executing forward FFT\n";
    r2cfft.execute(d_tim.get_data(), d_fseries.get_data());
    if (args.verbose) std::cout << "Forming power spectrum\n";
    former.form(d_fseries, d_pspec);
    if (args.verbose) std::cout << "Calculating running median\n";
    rednoise.calculate_median(d_pspec);
    if (args.verbose) std::cout << "Dereddening Fourier series\n";
    rednoise.deredden(d_fseries);
    if (bzap) {
        if (args.verbose) std::cout << "Zapping birdies\n";
        bzap->zap(d_fseries);
    }
    if (args.verbose) std::cout << "Forming interpolated spectrum\n";
    former.form_interpolated(d_fseries, d_pspec);
    if (args.verbose) std::cout << "Computing stats\n";
    //stats::stats<float>(d_pspec.get_data(), d_pspec.get_nbins(), &mean, nullptr, &std);
    //Check later if d_pspec.get_nbins() = size/2+1 (should be true)
    stats::stats<float>(d_pspec.get_data(), size/2+1, &mean, &rms, &std);
    if (args.verbose) std::cout << "Inverse FFT\n";
    c2rfft.execute(d_fseries.get_data(), d_tim.get_data());
    if (args.verbose) std::cout << "Rednoise removal and zapping complete\n";

    }

  
void run_search_and_find_candidates(DeviceTimeSeries<float>& d_tim_resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    SpectrumCandidates& trial_cands,
    CandidateCollection& output_cands,
    float mean, float std, unsigned int size) {

    if (args.verbose) std::cout << "Executing forward FFT\n";
    r2cfft.execute(d_tim_resampled.get_data(), d_fseries.get_data());
    if (args.verbose) std::cout << "Forming interpolated power spectrum\n";
    former.form_interpolated(d_fseries, d_pspec);
    if (args.verbose) std::cout << "Normalising power spectrum\n";
    stats::normalise(d_pspec.get_data(), mean * size, std * size, size / 2 + 1);
    if (args.verbose) std::cout << "Harmonic summing\n";
    harm_folder.fold(d_pspec);
    if (args.verbose) std::cout << "Finding peaks\n";
    cand_finder.find_candidates(d_pspec, trial_cands);
    cand_finder.find_candidates(sums, trial_cands);
    if (args.verbose) std::cout << "Distilling harmonics\n";
    output_cands.append(harm_finder.distill(trial_cands.cands));
}

void run_acceleration_time_domain_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    float acc, unsigned int size) {
    if (args.verbose) std::cout << "Resampling to " << acc << " m/s/s\n";
    TimeDomainResampler resampler;
    resampler.resampleII(d_tim, d_tim_resampled, size, acc);
    if (args.verbose) std::cout << "Resampling complete\n"; 
}


void run_acceleration_search(int idx,
    AccelerationPlan& acc_plan,
    CandidateCollection& accel_search_cands,
    std::vector<float>& acc_list,
    DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    float mean, float std, unsigned int size
)
{
    if (args.verbose) std::cout << "Generating acceleration list\n";
    acc_plan.generate_accel_list(tim.get_dm(), args.cdm, acc_list);
    if (args.verbose) std::cout << "Searching " << acc_list.size() << " acceleration trials for DM " << tim.get_dm() << "\n";
    
    PUSH_NVTX_RANGE("Acceleration-Loop",1)

    for (int jj = 0; jj < acc_list.size(); jj++) {
        run_acceleration_time_domain_resampler(d_tim, d_tim_resampled, acc_list[jj], size);
        SearchParams accel_search;
        accel_search.acc = acc_list[jj];
        SpectrumCandidates trial_cands(tim.get_dm(), idx, accel_search);
        run_search_and_find_candidates(
            d_tim_resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
            sums, harm_folder, cand_finder, harm_finder, trial_cands,
            accel_search_cands, mean, std, size);
        // Update progress bar
        if (prog) prog->tick_bin(); 
    }
    POP_NVTX_RANGE
}

void run_circular_orbit_search_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi,  double tsamp, double inverse_tsamp) {
    if (args.verbose) std::cout << "Resampling to circular orbit with n=" << n << ", a1=" << a1 << ", phi=" << phi << "\n";
    TimeDomainResampler resampler;
    resampler.circular_orbit_resampler(d_tim, d_tim_resampled, size, n, a1, phi, tsamp, inverse_tsamp);
    if (args.verbose) std::cout << "Resampling complete\n"; 
}

void run_elliptical_orbit_search_resampler(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp, double inverse_tsamp) {
    if (args.verbose) std::cout << "Resampling to elliptical orbit with n=" << n << ", a1=" << a1 << ", phi=" << phi << ", omega=" << omega << ", ecc=" << ecc << "\n";
    TimeDomainResampler resampler;

    if (ecc >= 0.8) {
        if (args.verbose) std::cout << "Using BT model resampler for high eccentricity orbit\n";
        resampler.bt_model_resampler(d_tim, d_tim_resampled, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, size);
    }
    else {
        if (args.verbose) std::cout << "Using ELL8 resampler for low eccentricity orbit\n";
        resampler.ell8_resampler(d_tim, d_tim_resampled, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, size);
       
    }
}

void exact_resampler_elliptical(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp) {

    TimeDomainResampler resampler;
    // Interpolator resampler part.
    double minele, maxele;
    double binary_start_time = phi/n;
    thrust::host_vector<double> t_binary_grid(size);
    //Create a uniform grid every tsamp seconds from binary_start_time
    thrust::sequence(t_binary_grid.begin(), t_binary_grid.end(), binary_start_time, tsamp);
    thrust::device_vector<double> d_t_binary_grid = t_binary_grid;
    // t_telescope_nonuniform is the arrival time of the signal at the telescope after subtracting roemer delay. This is a non-uniform grid.
    thrust::host_vector<double> t_telescope_nonuniform(size);
    thrust::device_vector<double> d_t_telescope_nonuniform = t_telescope_nonuniform;
    /* Thrust vectors cannot be directly passed onto cuda kernels. Hence you need to cast them as raw pointers */
    double* d_t_binary_grid_ptr = thrust::raw_pointer_cast(d_t_binary_grid.data());
    double* d_t_telescope_nonuniform_ptr = thrust::raw_pointer_cast(d_t_telescope_nonuniform.data());
    resampler.subtract_roemer_delay_elliptical_bt_model(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n, a1, phi, omega, ecc, tsamp, size);

    // Find min. and max. of the telescope arrival time non-uniform grid. We only use the min.
    find_min_max(d_t_telescope_nonuniform, &minele, &maxele);
    if (args.verbose) std::cout << "Roemer delay min: " << minele << ", max: " << maxele << "\n";
    /* Using minimum value of roemer delay, now generate your output samples.
    say minimum is 5400.0, array is then 5400, 5400 + tsamp, 5400 + 2*.tsamp + ... 5400 + (total_samples - 1) * tsamp */ 

    thrust::host_vector<double> t_binary_target(size);
    // Using the minima of d_t_telescope_nonuniform, our goal now is to create a target uniform grid separated every tsamp seconds.
    thrust::sequence(t_binary_target.begin(), t_binary_target.end(), minele, tsamp);
    thrust::device_vector<double> d_t_binary_target = t_binary_target;
    double* d_t_binary_target_ptr = thrust::raw_pointer_cast(d_t_binary_target.data());
    resampler.resample_using_1D_lerp(d_t_telescope_nonuniform_ptr, d_tim, size, d_t_binary_target_ptr, d_tim_resampled);
}

void exact_resampler_circular(
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled, unsigned int size,
    double n, double a1, double phi,
    double tsamp) {

    // Only the roemer delay part is different for circular orbit.

    TimeDomainResampler resampler;
    // Interpolator resampler part.
    double minele, maxele;
    double binary_start_time = phi/n;
    thrust::host_vector<double> t_binary_grid(size);
    //Create a uniform grid every tsamp seconds from binary_start_time
    thrust::sequence(t_binary_grid.begin(), t_binary_grid.end(), binary_start_time, tsamp);
    thrust::device_vector<double> d_t_binary_grid = t_binary_grid;
    // t_telescope_nonuniform is the arrival time of the signal at the telescope after subtracting roemer delay. This is a non-uniform grid.
    thrust::host_vector<double> t_telescope_nonuniform(size);
    thrust::device_vector<double> d_t_telescope_nonuniform = t_telescope_nonuniform;
    /* Thrust vectors cannot be directly passed onto cuda kernels. Hence you need to cast them as raw pointers */
    double* d_t_binary_grid_ptr = thrust::raw_pointer_cast(d_t_binary_grid.data());
    double* d_t_telescope_nonuniform_ptr = thrust::raw_pointer_cast(d_t_telescope_nonuniform.data());
    resampler.subtract_roemer_delay_circular(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n, a1, phi, tsamp, size);
    // Find min. and max. of the telescope arrival time non-uniform grid. We only use the min.
    find_min_max(d_t_telescope_nonuniform, &minele, &maxele);
    if (args.verbose) std::cout << "Roemer delay min: " << minele << ", max: " << maxele << "\n";
    /* Using minimum value of roemer delay, now generate your output samples.
    say minimum is 5400.0, array is then 5400, 5400 + tsamp, 5400 + 2*.tsamp + ... 5400 + (total_samples - 1) * tsamp */ 

    thrust::host_vector<double> t_binary_target(size);
    // Using the minima of d_t_telescope_nonuniform, our goal now is to create a target uniform grid separated every tsamp seconds.
    thrust::sequence(t_binary_target.begin(), t_binary_target.end(), minele, tsamp);
    thrust::device_vector<double> d_t_binary_target = t_binary_target;
    double* d_t_binary_target_ptr = thrust::raw_pointer_cast(d_t_binary_target.data());
    resampler.resample_using_1D_lerp(d_t_telescope_nonuniform_ptr, d_tim, size, d_t_binary_target_ptr, d_tim_resampled);
}


       
void run_keplerian_search(int idx,
    Keplerian_TemplateBank_Reader& keplerian_tb,
    CandidateCollection& keplerian_search_cands,
    DedispersedTimeSeries<DedispOutputType>& tim,
    ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
    DeviceTimeSeries<float>& d_tim_resampled,
    CuFFTerR2C& r2cfft,
    CuFFTerC2R& c2rfft,
    DeviceFourierSeries<cufftComplex>& d_fseries,
    DevicePowerSpectrum<float>& d_pspec,
    SpectrumFormer& former,
    HarmonicSums<float>& sums,
    HarmonicFolder& harm_folder,
    PeakFinder& cand_finder,
    HarmonicDistiller& harm_finder,
    float mean, float std, unsigned int size,
    double tsamp, double inverse_tsamp
    ) {

    const auto& n   = keplerian_tb.get_n();
    const auto& a1  = keplerian_tb.get_a1();
    const auto& phi = keplerian_tb.get_phi();
    const auto& omega  = keplerian_tb.get_omega();
    const auto& ecc  = keplerian_tb.get_ecc();


    if (elliptical_orbit_search) {
        if (args.exact_resampler) {
                if (args.verbose) std::cout << "Using exact BT model LERP resampler for elliptical orbit search\n";
                for (size_t kk = 0; kk < a1.size(); ++kk) {
                    exact_resampler_elliptical(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], omega[kk], ecc[kk], tsamp);
                    SearchParams elliptical_orbit_search;
                    elliptical_orbit_search.n = n[kk];
                    elliptical_orbit_search.a1 = a1[kk];
                    elliptical_orbit_search.phi = phi[kk];
                    elliptical_orbit_search.omega = omega[kk];
                    elliptical_orbit_search.ecc = ecc[kk];
                    SpectrumCandidates trial_cands(tim.get_dm(), idx, elliptical_orbit_search);
                    run_search_and_find_candidates(
                        d_tim_resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
                        sums, harm_folder, cand_finder, harm_finder, trial_cands,
                        keplerian_search_cands, mean, std, size); 
                    // Update progress bar
                    if (prog) prog->tick_bin();     
            }
        }
        else {
            if (args.verbose) std::cout << "Using nearest neighbour resampler for elliptical orbit search\n";
            for (size_t kk = 0; kk < a1.size(); ++kk) {
                run_elliptical_orbit_search_resampler(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], omega[kk], ecc[kk], tsamp, inverse_tsamp);
                SearchParams elliptical_orbit_search;
                elliptical_orbit_search.n = n[kk];
                elliptical_orbit_search.a1 = a1[kk];
                elliptical_orbit_search.phi = phi[kk];
                elliptical_orbit_search.omega = omega[kk];
                elliptical_orbit_search.ecc = ecc[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, elliptical_orbit_search);
                run_search_and_find_candidates(
                    d_tim_resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin(); 
            }
        }

    }
    // Circular orbit search
    else {
        if (args.exact_resampler) {
            for (size_t kk = 0; kk < a1.size(); ++kk) {
                if (args.verbose) std::cout << "Using exact LERP resampler for circular orbit search\n";
                exact_resampler_circular(d_tim, d_tim_resampled, size, n[kk], a1[kk], phi[kk], tsamp);
                SearchParams circular_orbit_search;
                circular_orbit_search.n = n[kk];
                circular_orbit_search.a1 = a1[kk];
                circular_orbit_search.phi = phi[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, circular_orbit_search);
                run_search_and_find_candidates(
                    d_tim_resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin();
            }
        }
        else {
            for (size_t kk = 0; kk < a1.size(); ++kk) {
                if (args.verbose) std::cout << "Using nearest neighbour resampler for circular orbit search\n";
                run_circular_orbit_search_resampler(d_tim, d_tim_resampled, size,  n[kk], a1[kk], phi[kk], tsamp, inverse_tsamp);
                SearchParams circular_orbit_search;
                circular_orbit_search.n = n[kk];
                circular_orbit_search.a1 = a1[kk];
                circular_orbit_search.phi = phi[kk];
                SpectrumCandidates trial_cands(tim.get_dm(), idx, circular_orbit_search);
                run_search_and_find_candidates(
                    d_tim_resampled, r2cfft, c2rfft, d_fseries, d_pspec, former,
                    sums, harm_folder, cand_finder, harm_finder, trial_cands,
                    keplerian_search_cands, mean, std, size);
                // Update progress bar
                if (prog) prog->tick_bin();
            }
        }
    }
}

  void run_annealed_search(int idx,
      DedispersedTimeSeries<DedispOutputType>& tim,
      ReusableDeviceTimeSeries<float, DedispOutputType>& d_tim,
      DeviceTimeSeries<float>& d_tim_resampled,
      CuFFTerR2C& r2cfft, CuFFTerC2R& c2rfft,
      DeviceFourierSeries<cufftComplex>& d_fseries,
      DevicePowerSpectrum<float>& d_pspec, SpectrumFormer& former,
      HarmonicSums<float>& sums, HarmonicFolder& harm_folder,
      PeakFinder& cand_finder, HarmonicDistiller& harm_finder,
      float mean, float std, unsigned int size, double tsamp,
      double inverse_tsamp) {
    const AnnealConfig config = make_anneal_config(args);
    AnnealedSearch search(config);
    std::experimental::filesystem::create_directories(args.outdir);
    std::ofstream trace(args.outdir + "/anneal_trace.csv");
    std::ofstream timing(args.outdir + "/anneal_generation_times.csv");
    if (!trace || !timing)
      throw std::runtime_error("Cannot create annealed-search output files");
    trace << std::setprecision(17);
    timing << std::setprecision(17);
    const char* fields = config.mode == AnnealMode::Orbit ? "n,a1,phi" :
                         config.mode == AnnealMode::Acc ? "acc" : "acc,jerk";
    if (config.mode == AnnealMode::Orbit)
      trace << "generation,chain_id,proposal_n,proposal_a1,proposal_phi,"
               "proposal_snr,proposal_frequency,proposal_nh,accepted,"
               "current_n,current_a1,current_phi,current_snr,current_frequency,current_nh,"
               "best_n,best_a1,best_phi,best_snr,best_frequency,best_nh,temperature";
    else if (config.mode == AnnealMode::Acc)
      trace << "generation,chain_id,proposal_acc,proposal_snr,proposal_frequency,proposal_nh,"
               "accepted,current_acc,current_snr,current_frequency,current_nh,"
               "best_acc,best_snr,best_frequency,best_nh,temperature";
    else
      trace << "generation,chain_id,proposal_acc,proposal_jerk,proposal_snr,proposal_frequency,proposal_nh,"
               "accepted,current_acc,current_jerk,current_snr,current_frequency,current_nh,"
               "best_acc,best_jerk,best_snr,best_frequency,best_nh,temperature";
    if (config.mixed()) trace << ",move_kind,move_sigma,center_chain";
    trace << '\n';
    if (args.anneal_profile_steps) {
      timing << "generation,elapsed_seconds,templates,resample_cuda_seconds,"
                "fft_cuda_seconds,power_cuda_seconds,normalise_cuda_seconds,"
                "harmonic_cuda_seconds,peak_score_wall_seconds,evaluate_wall_seconds,"
                "proposal_cpu_seconds,update_cpu_seconds,trace_io_wall_seconds,"
                "other_wall_seconds\n";
    } else {
      timing << "generation,elapsed_seconds\n";
    }
    using Clock = std::chrono::steady_clock;
    Clock::time_point generation_start;
    int current_generation = 0;
    std::vector<AnnealStageTiming> stage_timings;
    std::unique_ptr<AnnealCudaStageTimer> profiler;
    if (args.anneal_profile_steps) {
      stage_timings.resize(static_cast<std::size_t>(args.anneal_iterations) + 1);
      profiler.reset(new AnnealCudaStageTimer());
    }
    generation_start = Clock::now();

    auto evaluate = [&](const CircularOrbit& orbit) -> TemplateScore {
      const auto evaluate_start = profiler ? Clock::now() : Clock::time_point{};
      if (profiler) profiler->mark(0);
      if (config.mode == AnnealMode::Orbit) {
        if (args.exact_resampler)
          exact_resampler_circular(d_tim, d_tim_resampled, size,
                                   orbit.n, orbit.a1, orbit.phi, tsamp);
        else
          run_circular_orbit_search_resampler(d_tim, d_tim_resampled, size,
                                               orbit.n, orbit.a1, orbit.phi,
                                               tsamp, inverse_tsamp);
      } else if (config.mode == AnnealMode::Acc) {
        run_acceleration_time_domain_resampler(d_tim, d_tim_resampled,
                                               static_cast<float>(orbit.acc), size);
      } else {
        TimeDomainResampler resampler;
        resampler.resample_acc_jerk(d_tim, d_tim_resampled, size,
                                   static_cast<float>(orbit.acc),
                                   static_cast<float>(orbit.jerk));
      }
      if (profiler) profiler->mark(1);
      r2cfft.execute(d_tim_resampled.get_data(), d_fseries.get_data());
      if (profiler) profiler->mark(2);
      former.form_interpolated(d_fseries, d_pspec);
      if (profiler) profiler->mark(3);
      stats::normalise(d_pspec.get_data(), mean * size, std * size, size / 2 + 1);
      if (profiler) profiler->mark(4);
      harm_folder.fold(d_pspec);
      if (profiler) {
        profiler->mark(5);
        profiler->finish_gpu_stages();
      }
      const auto peak_start = profiler ? Clock::now() : Clock::time_point{};
      TemplateScore result = cand_finder.find_max(d_pspec, sums);
      if (profiler) {
        auto& stage = stage_timings[current_generation];
        stage.peak_score_wall_seconds +=
            std::chrono::duration<double>(Clock::now() - peak_start).count();
        profiler->accumulate(stage);
      }
      if (prog) prog->tick_bin();
      if (profiler) {
        stage_timings[current_generation].evaluate_wall_seconds +=
            std::chrono::duration<double>(Clock::now() - evaluate_start).count();
      }
      return result;
    };
    auto record = [&](int generation, std::size_t chain_id,
                      const CircularOrbit& proposal, const TemplateScore& proposal_score,
                      bool accepted, const CircularOrbit& current,
                      const TemplateScore& current_score, const CircularOrbit& best,
                      const TemplateScore& best_score, double temperature) {
      const auto trace_start = profiler ? Clock::now() : Clock::time_point{};
      trace << generation << ',' << chain_id << ',';
      auto values = [&](const CircularOrbit& p) {
        if (config.mode == AnnealMode::Orbit)
          trace << p.n << ',' << p.a1 << ',' << p.phi;
        else if (config.mode == AnnealMode::Acc)
          trace << p.acc;
        else
          trace << p.acc << ',' << p.jerk;
      };
      values(proposal);
      trace << ',' << proposal_score.snr << ',' << proposal_score.frequency << ','
            << proposal_score.nh << ',' << (accepted ? 1 : 0) << ',';
      values(current);
      trace << ',' << current_score.snr << ',' << current_score.frequency << ','
            << current_score.nh << ',';
      values(best);
      trace << ',' << best_score.snr << ',' << best_score.frequency << ','
            << best_score.nh << ',' << temperature;
      if (config.mixed()) {
        const auto& m = search.move(chain_id);
        trace << ',' << m.kind << ',' << m.sigma << ',' << m.center;
      }
      trace << '\n';
      if (profiler) {
        stage_timings[current_generation].trace_io_wall_seconds +=
            std::chrono::duration<double>(Clock::now() - trace_start).count();
      }
    };
    auto on_generation = [&](int generation, double proposal_seconds,
                             double update_seconds) {
      const auto flush_start = profiler ? Clock::now() : Clock::time_point{};
      trace.flush();
      if (profiler) {
        stage_timings[generation].trace_io_wall_seconds +=
            std::chrono::duration<double>(Clock::now() - flush_start).count();
      }
      const double elapsed =
          std::chrono::duration<double>(Clock::now() - generation_start).count();
      timing << generation << ',' << elapsed;
      if (profiler) {
        auto& stage = stage_timings[generation];
        stage.proposal_cpu_seconds = proposal_seconds;
        stage.update_cpu_seconds = update_seconds;
        const double other = elapsed - stage.evaluate_wall_seconds -
            proposal_seconds - update_seconds - stage.trace_io_wall_seconds;
        timing << ',' << args.anneal_chains
               << ',' << stage.resample_cuda_seconds
               << ',' << stage.fft_cuda_seconds
               << ',' << stage.power_cuda_seconds
               << ',' << stage.normalise_cuda_seconds
               << ',' << stage.harmonic_cuda_seconds
               << ',' << stage.peak_score_wall_seconds
               << ',' << stage.evaluate_wall_seconds
               << ',' << proposal_seconds
               << ',' << update_seconds
               << ',' << stage.trace_io_wall_seconds
               << ',' << other;
      }
      timing << '\n';
      timing.flush();
      generation_start = Clock::now();
      ++current_generation;
    };
    auto chains = search.run(evaluate, record, on_generation,
                             args.anneal_profile_steps);

    std::ofstream best_file(args.outdir + "/anneal_best.csv");
    std::ofstream global_file(args.outdir + "/anneal_global_best.csv");
    if (!best_file || !global_file)
      throw std::runtime_error("Cannot create annealed-search summary files");
    best_file << std::setprecision(17);
    global_file << std::setprecision(17);
    best_file << "chain_id,best_generation," << fields << ",snr,frequency,nh\n";
    global_file << "chain_id,best_generation," << fields << ",snr,frequency,nh\n";
    auto write_best = [&](std::ostream& out, std::size_t index,
                          const AnnealChain& chain) {
      out << index << ',' << chain.best_generation << ',';
      if (config.mode == AnnealMode::Orbit)
        out << chain.best.n << ',' << chain.best.a1 << ',' << chain.best.phi;
      else if (config.mode == AnnealMode::Acc)
        out << chain.best.acc;
      else
        out << chain.best.acc << ',' << chain.best.jerk;
      out << ',' << chain.best_score.snr << ',' << chain.best_score.frequency
          << ',' << chain.best_score.nh << '\n';
    };
    int global_index = -1;
    for (std::size_t i = 0; i < chains.size(); ++i) {
      const auto& chain = chains[i];
      write_best(best_file, i, chain);
      if (chain.best_score.valid() &&
          (global_index < 0 || chain.best_score.snr > chains[global_index].best_score.snr))
        global_index = static_cast<int>(i);
    }
    if (global_index >= 0) {
      const auto& chain = chains[global_index];
      write_best(global_file, global_index, chain);
    }

    if (!args.anneal_score_only) {
      // The normal candidate pipeline is run only for each chain's best-ever template.
      CandidateCollection final_candidates;
      for (const auto& chain : chains) {
        if (!chain.best_score.valid()) continue;
        const auto& orbit = chain.best;
        if (config.mode == AnnealMode::Orbit) {
          if (args.exact_resampler)
            exact_resampler_circular(d_tim, d_tim_resampled, size,
                                     orbit.n, orbit.a1, orbit.phi, tsamp);
          else
            run_circular_orbit_search_resampler(d_tim, d_tim_resampled, size,
                                                 orbit.n, orbit.a1, orbit.phi,
                                                 tsamp, inverse_tsamp);
        } else if (config.mode == AnnealMode::Acc) {
          run_acceleration_time_domain_resampler(d_tim, d_tim_resampled,
                                                 static_cast<float>(orbit.acc), size);
        } else {
          TimeDomainResampler resampler;
          resampler.resample_acc_jerk(d_tim, d_tim_resampled, size,
                                     static_cast<float>(orbit.acc),
                                     static_cast<float>(orbit.jerk));
        }
        SearchParams params;
        if (config.mode == AnnealMode::Orbit) {
          params.n = orbit.n;
          params.a1 = orbit.a1;
          params.phi = orbit.phi;
        } else {
          params.acc = static_cast<float>(orbit.acc);
          params.jerk = static_cast<float>(orbit.jerk);
        }
        SpectrumCandidates trial(tim.get_dm(), idx, params);
        run_search_and_find_candidates(d_tim_resampled, r2cfft, c2rfft,
            d_fseries, d_pspec, former, sums, harm_folder, cand_finder,
            harm_finder, trial, final_candidates, mean, std, size);
        if (prog) prog->tick_bin();
      }
      if (config.mode == AnnealMode::Orbit && args.distill_circular_orbit_cands) {
        Template_Bank_Circular_Distiller distiller(args.freq_tol, true);
        dm_trial_cands.append(distiller.distill(final_candidates.cands));
      } else {
        dm_trial_cands.append(final_candidates.cands);
      }
    }
  }

public:
  CandidateCollection dm_trial_cands;

  inline void find_min_max(thrust::device_vector<double> &dev_vec, double *min, double *max){
    thrust::pair<thrust::device_vector<double>::iterator,thrust::device_vector<double>::iterator> tuple;
    tuple = thrust::minmax_element(dev_vec.begin(),dev_vec.end());
    *min = *(tuple.first);
    *max = *tuple.second;
}

  Worker(DispersionTrials<DedispOutputType>& trials, DMDispenser& manager,
	 AccelerationPlan& acc_plan, CmdLineOptions& args, unsigned int size, int device, ProgressMonitor* prog,
         std::experimental::optional<Keplerian_TemplateBank_Reader>& keplerian_tb,
         bool elliptical_orbit_search,
         const std::vector<FrequencyMaskBand>& frequency_mask)
    :trials(trials)
    ,manager(manager)
    ,acc_plan(acc_plan)
    ,args(args)
    ,size(size)
    ,device(device)
    ,prog(prog)
    ,keplerian_tb(keplerian_tb)
    ,elliptical_orbit_search(elliptical_orbit_search)
    ,frequency_mask(frequency_mask)
  {}

  void start(void)
  {
    const cudaError_t device_error = cudaSetDevice(device);
    if (device_error != cudaSuccess)
      ErrorChecker::throw_error(std::string("cudaSetDevice failed: ") +
                                cudaGetErrorString(device_error));
    Stopwatch pass_timer;
    pass_timer.start();

    CuFFTerR2C r2cfft(size);
    CuFFTerC2R c2rfft(size);
    float tobs = size*trials.get_tsamp();
    float bin_width = 1.0/tobs;
    double tsamp = trials.get_tsamp();
    double inverse_tsamp = 1.0 / tsamp;
    DeviceFourierSeries<cufftComplex> d_fseries(size/2+1,bin_width);
    DedispersedTimeSeries<DedispOutputType> tim;
    ReusableDeviceTimeSeries<float, DedispOutputType> d_tim(size);
    DeviceTimeSeries<float> d_tim_resampled(size);
    DevicePowerSpectrum<float> d_pspec(d_fseries);
    Dereddener rednoise(size/2+1);
    SpectrumFormer former;
    PeakFinder cand_finder(args.min_snr,args.min_freq,args.max_freq,size,30,
                           frequency_mask);
    HarmonicSums<float> sums(d_pspec,args.nharmonics);
    HarmonicFolder harm_folder(sums, args.single_precision_harmonic_sums);
    HarmonicDistiller harm_finder(args.freq_tol,args.max_harm,false);
    float mean,std,rms;
    int idx;

    if(args.single_precision_harmonic_sums){
        if (args.verbose) std::cout << "Using single precision harmonic sums\n";
    }else {
        if (args.verbose) std::cout << "Using double precision harmonic sums\n";
    }
    
    

    // Set up zapper if requested
    Zapper* bzap = nullptr; 
    if (!args.zapfilename.empty()) {            
        if (args.verbose) 
          std::cout << "Using zapfile: " << args.zapfilename << "\n";
        bzap = new Zapper(args.zapfilename);     
      }
    
    std::vector<float> acc_list;
    AccelerationDistiller acc_still(tobs,args.freq_tol,true);



	PUSH_NVTX_RANGE("DM-Loop",0)
    while (true) {
        idx = manager.get_dm_trial_idx();
        if (idx == -1) break;
        trials.get_idx(idx, tim, size);
        //Start processing
        preprocess_time_series(tim, d_tim);
        remove_rednoise_and_zap(d_tim, r2cfft, c2rfft, d_fseries, d_pspec, rednoise, bzap, former, mean, rms, std);

        if (args.anneal_search) {
            run_annealed_search(idx, tim, d_tim, d_tim_resampled,
                r2cfft, c2rfft, d_fseries, d_pspec, former, sums,
                harm_folder, cand_finder, harm_finder, mean, std,
                size, tsamp, inverse_tsamp);
        }
        else if (keplerian_tb) {
            
            if (args.verbose) std::cout << "Searching Keplerian templates for DM " << tim.get_dm() << "\n";
            

            CandidateCollection keplerian_search_cands;
           
            run_keplerian_search(
                idx, *keplerian_tb, keplerian_search_cands, tim, d_tim, d_tim_resampled,
                r2cfft, c2rfft, d_fseries, d_pspec, former, sums, harm_folder,
                cand_finder, harm_finder, mean, std, size, tsamp, inverse_tsamp);
            
            if (args.distill_circular_orbit_cands) {
                if (args.verbose) std::cout << "Distilling circular orbit candidates\n";
                Template_Bank_Circular_Distiller circular_distiller(args.freq_tol,true);
                dm_trial_cands.append(circular_distiller.distill(keplerian_search_cands.cands));
            } else {
                if (args.verbose) std::cout << "Not distilling circular orbit candidates\n";
                dm_trial_cands.append(keplerian_search_cands.cands);
            }
        }

        else {
        
            CandidateCollection accel_search_cands;
            
            // Acceleration search only
            run_acceleration_search(
                idx, acc_plan, accel_search_cands, acc_list, tim, d_tim, d_tim_resampled, r2cfft, c2rfft,
                d_fseries, d_pspec, former, sums, harm_folder, cand_finder,
                harm_finder, mean, std, size);

            if (args.verbose) std::cout << "Distilling accelerations" << std::endl;
            dm_trial_cands.append(acc_still.distill(accel_search_cands.cands));
        }
    }
	POP_NVTX_RANGE

    if (args.zapfilename!="")
      delete bzap;

    if (args.verbose)
      std::cout << "DM processing took " << pass_timer.getTime() << " seconds"<< std::endl;
  }

};

void* launch_worker_thread(void* ptr){
  reinterpret_cast<Worker*>(ptr)->start();
  return NULL;
}


bool getFileContent(std::string fileName, std::vector<float> & vecOfDMs)
{
    std::ifstream in(fileName.c_str());
    if(!in)
    {
        std::cerr << "Cannot open the File : "<<fileName<<std::endl;
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream stream(line);
        stream >> std::ws;
        if (stream.eof() || stream.peek() == '#') continue;
        float dm;
        if (!(stream >> dm)) return false;
        stream >> std::ws;
        if (!stream.eof() && stream.peek() != '#') return false;
        vecOfDMs.push_back(dm);
    }
    return !vecOfDMs.empty();
}

int main(int argc, char **argv)
{
  std::map<std::string,Stopwatch> timers;
  timers["reading"]      = Stopwatch();
  timers["dedispersion"] = Stopwatch();
  timers["searching"]    = Stopwatch();
  timers["folding"]      = Stopwatch();
  timers["total"]        = Stopwatch();
  timers["total"].start();

  CmdLineOptions args;
  ProgressMonitor* progPtr = nullptr;
  if (!read_cmdline_options(args,argc,argv))
    ErrorChecker::throw_error("Failed to parse command line arguments.");
  if (args.anneal_score_only && !args.anneal_search)
    ErrorChecker::throw_error("--anneal_score_only requires --anneal_search.");
  const std::vector<FrequencyMaskBand> frequency_mask =
      read_frequency_mask(args.frequency_mask_file);
  if (!frequency_mask.empty()) {
    std::cout << "Using " << frequency_mask.size()
              << " frequency-mask intervals from "
              << args.frequency_mask_file << std::endl;
    for (const auto& interval : frequency_mask) {
      std::cout << "Frequency mask: " << interval.low << " to "
                << interval.high << " Hz" << std::endl;
    }
  }

  if (args.anneal_search) {
    if (args.keplerian_tb_file != "none")
      ErrorChecker::throw_error("--anneal_search generates its own templates; omit -K.");
    if (!(args.min_freq > 0.0f && args.max_freq > args.min_freq))
      ErrorChecker::throw_error("Annealed search requires 0 < min_freq < max_freq.");
    if (args.nharmonics < 0 || args.nharmonics > 5)
      ErrorChecker::throw_error("Annealed search supports 0 to 5 harmonic sums.");
    AnnealConfig config = make_anneal_config(args);
    AnnealedSearch validated(config);
  }

  int visible_gpus = 0;
  const cudaError_t count_error = cudaGetDeviceCount(&visible_gpus);
  if (count_error != cudaSuccess || visible_gpus < 1)
    ErrorChecker::throw_error(std::string("No usable CUDA device: ") +
        (count_error == cudaSuccess ? "zero devices visible" :
                                      cudaGetErrorString(count_error)));
  if (args.max_num_threads < 1)
    ErrorChecker::throw_error("-t must request at least one GPU.");

  // The dedispersion plan and the search worker both start at CUDA ordinal 0.
  // Some PBS installations expose every physical GPU even for a one-GPU job.
  // Keep feasibility runs possible, but report the ambiguous binding so their
  // timing is not mistaken for an isolated-GPU benchmark.
  const char* pbs_job = std::getenv("PBS_JOBID");
  const char* visible_devices = std::getenv("CUDA_VISIBLE_DEVICES");
  if (pbs_job && *pbs_job &&
      (!visible_devices || !*visible_devices) && visible_gpus > 1)
    std::cerr << "WARNING: PBS job sees " << visible_gpus
              << " CUDA devices without a CUDA_VISIBLE_DEVICES binding. "
              << "Peasoup will use CUDA logical device 0 for this feasibility "
              << "run; its PBS allocation cannot be verified and its timing "
              << "may be affected by other users. See the device UUID below."
              << std::endl;

  int nthreads = std::min(visible_gpus,args.max_num_threads);
  if (args.anneal_search) nthreads = 1;

  for (int device = 0; device < nthreads; ++device) {
    cudaDeviceProp properties{};
    const cudaError_t property_error = cudaGetDeviceProperties(&properties, device);
    if (property_error != cudaSuccess)
      ErrorChecker::throw_error(std::string("cudaGetDeviceProperties failed: ") +
                                cudaGetErrorString(property_error));
    std::cout << "Peasoup CUDA device " << device << ": " << properties.name
              << ", UUID=" << format_cuda_uuid(properties.uuid) << std::endl;
  }

  if (args.verbose)
    std::cout << "Using file: " << args.infilename << std::endl;
  std::string filename(args.infilename);
  std::experimental::filesystem::path filpath = filename;

  if(args.timeseries_dump_dir == "" && args.no_search){
    std::cout << "-nosearch is only useful if you are only dumping timeseries. Otherwise it does nothing." << std::endl;
  }

 
  if (args.nsamples > 0 && args.size > 0 && args.nsamples > args.size) ErrorChecker::throw_error("nsamples cannot be > fft size.");
  if (args.size > 0 && args.nsamples == 0){
     args.nsamples =  args.size;
    }  

  timers["reading"].start();
  SigprocFilterbank filobj(filename, args.start_sample, args.nsamples);
  SigprocHeader header = filobj.get_header();
  timers["reading"].stop();

  if (args.progress_bar){
    printf("Filterbank Reading Complete\n");
  }
  unsigned int size;
  if (args.size == 0){
    size =  Utils::prev_power_of_two(filobj.get_effective_nsamps()); // By this time  fft size = effective nsamps in the default case. 
  }
    else {
    size = args.size;
  }
  //Set for pepoch calculation later
  filobj.size = size;
  if (args.anneal_search && args.min_freq >= 0.5 / filobj.get_tsamp())
    ErrorChecker::throw_error("Annealed search min_freq is at or above Nyquist frequency.");


  if (args.verbose)
    std::cout << "Effective nsamples " << filobj.get_effective_nsamps() << " points" << std::endl;


  DMDistiller dm_still(args.freq_tol,true);
  HarmonicDistiller harm_still(args.freq_tol,args.max_harm,true,false);
  CandidateCollection dm_cands;



  AccelerationPlan acc_plan(
    args.acc_start, // m/s^2
    args.acc_end,   // m/s^2
    args.acc_tol,   // dimensionless
    args.acc_pulse_width * 1e-6, // cmd line arg is microseconds but needs to be passed as seconds
    size, // Number of samples in FFT. Set based on segment samples and power of 2.
    filobj.get_tsamp(), // seconds
    filobj.get_cfreq() * 1e6, // from header in MHz needs converted to Hz
    filobj.get_foff() * 1e6 // from header in MHz needs converted to Hz
    );
 

  std::experimental::optional<Keplerian_TemplateBank_Reader> keplerian_tb;

  if (args.keplerian_tb_file != "none") {
    if (args.verbose)
        std::cout << "Using template bank file: " << args.keplerian_tb_file << std::endl;

    keplerian_tb.emplace(args.keplerian_tb_file);
    if (args.verbose) std::cout << "Loaded " << keplerian_tb->get_n().size()  << " templates\n";
}

  // Compute the “elliptical or circular” flag once
  bool elliptical_orbit_search = false;
  if (keplerian_tb && keplerian_tb->get_num_columns() == 5) {
    elliptical_orbit_search = true;
  }


  if (args.verbose)
    std::cout << "Generating DM list" << std::endl;
  std::vector<float> full_dm_list;

  if (args.dm_file=="none") {
    Dedisperser dedisperser(filobj, nthreads);
    dedisperser.generate_dm_list(args.dm_start, args.dm_end, args.dm_pulse_width, args.dm_tol);
    full_dm_list = dedisperser.get_dm_list();
  }
  else {
      bool result = getFileContent(args.dm_file, full_dm_list);
      if (!result) ErrorChecker::throw_error("Could not read DM list.");
  }
  if (args.anneal_search &&
      (full_dm_list.size() != 1 || !std::isfinite(full_dm_list[0]) || full_dm_list[0] < 0.0f))
    ErrorChecker::throw_error("Annealed search requires exactly one finite nonnegative DM trial.");

  float nbytes = args.host_ram_limit_gb * 1e9;
  std::size_t ndm_trial_gulp = std::size_t(nbytes / (filobj.get_effective_nsamps() * sizeof(float)));
  if (ndm_trial_gulp == 0)
  {
    throw std::runtime_error("Insufficient RAM specified to allow for dedispersion");
  }
  else if (ndm_trial_gulp > full_dm_list.size())
  {
    ndm_trial_gulp = full_dm_list.size();
  }
  for(std::size_t idx=0; idx < full_dm_list.size(); idx += ndm_trial_gulp){
    std::size_t start = idx;
    std::size_t end   = (idx + ndm_trial_gulp) > full_dm_list.size() ? full_dm_list.size(): (idx + ndm_trial_gulp) ;
    if(args.verbose) std::cout << "Gulp start: " << start << " end: " << end << std::endl;
    std::vector<float> dm_list_chunk(full_dm_list.begin() + start,  full_dm_list.begin() + end);
    Dedisperser dedisperser(filobj, nthreads);
    if (args.killfilename!=""){
      if (args.verbose)
        std::cout << "Using killfile: " << args.killfilename << std::endl;
      dedisperser.set_killmask(args.killfilename);
    }

    dedisperser.set_dm_list(dm_list_chunk);

    if (args.verbose){
    std::cout << dm_list_chunk.size() << " DM trials" << std::endl;
    for (std::size_t ii = 0; ii < dm_list_chunk.size(); ii++)
    {
      std::cout << dm_list_chunk[ii] << std::endl;
    }
    std::cout << "Executing dedispersion" << std::endl;
    }

    timers["dedispersion"].start();
    PUSH_NVTX_RANGE("Dedisperse",3)
    DispersionTrials<DedispOutputType> trials(filobj.get_tsamp());
    std::cout <<"dedispersing...." <<std::endl;

    std::size_t gulp_size;
    if (args.dedisp_gulp == -1){
      gulp_size = filobj.get_effective_nsamps();
    } else {
      gulp_size = args.dedisp_gulp;
    }
    if(args.verbose){
      std::cout<< "Starting to dedisperse filterbank from Sample:" << filobj.get_start_sample() 
            << " to " << filobj.get_end_sample() << " samples, with gulp size of " << gulp_size << " samples" << std::endl;
    }
    dedisperser.dedisperse(trials, filobj.get_start_sample(), filobj.get_end_sample(), gulp_size);
    POP_NVTX_RANGE
    //trials.set_nsamps(size);
    timers["dedispersion"].stop();
    
    std::cout << "Setting FFT length to " << size << " points" << std::endl;
    std::cout <<"Starting searching..."  << std::endl;

    //Multithreading commands
    timers["searching"].start();
    
    std::vector<Worker*> workers(nthreads);
    std::vector<pthread_t> threads(nthreads);

    std::size_t total_bin_trials;
    if (args.anneal_search) {
        total_bin_trials = static_cast<std::size_t>(args.anneal_chains) *
                           static_cast<std::size_t>(args.anneal_iterations +
                               (args.anneal_score_only ? 1 : 2));
    } else if (keplerian_tb) {
        total_bin_trials = full_dm_list.size() * keplerian_tb->get_n().size();
    } else {
        // number of acceleration trials changes with each DM.
        total_bin_trials = 0;
        std::vector<float> acc_tmp;
        for (float dm : full_dm_list) {
            acc_tmp.clear();
            acc_plan.generate_accel_list(dm, args.cdm, acc_tmp);
            total_bin_trials += acc_tmp.size();
        }
    }
   
    // choose your time step for the progress bar
    if (args.progress_bar) {
        double dm_step  = 0.05;
        double bin_step = 0.05;
        auto   t_step   = std::chrono::seconds(3600); // 1 hour
        progPtr = new ProgressMonitor(full_dm_list.size(),
                                    total_bin_trials,
                                    dm_step, bin_step, t_step);
    }

    DMDispenser dispenser(trials, progPtr);
 

    if (args.timeseries_dump_dir != ""){
      std::cout << "Dumping time series to " << args.timeseries_dump_dir << std::endl;
      std::cout << "filename without ext: " << filpath.stem().string() << std::endl;
      std::experimental::filesystem::create_directories(args.timeseries_dump_dir);
      for (int ii=0;ii<dm_list_chunk.size();ii++){
        trials.write_timeseries_to_file(args.timeseries_dump_dir, filpath.stem().string(), ii, header);
      }
      if(args.no_search){
        std::cout << "No search requested, exiting" << std::endl;
        return 0;
      }
    }
    
    if (args.anneal_search) {
      Worker worker(trials, dispenser, acc_plan, args, size, 0, progPtr,
                    keplerian_tb, elliptical_orbit_search, frequency_mask);
      worker.start();
      dm_cands.append(worker.dm_trial_cands.cands);
    } else {
      for (int ii=0;ii<nthreads;ii++){
        workers[ii] = (new Worker(
            trials,dispenser,acc_plan,args,size,ii,progPtr,keplerian_tb,
            elliptical_orbit_search,frequency_mask));
        pthread_create(&threads[ii], NULL, launch_worker_thread, (void*) workers[ii]);
      }

      if(args.verbose)
        std::cout << "Joining worker threads" << std::endl;

      for (int ii=0; ii<nthreads; ii++){
        pthread_join(threads[ii],NULL);
        dm_cands.append(workers[ii]->dm_trial_cands.cands);
        delete workers[ii];
      }
    }
    if (progPtr) progPtr->finish(); 
    timers["searching"].stop();

  }

  if (args.verbose)
    std::cout << "Distilling DMs" << std::endl;
  
  dm_cands.cands = dm_still.distill(dm_cands.cands);
  dm_cands.cands = harm_still.distill(dm_cands.cands);

  CandidateScorer cand_scorer(filobj.get_tsamp(),filobj.get_cfreq(), filobj.get_foff(),
			      fabs(filobj.get_foff())*filobj.get_nchans());
  cand_scorer.score_all(dm_cands.cands);

  if (args.verbose)
    std::cout << "Setting up time series folder" << std::endl;

  if (args.verbose)
    std::cout << "Writing output files" << std::endl;

  int new_size = std::min(args.limit,(int) dm_cands.cands.size());
  dm_cands.cands.resize(new_size);

  CandidateFileWriter cand_files(args.outdir);
  //cand_files.write_binary(dm_cands.cands,"candidates.peasoup");

  OutputFileWriter stats;
  stats.add_misc_info();
  stats.add_header(filename);
  if (keplerian_tb) {
    stats.add_search_parameters(args, &*keplerian_tb);
  } else {
    stats.add_search_parameters(args, nullptr);
  }
  stats.add_segment_parameters(filobj, args);
  stats.add_dm_list(full_dm_list);

  std::vector<float> acc_list;
  acc_plan.generate_accel_list(args.cdm, args.cdm, acc_list);
  stats.add_acc_list(acc_list, args.cdm);

  std::vector<int> device_idxs;
  for (int device_idx=0;device_idx<nthreads;device_idx++)
    device_idxs.push_back(device_idx);
  stats.add_gpu_info(device_idxs);
  stats.add_candidates(dm_cands.cands,cand_files.byte_mapping,filobj);
  timers["total"].stop();
  stats.add_timing_info(timers);

  std::stringstream xml_filepath;
  xml_filepath << args.outdir << "/" << "overview.xml";
  stats.to_file(xml_filepath.str());

  if (progPtr) {
        delete progPtr;
        progPtr = nullptr;
    }
  //Print time for dedispersion, searching and total
  if (args.progress_bar) {
        std::cout << "Dedispersion took " << timers["dedispersion"].getTime() << " seconds" << std::endl;
        std::cout << "Searching took " << timers["searching"].getTime() << " seconds" << std::endl;
        std::cout << "Total time taken: " << timers["total"].getTime() << " seconds" << std::endl;
    }
  std::cout << "all done" << std::endl;

  return 0;
}
