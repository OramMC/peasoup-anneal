// Diagnostic only. Re-evaluate an externally supplied list of fixed templates.
// Do not update any walker, or use the true frequency to alter the GPU score.
#pragma once
#include "transforms/annealed_search.hpp"
#include <iomanip>
#include <fstream>
#include <string>
#include <stdexcept>
namespace pilot {
template <class Eval>
void experiment(AnnealConfig config, Eval evaluate, const std::string &outdir, int count) {
  const char *name=std::getenv("PILOT_FIXED_FILE");
  if(!name || count<1) throw std::runtime_error("fixed-template input required");
  std::ifstream infile(name);
  std::ofstream out(outdir+"/replay.csv");
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(17) << "from_case,seed,arm,n,x,phi,snr,f,nh\n";
  std::string origin, arm;
  int seed;
  const auto &b=config.bounds;
  for(int i=0;i<count;i++) {
    CircularOrbit orbit{};
    if(!(infile>>origin>>seed>>arm>>orbit.n>>orbit.a1>>orbit.phi) ||
       orbit.n < b.n_min || orbit.n > b.n_max || orbit.a1 < b.a1_min || orbit.a1 > b.a1_max ||
       orbit.phi < 0. || orbit.phi >= 6.28318530717958647692)
        throw std::runtime_error("invalid fixed template");
    const auto s=evaluate(orbit);
    if(!s.valid()) throw std::runtime_error("no peak for fixed template");
    out<<origin<<','<<seed<<','<<arm<<','<<orbit.n<<','<<orbit.a1<<','<<orbit.phi<<','
       <<s.snr<<','<<s.frequency<<','<<s.nh<<'\n';
  }
  if(infile>>origin) throw std::runtime_error("too many fixed templates");
  out.flush();
}
}
