// CPU cross-check with a narrow complex baseband, one sinusoid per source.
// No attempt to model the Peasoup noise normalization or harmonic summing.
#include "pilot.hpp"
#include <Accelerate/Accelerate.h>
#include <complex>
#include <vector>
#include <cassert>
#include <array>
#include <random>
using namespace pilot;
constexpr int M=512;
constexpr double F=273.353573572, length=10275.809605376278;
constexpr double n0=tau/(245.8512*60),x0=.0406;
constexpr int N=65536;
using Cx=std::complex<double>;
struct Tone { CircularOrbit orb; double bin; double amp; };
double phase(const Tone& s,int t){
  const double f=F+s.bin/length;
  return tau*(s.bin*t/M-f*s.orb.a1*std::sin(s.orb.n*t*length/M-s.orb.phi));
}
double quality(const Tone& s,const Trial& w) {
  Tone model{w.p,double(w.s.frequency),1};
  Cx y=0.;
  for(int t=0;t<M;t++) y+=std::polar(1.,phase(s,t)-phase(model,t));
  return std::norm(y)/double(M*M);
}
struct Test {
  FFTSetup setup=vDSP_create_fftsetup(9,kFFTRadix2);
  float re[M],im[M],power[M];
  DSPSplitComplex xy{re,im};
  std::vector<float> cs,sn;
  double I[M],Q[M];
  Test():cs(N),sn(N) {
    check(setup!=nullptr,"FFT");
    for(int j=0;j<N;j++){cs[j]=std::cos(tau*j/N);sn[j]=std::sin(tau*j/N);}
  }
  ~Test(){vDSP_destroy_fftsetup(setup);}
  void make(std::uint64_t seed,const Tone& src, const Tone& other) {
    std::mt19937_64 random(seed);
    std::normal_distribution<double> z(0,1./std::sqrt(2.));
    for(int t=0;t<M;t++){
      Cx y(z(random),z(random));
      y+=std::polar(src.amp/std::sqrt(M),phase(src,t));
      y+=std::polar(other.amp/std::sqrt(M),phase(other,t));
      I[t]=y.real(); Q[t]=y.imag();
    }
  }
  TemplateScore eval(const CircularOrbit& p){
    const double w=p.n*length/M, c=std::cos(w),s=std::sin(w);
    double a=std::cos(-p.phi),b=std::sin(-p.phi);
    const double scale=F*p.a1*N;
    for(int t=0;t<M;t++){
      const int j=int(std::nearbyint(b*scale))&(N-1);
      re[t]=I[t]*cs[j]-Q[t]*sn[j]; im[t]=I[t]*sn[j]+Q[t]*cs[j];
      const double x=a*c-b*s;
      b=b*c+a*s; a=x;
    }
    vDSP_fft_zip(setup,&xy,1,9,kFFTDirection_Forward);
    vDSP_zvmags(&xy,1,power,1,M);
    // Same 257 frequency bins in all arms, including the noise control.
    int k=0;
    for(int i=1;i<=128;i++){
      if(power[i]>power[k]) k=i;
      if(power[M-i]>power[k]) k=M-i;
    }
    return {power[k]/M-1.f,float(k>M/2?k-M:k),0};
  }
  void verify(const CircularOrbit& p){
    auto v=eval(p);
    double high=-1e6;
    int bin=0;
    for(int k=-128;k<=128;k++){
      Cx acc=0.;
      for(int t=0;t<M;t++){
        double phase=tau*(F*p.a1*std::sin(p.n*t*length/M-p.phi)-double(k)*t/M);
        acc+=Cx(I[t],Q[t])*std::polar(1.,phase);
      }
      double score=std::norm(acc)/M-1;
      if(score>high){high=score;bin=k;}
    }
    check(int(v.frequency)==bin&&std::abs(v.snr-high)<.002,"FFT vs direct DFT");
  }
};
int main(int argc,char**argv) {
  if(argc!=6) return 2;
  const int mode=std::stoi(argv[1]), reps=std::stoi(argv[2]),nc=std::stoi(argv[3]),ng=std::stoi(argv[4]);
  std::ofstream out(argv[5]);
  out.exceptions(std::ios::badbit|std::ios::failbit);
  out<<std::setprecision(14)<<"mode,rep,arm,chains,budget,score,bin,target_bin,residual_bin,match,residual_match,first_half_match_eval,first_half_match_score15,peak_g,peak_walker,seconds,target_phi,n,x,phi\n";
  Test test;
  for(int r=0;r<reps;r++){
    std::mt19937_64 rng(2026121200ULL+r);
    double a=std::uniform_real_distribution<double>(0,tau)(rng);
    if(r==0) a=tau-.008;
    if(r==1) a=.006;
    const double shift=std::uniform_real_distribution<double>(-.45,.45)(rng);
    Tone src{{n0,x0,a},19.+shift,mode==0?0.:4.3};
    Tone other{{n0*1.094,x0*.90,std::fmod(a+2.6,tau)},-76.18,mode==2?4.0:0.};
    test.make(17000+r,src,other);
    test.verify(src.orb);
    test.verify(other.orb);
    AnnealConfig cfg{{n0/1.15,n0/.85,x0*.8,x0*1.2},nc,ng-1,20261212ULL+r};
    cfg.initialization=AnnealInitialization::Stratified;
    auto eval=[&](const CircularOrbit &p){return test.eval(p);};
    pilot::paired(cfg,eval,[&](char arm,const Log& run){
      std::size_t peak=0;
      int hit=-1,hit15=-1;
      for(std::size_t i=0;i<run.rows.size();++i){
        auto& v=run.rows[i];
        if(v.s.snr>run.rows[peak].s.snr) peak=i;
        if(mode && hit15<0 && std::abs(v.s.frequency-src.bin)<=2 && quality(src,v)>=.5){
          if(hit<0)hit=int(i)+1;
          if(v.s.snr>=15)hit15=int(i)+1;
        }
      }
      const auto &w=run.rows[peak];
      out<<mode<<','<<r<<','<<arm<<','<<run.chains<<','<<run.rows.size()<<','<<w.s.snr<<','<<w.s.frequency<<','<<src.bin<<','<<other.bin<<','<<quality(src,w)<<','<<quality(other,w)<<','<<hit<<','<<hit15<<','<<peak/run.chains<<','<<peak%run.chains<<','<<run.total<<','<<src.orb.phi<<','<<w.p.n<<','<<w.p.a1<<','<<w.p.phi<<'\n';
    });
    out.flush();
    std::cerr<<"case="<<mode<<" paired replicate "<<r+1<<" DFT parity ok\n";
  }
}
