// Standalone analysis driver for the frozen Peasoup snapshot. Only the
// CPU proposal logic varies. Each proposal takes one unmodified GPU score.
#pragma once
#include "transforms/annealed_search.hpp"
#include <iomanip>
#include <array>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>
#include <utility>
#include <tuple>

namespace pilot {
static float low=1.f, high=1000.f;
inline void select_view(double center=-1.) {
  low=center<0?1.f:float(std::max(1.,center-.01));
  high=center<0?1000.f:float(std::min(1000.,center+.01));
}
using Clock=std::chrono::steady_clock;
constexpr double tau=6.28318530717958647692;
struct Trial { CircularOrbit p; TemplateScore s; bool accept; double temperature; int group; };
struct Log {
  int chains;
  std::vector<Trial> rows;
  std::vector<AnnealChain> split;
  double first=0, total=0;
  explicit Log(int c):chains(c){}
};
inline double secs(const Clock::time_point& t){
  return std::chrono::duration<double>(Clock::now()-t).count();
}
inline bool identical(const Trial& a,const Trial& b) {
  return a.p.n==b.p.n && a.p.a1==b.p.a1 && a.p.phi==b.p.phi &&
    a.s.snr==b.s.snr && a.s.frequency==b.s.frequency && a.s.nh==b.s.nh &&
    a.accept==b.accept && a.temperature==b.temperature;
}
inline void check(bool x,const char* why) {if(!x) throw std::runtime_error(why);}

// A, B, C use the release implementation directly, B modifies only one width.
template<class Evaluate> Log regular(AnnealConfig cfg, Evaluate& eval, bool shrink) {
  Log r(cfg.chains);
  r.rows.reserve(cfg.chains*(cfg.iterations+1));
  const auto start=Clock::now();
  AnnealedSearch search(cfg);
  search.pilot_phase=shrink;
  int cut=(cfg.iterations+1)/2;
  r.split.resize(cfg.chains);
  search.run(eval,[&](int g,std::size_t i,const CircularOrbit &p,const TemplateScore &s,
                 bool acc,const CircularOrbit& cur,const TemplateScore &cs,
                 const CircularOrbit& best,const TemplateScore& bs,double t){
    check(s.valid(),"No score in pilot window");
    r.rows.push_back({p,s,acc,t,-1});
    if(g==cut-1) {
      r.split[i]={cur,cs,best,bs,0};
      if(i+1==r.split.size()) r.first=secs(start);
    }
  });
  r.total=secs(start);
  return r;
}
inline double distance(const CircularOrbit &x,const CircularOrbit &y,const AnnealBounds& b){
  return std::max({std::abs(x.n-y.n)/(b.n_max-b.n_min),std::abs(x.a1-y.a1)/(b.a1_max-b.a1_min),
                  std::abs(std::remainder(x.phi-y.phi,tau))/tau});
}
// Keep the strongest seed first. Greedy separation is a soft preference;
// fill spare places from the next highest chain records, with no true frequency input.
inline std::vector<int> anchors(const Log& c,const AnnealBounds& b){
  std::vector<int> ids(c.chains), selected;
  std::iota(ids.begin(),ids.end(),0);
  std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){return c.split[i].best_score.snr>c.split[j].best_score.snr;});
  for(double sep: {0.10,0.04,0.0}) for(int i:ids) {
    bool keep=true;
    for(int j:selected) {
      if(i==j || (distance(c.split[i].best,c.split[j].best,b)<sep &&
          std::abs(c.split[i].best_score.frequency-c.split[j].best_score.frequency)<0.01)) keep=false;
    }
    if(keep) selected.push_back(i);
    if(selected.size()==8) return selected;
  }
  throw std::runtime_error("insufficient pilot centers");
}
struct Block {
  int count, off;
  CircularOrbit center;
  std::mt19937_64 rng;
  std::uniform_real_distribution<double> u{0.,1.};
  std::normal_distribution<double> z{0.,1.};
  Block(int count_,int off_,CircularOrbit center_,std::uint64_t seed):
        count(count_),off(off_),center(center_),rng(seed){}
  CircularOrbit propose(const std::vector<AnnealChain>& old, int i,const AnnealBounds &b,
                        bool local, bool replant, double progress){
    const double width[3]={b.n_max-b.n_min,b.a1_max-b.a1_min,tau};
    double lower[3]={b.n_min,b.a1_min,0.},upper[3]={b.n_max,b.a1_max,tau};
    const double mid[3]={center.n,center.a1,center.phi};
    if(local) for(int k=0;k<3;k++){
      lower[k]=k==2 ? mid[k]-0.1*tau:std::max(lower[k],mid[k]-0.1*width[k]);
      upper[k]=k==2 ? mid[k]+0.1*tau:std::min(upper[k],mid[k]+0.1*width[k]);
    }
    auto xyz=[&](int j){
      const auto &v=old[off+j].current;
      return std::array<double,3>{v.n,v.a1,local ? mid[2]+std::remainder(v.phi-mid[2],tau) : v.phi};
    };
    auto p=xyz(i);
    if(replant){
      // Keep an exact cached anchor as the parent of member zero.
      for(int k=0;k<3;++k) p[k]=i==0?mid[k]+0.01*width[k]*z(rng):lower[k]+u(rng)*(upper[k]-lower[k]);
    } else if(u(rng)<0.30){
      std::uniform_int_distribution<int> choose(0,count-1);
      int a,j;
      do a=choose(rng); while(a==i);
      do j=choose(rng); while(j==i||j==a);
      auto x=xyz(a),y=xyz(j);
      for(int k=0;k<3;++k){
        double d=x[k]-y[k];
        if(k==2) d=std::remainder(d,tau);
        p[k]+=2.38/std::sqrt(6.)*d+0.01*(upper[k]-lower[k])*z(rng);
      }
    } else {
      for(int k=0;k<3;++k){
        const double rate=local ? 0.01*std::pow(k==2?1./3.6:0.3,progress) : 0.05;
        p[k]+=rate*width[k]*z(rng);
      }
    }
    for(int k=0;k<(local?3:2);++k) p[k]=AnnealedSearch::reflect(p[k],lower[k],upper[k]);
    return {p[0],p[1],AnnealedSearch::wrap_phase(p[2])};
  }
};
template<class Evaluate> Log refine(const Log &c,const AnnealConfig& cfg,Evaluate& eval,bool shrink, int rule=0) {
  const int C=c.chains, G=int(c.rows.size()/C), cut=G/2, m=C*3/32;
  check(C%32==0 && m>=3 && G%2==0,"invalid two-stage layout");
  Log r(C);
  r.rows.reserve(c.rows.size());
  r.rows.assign(c.rows.begin(),c.rows.begin()+cut*C);
  r.first=c.first;
  const auto start=Clock::now();
  auto ids=anchors(c,cfg.bounds);
  std::vector<const Trial*> separated;
  if(rule){
    std::vector<const Trial*> ordered;
    for(int q=0;q<cut*C;q++) ordered.push_back(&c.rows[q]);
    std::stable_sort(ordered.begin(),ordered.end(),[](auto a, auto b){return a->s.snr>b->s.snr;});
    for(auto candidate:ordered){
      bool unique=true;
      for(auto used:separated) if(std::abs(double(used->s.frequency)-candidate->s.frequency)<=0.010) unique=false;
      if(unique) separated.push_back(candidate);
      if(separated.size()==8) break;
    }
    check(separated.size()==8,"less than eight frequency seeds");
  }
  auto state=c.split;
  // A quarter of the walkers continue globally, sampled by index before
  // conditioning on rank. All previous records remain in the common prefix.
  std::vector<Block> groups;
  for(int j=0;j<8;++j){
    auto seed=c.split[ids[j]];
    if(rule){seed.best=separated[j]->p;seed.best_score=separated[j]->s;}
    groups.emplace_back(m,j*m,seed.best,cfg.seed+81211+1019*j);
    for(int i=0;i<m;++i) state[j*m+i]={seed.best,seed.best_score,seed.best,seed.best_score,0};
  }
  groups.emplace_back(C/4,8*m,CircularOrbit{},cfg.seed+93566);
  std::vector<CircularOrbit> ps(C);
  std::vector<TemplateScore> scores(C);
  for(int g=cut;g<G;++g){
    const double T=c.rows[g*C].temperature;
    const double u=shrink?double(g-cut)/(G-1-cut):0.;
    for(auto &b:groups) for(int i=0;i<b.count;i++){
      bool local=b.off!=8*m;
      ps[b.off+i]=b.propose(state,i,cfg.bounds,local,local&&g==cut,u);
    }
    for(int j=0;j<C;++j) {
      select_view(rule==2 && j<8*m ? double(separated[j/m]->s.frequency) : -1.);
      scores[j]=eval(ps[j]);
      if(rule==2 && j<8*m)
        check(scores[j].frequency>=low-.00015f && scores[j].frequency<=high+.00015f,"band limit");
    }
    select_view();
    for(int j=0;j<9;++j){
      auto& b=groups[j];
      for(int i=0;i<b.count;++i){
        const int ix=b.off+i;
        auto& st=state[ix];
        auto s=scores[ix];
        check(s.valid(),"empty score at refinement");
        bool reseed=(j<8 && g==cut && i!=0);
        bool accept=reseed||s.snr>=st.current_score.snr||b.u(b.rng)<std::exp((s.snr-st.current_score.snr)/T);
        if(accept){st.current=ps[ix]; st.current_score=s;}
        r.rows.push_back({ps[ix],s,accept,T,j});
      }
    }
  }
  r.total=r.first+secs(start);
  return r;
}
template<class Evaluate, class Save> void paired(AnnealConfig cfg,Evaluate& eval,Save save) {
  check(cfg.mode==AnnealMode::Orbit && cfg.chains%16==0 && cfg.chains>=16 &&
        (cfg.iterations+1)%4==0 && cfg.iterations>=15,"expected 16m walkers, 4n generations");
  const auto budget=std::size_t(cfg.chains)*(cfg.iterations+1);
  select_view();
  auto a=regular(cfg,eval,false);
  check(a.rows.size()==budget,"A budget");
  save('A',a);
  cfg.chains*=2; cfg.iterations=(cfg.iterations+1)/2-1;
  auto c=regular(cfg,eval,false);
  check(c.rows.size()==budget,"C budget");
  save('C',c);
  auto e=refine(c,cfg,eval,true,0);
  auto f=refine(c,cfg,eval,true,1);
  auto g=refine(c,cfg,eval,true,2);
  for(std::size_t k=0;k<budget;++k){
    if(k<budget/2 || e.rows.at(k).group==8){
      check(identical(e.rows.at(k),f.rows.at(k))&&identical(f.rows.at(k),g.rows.at(k)),"global or prefix");
    }
  }
  check(e.rows.size()==budget && f.rows.size()==budget && g.rows.size()==budget,"E/F/G budget");
  save('E',e);save('F',f);save('G',g);
}
template<class Evaluate> void experiment(AnnealConfig cfg,Evaluate& eval,const std::string& dir,int reps){
  check(reps>=1&&reps<=20,"invalid repetitions");
  std::ofstream trace(dir+"/pilot_scores.csv"),out(dir+"/pilot_results.csv");
  trace.exceptions(std::ios::badbit|std::ios::failbit);
  out.exceptions(std::ios::badbit|std::ios::failbit);
  trace<<std::setprecision(17)<<"seed,arm,g,walker,group,n,x,phi,snr,f,nh,accepted,T\n";
  out<<std::setprecision(17)<<"seed,arm,chains,budget,snr,f,nh,n,x,phi,g,walker,seconds,shared_prefix_s\n";
  const auto seed=cfg.seed;
  for(int rep=0;rep<reps;rep++){
    cfg.seed=seed+rep;
    paired(cfg,eval,[&](char arm,const Log& r){
      std::size_t win=0;
      for(std::size_t k=0;k<r.rows.size();++k){
        const auto &v=r.rows[k];
        if(v.s.snr>r.rows[win].s.snr) win=k;
        trace<<cfg.seed<<','<<arm<<','<<k/r.chains<<','<<k%r.chains<<','<<v.group<<','<<v.p.n<<','<<v.p.a1<<','<<v.p.phi<<','<<v.s.snr<<','<<v.s.frequency<<','<<v.s.nh<<','<<v.accept<<','<<v.temperature<<'\n';
      }
      const auto &w=r.rows[win];
      out<<cfg.seed<<','<<arm<<','<<r.chains<<','<<r.rows.size()<<','<<w.s.snr<<','<<w.s.frequency<<','<<w.s.nh<<','<<w.p.n<<','<<w.p.a1<<','<<w.p.phi<<','<<win/r.chains<<','<<win%r.chains<<','<<r.total<<','<<r.first<<'\n';
      out.flush(); trace.flush();
      std::cout<<"pilot "<<cfg.seed<<" "<<arm<<" peak "<<w.s.snr<<" Hz "<<w.s.frequency<<" seconds "<<r.total<<std::endl;
    });
  }
}
}
