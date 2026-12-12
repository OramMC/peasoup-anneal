from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'inject.cpp').read_text()
src=src.replace('if(argc!=6) return 2;','if(argc!=7) return 2; const int offset=std::stoi(argv[6]);')
src=src.replace('for(int r=0;r<reps;r++){','for(int r=offset;r<reps+offset;r++){')
src=src.replace('target_phi,n,x,phi','target_phi,n,x,phi,rank_true_top8,true_power_top8,n_ranked')
at="      const auto &w=run.rows[peak];"
src=src.replace(at,at+'''
      // Keep the best-scoring template in each FFT bin, then take up to
      // eight highest bins with minimum separation >2. No truth in selection.
      std::array<const Trial*,257> bins{};
      for(const auto& v:run.rows){
        auto &b=bins.at(int(v.s.frequency)+128);
        if(!b || v.s.snr>b->s.snr)b=&v;
      }
      int true_rank=0,nrank=0;
      double true_score=-1;
      for(int k=1;k<=8;k++){
        const Trial* best=nullptr;
        for(auto v:bins) if(v && (!best || v->s.snr>best->s.snr || (v->s.snr==best->s.snr && v<best)))best=v;
        if(!best)break;
        nrank++;
        if(k==1)check(best==&w,"raw winner lost");
        if(mode && !true_rank && std::abs(best->s.frequency-src.bin)<=2 && quality(src,*best)>=.5){
          true_rank=k;
          true_score=best->s.snr;
        }
        for(auto &v:bins) if(v && std::abs(v->s.frequency-best->s.frequency)<=2) v=nullptr;
      }
''')
src=src.replace("<<w.p.phi<<", "<<w.p.phi<<','<<true_rank<<','<<true_score<<','<<nrank<<")
assert '<<true_score' in src
(p/'ranked.cpp').write_text(src)
