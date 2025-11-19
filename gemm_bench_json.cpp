// src/bm_gemm_json.cpp
#include <benchmark/benchmark.h>
#include <vector>
#include <random>
#include <string>
#include <cstring>
#include <cmath>
#include <tuple>
#include <algorithm>

#include "utils.h"
#include "gemm.h"
#include "utils_schedule.h" // bool LoadScheduleFromJSON(ScheduleParams&, const std::string&)

#ifdef USE_MKL
  #include <mkl.h>
#endif

using namespace swiftware::hpp;

// --------- 简单参考实现（无 MKL 时做正确性） ---------
static void gemm_naive(int m,int n,int k,const float* A,const float* B,float* C){
  for(int i=0;i<m;++i)
    for(int j=0;j<n;++j){
      float s=0.f;
      for(int p=0;p<k;++p) s += A[i*k+p]*B[p*n+j];
      C[i*n+j] += s;
    }
}

static double rel_l2(const std::vector<float>& x, const std::vector<float>& y){
  long long N = (long long)x.size();
  long double num=0, den=0;
  for(long long i=0;i<N;++i){ long double d = (long double)x[i]-y[i]; num+=d*d; den+=(long double)y[i]*y[i]; }
  return std::sqrt((double)num) / (std::sqrt((double)den) + 1e-12);
}

// --------- 自定义参数：--schedule_json= --sizes= ---------
static std::string g_sched_json = "gen/gemm/variant_001.json";
static std::vector<std::tuple<int,int,int>> g_sizes;

static void ParseCustomArgs(int& argc, char** argv){
  int w = 1;
  for(int r=1; r<argc; ++r){
    std::string a = argv[r];
    if(a.rfind("--schedule_json=",0)==0){ g_sched_json = a.substr(strlen("--schedule_json=")); continue; }
    if(a.rfind("--sizes=",0)==0){
      std::string s = a.substr(strlen("--sizes="));
      size_t pos=0;
      while(pos<s.size()){
        size_t q = s.find(';', pos);
        std::string t = s.substr(pos, q==std::string::npos? std::string::npos : q-pos);
        int m,n,k; if(sscanf(t.c_str(), "%dx%dx%d", &m,&n,&k)==3) g_sizes.emplace_back(m,n,k);
        if(q==std::string::npos) break; else pos=q+1;
      }
      continue;
    }
    argv[w++] = argv[r];
  }
  argc = w;
  if(g_sizes.empty()){
    g_sizes = { {512,512,512}, {1024,1024,1024}, {2048,1024,512} };
  }
}

// --------- 注册每个尺寸的基准 ---------
static void RegisterGemmBenches(){
  for(auto [m,n,k] : g_sizes){
    benchmark::RegisterBenchmark(
      ("GEMM/"+std::to_string(m)+"x"+std::to_string(n)+"x"+std::to_string(k)).c_str(),
      [m,n,k](benchmark::State& state){
        // 数据准备
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.f,1.f);
        std::vector<float> A((size_t)m*k), B((size_t)k*n), C((size_t)m*n), Cref((size_t)m*n,0.f);
        for(auto& x:A) x=dist(rng); for(auto& x:B) x=dist(rng);
        std::fill(C.begin(),C.end(),0.f);

        // 读取 JSON 调度
        ScheduleParams sp{};
        if(!LoadScheduleFromJSON(sp, g_sched_json)){ state.SkipWithError("cannot read schedule_json"); return; }

        // 正确性一次性校验
#ifdef USE_MKL
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    m,n,k, 1.0f, A.data(), k, B.data(), n, 1.0f, Cref.data(), n);
#else
        gemm_naive(m,n,k, A.data(), B.data(), Cref.data());
#endif
        std::fill(C.begin(),C.end(),0.f);
        gemm(m,n,k, A.data(), B.data(), C.data(), sp);
        double rel = rel_l2(C, Cref);
        if(rel > 1e-4){ state.SkipWithError("rel_err>1e-4"); return; }

        // 预热
        for(int t=0;t<2;++t){
          std::fill(C.begin(),C.end(),0.f);
          gemm(m,n,k, A.data(), B.data(), C.data(), sp);
        }

        // 基准循环
        for(auto _ : state){
          std::fill(C.begin(),C.end(),0.f);
          gemm(m,n,k, A.data(), B.data(), C.data(), sp);
          benchmark::DoNotOptimize(C.data());
        }

        // 计数器：GFLOPs + RelErr
        state.counters["GFLOPs"] = benchmark::Counter(2.0*m*n*k, benchmark::Counter::kIsRate);
        state.counters["RelErr"] = rel;
      }
    );
  }
}

int main(int argc, char** argv){
  ParseCustomArgs(argc, argv);
  RegisterGemmBenches();
  ::benchmark::Initialize(&argc, argv);
  if(::benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  ::benchmark::RunSpecifiedBenchmarks();
  ::benchmark::Shutdown();
  return 0;
}
