// PEA-018: integer block dot for MXFP4 x MXFP8; SiTU-GLU. Experimental scale policy.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>
static constexpr int8_t wlut[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
// E4M3FN positive values in exact units of 2^-9, codes 0..126.
static int units(int c){int e=(c>>3)&15,m=c&7;return e?((8+m)<<(e-1)):m;}
struct Q{std::vector<int32_t> v;std::vector<int> e;std::vector<float> deq;};
static Q quant(const std::vector<float>& x,bool floor_scale){
 Q a; a.v.resize(x.size());a.deq.resize(x.size());a.e.resize(x.size()/32);std::array<int,127> grid{};for(int i=0;i<127;++i)grid[i]=units(i);
 for(size_t b=0;b<x.size()/32;++b){double m=0;for(int j=0;j<32;++j){if(!std::isfinite(x[b*32+j]))throw std::runtime_error("nonfinite activation");m=std::max(m,std::abs(double(x[b*32+j])));}
 int e=m==0?0:floor_scale?int(std::floor(std::log2(m)))-8:int(std::ceil(std::log2(m/448.)));e=std::clamp(e,-127,127);a.e[b]=e;
 for(int j=0;j<32;++j){double z=std::ldexp(std::abs(double(x[b*32+j])),9-e);auto it=std::lower_bound(grid.begin(),grid.end(),z);int i=int(it-grid.begin());if(i==127)i=126;else if(i>0){double hi=grid[i]-z,lo=z-grid[i-1];if(lo<hi||(lo==hi&&(i&1)))--i;}int v=grid[i]*(std::signbit(x[b*32+j])?-1:1);a.v[b*32+j]=v;a.deq[b*32+j]=std::ldexp(float(v),e-9);}}
 return a;
}
static inline float sigmoid(float x){return x>=0?1.f/(1.f+std::exp(-x)):std::exp(x)/(1.f+std::exp(x));}
static std::vector<float> matrix(const uint8_t* w,int rows,int cols,const Q& x,bool simd){
 std::vector<float> y(rows);const int stride=cols/32*17;const __m128i lut=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wlut)),mask=_mm_set1_epi8(15);
 for(int i=0;i<rows;++i){double sum=0;for(int b=0;b<cols/32;++b){const uint8_t*p=w+size_t(i)*stride+b*17;const int32_t*q=x.v.data()+b*32;if(p[16]==255)throw std::runtime_error("NaN weight scale");
 if(simd){auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));auto lo=_mm_shuffle_epi8(lut,_mm_and_si128(v,mask));auto hi=_mm_shuffle_epi8(lut,_mm_and_si128(_mm_srli_epi16(v,4),mask));auto f=_mm_unpacklo_epi8(lo,hi),s=_mm_unpackhi_epi8(lo,hi);auto z=_mm256_setzero_si256();
 auto mac=[&](__m128i a,int k){z=_mm256_add_epi32(z,_mm256_mullo_epi32(_mm256_cvtepi8_epi32(a),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+k))));};mac(f,0);mac(_mm_srli_si128(f,8),8);mac(s,16);mac(_mm_srli_si128(s,8),24);alignas(32) int32_t tmp[8];_mm256_store_si256(reinterpret_cast<__m256i*>(tmp),z);int32_t dot=0;for(auto t:tmp)dot+=t;sum+=std::ldexp(double(dot),int(p[16])-127+x.e[b]-10);
 }else{for(int j=0;j<16;++j){sum+=std::ldexp(.5*wlut[p[j]&15]*double(x.deq[b*32+2*j]),int(p[16])-127);sum+=std::ldexp(.5*wlut[p[j]>>4]*double(x.deq[b*32+2*j+1]),int(p[16])-127);}}
 }y[i]=float(sum);}return y;
}
static std::vector<float> expert(const std::vector<uint8_t>& w,int d,int h,const std::vector<float>& x,bool policy,bool simd,bool situ){size_t n=size_t(d)*h/32*17;auto q=quant(x,policy);auto g=matrix(w.data(),h,d,q,simd),u=matrix(w.data()+n,h,d,q,simd);for(int i=0;i<h;++i)g[i]=situ?4*std::tanh(g[i]/4)*sigmoid(g[i])*25*std::tanh(u[i]/25):g[i]*sigmoid(g[i])*u[i];return matrix(w.data()+2*n,d,h,quant(g,policy),simd);}
static double rel(const std::vector<float>& a,const std::vector<float>& b){double err=0,den=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite output");double d=double(a[i])-b[i];err+=d*d;den+=double(b[i])*b[i];}return std::sqrt(err/std::max(den,1e-300));}
int main(int argc,char**argv){if(argc!=4)return 2;int d=atoi(argv[2]),h=atoi(argv[3]);if(d<=0||h<=0||d%32||h%32||d>8192||h>8192)return 2;struct rlimit lim={512ull<<20,512ull<<20};if(setrlimit(RLIMIT_AS,&lim))return 2;
 std::vector<uint8_t>w(3ull*d*h/32*17);std::mt19937 rng(17);std::normal_distribution<float> norm(0,1);if(std::string(argv[1])=="synthetic"){for(size_t i=0;i<w.size();i+=17){for(int j=0;j<16;++j)w[i+j]=rng()%256;w[i+16]=118+rng()%5;}}else{std::ifstream f(argv[1],std::ios::binary);if(!f.read(reinterpret_cast<char*>(w.data()),w.size())||f.peek()!=EOF)return 2;}
 if(units(126)!=229376||units(1)!=1||units(8)!=8)throw std::runtime_error("E4M3 fixture");
 for(float scale:{.1f,1.f,4.f}){std::vector<float>x(d);for(auto& v:x)v=scale*norm(rng);auto other=expert(w,d,h,x,true,true,true);auto sw=expert(w,d,h,x,false,true,false);auto y=expert(w,d,h,x,false,true,true);auto ref=expert(w,d,h,x,false,false,true);auto e=rel(y,ref);if(e>2e-5)throw std::runtime_error("integer dot mismatch");double ts=0,tr=0;volatile float sink=0;for(int j=0;j<3;++j){auto t=std::chrono::steady_clock::now();auto v=expert(w,d,h,x,false,true,true);ts+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();sink=sink+v[j];}auto t=std::chrono::steady_clock::now();ref=expert(w,d,h,x,false,false,true);tr=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();struct rusage r{};getrusage(RUSAGE_SELF,&r);printf("{\"D\":%d,\"H\":%d,\"activation_scale\":%.3g,\"integer_reference_rel_l2\":%.9g,\"swiglu_vs_situ_rel_l2\":%.9g,\"scale_policy_rel_l2\":%.9g,\"simd_seconds\":%.9g,\"scalar_reference_seconds\":%.9g,\"rss_kib\":%ld,\"sink\":%.9g}\n",d,h,scale,e,rel(sw,y),rel(other,y),ts/3,tr,r.ru_maxrss,double(sink));}
}
