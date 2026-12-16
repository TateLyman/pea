// PEA-016: synthetic MXFP4 packed matrix-vector benchmark; not Kimi inference.
// Format: 16 packed E2M1 bytes + one E8M0 scale byte per 32 weights, low nibble first.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <stdexcept>
#include <sys/resource.h>
static constexpr float lut[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
static constexpr int8_t ilut[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
static float scales[256];
// Scalar reference: double accumulation, same packed data and E8M0 scales.
static float ref(const uint8_t* a,const float*x,int cols){double s=0;for(int b=0;b<cols/32;++b,a+=17,x+=32){double z=0;for(int j=0;j<16;++j){z+=double(lut[a[j]&15])*x[2*j];z+=double(lut[a[j]>>4])*x[2*j+1];}s+=z*scales[a[16]];}return float(s);}
// FP32 scalar accumulation, baseline.
static float scalar(const uint8_t*a,const float*x,int cols){float s=0;for(int b=0;b<cols/32;++b,a+=17,x+=32){float z=0;for(int j=0;j<16;++j){z+=lut[a[j]&15]*x[2*j];z+=lut[a[j]>>4]*x[2*j+1];}s+=z*scales[a[16]];}return s;}
// AVX2 byte shuffle -> signed integer E2M1 lookup -> four eight-wide float vectors.
// No dense weight materialization. E2M1 lookup is exactly twice the float value.
static float simd(const uint8_t*a,const float*x,int cols){
    const __m128i table=_mm_loadu_si128(reinterpret_cast<const __m128i*>(ilut));
    const __m128i mask=_mm_set1_epi8(15); __m256 sum=_mm256_setzero_ps();
    for(int b=0;b<cols/32;++b,a+=17,x+=32){
        auto p=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        auto lo=_mm_shuffle_epi8(table,_mm_and_si128(p,mask));
        auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(p,4),mask));
        auto first=_mm_unpacklo_epi8(lo,hi), second=_mm_unpackhi_epi8(lo,hi);
        auto cv=[](__m128i q){return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));};
        auto z=_mm256_mul_ps(cv(first),_mm256_loadu_ps(x));
        z=_mm256_fmadd_ps(cv(_mm_srli_si128(first,8)),_mm256_loadu_ps(x+8),z);
        z=_mm256_fmadd_ps(cv(second),_mm256_loadu_ps(x+16),z);
        z=_mm256_fmadd_ps(cv(_mm_srli_si128(second,8)),_mm256_loadu_ps(x+24),z);
        sum=_mm256_fmadd_ps(z,_mm256_set1_ps(scales[a[16]]*.5f),sum);
    }
    alignas(32) float t[8];_mm256_store_ps(t,sum);float s=0;for(auto v:t)s+=v;return s;
}
// Pair-table algorithm: precompute products for each nibble at each input position;
// no float multiplication by individual weight in the hot inner loop.
static void table_build(const float*x,float*t,int cols){for(int i=0;i<cols;++i)for(int j=0;j<16;++j)t[i*16+j]=x[i]*lut[j];}
static float table_dot(const uint8_t*a,const float*t,int cols){float s=0;for(int b=0;b<cols/32;++b,a+=17,t+=512){float z=0;for(int j=0;j<16;++j)z+=t[j*32+(a[j]&15)]+t[j*32+16+(a[j]>>4)];s+=z*scales[a[16]];}return s;}
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
    int rows=argc>1?atoi(argv[1]):3072, cols=argc>2?atoi(argv[2]):3584, reps=argc>3?atoi(argv[3]):12;
    if(rows<=0||cols<=0||cols%32||reps<=0)return 2;
    struct rlimit lim={512ull<<20,512ull<<20};if(setrlimit(RLIMIT_AS,&lim))throw std::runtime_error("rlimit");
    for(int i=0;i<255;++i)scales[i]=std::ldexp(1.0f,i-127);scales[255]=NAN;
    std::mt19937 rng(7);std::uniform_int_distribution<int> bytes(0,255), exp(117,125);std::normal_distribution<float> norm(0,1);
    const size_t stride=cols/32*17;std::vector<uint8_t> data(rows*stride);std::vector<float>x(cols),truth(rows),out(rows),tab(cols*16);
    for(size_t i=0;i<data.size();i+=17){for(int j=0;j<16;++j)data[i+j]=bytes(rng);data[i+16]=exp(rng);}for(auto&v:x)v=norm(rng);
    for(int i=0;i<rows;++i)truth[i]=ref(data.data()+i*stride,x.data(),cols);
    for(int method=0;method<3;++method){
        auto calc=[&](){if(method==2)table_build(x.data(),tab.data(),cols);for(int i=0;i<rows;++i){const auto*p=data.data()+i*stride;out[i]=method==0?scalar(p,x.data(),cols):method==1?simd(p,x.data(),cols):table_dot(p,tab.data(),cols);}};
        calc();double sq=0,den=0,ma=0;for(int i=0;i<rows;++i){double e=double(out[i])-truth[i];sq+=e*e;den+=double(truth[i])*truth[i];ma=std::max(ma,std::abs(e));}if(std::sqrt(sq/den)>1e-5)throw std::runtime_error("numerical mismatch");
        std::vector<double> times;volatile float check=0;for(int k=0;k<reps;++k){double st=now();calc();times.push_back(now()-st);check=check+out[k%rows];}std::sort(times.begin(),times.end());double sec=times[times.size()/2];struct rusage r;getrusage(RUSAGE_SELF,&r);
        printf("{\"rows\":%d,\"cols\":%d,\"method\":\"%s\",\"packed_bytes\":%zu,\"median_seconds\":%.9g,\"min_seconds\":%.9g,\"logical_GB_s\":%.9g,\"relative_l2\":%.9g,\"max_abs\":%.9g,\"peak_rss_kib\":%ld,\"reps\":%d,\"check\":%.9g}\n",rows,cols,method==0?"scalar":method==1?"avx2":"table",data.size(),sec,times[0],data.size()/sec/1e9,sqrt(sq/den),ma,r.ru_maxrss,reps,double(check));
    }
}
