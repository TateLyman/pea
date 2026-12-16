// PEA-035: AVX2 direct signed-int8/FP16-scale projection, BF16 original row dot.
// Double accumulation, no dense decoded weight matrix in these kernels.
// x is float64 (the same exact input to both paths); finite input required.
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <cmath>
static inline double sum4(__m256d v) {
    alignas(32) double t[4]; _mm256_store_pd(t,v); return (t[0]+t[1])+(t[2]+t[3]);
}
static inline double bfrow(const uint16_t* w,const double* x,int d){
    __m256d a=_mm256_setzero_pd(),b=a;
    for(int j=0;j<d;j+=8){
        __m128i raw=_mm_loadu_si128((const __m128i*)(w+j));
        __m256 f=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw),16));
        a=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f)),_mm256_loadu_pd(x+j),a);
        b=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f,1)),_mm256_loadu_pd(x+j+4),b);
    }
    return sum4(a)+sum4(b);
}
extern "C" int bf16_rows(const uint16_t* w,const double* x,double* y,int n,int d,int threads){
    if(n<0||d<=0||d%8||threads<1)return -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++)y[i]=bfrow(w+(size_t)i*d,x,d);
    return 0;
}
extern "C" int bf16_index(const uint16_t* w,const double* x,const int32_t* ids,double* y,int n,int d,int threads){
    if(n<0||d<=0||d%8||threads<1)return -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++)y[i]=bfrow(w+(size_t)ids[i]*d,x,d);
    return 0;
}
extern "C" int q8_rows(const int8_t* w,const uint16_t* scales,const float* bounds,
                       const double* x,const double* xn,double* y,double* r,
                       int n,int d,int block,int threads){
    if(n<0||d<=0||block<=0||d%block||block%8||threads<1)return -1;
    int B=d/block;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++){
        double total=0,rad=0;
        for(int k=0;k<B;k++){
            __m256d a=_mm256_setzero_pd(),b=a;
            const int8_t* q=w+(size_t)i*d+k*block;
            const double* z=x+k*block;
            for(int j=0;j<block;j+=8){
                __m128i raw=_mm_loadl_epi64((const __m128i*)(q+j));
                __m256i t=_mm256_cvtepi8_epi32(raw);
                a=_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(t)),_mm256_loadu_pd(z+j),a);
                b=_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(t,1)),_mm256_loadu_pd(z+j+4),b);
            }
            float sc=_cvtsh_ss(scales[(size_t)i*B+k]);
            total+=double(sc)*(sum4(a)+sum4(b));
            rad+=double(bounds[(size_t)i*B+k])*xn[k];
        }
        y[i]=total;r[i]=rad;
    }
    return 0;
}
