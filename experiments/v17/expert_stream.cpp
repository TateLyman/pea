// PEA-017: bounded, direct-packed expert evaluation with batched read/decode reuse.
// Input: three row-major interleaved MXFP4 matrices, gate (H,D), up (H,D), down (D,H).
// FP32 activations; not the official MXFP8 activation path. Linux AVX2/FMA.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <cerrno>
static const int8_t lut[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
static float scales[256];
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static uint64_t physical(){std::ifstream f("/proc/self/io");std::string k;uint64_t x;while(f>>k>>x)if(k=="read_bytes:")return x;throw std::runtime_error("missing read_bytes");}
static void readall(int fd,uint8_t*p,size_t n,off_t off){while(n){ssize_t z=pread(fd,p,n,off);if(z<0&&errno==EINTR)continue;if(z<=0)throw std::runtime_error("pread failed/short");p+=z;n-=z;off+=z;}}
static inline __m256 cv(__m128i q){return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));}
// Identical accumulation order for every batch size, reuse weight decode across vectors.
static void dot_batch(const uint8_t*a,const float*x,float*y,int cols,int B,int ystride){
    const __m128i table=_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut)), mask=_mm_set1_epi8(15);
    __m256 sum[8];for(int t=0;t<B;++t)sum[t]=_mm256_setzero_ps();
    for(int b=0;b<cols/32;++b,a+=17){
        auto p=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        auto lo=_mm_shuffle_epi8(table,_mm_and_si128(p,mask));auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(p,4),mask));
        auto f=_mm_unpacklo_epi8(lo,hi),s=_mm_unpackhi_epi8(lo,hi);
        auto w0=cv(f),w1=cv(_mm_srli_si128(f,8)),w2=cv(s),w3=cv(_mm_srli_si128(s,8));auto sc=_mm256_set1_ps(scales[a[16]]*.5f);
        for(int t=0;t<B;++t){const float*q=x+t*cols+b*32;auto z=_mm256_mul_ps(w0,_mm256_loadu_ps(q));z=_mm256_fmadd_ps(w1,_mm256_loadu_ps(q+8),z);z=_mm256_fmadd_ps(w2,_mm256_loadu_ps(q+16),z);z=_mm256_fmadd_ps(w3,_mm256_loadu_ps(q+24),z);sum[t]=_mm256_fmadd_ps(z,sc,sum[t]);}
    }
    for(int t=0;t<B;++t){alignas(32) float v[8];_mm256_store_ps(v,sum[t]);float z=0;for(float u:v)z+=u;y[t*ystride]=z;}
}
static float dot_ref(const uint8_t*a,const float*x,int cols){double s=0;for(int b=0;b<cols/32;++b,a+=17,x+=32){double z=0;for(int j=0;j<16;++j){z+=.5*lut[a[j]&15]*x[2*j];z+=.5*lut[a[j]>>4]*x[2*j+1];}s+=z*scales[a[16]];}return float(s);}
static void matrix(int fd,off_t off,int rows,int cols,const float*x,float*y,int B,bool ref,uint64_t&logical){const size_t stride=cols/32*17;constexpr int tile=64;std::vector<uint8_t> buf(tile*stride);for(int i=0;i<rows;i+=tile){int n=std::min(tile,rows-i);readall(fd,buf.data(),n*stride,off+i*stride);logical+=n*stride;for(int j=0;j<n;++j){auto*p=buf.data()+j*stride;if(ref){for(int t=0;t<B;++t)y[t*rows+i+j]=dot_ref(p,x+t*cols,cols);}else dot_batch(p,x,y+i+j,cols,B,rows);}}}
static float silu(float x){return x>=0?x/(1+std::exp(-x)):x*std::exp(x)/(1+std::exp(x));}
static void expert(int fd,int D,int H,const float*x,float*y,int B,bool ref,uint64_t&logical){std::vector<float> g(B*H),u(B*H);off_t n=static_cast<off_t>(D)*H/32*17;matrix(fd,0,H,D,x,g.data(),B,ref,logical);matrix(fd,n,H,D,x,u.data(),B,ref,logical);for(int i=0;i<B*H;++i)g[i]=silu(g[i])*u[i];matrix(fd,2*n,D,H,g.data(),y,B,ref,logical);}
int main(int argc,char**argv){if(argc!=6){fprintf(stderr,"usage: expert_stream file D H batch reps\n");return 2;}int D=atoi(argv[2]),H=atoi(argv[3]),B=atoi(argv[4]),reps=atoi(argv[5]);if(D<=0||H<=0||D%32||H%32||B<1||B>8||reps<1||D>16384||H>16384)return 2;
    struct rlimit lim={512ull<<20,512ull<<20};if(setrlimit(RLIMIT_AS,&lim))throw std::runtime_error("rlimit");for(int i=0;i<255;++i)scales[i]=std::ldexp(1.0f,i-127);scales[255]=NAN;
    int fd=open(argv[1],O_RDONLY);if(fd<0)throw std::runtime_error("open");struct stat st{};if(fstat(fd,&st)||st.st_size!=3ll*D*H/32*17)throw std::runtime_error("file size");
    std::mt19937 rng(17);std::normal_distribution<float> norm(0,1);std::vector<float> x(B*D),truth(B*D),seq(B*D),y(B*D);for(float&v:x)v=norm(rng);
    uint64_t ignored=0;expert(fd,D,H,x.data(),truth.data(),B,true,ignored);for(int t=0;t<B;++t)expert(fd,D,H,x.data()+t*D,seq.data()+t*D,1,false,ignored);expert(fd,D,H,x.data(),y.data(),B,false,ignored);
    double err=0,den=0,maxabs=0;int mismatches=0;for(int i=0;i<B*D;++i){if(!std::isfinite(y[i])||!std::isfinite(truth[i]))throw std::runtime_error("nonfinite output");double d=double(y[i])-truth[i];err+=d*d;den+=double(truth[i])*truth[i];maxabs=std::max(maxabs,std::abs(d));mismatches+=(y[i]!=seq[i]);}double rel=std::sqrt(err/std::max(den,1e-300));if(rel>2e-5||mismatches)throw std::runtime_error("numerical mismatch");
    for(int cold=0;cold<=1;++cold)for(int method=0;method<=1;++method){std::vector<double> times;uint64_t phy=0,logical=0;int adv_err=0;volatile float check=0;for(int r=0;r<reps;++r){if(cold){int e=posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);if(e)adv_err=e;}uint64_t before=physical(),l=0;double t0=now();if(method){expert(fd,D,H,x.data(),y.data(),B,false,l);}else{for(int t=0;t<B;++t)expert(fd,D,H,x.data()+t*D,y.data()+t*D,1,false,l);}times.push_back(now()-t0);phy+=physical()-before;logical+=l;check=check+y[r%(B*D)];}std::sort(times.begin(),times.end());struct rusage r{};getrusage(RUSAGE_SELF,&r);printf("{\"D\":%d,\"H\":%d,\"batch\":%d,\"method\":\"%s\",\"cold_advice\":%d,\"fadvise_error\":%d,\"median_seconds\":%.9g,\"logical_bytes_per_trial\":%llu,\"physical_bytes_sum\":%llu,\"reps\":%d,\"rss_kib\":%ld,\"relative_l2\":%.9g,\"max_abs\":%.9g,\"sequence_mismatches\":%d,\"check\":%.9g}\n",D,H,B,method?"batch":"separate",cold,adv_err,times[times.size()/2],(unsigned long long)(logical/reps),(unsigned long long)phy,reps,r.ru_maxrss,rel,maxabs,mismatches,double(check));}
    close(fd);
}
