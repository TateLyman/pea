// Compile beside v18/mx_exact.cpp or pass -I with that directory.
#define main pea18_main
#include "mx_exact.cpp"
#undef main
extern "C" int quant_probe(const float* x,int n,int* e,float* out){try{auto q=quant(std::vector<float>(x,x+n),false);std::copy(q.e.begin(),q.e.end(),e);std::copy(q.deq.begin(),q.deq.end(),out);return 0;}catch(...){return 1;}}
extern "C" int matrix_probe(const uint8_t* w,int r,int c,const float* x,float* out){try{auto q=quant(std::vector<float>(x,x+c),false);auto y=matrix(w,r,c,q,true);std::copy(y.begin(),y.end(),out);return 0;}catch(...){return 1;}}
