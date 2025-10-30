// mnist_speedrun.cu (working, fused AdamW simplified)
//
// Build:
// nvcc -O3 -use_fast_math -Xptxas=-O3 -std=c++17 \
//   -gencode arch=compute_80,code=sm_80 \
//   -gencode arch=compute_90,code=sm_90 \
//   mnist_speedrun.cu -o mnist_speedrun
//
// Run (your tree):
//   ./mnist_speedrun --data data/MNIST/raw
//
// Notes:
// - biases now have m/v
// - fused AdamW no longer does per-element powf() bias correction (safer)
// - OneCycleLR no longer uses device-side std::max
// - everything else kept as in your prompt

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>
#include <random>
#include <algorithm>
#include <cassert>

#define CUDA_CHECK(x) do { cudaError_t err = (x); if (err != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(1);} } while(0)

struct Args {
  int batch = 256;
  int epochs = 1;
  float max_lr = 1.0e-2f;
  float pct_start = 0.30f;
  float div_factor = 25.0f;
  float final_div = 1.0e4f;
  float beta1 = 0.70f;
  float beta2 = 0.90f;
  float eps = 1e-8f;
  float wd = 0.0f;
  float verify = 99.0f;
  unsigned seed = 123;
  std::string data_dir = "data";
};

static void parse_args(int argc, char** argv, Args& a) {
  auto get = [&](const char* flag, const char* val){
    if (strcmp(flag, "--batch")==0) a.batch = std::stoi(val);
    else if (strcmp(flag, "--epochs")==0) a.epochs = std::stoi(val);
    else if (strcmp(flag, "--max_lr")==0) a.max_lr = std::stof(val);
    else if (strcmp(flag, "--pct_start")==0) a.pct_start = std::stof(val);
    else if (strcmp(flag, "--div_factor")==0) a.div_factor = std::stof(val);
    else if (strcmp(flag, "--final_div")==0) a.final_div = std::stof(val);
    else if (strcmp(flag, "--beta1")==0) a.beta1 = std::stof(val);
    else if (strcmp(flag, "--beta2")==0) a.beta2 = std::stof(val);
    else if (strcmp(flag, "--eps")==0) a.eps = std::stof(val);
    else if (strcmp(flag, "--wd")==0) a.wd = std::stof(val);
    else if (strcmp(flag, "--verify")==0) a.verify = std::stof(val);
    else if (strcmp(flag, "--seed")==0) a.seed = (unsigned)std::stoul(val);
    else if (strcmp(flag, "--data")==0) a.data_dir = val;
  };
  for (int i=1;i<argc;i++){
    if (argv[i][0]=='-' && i+1<argc){ get(argv[i], argv[i+1]); i++; }
  }
}

// ---------------------------------------------------------------------
// MNIST loader
// ---------------------------------------------------------------------
static bool read_ubyte_images(const std::string& path, std::vector<uint8_t>& out, int& n, int& rows, int& cols) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  uint32_t magic=0, num=0, r=0, c=0;
  f.read(reinterpret_cast<char*>(&magic),4);
  f.read(reinterpret_cast<char*>(&num),4);
  f.read(reinterpret_cast<char*>(&r),4);
  f.read(reinterpret_cast<char*>(&c),4);
  auto swap32 = [](uint32_t x){ return (x>>24) | ((x>>8)&0x0000FF00) | ((x<<8)&0x00FF0000) | (x<<24); };
  magic = swap32(magic); num = swap32(num); r = swap32(r); c = swap32(c);
  if (magic != 2051) return false;
  n = (int)num; rows=(int)r; cols=(int)c;
  out.resize((size_t)n*rows*cols);
  f.read(reinterpret_cast<char*>(out.data()), out.size());
  return true;
}
static bool read_ubyte_labels(const std::string& path, std::vector<uint8_t>& out, int& n) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  uint32_t magic=0, num=0;
  f.read(reinterpret_cast<char*>(&magic),4);
  f.read(reinterpret_cast<char*>(&num),4);
  auto swap32 = [](uint32_t x){ return (x>>24) | ((x>>8)&0x0000FF00) | ((x<<8)&0x00FF0000) | (x<<24); };
  magic = swap32(magic); num = swap32(num);
  if (magic != 2049) return false;
  n = (int)num;
  out.resize((size_t)n);
  f.read(reinterpret_cast<char*>(out.data()), out.size());
  return true;
}

// ---------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------
__host__ __device__ inline float kaiming_uniform(float rng01, int fan_in) {
  float bound = std::sqrt(6.0f / float(fan_in));
  return (rng01*2.f - 1.f) * bound;
}

// ---------------------------------------------------------------------
// Tensors
// ---------------------------------------------------------------------
struct Tensor {
  float* f32 = nullptr;
  __nv_bfloat16* bf16 = nullptr;
  float* m = nullptr;
  float* v = nullptr;
  float* grad = nullptr;
  size_t n = 0;
};

struct CNN {
  Tensor W1, B1;
  Tensor W2, B2;
  Tensor W3, B3;
  Tensor W4, B4;
};

// ---------------------------------------------------------------------
// OneCycleLR (no device-side std::max)
// ---------------------------------------------------------------------
struct OneCycleLR {
  int   S=0, S_up=0, S_down=0;
  float max_lr=1e-2f, div_factor=25.f, final_div=1e4f, pct_start=0.3f;
  float initial_lr=0.f, min_lr=0.f;

  void init(int total_steps, float max_lr_, float pct_start_,
            float div_factor_, float final_div_) {
    S          = total_steps;
    max_lr     = max_lr_;
    pct_start  = pct_start_;
    div_factor = div_factor_;
    final_div  = final_div_;

    initial_lr = max_lr / div_factor;
    min_lr     = initial_lr / final_div;

    S_up   = (int)floorf(pct_start * S);
    if (S_up < 1) S_up = 1;
    S_down = S - S_up;
  }

  __host__ __device__ float lr_at(int s) const {
    if (s < S_up) {
      float p = (float)s / (float)S_up;
      return initial_lr + 0.5f * (max_lr - initial_lr) * (1.f - cosf(3.1415926535f * p));
    } else {
      int denom = (S_down > 0) ? S_down : 1;
      float p = (float)(s - S_up) / (float)denom;
      return min_lr + 0.5f * (max_lr - min_lr) * (1.f + cosf(3.1415926535f * p));
    }
  }
};

// ---------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------

// ReLU backward
__global__ void relu_bwd_kernel(const float* __restrict__ y,
                                const float* __restrict__ dy,
                                float* __restrict__ dx,
                                int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i<n) dx[i] = (y[i] > 0.f) ? dy[i] : 0.f;
}

template<int KH, int KW, int CIN, int COUT>
__global__ void conv2d_forward_nhwc(
    const float* __restrict__ x, int N, int H, int W,
    const __nv_bfloat16* __restrict__ w_bf16, const float* __restrict__ b,
    float* __restrict__ y)
{
  const int Ho = H - KH + 1;
  const int Wo = W - KW + 1;

  int n = blockIdx.z;
  int co = blockIdx.y * blockDim.y + threadIdx.y;
  int hw = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || co >= COUT || hw >= Ho*Wo) return;

  int oh = hw / Wo;
  int ow = hw % Wo;

  float acc = b ? b[co] : 0.f;
  #pragma unroll
  for (int kh=0; kh<KH; ++kh){
    #pragma unroll
    for (int kw=0; kw<KW; ++kw){
      const float* xptr = x + ((n*H + (oh+kh))*W + (ow+kw))*CIN;
      const __nv_bfloat16* wptr = w_bf16 + (((kh*KW + kw)*CIN)*COUT + co);
      #pragma unroll
      for (int ci=0; ci<CIN; ++ci){
        float xv = xptr[ci];
        float wv = __bfloat162float(wptr[ci*COUT]);
        acc = fmaf(xv, wv, acc);
      }
    }
  }
  y[((n*Ho + oh)*Wo + ow)*COUT + co] = acc;
}

__global__ void maxpool2x2_forward_nhwc(const float* __restrict__ x, int N,int H,int W,int C,
                                        float* __restrict__ y) {
  int Ho = H/2, Wo = W/2;
  int n = blockIdx.z;
  int c = blockIdx.y * blockDim.y + threadIdx.y;
  int hw = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N || c>=C || hw>=Ho*Wo) return;
  int oh = hw / Wo, ow = hw % Wo;

  int h0 = oh*2, w0 = ow*2;
  const float* base = x + ((n*H + h0)*W + w0)*C + c;
  float a = base[0];
  float b = base[(0*W + 1)*C + 0];
  float d = base[(1*W + 0)*C + 0];
  float e = base[(1*W + 1)*C + 0];
  float m = fmaxf(fmaxf(a,b), fmaxf(d,e));
  y[((n*Ho + oh)*Wo + ow)*C + c] = m;
}

__global__ void relu_forward(float* x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i<n) x[i] = x[i] > 0.f ? x[i] : 0.f;
}

__global__ void dense_forward(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W_bf16,
                              const float* __restrict__ b, float* __restrict__ Y,
                              int N, int K, int M)
{
  int n = blockIdx.y * blockDim.y + threadIdx.y;
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N || m>=M) return;
  float acc = b ? b[m] : 0.f;
  for (int k=0;k<K;k++){
    float xv = X[n*K + k];
    float wv = __bfloat162float(W_bf16[k*M + m]);
    acc = fmaf(xv, wv, acc);
  }
  Y[n*M + m] = acc;
}

__global__ void softmax_xent_grad(const float* __restrict__ logits, const uint8_t* __restrict__ y,
                                  float* __restrict__ dlogits, int N, int C)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N) return;
  const float* row = logits + n*C;
  float maxv = -1e30f;
  for (int j=0;j<C;j++) maxv = fmaxf(maxv, row[j]);
  float sum = 0.f;
  for (int j=0;j<C;j++) sum += expf(row[j]-maxv);
  float inv_sum = 1.f / sum;
  int label = (int)y[n];
  float* gout = dlogits + n*C;
  for (int j=0;j<C;j++){
    float p = expf(row[j]-maxv) * inv_sum;
    float g = p - (j==label? 1.f : 0.f);
    gout[j] = g / float(N);
  }
}

__global__ void dense_dX(const float* __restrict__ dY, const __nv_bfloat16* __restrict__ W_bf16,
                         float* __restrict__ dX, int N, int K, int M)
{
  int n = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N || k>=K) return;
  float acc=0.f;
  for (int m=0;m<M;m++){
    float w = __bfloat162float(W_bf16[k*M + m]);
    acc = fmaf(dY[n*M + m], w, acc);
  }
  dX[n*K + k] = acc;
}

__global__ void dense_backward_params(const float* __restrict__ X, const float* __restrict__ dY,
                                      float* __restrict__ dW, float* __restrict__ db,
                                      int N, int K, int M)
{
  int k = blockIdx.y * blockDim.y + threadIdx.y;
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < K && m < M){
    float acc=0.f;
    for (int n=0;n<N;n++) acc += X[n*K + k]*dY[n*M + m];
    dW[k*M + m] = acc;
  }
  if (db && k==0 && m < M){
    float accb=0.f;
    for (int n=0;n<N;n++) accb += dY[n*M + m];
    db[m] = accb;
  }
}

__global__ void maxpool2x2_backward_nhwc(const float* __restrict__ prepool, const float* __restrict__ dY,
                                         float* __restrict__ dX, int N,int H,int W,int C)
{
  int Ho = H/2, Wo = W/2;
  int n = blockIdx.z;
  int c = blockIdx.y * blockDim.y + threadIdx.y;
  int hw = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N || c>=C || hw>=Ho*Wo) return;
  int oh = hw / Wo, ow = hw % Wo;

  int h0 = oh*2, w0 = ow*2;
  const float* base = prepool + ((n*H + h0)*W + w0)*C + c;
  float a = base[0];
  float b = base[(0*W + 1)*C + 0];
  float d = base[(1*W + 0)*C + 0];
  float e = base[(1*W + 1)*C + 0];
  float m = fmaxf(fmaxf(a,b), fmaxf(d,e));

  float g = dY[((n*Ho + oh)*Wo + ow)*C + c];

  float wa = (a==m); float wb=(b==m); float wd_=(d==m); float we=(e==m);
  float cnt = wa+wb+wd_+we;
  float share = (cnt>0.f)? (g/cnt) : 0.f;

  if (wa) atomicAdd(dX + ((n*H + h0)*W + w0)*C + c, share);
  if (wb) atomicAdd(dX + ((n*H + h0)*W + (w0+1))*C + c, share);
  if (wd_) atomicAdd(dX + ((n*H + (h0+1))*W + w0)*C + c, share);
  if (we) atomicAdd(dX + ((n*H + (h0+1))*W + (w0+1))*C + c, share);
}

template<int KH, int KW, int CIN, int COUT>
__global__ void conv2d_backward_params_nhwc(
    const float* __restrict__ x, const float* __restrict__ dy,
    float* __restrict__ dW, float* __restrict__ dB,
    int N, int H, int W)
{
  const int Ho = H - KH + 1;
  const int Wo = W - KW + 1;

  int kh = blockIdx.z % KH;
  int kw = (blockIdx.z / KH) % KW;
  int ci = blockIdx.y * blockDim.y + threadIdx.y;
  int co = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci < CIN && co < COUT){
    float acc = 0.f;
    for (int n=0;n<N;n++){
      for (int oh=0; oh<Ho; ++oh){
        for (int ow=0; ow<Wo; ++ow){
          float xv = x[((n*H + (oh+kh))*W + (ow+kw))*CIN + ci];
          float gy = dy[((n*Ho + oh)*Wo + ow)*COUT + co];
          acc = fmaf(xv, gy, acc);
        }
      }
    }
    dW[ (((kh*KW + kw)*CIN)+ci)*COUT + co ] = acc;
  }
  if (dB && ci==0 && kh==0 && kw==0 && co < COUT){
    float accb=0.f;
    for (int n=0;n<N;n++)
      for (int oh=0; oh<Ho; ++oh)
        for (int ow=0; ow<Wo; ++ow)
          accb += dy[((n*Ho + oh)*Wo + ow)*COUT + co];
    dB[co] = accb;
  }
}

template<int KH, int KW, int CIN, int COUT>
__global__ void conv2d_dx_nhwc(
    const float* __restrict__ dy, const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ dx, int N, int H, int W)
{
  const int Ho = H - KH + 1;
  const int Wo = W - KW + 1;
  int n = blockIdx.z;
  int h = blockIdx.y * blockDim.y + threadIdx.y;
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N || h>=H || w>=W) return;
  for (int ci=0; ci<CIN; ++ci){
    float acc=0.f;
    for (int kh=0; kh<KH; ++kh){
      for (int kw=0; kw<KW; ++kw){
        int oh = h - kh;
        int ow = w - kw;
        if (oh>=0 && ow>=0 && oh<Ho && ow<Wo){
          for (int co=0; co<COUT; ++co){
            float gy = dy[((n*Ho + oh)*Wo + ow)*COUT + co];
            float wv = __bfloat162float(w_bf16[ (((kh*KW + kw)*CIN)+ci)*COUT + co ]);
            acc = fmaf(gy, wv, acc);
          }
        }
      }
    }
    dx[((n*H + h)*W + w)*CIN + ci] = acc;
  }
}

// Flatten NHWC (N,5,5,32) -> (N,800)
__global__ void flatten_5x5x32_to_800(const float* __restrict__ src, float* __restrict__ dst, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * 5 * 5 * 32;
  if (idx < total) dst[idx] = src[idx];
}

// Simplified fused multi-tensor AdamW
// - no bias correction
// - safe when m/v are nullptr
extern "C" __global__
void adamw_fused_multi(
  float** __restrict__ masters, __nv_bfloat16** __restrict__ runtimes,
  float** __restrict__ grads, float** __restrict__ m1, float** __restrict__ m2,
  const size_t* __restrict__ sizes, int ntensors,
  float lr, float beta1, float beta2, float eps, float weight_decay)
{
  for (int t = blockIdx.y; t < ntensors; t += gridDim.y){
    float* w  = masters[t];
    __nv_bfloat16* wr = runtimes[t];
    float* g  = grads[t];
    float* m  = m1[t];
    float* v  = m2[t];
    size_t n  = sizes[t];

    for (size_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x){
      float gi = g[i];
      if (weight_decay != 0.f) {
        gi += weight_decay * w[i];
      }

      if (m == nullptr || v == nullptr) {
        // plain SGD-ish update
        w[i] -= lr * gi;
        if (wr) wr[i] = __float2bfloat16(w[i]);
        continue;
      }

      float mi = m[i] = beta1 * m[i] + (1.f - beta1) * gi;
      float vi = v[i] = beta2 * v[i] + (1.f - beta2) * (gi * gi);

      float denom = rsqrtf(vi + eps); // 1 / sqrt(v + eps)
      float upd = mi * denom;
      w[i] -= lr * upd;
      if (wr) wr[i] = __float2bfloat16(w[i]);
    }
  }
}

__global__ void argmax_rows(const float* __restrict__ logits, uint8_t* __restrict__ preds, int N, int C){
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n>=N) return;
  const float* row = logits + n*C;
  int best = 0; float bv = row[0];
  for (int j=1;j<C;j++){ if (row[j]>bv){ bv=row[j]; best=j; } }
  preds[n] = (uint8_t)best;
}

// ---------------------------------------------------------------------
// Host alloc/init
// ---------------------------------------------------------------------
static void alloc_param(Tensor& t, size_t n) {
  t.n = n;
  CUDA_CHECK(cudaMalloc(&t.f32, n*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&t.bf16, n*sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&t.m, n*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&t.v, n*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&t.grad, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.m, 0, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.v, 0, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.grad, 0, n*sizeof(float)));
}

static void alloc_bias(Tensor& t, size_t n) {
  t.n = n;
  CUDA_CHECK(cudaMalloc(&t.f32, n*sizeof(float)));
  t.bf16 = nullptr;
  CUDA_CHECK(cudaMalloc(&t.m, n*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&t.v, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.m, 0, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.v, 0, n*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&t.grad, n*sizeof(float)));
  CUDA_CHECK(cudaMemset(t.grad, 0, n*sizeof(float)));
}

static void init_param_host(std::vector<float>& buf, int fan_in, unsigned& seed) {
  std::mt19937 rng(seed ^= 0x9e3779b9);
  std::uniform_real_distribution<float> U(0.f,1.f);
  for (auto& x : buf) x = kaiming_uniform(U(rng), fan_in);
}

static void copy_master_and_runtime(Tensor& t, const std::vector<float>& host) {
  CUDA_CHECK(cudaMemcpy(t.f32, host.data(), host.size()*sizeof(float), cudaMemcpyHostToDevice));
  std::vector<__nv_bfloat16> tmp(host.size());
  for (size_t i=0;i<host.size();++i) tmp[i] = __float2bfloat16(host[i]);
  CUDA_CHECK(cudaMemcpy(t.bf16, tmp.data(), tmp.size()*sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}

// ---------------------------------------------------------------------
// main
// ---------------------------------------------------------------------
int main(int argc, char** argv){
  Args args; parse_args(argc, argv, args);

  // Load MNIST
  std::vector<uint8_t> tr_img, te_img, tr_lab, te_lab;
  int ntr=0, nte=0, rows=0, cols=0, rows_t=0, cols_t=0;
  if (!read_ubyte_images(args.data_dir + "/train-images-idx3-ubyte", tr_img, ntr, rows, cols) ||
      !read_ubyte_labels(args.data_dir + "/train-labels-idx1-ubyte", tr_lab, ntr) ||
      !read_ubyte_images(args.data_dir + "/t10k-images-idx3-ubyte", te_img, nte, rows_t, cols_t) ||
      !read_ubyte_labels(args.data_dir + "/t10k-labels-idx1-ubyte", te_lab, nte))
  {
    std::cerr << "MNIST files not found in " << args.data_dir << "\n";
    return 2;
  }
  if (rows!=28 || cols!=28) {
    std::cerr << "Unexpected MNIST dims\n";
    return 2;
  }

  // Normalize to [0,1]
  std::vector<float> tr_x(ntr*28*28);
  std::vector<float> te_x(nte*28*28);
  for (size_t i=0;i<tr_x.size();++i) tr_x[i] = float(tr_img[i]) / 255.f;
  for (size_t i=0;i<te_x.size();++i) te_x[i] = float(te_img[i]) / 255.f;

  float *d_tr, *d_te; uint8_t *d_tr_y, *d_te_y;
  CUDA_CHECK(cudaMalloc(&d_tr, tr_x.size()*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_te, te_x.size()*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_tr_y, tr_lab.size()*sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_te_y, te_lab.size()*sizeof(uint8_t)));
  CUDA_CHECK(cudaMemcpy(d_tr, tr_x.data(), tr_x.size()*sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_te, te_x.data(), te_x.size()*sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tr_y, tr_lab.data(), tr_lab.size()*sizeof(uint8_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_te_y, te_lab.data(), te_lab.size()*sizeof(uint8_t), cudaMemcpyHostToDevice));

  // Model alloc
  CNN M;
  alloc_param(M.W1, 5*5*1*24); alloc_bias(M.B1, 24);
  alloc_param(M.W2, 3*3*24*32); alloc_bias(M.B2, 32);
  alloc_param(M.W3, 800*256);   alloc_bias(M.B3, 256);
  alloc_param(M.W4, 256*10);    alloc_bias(M.B4, 10);

  // Init weights
  unsigned seed = args.seed;
  std::vector<float> hW1(M.W1.n), hW2(M.W2.n), hW3(M.W3.n), hW4(M.W4.n);
  init_param_host(hW1, 5*5*1, seed);
  init_param_host(hW2, 3*3*24, seed);
  init_param_host(hW3, 800,    seed);
  init_param_host(hW4, 256,    seed);
  copy_master_and_runtime(M.W1, hW1);
  copy_master_and_runtime(M.W2, hW2);
  copy_master_and_runtime(M.W3, hW3);
  copy_master_and_runtime(M.W4, hW4);
  CUDA_CHECK(cudaMemset(M.B1.f32, 0, M.B1.n*sizeof(float)));
  CUDA_CHECK(cudaMemset(M.B2.f32, 0, M.B2.n*sizeof(float)));
  CUDA_CHECK(cudaMemset(M.B3.f32, 0, M.B3.n*sizeof(float)));
  CUDA_CHECK(cudaMemset(M.B4.f32, 0, M.B4.n*sizeof(float)));

  // Work buffers
  int B = args.batch;
  float *xB=nullptr, *c1=nullptr, *p1=nullptr, *c2=nullptr, *p2=nullptr, *flat=nullptr;
  float *h1=nullptr, *h1r=nullptr, *logits=nullptr;
  CUDA_CHECK(cudaMalloc(&xB,   B*28*28*1*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&c1,   B*24*24*24*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p1,   B*12*12*24*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&c2,   B*10*10*32*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p2,   B*5*5*32*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&flat, B*800*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&h1,   B*256*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&h1r,  B*256*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&logits, B*10*sizeof(float)));

  // Grad buffers
  float *dlogits=nullptr, *dh1=nullptr, *dflat=nullptr, *dp2=nullptr, *dc2=nullptr, *dp1=nullptr, *dc1=nullptr, *dxB=nullptr;
  CUDA_CHECK(cudaMalloc(&dlogits, B*10*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dh1,     B*256*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dflat,   B*800*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dp2,     B*5*5*32*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc2,     B*10*10*32*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dp1,     B*12*12*24*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc1,     B*24*24*24*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dxB,     B*28*28*1*sizeof(float)));

  // OneCycle
  int steps_per_epoch = (ntr + B - 1)/B;
  OneCycleLR oc; oc.init(steps_per_epoch * args.epochs,
                         args.max_lr, args.pct_start,
                         args.div_factor, args.final_div);

  // Fused AdamW pointer lists
  std::vector<float*> masters = { M.W1.f32, M.B1.f32, M.W2.f32, M.B2.f32, M.W3.f32, M.B3.f32, M.W4.f32, M.B4.f32 };
  std::vector<__nv_bfloat16*> runtimes = { M.W1.bf16, nullptr, M.W2.bf16, nullptr, M.W3.bf16, nullptr, M.W4.bf16, nullptr };
  std::vector<float*> grads = { M.W1.grad, M.B1.grad, M.W2.grad, M.B2.grad, M.W3.grad, M.B3.grad, M.W4.grad, M.B4.grad };
  std::vector<float*> m1 = { M.W1.m, M.B1.m, M.W2.m, M.B2.m, M.W3.m, M.B3.m, M.W4.m, M.B4.m };
  std::vector<float*> m2 = { M.W1.v, M.B1.v, M.W2.v, M.B2.v, M.W3.v, M.B3.v, M.W4.v, M.B4.v };
  std::vector<size_t> sizes = { M.W1.n, M.B1.n, M.W2.n, M.B2.n, M.W3.n, M.B3.n, M.W4.n, M.B4.n };

  float **d_masters, **d_grads, **d_m1, **d_m2;
  __nv_bfloat16 **d_runtimes;
  size_t *d_sizes;
  CUDA_CHECK(cudaMalloc(&d_masters,  masters.size()*sizeof(float*)));
  CUDA_CHECK(cudaMalloc(&d_runtimes, runtimes.size()*sizeof(__nv_bfloat16*)));
  CUDA_CHECK(cudaMalloc(&d_grads,    grads.size()*sizeof(float*)));
  CUDA_CHECK(cudaMalloc(&d_m1,       m1.size()*sizeof(float*)));
  CUDA_CHECK(cudaMalloc(&d_m2,       m2.size()*sizeof(float*)));
  CUDA_CHECK(cudaMalloc(&d_sizes,    sizes.size()*sizeof(size_t)));
  CUDA_CHECK(cudaMemcpy(d_masters,  masters.data(),  masters.size()*sizeof(float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_runtimes, runtimes.data(), runtimes.size()*sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_grads,    grads.data(),    grads.size()*sizeof(float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_m1,       m1.data(),       m1.size()*sizeof(float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_m2,       m2.data(),       m2.size()*sizeof(float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sizes,    sizes.data(),    sizes.size()*sizeof(size_t), cudaMemcpyHostToDevice));

  auto t0 = std::chrono::high_resolution_clock::now();

  int global_step = 0;
  for (int epoch=0; epoch<args.epochs; ++epoch){
    for (int s=0; s<steps_per_epoch; ++s, ++global_step){
      int start = s * B;
      int curB = std::min(B, ntr - start);

      CUDA_CHECK(cudaMemcpy(xB, d_tr + start*28*28,
                            curB*28*28*sizeof(float),
                            cudaMemcpyDeviceToDevice));
      uint8_t* yB = d_tr_y + start;

      // ---- forward ----
      {
        dim3 block(16, 8, 1);
        dim3 grid( ((24*24 + block.x -1)/block.x),
                   ((24 + block.y -1)/block.y),
                   curB );
        conv2d_forward_nhwc<5,5,1,24><<<grid, block>>>(
          xB, curB, 28, 28, M.W1.bf16, M.B1.f32, c1);
      }
      {
        dim3 block(64, 4, 1);
        dim3 grid( ((12*12 + block.x -1)/block.x),
                   ((24 + block.y -1)/block.y),
                   curB );
        maxpool2x2_forward_nhwc<<<grid, block>>>(c1, curB, 24,24,24, p1);
        relu_forward<<<(curB*12*12*24+255)/256,256>>>(p1, curB*12*12*24);
      }
      {
        dim3 block(16, 8, 1);
        dim3 grid( ((10*10 + block.x -1)/block.x),
                   ((32 + block.y -1)/block.y),
                   curB );
        conv2d_forward_nhwc<3,3,24,32><<<grid, block>>>(
          p1, curB, 12, 12, M.W2.bf16, M.B2.f32, c2);
      }
      {
        dim3 block(64, 4, 1);
        dim3 grid( ((5*5 + block.x -1)/block.x),
                   ((32 + block.y -1)/block.y),
                   curB );
        maxpool2x2_forward_nhwc<<<grid, block>>>(c2, curB, 10,10,32, p2);
        relu_forward<<<(curB*5*5*32+255)/256,256>>>(p2, curB*5*5*32);
      }
      {
        int total = curB * 5 * 5 * 32;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        flatten_5x5x32_to_800<<<blocks, threads>>>(p2, flat, curB);
      }
      {
        dim3 block(32, 8);
        dim3 grid( (256+block.x-1)/block.x,
                   (curB+block.y-1)/block.y );
        dense_forward<<<grid, block>>>(flat, M.W3.bf16, M.B3.f32, h1,
                                       curB, 800, 256);
        CUDA_CHECK(cudaMemcpy(h1r, h1, curB*256*sizeof(float),
                              cudaMemcpyDeviceToDevice));
        relu_forward<<<(curB*256+255)/256,256>>>(h1r, curB*256);
      }
      {
        dim3 block(16, 16);
        dim3 grid( (10+block.x-1)/block.x,
                   (curB+block.y-1)/block.y );
        dense_forward<<<grid, block>>>(h1r, M.W4.bf16, M.B4.f32, logits,
                                       curB, 256, 10);
      }
      {
        int threads = 256;
        int blocks  = (curB + threads - 1)/threads;
        softmax_xent_grad<<<blocks, threads>>>(logits, yB, dlogits, curB, 10);
      }

      // ---- backward ----
      // FC2
      {
        dim3 block(16,16);
        dim3 grid((10+block.x-1)/block.x,
                  (256+block.y-1)/block.y);
        dense_backward_params<<<grid, block>>>(h1r, dlogits,
                                               M.W4.grad, M.B4.grad,
                                               curB, 256, 10);

        dim3 block2(32,8);
        dim3 grid2((256+block2.x-1)/block2.x,
                   (curB+block2.y-1)/block2.y);
        dense_dX<<<grid2, block2>>>(dlogits, M.W4.bf16, dh1,
                                    curB, 256, 10);
      }
      // ReLU back
      {
        int n = curB * 256;
        int threads = 256;
        int blocks  = (n + threads - 1)/threads;
        relu_bwd_kernel<<<blocks, threads>>>(h1r, dh1, dh1, n);
      }
      // FC1
      {
        dim3 block(16,16);
        dim3 grid((256+block.x-1)/block.x,
                  (800+block.y-1)/block.y);
        dense_backward_params<<<grid, block>>>(flat, dh1,
                                               M.W3.grad, M.B3.grad,
                                               curB, 800, 256);

        dim3 block2(32,8);
        dim3 grid2((800+block2.x-1)/block2.x,
                   (curB+block2.y-1)/block2.y);
        dense_dX<<<grid2, block2>>>(dh1, M.W3.bf16, dflat,
                                    curB, 800, 256);
      }
      // dflat -> dp2
      CUDA_CHECK(cudaMemcpy(dp2, dflat, curB*800*sizeof(float),
                            cudaMemcpyDeviceToDevice));

      // pool2 backward
      {
        dim3 block(64,4,1);
        dim3 grid(((5*5 + block.x -1)/block.x),
                  ((32 + block.y -1)/block.y),
                  curB);
        CUDA_CHECK(cudaMemset(dc2, 0, curB*10*10*32*sizeof(float)));
        maxpool2x2_backward_nhwc<<<grid, block>>>(c2, dp2, dc2,
                                                  curB, 10,10,32);
      }
      // conv2 backward
      {
        dim3 block(16,16,1);
        dim3 grid((32+block.x-1)/block.x,
                  (24+block.y-1)/block.y,
                  3*3);
        conv2d_backward_params_nhwc<3,3,24,32><<<grid, block>>>(
          p1, dc2, M.W2.grad, M.B2.grad, curB, 12,12);

        dim3 block2(16,16,1);
        dim3 grid2((12+block2.x-1)/block2.x,
                   (12+block2.y-1)/block2.y,
                   curB);
        conv2d_dx_nhwc<3,3,24,32><<<grid2, block2>>>(dc2, M.W2.bf16, dp1,
                                                      curB, 12,12);
      }
      // pool1 backward
      {
        dim3 block(64,4,1);
        dim3 grid(((12*12 + block.x -1)/block.x),
                  ((24 + block.y -1)/block.y),
                  curB);
        CUDA_CHECK(cudaMemset(dc1, 0, curB*24*24*24*sizeof(float)));
        maxpool2x2_backward_nhwc<<<grid, block>>>(c1, dp1, dc1,
                                                  curB, 24,24,24);
      }
      // conv1 backward
      {
        dim3 block(16,16,1);
        dim3 grid((24+block.x-1)/block.x,
                  (1 + block.y -1)/block.y,
                  5*5);
        conv2d_backward_params_nhwc<5,5,1,24><<<grid, block>>>(
          xB, dc1, M.W1.grad, M.B1.grad, curB, 28,28);

        dim3 block2(16,16,1);
        dim3 grid2((28+block2.x-1)/block2.x,
                   (28+block2.y-1)/block2.y,
                   curB);
        conv2d_dx_nhwc<5,5,1,24><<<grid2, block2>>>(dc1, M.W1.bf16, dxB,
                                                     curB, 28,28);
      }

      // ---- optimizer ----
      float lr = oc.lr_at(global_step);
      dim3 ogrid(256, 8); dim3 oblk(256);
      adamw_fused_multi<<<ogrid, oblk>>>(
        d_masters, d_runtimes, d_grads, d_m1, d_m2, d_sizes,
        (int)sizes.size(),
        lr, args.beta1, args.beta2, args.eps, args.wd
      );

      // zero grads
      CUDA_CHECK(cudaMemset(M.W1.grad, 0, M.W1.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.B1.grad, 0, M.B1.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.W2.grad, 0, M.W2.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.B2.grad, 0, M.B2.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.W3.grad, 0, M.W3.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.B3.grad, 0, M.B3.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.W4.grad, 0, M.W4.n*sizeof(float)));
      CUDA_CHECK(cudaMemset(M.B4.grad, 0, M.B4.n*sizeof(float)));

      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  auto t1 = std::chrono::high_resolution_clock::now();
  double ms = std::chrono::duration<double,std::milli>(t1-t0).count();

  // ---- eval ----
  int N = nte;
  uint8_t* d_pred; CUDA_CHECK(cudaMalloc(&d_pred, B*sizeof(uint8_t)));
  int correct = 0;
  for (int s=0; s<(N + B -1)/B; ++s){
    int start = s * B;
    int curB  = std::min(B, N - start);
    CUDA_CHECK(cudaMemcpy(xB, d_te + start*28*28,
                          curB*28*28*sizeof(float),
                          cudaMemcpyDeviceToDevice));

    {
      dim3 block(16, 8, 1);
      dim3 grid( ((24*24 + block.x -1)/block.x),
                 ((24 + block.y -1)/block.y),
                 curB );
      conv2d_forward_nhwc<5,5,1,24><<<grid, block>>>(
        xB, curB, 28, 28, M.W1.bf16, M.B1.f32, c1);
    }
    {
      dim3 block(64, 4, 1);
      dim3 grid( ((12*12 + block.x -1)/block.x),
                 ((24 + block.y -1)/block.y),
                 curB );
      maxpool2x2_forward_nhwc<<<grid, block>>>(c1, curB, 24,24,24, p1);
      relu_forward<<<(curB*12*12*24+255)/256,256>>>(p1, curB*12*12*24);
    }
    {
      dim3 block(16, 8, 1);
      dim3 grid( ((10*10 + block.x -1)/block.x),
                 ((32 + block.y -1)/block.y),
                 curB );
      conv2d_forward_nhwc<3,3,24,32><<<grid, block>>>(
        p1, curB, 12, 12, M.W2.bf16, M.B2.f32, c2);
    }
    {
      dim3 block(64, 4, 1);
      dim3 grid( ((5*5 + block.x -1)/block.x),
                 ((32 + block.y -1)/block.y),
                 curB );
      maxpool2x2_forward_nhwc<<<grid, block>>>(c2, curB, 10,10,32, p2);
      relu_forward<<<(curB*5*5*32+255)/256,256>>>(p2, curB*5*5*32);
    }
    CUDA_CHECK(cudaMemcpy(flat, p2, curB*800*sizeof(float),
                          cudaMemcpyDeviceToDevice));
    {
      dim3 block(32, 8);
      dim3 grid( (256+block.x-1)/block.x,
                 (curB+block.y-1)/block.y );
      dense_forward<<<grid, block>>>(flat, M.W3.bf16, M.B3.f32, h1,
                                     curB, 800, 256);
      CUDA_CHECK(cudaMemcpy(h1r, h1, curB*256*sizeof(float),
                            cudaMemcpyDeviceToDevice));
      relu_forward<<<(curB*256+255)/256,256>>>(h1r, curB*256);
    }
    {
      dim3 block(16, 16);
      dim3 grid( (10+block.x-1)/block.x,
                 (curB+block.y-1)/block.y );
      dense_forward<<<grid, block>>>(h1r, M.W4.bf16, M.B4.f32, logits,
                                     curB, 256, 10);
    }
    argmax_rows<<<(curB+255)/256,256>>>(logits, d_pred, curB, 10);

    std::vector<uint8_t> hpred(curB), hy(curB);
    CUDA_CHECK(cudaMemcpy(hpred.data(), d_pred,
                          curB*sizeof(uint8_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy.data(), d_te_y + start,
                          curB*sizeof(uint8_t),
                          cudaMemcpyDeviceToHost));
    for (int i=0;i<curB;i++) if (hpred[i]==hy[i]) correct++;
  }

  float acc = 100.f * float(correct) / float(nte);
  printf("epoch_time_ms=%.3f  test_acc=%.3f%%\n", ms, acc);
  if (acc < args.verify){
    fprintf(stderr, "Verification failed: acc %.3f < %.3f\n", acc, args.verify);
    return 1;
  }
  return 0;
}

