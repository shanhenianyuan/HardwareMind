// Runtime compiled with NVRTC. Keep dependency chains and memory accesses explicit.
extern "C" __global__ void arithmetic(float *out, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = i, y = i+1, z = i+2, w = i+3;
    #pragma unroll 8
    for (int j=0; j<256; ++j) {
        x = __fmaf_rn(x,a,b);
        y = __fmaf_rn(y,a,b);
        z = __fmaf_rn(z,a,b);
        w = __fmaf_rn(w,a,b);
    }
    out[i] = (x+y)+(z+w);
}

extern "C" __global__ void exchange(float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = i;
    #pragma unroll 8
    for (int j=0; j<128; ++j)
        x = __shfl_xor_sync(0xffffffff, x, 1) + 1.0f;
    out[i] = x;
}

extern "C" __global__ void banks(float *out, int stride) {
    __shared__ volatile float tile[256];
    int t = threadIdx.x;
    tile[t] = t;
    __syncthreads();
    float sum = 0;
    #pragma unroll 8
    for (int j=0; j<128; ++j)
        sum += tile[(t*stride + j) & 255];
    out[blockIdx.x * blockDim.x + t] = sum;
}

extern "C" __global__ void chase(int steps, const volatile unsigned *next, unsigned *out) {
    unsigned p = 0;
    #pragma unroll 16
    for (int j=0; j<steps; ++j) p = next[p];
    *out = p;
}

#if __CUDA_ARCH__ >= 800
// All lanes supply packed half-precision ones for both fragments.
extern "C" __global__ void tensor(float *out, unsigned ones) {
    float x=0, y=0, z=0, w=0;
    #pragma unroll 8
    for (int j=0; j<128; ++j) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
            : "+f"(x), "+f"(y), "+f"(z), "+f"(w) : "r"(ones));
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = x+y+z+w;
}
#endif

extern "C" __global__ void packed(float4 *out, const float4 *in) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 a = in[i];
    out[i] = make_float4(a.x+1, a.y+1, a.z+1, a.w+1);
}
