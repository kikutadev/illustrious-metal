#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// NHWC float activations, half weights, half operands and float accumulators.
// Each group computes a 32x32 tile without allocating a global im2col buffer.
struct Conv {uint h,w,ci,co,k,stride,pad,up,oh,ow,base;};
// Two-pass, stable variance across all spatial locations and channels in a group.
struct Norm {uint pixels,channels,groups,activate;float eps;};
// Bounded score workspace. A threadgroup computes 32x32 QK products.
struct Att {uint n,d,base,rows;};
// Parallel spatial reduction; each tile uses centered variance, merged by Chan's formula.
struct SplitNorm {uint pixels,channels,groups,activate;float eps;uint parts;};

struct MultiAtt {uint keys,d,base,rows,channels;};

struct LN {uint rows,channels;};
// Online softmax: 32 queries per group, one 64-channel head.
// The score matrix stays in SIMD registers; max/sum and output accumulator
// are updated for each 32-key tile. No global score allocation.
struct Flash64 {uint keys,queries,channels,base,causal;};
// Pack each bounded NHWC convolution window once, then reuse across output channels.
struct PackedConv {uint h,w,ci,co,k,stride,pad,up,oh,ow,base,rows;};

// F(2x2,3x3) Winograd, bounded tile batches. Transform in float, matrix operands half.
// Layout: [transform coordinate, tile/output-channel, input-channel].
struct WG2 {uint h,w,ci,co,base,rows;};

struct WG2Batch {uint h,w,ci,co,base,rows,batch;};
