// FP32 scheduler, with explicit non-contracted arithmetic matching the Rust scalar path.
kernel void sampler_normalize(device const float* x [[buffer(0)]],
 device float* y [[buffer(1)]], constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<p[0]) y[i]=x[i]*as_type<float>(p[1]);
}
kernel void sampler_update(device float* x [[buffer(0)]], device const float* pos [[buffer(1)]],
 device const float* neg [[buffer(2)]], device float* previous [[buffer(3)]],
 device const float* noise [[buffer(4)]], device atomic_uint* nonfinite [[buffer(5)]], constant uint* p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if(i>=p[0]) return;
    float e=pos[i];
    if(p[1]) e=neg[i]+as_type<float>(p[3])*(e-neg[i]);
    float v=x[i], s=as_type<float>(p[4]), delta=as_type<float>(p[5]), up=as_type<float>(p[6]);
    if(p[2]==1){
        float ratio=as_type<float>(p[7]), w=as_type<float>(p[8]);
        float den=v-s*e;
        float d=den+(w==0.f?0.f:w*(den-previous[i]));
        x[i]=ratio*v+(1.f-ratio)*d;
        previous[i]=den;
    }else if(p[2]==2){
        // At the terminal step CPU supplies no noise; equivalent to the zero vector.
        x[i]=v+(e*delta+(p[9]?noise[i]*up:0.f));
    }else{
        x[i]=v+e*delta;
    }
    if(!isfinite(x[i])) atomic_fetch_or_explicit(nonfinite,1u,memory_order_relaxed);
}
