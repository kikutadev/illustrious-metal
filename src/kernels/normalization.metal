kernel void gn_stats(device const float* x [[buffer(0)]],device float* stats [[buffer(1)]],constant Norm& s [[buffer(2)]],uint g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    uint cg=s.channels/s.groups,n=s.pixels*cg;
    threadgroup float t[8];float v=0;
    for(uint i=tid;i<n;i+=256)v+=x[(i/cg)*s.channels+g*cg+i%cg];
    v=simd_sum(v);if(lane==0)t[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float z=0;for(uint i=0;i<8;i++)z+=t[i];stats[g*2]=z/float(n);}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    float mean=stats[g*2];v=0;
    for(uint i=tid;i<n;i+=256){float z=x[(i/cg)*s.channels+g*cg+i%cg]-mean;v+=z*z;}
    v=simd_sum(v);if(lane==0)t[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float z=0;for(uint i=0;i<8;i++)z+=t[i];stats[g*2+1]=rsqrt(z/float(n)+s.eps);}
}
kernel void gn_apply(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device const float* st [[buffer(3)]],device float* y [[buffer(4)]],constant Norm& s [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(i>=s.pixels*s.channels)return;
    uint c=i%s.channels,g=c/(s.channels/s.groups);
    float z=(x[i]-st[g*2])*st[g*2+1]*float(w[c])+float(b[c]);
    y[i]=s.activate?z/(1+exp(-z)):z;
}
kernel void gn_partial(device const float* x [[buffer(0)]],device float* partial [[buffer(1)]],constant SplitNorm& s [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    uint cg=s.channels/s.groups,n=s.pixels*cg,begin=g.y*4096,end=min(begin+4096,n);
    threadgroup float t[8],mean;
    float v=0;for(uint i=begin+tid;i<end;i+=256)v+=x[(i/cg)*s.channels+g.x*cg+i%cg];
    v=simd_sum(v);if(lane==0)t[sg]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float z=0;for(uint i=0;i<8;i++)z+=t[i];mean=z/float(end-begin);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v=0;for(uint i=begin+tid;i<end;i+=256){float d=x[(i/cg)*s.channels+g.x*cg+i%cg]-mean;v+=d*d;}
    v=simd_sum(v);if(lane==0)t[sg]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float z=0;for(uint i=0;i<8;i++)z+=t[i];uint i=(g.x*s.parts+g.y)*2;partial[i]=mean;partial[i+1]=z;}
}
kernel void gn_merge(device const float* partial [[buffer(0)]],device float* stats [[buffer(1)]],constant SplitNorm& s [[buffer(2)]],uint g [[thread_position_in_grid]]){
    if(g>=s.groups)return;
    uint n=s.pixels*(s.channels/s.groups);float mean=0,m2=0,count=0;
    for(uint i=0;i<s.parts;i++){
        float m=float(min(4096u,n-i*4096));uint j=(g*s.parts+i)*2;
        float delta=partial[j]-mean,total=count+m;
        m2+=partial[j+1]+delta*delta*(count*m/total);mean+=delta*m/total;count=total;
    }
    stats[2*g]=mean;stats[2*g+1]=rsqrt(m2/count+s.eps);
}
kernel void layer_norm(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device float* y [[buffer(3)]],constant LN& s [[buffer(4)]],uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float mean=0;for(uint i=lane;i<s.channels;i+=32)mean+=x[r*s.channels+i];mean=simd_sum(mean)/float(s.channels);
    float v=0;for(uint i=lane;i<s.channels;i+=32){float z=x[r*s.channels+i]-mean;v+=z*z;}v=rsqrt(simd_sum(v)/float(s.channels)+1e-5f);
    for(uint i=lane;i<s.channels;i+=32)y[r*s.channels+i]=(x[r*s.channels+i]-mean)*v*float(w[i])+float(b[i]);
}

kernel void gn_apply_half(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device const float* st [[buffer(3)]],device half* y [[buffer(4)]],constant Norm& s [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(i>=s.pixels*s.channels)return;
    uint c=i%s.channels,g=c/(s.channels/s.groups);
    float z=(x[i]-st[g*2])*st[g*2+1]*float(w[c])+float(b[c]);
    y[i]=half(s.activate?z/(1+exp(-z)):z);
}

kernel void layer_norm_half(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device half* y [[buffer(3)]],constant LN& s [[buffer(4)]],uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float mean=0;for(uint i=lane;i<s.channels;i+=32)mean+=x[r*s.channels+i];mean=simd_sum(mean)/float(s.channels);
    float v=0;for(uint i=lane;i<s.channels;i+=32){float z=x[r*s.channels+i]-mean;v+=z*z;}v=rsqrt(simd_sum(v)/float(s.channels)+1e-5f);
    for(uint i=lane;i<s.channels;i+=32)y[r*s.channels+i]=half((x[r*s.channels+i]-mean)*v*float(w[i])+float(b[i]));
}

kernel void layer_norm_half_input(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device half* y [[buffer(3)]],constant LN& s [[buffer(4)]],uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float mean=0;for(uint i=lane;i<s.channels;i+=32)mean+=x[r*s.channels+i];mean=simd_sum(mean)/float(s.channels);
    float v=0;for(uint i=lane;i<s.channels;i+=32){float z=x[r*s.channels+i]-mean;v+=z*z;}v=rsqrt(simd_sum(v)/float(s.channels)+1e-5f);
    for(uint i=lane;i<s.channels;i+=32)y[r*s.channels+i]=half((x[r*s.channels+i]-mean)*v*float(w[i])+float(b[i]));
}
