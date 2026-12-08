kernel void geglu(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],constant uint2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;
    uint r=i/s.y,c=i%s.y;float a=x[r*s.y*2+c],g=x[r*s.y*2+s.y+c];
    // Stable erf approximation; max abs error about 1.5e-7 in erf.
    float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
    float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
    y[i]=a*g*.5f*(1.f+copysign(e,g));
}
kernel void geglu_half(device const float* x [[buffer(0)]],device half* y [[buffer(1)]],constant uint2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;
    uint r=i/s.y,c=i%s.y;float a=x[r*s.y*2+c],g=x[r*s.y*2+s.y+c];
    // Stable erf approximation; max abs error about 1.5e-7 in erf.
    float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
    float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
    y[i]=a*g*.5f*(1.f+copysign(e,g));
}









kernel void geglu_fp16_mid(device const half* x [[buffer(0)]],device half* y [[buffer(1)]],constant uint2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;
    uint r=i/s.y,c=i%s.y;float a=x[r*s.y*2+c],g=x[r*s.y*2+s.y+c];
    // Stable erf approximation; max abs error about 1.5e-7 in erf.
    float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
    float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
    y[i]=a*g*.5f*(1.f+copysign(e,g));
}

// Fused FFN up projection + GEGLU. Included after common Metal declarations.

kernel void ffn_geglu_fused(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2],gate[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
                gg[j].thread_elements()[0]=gt[(cn+j*16)*LD+p+fm];
                gg[j].thread_elements()[1]=gt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            for(uint eidx=0;eidx<2;eidx++){
                float a=c[i][j].thread_elements()[eidx]+float(b[n+eidx]),g=gate[i][j].thread_elements()[eidx]+float(b[s.co+n+eidx]);
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                y[r*s.co+n+eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_vec(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2],gate[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_vec_k64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=64,LD=72;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2],gate[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_vec_m32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=32,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[2][2],gate[2][2];
    for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[2],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_vec_n64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4],gate[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4],gg[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_vec_m32n64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=32,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[2][4],gate[2][4];
    for(uint i=0;i<2;i++) for(uint j=0;j<4;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[2],bb[4],gg[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_float(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2],gate[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<float,8,8> aa[4],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread float2&>(aa[i].thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn));
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread float2&>(bb[j].thread_elements())=float2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread float2&>(gg[j].thread_elements())=float2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_geglu_serp(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2],gate[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*(M/2)+fm,cn=(sg%2)*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<float,8,8> aa[4],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread float2&>(aa[i].thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn));
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread float2&>(bb[j].thread_elements())=float2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread float2&>(gg[j].thread_elements())=float2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint jj=0;jj<2;jj++){uint j=(i&1)?1-jj:jj;simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(64)]] void ffn_geglu_2sg(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[8][2],gate[8][2];
    for(uint i=0;i<8;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=fm,cn=sg*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=64){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=64){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<float,8,8> aa[8],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                reinterpret_cast<thread float2&>(aa[i].thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn));
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread float2&>(bb[j].thread_elements())=float2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread float2&>(gg[j].thread_elements())=float2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                #pragma clang loop unroll(full)
                for(uint jj=0;jj<2;jj++){uint j=(i&1)?1-jj:jj;simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<8;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(64)]] void ffn_geglu_2sg_half(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD], gt[N*LD];
    simdgroup_matrix<float,8,8> c[8][2],gate[8][2];
    for(uint i=0;i<8;i++) for(uint j=0;j<2;j++) {c[i][j]=simdgroup_matrix<float,8,8>(0);gate[i][j]=simdgroup_matrix<float,8,8>(0);}
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=fm,cn=sg*(N/2)+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=64){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=64){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup uint4*>(gt+(i/(K/8))*LD+(i%(K/8))*8)=*reinterpret_cast<device const uint4*>(w+(n+s.co)*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[8],bb[2],gg[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
                reinterpret_cast<thread half2&>(gg[j].thread_elements())=half2(gt[(cn+j*8)*LD+p+fm],gt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                #pragma clang loop unroll(full)
                for(uint jj=0;jj<2;jj++){uint j=(i&1)?1-jj:jj;simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);simdgroup_multiply_accumulate(gate[i][j],aa[i],gg[j],gate[i][j]);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<8;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            float2 av=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
            float2 gv=reinterpret_cast<thread float2&>(gate[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+s.co+n));
            half2 out;
            for(uint eidx=0;eidx<2;eidx++){
                float a=av[eidx],g=gv[eidx];
                float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
                float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
                out[eidx]=a*g*.5f*(1.f+copysign(e,g));
            }
            *reinterpret_cast<device half2*>(y+r*s.co+n)=out;
        }
    }
}
