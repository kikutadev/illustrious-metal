kernel void linear_tile64(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint M=64,N=64,K=32;
    threadgroup half a[M*K], bt[N*K];
    threadgroup float out[M*N];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint r0=s.base+g.y*M, n0=g.x*N, rm=(sg/2)*32, cn=(sg%2)*32;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
            *reinterpret_cast<threadgroup half4*>(a+4*i)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+4*i)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            for(uint i=0;i<4;i++) simdgroup_load(aa[i],a+(rm+i*8)*K+p,K);
            for(uint j=0;j<4;j++) simdgroup_load(bb[j],bt+(cn+j*8)*K+p,K,ulong2(0),true);
            for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) simdgroup_store(c[i][j],out+(rm+i*8)*N+cn+j*8,N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<M*N;i+=128){
        uint r=r0+i/N,n=n0+i%N;
        if(r<s.oh*s.ow&&n<s.co) y[r*s.co+n]=out[i]+float(b[n]);
    }
}

kernel void linear_fragment64(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_fragment_wide(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=64,LD=72;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_fragment64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=*reinterpret_cast<device const half4*>(x+r*s.ci+z);
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}
// Each SIMD group computes one output for a narrow matrix; reduce over K.
kernel void linear_gemv(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device float* y [[buffer(3)]],constant Conv& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 uint o=g.x*4+sg,r=g.y;
 if(o>=s.co||r>=s.h*s.w)return;
 float sum=0.f;
 for(uint i=lane;i<s.ci;i+=32)sum+=float(half(x[r*s.ci+i]))*float(w[o*s.ci+i]);
 sum=simd_sum(sum);
 if(lane==0)y[r*s.co+o]=sum+float(b[o]);
}

kernel void linear_half_k16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=*reinterpret_cast<device const half4*>(x+r*s.ci+z);
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_k64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=64,LD=72;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=*reinterpret_cast<device const half4*>(x+r*s.ci+z);
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_aligned(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_m64n32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_m32n64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=32,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[2][4];
    for(uint i=0;i<2;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[2],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_to_half(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void linear_half_m64n32_f16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}





[[kernel,max_total_threads_per_threadgroup(128)]] void linear_vec_n64k32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*32+fm,cn=(sg%2)*(N/2)+fn;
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            *reinterpret_cast<device float2*>(y+r*s.co+n)=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void linear_vec_n32k32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*32+fm,cn=(sg%2)*(N/2)+fn;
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            *reinterpret_cast<device float2*>(y+r*s.co+n)=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void linear_vec_n64k16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*32+fm,cn=(sg%2)*(N/2)+fn;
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            *reinterpret_cast<device float2*>(y+r*s.co+n)=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(64)]] void linear_vec_2sg_n64k16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=16,LD=24;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[8][4];
    for(uint i=0;i<8;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[8],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                reinterpret_cast<thread half2&>(aa[i].thread_elements())=*reinterpret_cast<threadgroup half2*>(a+(rm+i*8)*LD+p+fn);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                reinterpret_cast<thread half2&>(bb[j].thread_elements())=half2(bt[(cn+j*8)*LD+p+fm],bt[(cn+j*8+1)*LD+p+fm]);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<8;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*8,n=n0+cn+j*8;
            *reinterpret_cast<device float2*>(y+r*s.co+n)=reinterpret_cast<thread float2&>(c[i][j].thread_elements())+float2(*reinterpret_cast<device const half2*>(b+n));
        }
    }
}

kernel void project_aligned32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void project_aligned64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}
