kernel void ffn_down_add32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void ffn_down_add64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_down_add32k16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=16,LD=24;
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_down_add32k64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=64,LD=72;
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_down_add64k16(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=64,K=16,LD=24;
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

[[kernel,max_total_threads_per_threadgroup(128)]] void ffn_down_add64k64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=64,K=64,LD=72;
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void ffn_down_half32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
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
            y[r*s.co+n]=half(float(y[r*s.co+n])+(c[i][j].thread_elements()[0]+float(b[n])));
            y[r*s.co+n+1]=half(float(y[r*s.co+n+1])+(c[i][j].thread_elements()[1]+float(b[n+1])));
        }
    }
}

kernel void ffn_down_half64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device half* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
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
            y[r*s.co+n]=half(float(y[r*s.co+n])+(c[i][j].thread_elements()[0]+float(b[n])));
            y[r*s.co+n+1]=half(float(y[r*s.co+n+1])+(c[i][j].thread_elements()[1]+float(b[n+1])));
        }
    }
}





kernel void ffn_down_add_m32n64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=32,N=64,K=32,LD=40;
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
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void ffn_down_add_m32n32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=32,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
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
            simdgroup_matrix<half,8,8> aa[2],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void ffn_down_add_ping32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a2[2*M*LD], b2[2*N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        uint bank=(start/K)&1;
        threadgroup half* a=a2+bank*M*LD;
        threadgroup half* bt=b2+bank*N*LD;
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
        // Next iteration uses the other bank; its load barrier also retires this bank.
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void ffn_down_add_ping64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a2[2*M*LD], b2[2*N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        uint bank=(start/K)&1;
        threadgroup half* a=a2+bank*M*LD;
        threadgroup half* bt=b2+bank*N*LD;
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
        // Next iteration uses the other bank; its load barrier also retires this bank.
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            y[r*s.co+n]+=c[i][j].thread_elements()[0]+float(b[n]);
            y[r*s.co+n+1]+=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}
