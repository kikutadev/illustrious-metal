// One 64x64 output tile: Up[O,R] times Down[R,I], FP32 accumulation.
// Store the merged checkpoint directly, including edge tiles.
kernel void lora_merge(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],
 device half* y [[buffer(2)]],constant uint* s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s[2];
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K;i+=128){
            uint r=r0+i/K,k=start+i%K;
            a[(i/K)*LD+i%K]=(r<s[0]&&k<depth)?x[r*depth+k]:half(0);
        }
        for(uint i=tid;i<N*K;i+=128){
            uint n=n0+i/K,k=start+i%K;
            bt[(i/K)*LD+i%K]=(n<s[1]&&k<depth)?w[k*s[1]+n]:half(0);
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
            float scale=as_type<float>(s[3]);
            if(r<s[0]&&n<s[1])y[r*s[1]+n]=half(float(y[r*s[1]+n])+scale*c[i][j].thread_elements()[0]);
            if(r<s[0]&&n+1<s[1])y[r*s[1]+n+1]=half(float(y[r*s[1]+n+1])+scale*c[i][j].thread_elements()[1]);
        }
    }
}
