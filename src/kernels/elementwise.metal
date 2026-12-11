kernel void add_inplace(device float* x [[buffer(0)]],device const float* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]+=y[i];}
kernel void broadcast_add(device float* x [[buffer(0)]],device const float* y [[buffer(1)]],constant uint2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<s.x)x[i]+=y[i%s.y];}
kernel void silu_inplace(device float* x [[buffer(0)]],constant uint& n [[buffer(1)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]=x[i]/(1+exp(-x[i]));}
kernel void concatenate(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],device float* y [[buffer(2)]],constant uint3& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
    uint c=s.y+s.z,r=i/c,j=i%c;if(r<s.x)y[i]=j<s.y?a[r*s.y+j]:b[r*s.z+j-s.y];
}
kernel void clip_act(device float* x [[buffer(0)]],constant uint2& s [[buffer(1)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x)return;float g=x[i];
    if(s.y){x[i]=g/(1+exp(-1.702f*g));return;}
    float z=abs(g)*0.7071067811865475f,t=1.f/(1.f+0.3275911f*z);
    float e=1.f-(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t)*exp(-z*z);
    x[i]=g*.5f*(1+copysign(e,g));
}

kernel void broadcast_batch(device float* x [[buffer(0)]],device const float* y [[buffer(1)]],constant uint* s [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<s[0])x[i]+=y[(i/s[2])*s[1]+i%s[1]];}

kernel void cast_half(device const float* x [[buffer(0)]],device half* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)y[i]=half(x[i]);}
kernel void pad_br(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],constant uint* s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 uint h=s[0],w=s[1],c=s[2],r=i/c,yy=r/(w+1),xx=r%(w+1);
 if(i<(h+1)*(w+1)*c)y[i]=(yy<h&&xx<w)?x[(yy*w+xx)*c+i%c]:0.f;
}

kernel void concatenate_half(device const float* a [[buffer(0)]],device const half* b [[buffer(1)]],device float* y [[buffer(2)]],constant uint* s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 uint c=s[1]+s[2],r=i/c,j=i%c;if(r<s[0])y[i]=j<s[1]?a[r*s[1]+j]:float(b[r*s[2]+j-s[1]]);
}
kernel void concatenate_half_control(device const float* a [[buffer(0)]],device const half* b [[buffer(1)]],device const float* ctrl [[buffer(2)]],device float* y [[buffer(3)]],constant uint* s [[buffer(4)]],uint i [[thread_position_in_grid]]){
 uint c=s[1]+s[2],r=i/c,j=i%c;
 if(r<s[0]) {
    if(j<s[1]) y[i]=a[r*s[1]+j];
    else {uint k=r*s[2]+j-s[1]; y[i]=float(b[k])+ctrl[k];}
 }
}

kernel void add_half_inplace(device float* x [[buffer(0)]],device const half* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]+=float(y[i]);}
kernel void concatenate_half_control_half(device const float* a [[buffer(0)]],device const half* b [[buffer(1)]],device const half* ctrl [[buffer(2)]],device float* y [[buffer(3)]],constant uint* s [[buffer(4)]],uint i [[thread_position_in_grid]]){
 uint c=s[1]+s[2],r=i/c,j=i%c;
 if(r<s[0]) {
    if(j<s[1]) y[i]=a[r*s[1]+j];
    else {uint k=r*s[2]+j-s[1]; y[i]=float(b[k])+float(ctrl[k]);}
 }
}
