// Each invocation differentiates one output sample with respect to one weight.
// The second lane carries the exact forward-mode derivative through each layer.
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> y: array<f32>;
@group(0) @binding(2) var<storage,read> indices: array<u32>;
@group(0) @binding(3) var<storage,read_write> state: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> partial: array<f32>;
@group(0) @binding(5) var<storage,read> cfg: array<f32>;
@group(0) @binding(6) var<storage,read> dilation: array<u32>;
const width = WIDTHu;
const count = COUNTu;
fn weight(i:u32, k:u32)->vec2<f32>{
    return vec2(state[i].x,select(0.,1.,i==k));
}
fn product(a:vec2<f32>, b:vec2<f32>)->vec2<f32>{
    return vec2(a.x*b.x,a.x*b.y+a.y*b.x);
}
@compute @workgroup_size(64)
fn gradient(@builtin(global_invocation_id) id:vec3<u32>){
    let sample=id.x;
    if sample>=arrayLength(&indices){return;}
    let k=id.y;
    let n=indices[sample];
    var history:array<vec2<f32>,WIDTH>;
    for(var t=0u;t<width;t++){
        history[t]=vec2(0.);
        if t<=n {history[t]=vec2(x[n-t],0.);}
    }
    var span=width;
    var skips=vec2(0.);
    for(var l=0u;l<arrayLength(&dilation);l++){
        let d=dilation[l];
        span-=d;
        let base=l*6u;
        for(var t=0u;t<span;t++){
            if t>n {break;}
            let cur=history[t];
            let lag=history[t+d];
            let z=product(weight(base,k),lag)+product(weight(base+1u,k),cur);
            let h=product(weight(base+2u,k),lag)+product(weight(base+3u,k),cur);
            let f=tanh(z.x);
            let g=1./(1.+exp(-h.x));
            let a=product(vec2(f,(1.-f*f)*z.y),vec2(g,g*(1.-g)*h.y));
            history[t]=cur+product(weight(base+4u,k),a);
            if t==0u {skips+=product(weight(base+5u,k),a);}
        }
    }
    let pred=product(weight(count-2u,k),skips*cfg[7])+weight(count-1u,k);
    let err=select(pred.x-y[n],0.,n<u32(cfg[6]));
    partial[k*arrayLength(&indices)+sample]=select(2.*err*pred.y,err*err,k==count);
}
@compute @workgroup_size(1)
fn update(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;
    let batch=arrayLength(&indices);
    var sum=0.;
    for(var i=0u;i<batch;i++){sum+=partial[k*batch+i];}
    if k==count {state[k].x=sum;return;}
    var s=state[k];
    var grad=sum/f32(batch)+cfg[3]*s.x;
    if cfg[4]>0. {grad=clamp(grad,-cfg[4],cfg[4]);}
    if cfg[5]>0. {
        s.z=.9*s.z+(1.-.9)*grad;
        s.w=.999*s.w+(1.-.999)*grad*grad;
        s.x-=cfg[0]*(s.z/(1.-pow(.9,cfg[1])))/(sqrt(s.w/(1.-pow(.999,cfg[1])))+1e-8);
    }else{
        s.y=cfg[2]*s.y+grad;
        s.x-=cfg[0]*s.y;
    }
    state[k]=s;
}
