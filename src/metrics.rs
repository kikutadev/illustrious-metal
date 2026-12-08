//! Stable JSON telemetry; inference arithmetic does not depend on its representation.
use crate::{
    model::Model,
    util::{footprint, rss},
};
use serde_json::{json, Value};

pub(crate) fn add_config(r: &mut Value, model: &Model<'_>) {
    let fields = json!({"native":true,"direct_weight_read":model.weights.options.direct,"flash":model.options.attention.flash,"resident":model.weights.options.resident,"resident_limit_bytes":model.weights.options.resident_limit,"kv_cache":model.options.attention.kv,"specialized":model.options.compute.specialized,"fragments":model.options.compute.fragments,"wide":model.options.compute.wide,"packed":model.options.compute.packed,"flash_fragments":model.options.attention.flash_fragments,"vae_compact":model.options.vae.vae_compact,"cfg_batch":model.options.inference.cfg_batch,"fuse_qkv":model.options.attention.fuse_qkv,"half_linear":model.options.compute.half_linear,"direct_qkv":model.options.attention.direct_qkv,"batch_grid":model.options.compute.batch_grid,"half_skips":model.options.inference.half_skips,"half_norm":model.options.inference.half_norm,"half_attention":model.options.attention.half_attention,"narrow_gemv":model.options.compute.narrow_gemv,"vae_lowmem":model.options.vae.vae_lowmem,"gpu_pack":model.options.compute.gpu_pack,"winograd":model.options.conv.winograd,"wg_batch":model.options.conv.wg_batch,"wg_rows":model.options.conv.wg_rows,"wg_tile":model.options.conv.wg_tile,"ff_half":model.options.ffn.ff_half,"gemm_k":model.options.compute.gemm_k,"gemm_aligned":model.options.compute.gemm_aligned,"attn_half_out":model.options.attention.attn_half_out,"attn_exp2":model.options.attention.attn_exp2,"qkv_half":model.options.attention.qkv_half,"gemm_shape":model.options.compute.gemm_shape,"cross80":model.options.attention.cross80,"attn_aligned":model.options.attention.attn_aligned,"attn_k":model.options.attention.attn_k,"attn_head":model.options.attention.attn_head,"attn_float":model.options.attention.attn_float,"attn_vector":model.options.attention.attn_vector,"attn_q":model.options.attention.attn_q,"ffn_fused":model.options.ffn.ffn_fused,"ffn_tile":model.options.ffn.ffn_tile,"ffn_budget":model.options.ffn.ffn_budget,"ffn_residual":model.options.ffn.ffn_residual,"ffn_swizzle":model.options.ffn.ffn_swizzle,"ffn_split":model.options.ffn.ffn_split,"ffn_down_n":model.options.ffn.ffn_down_n,"ffn_down_k":model.options.ffn.ffn_down_k,"proj_half_norm":model.options.ffn.proj_half_norm,"proj_residual":model.options.ffn.proj_residual,"proj_n":model.options.ffn.proj_n,"qkv_head":model.options.attention.qkv_head,"proj_budget":model.options.ffn.proj_budget,"arena_limit_bytes":model.g.arena_limit(),"queue_depth":model.g.queue_depth,"batch_commands":model.g.batch_commands,"mac_budget":model.options.compute.mac_budget,"attention_rows":model.options.attention.attn_rows});
    for (key, value) in fields.as_object().expect("configuration object") {
        r[key] = value.clone();
    }
}

pub(crate) fn finish(r: &mut Value, model: &Model<'_>) {
    r["sampled_metal_allocated_peak_bytes"] = json!(model.g.peak_bytes());
    r["rss_peak_bytes"] = json!(rss());
    r["physical_footprint_lifetime_peak_bytes"] = json!(footprint());
    r["command_buffers"] = json!(model.g.dispatch_count.get());
    r["compute_encoders"] = json!(model.g.encoder_count.get());
    r["shared_encoder"] = json!(model.g.shared_encoder);
    r["dependency_barriers"] = json!(model.g.dependency_barriers);
    r["barrier_count"] = json!(model.g.barrier_count.get());
    r["dispatch_ops"] = json!(model.g.dispatch_ops.get());
    r["gpu_command_elapsed_sum_seconds"] = json!(if model.g.gpu_timing {
        Some(model.g.gpu_elapsed.get())
    } else {
        None
    });
    r["gpu_timed_buffers"] = json!(model.g.gpu_timed.get());
    r["kernel_gpu_seconds"] = json!(*model.g.kernel_gpu.borrow());
    r["fast_math"] = json!(model.g.fast_math);
    r["arena_hits"] = json!(model.g.arena_hits());
    r["arena_misses"] = json!(model.g.arena_misses());
    for (key, value) in model.weights.metrics().as_object().unwrap() {
        r[key] = value.clone();
    }
}
