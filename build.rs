use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

enum ShaderCompiler {
    Glslc,
    GlslangValidator,
    None,
}

fn detect_compiler() -> ShaderCompiler {
    if Command::new("glslc").arg("--version").output().is_ok() {
        ShaderCompiler::Glslc
    } else if Command::new("glslangValidator")
        .arg("--version")
        .output()
        .is_ok()
    {
        ShaderCompiler::GlslangValidator
    } else {
        ShaderCompiler::None
    }
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed=shaders");

    let shaders = [
        ("matmul.comp", "matmul.spv"),
        ("matvec.comp", "matvec.spv"),
        ("matvec_quant.comp", "matvec_quant.spv"),
        ("rmsnorm.comp", "rmsnorm.spv"),
        ("rmsnorm_residual.comp", "rmsnorm_residual.spv"),
        ("rmsnorm_rope_kv.comp", "rmsnorm_rope_kv.spv"),
        ("geglu.comp", "geglu.spv"),
        ("elementwise.comp", "elementwise.spv"),
        ("gqa_attn.comp", "gqa_attn.spv"),
        ("gqa_attn_gqa.comp", "gqa_attn_gqa.spv"),
        ("gqa_attn_reduce.comp", "gqa_attn_reduce.spv"),
        ("moe_topk.comp", "moe_topk.spv"),
        ("moe_gate_up.comp", "moe_gate_up.spv"),
        ("moe_down_reduce.comp", "moe_down_reduce.spv"),
        ("argmax.comp", "argmax.spv"),
    ];

    let compiler = detect_compiler();

    for (src, dst) in shaders {
        let src_path = shader_dir.join(src);
        let dst_path = out_dir.join(dst);
        println!("cargo:rerun-if-changed={}", src_path.display());

        if !src_path.exists() {
            fs::write(&dst_path, []).expect("failed to write empty shader placeholder");
            continue;
        }

        match compiler {
            ShaderCompiler::Glslc => {
                let status = Command::new("glslc")
                    .args([
                        "-O",
                        "--target-env=vulkan1.1",
                        src_path.to_str().unwrap(),
                        "-o",
                        dst_path.to_str().unwrap(),
                    ])
                    .status()
                    .expect("failed to execute glslc");
                assert!(status.success(), "glslc failed to compile {src}");
            }
            ShaderCompiler::GlslangValidator => {
                let status = Command::new("glslangValidator")
                    .args([
                        "-V",
                        "--target-env",
                        "vulkan1.1",
                        src_path.to_str().unwrap(),
                        "-o",
                        dst_path.to_str().unwrap(),
                    ])
                    .status()
                    .expect("failed to execute glslangValidator");
                assert!(status.success(), "glslangValidator failed to compile {src}");
            }
            ShaderCompiler::None => {
                // Empty placeholder so include_bytes! compiles without a shader compiler;
                // runtime Vulkan init detects empty SPIR-V and falls back to CPU.
                fs::write(&dst_path, []).expect("failed to write empty shader placeholder");
            }
        }
    }
}
