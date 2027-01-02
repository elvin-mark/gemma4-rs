//! Zero-dependency Vulkan 1.1+ Compute GPU backend via dynamic `libvulkan.so.1` loading.
//!
//! Dispatches compiled SPIR-V compute shaders (`matmul`, `matvec`, `matvec_quant`, `rmsnorm`,
//! `geglu`, `gqa_attn`, `gqa_attn_reduce`) on any Vulkan-capable GPU (AMD, NVIDIA, Intel, Apple via MoltenVK).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_void, CStr};
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

const MATMUL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmul.spv"));
const MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec.spv"));
const MATVEC_QUANT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_quant.spv"));
const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
const RMSNORM_RESIDUAL_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm_residual.spv"));
const RMSNORM_ROPE_KV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm_rope_kv.spv"));
const GEGLU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/geglu.spv"));
const ELEMENTWISE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/elementwise.spv"));
const GQA_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa_attn.spv"));
const GQA_ATTN_GQA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa_attn_gqa.spv"));
const GQA_ATTN_REDUCE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa_attn_reduce.spv"));
const MOE_TOPK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_topk.spv"));
const MOE_GATE_UP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_gate_up.spv"));
const MOE_DOWN_REDUCE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_down_reduce.spv"));
const ARGMAX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/argmax.spv"));

mod ffi;
pub(crate) mod session;

pub use ffi::GpuBuffer;
use ffi::*;
pub(crate) use session::{
    VulkanSession, VulkanWeightDesc, VK_SCRATCH_ARGMAX_OUT, VK_SCRATCH_ARGMAX_TMP,
    VK_SCRATCH_ATTN_OUT, VK_SCRATCH_ATTN_SPLIT, VK_SCRATCH_FF_OUT, VK_SCRATCH_H, VK_SCRATCH_K,
    VK_SCRATCH_LOGITS, VK_SCRATCH_MLP_ACT, VK_SCRATCH_MLP_UP, VK_SCRATCH_MOE_H1,
    VK_SCRATCH_MOE_META, VK_SCRATCH_MOE_SCORES, VK_SCRATCH_MOE_X2, VK_SCRATCH_NORMED,
    VK_SCRATCH_PLE_ALL, VK_SCRATCH_PLE_TOK, VK_SCRATCH_Q, VK_SCRATCH_TMP, VK_SCRATCH_V,
    VK_SCRATCH_VIS_BIDS,
};

const VK_NUM_SCRATCH_SLOTS: usize = 21;

pub(super) struct ScratchBuffers {
    a: Option<GpuBuffer>,
    b: Option<GpuBuffer>,
    c: Option<GpuBuffer>,
    pub(super) slots: [Option<GpuBuffer>; VK_NUM_SCRATCH_SLOTS],
    pub(super) session_desc_sets: Vec<VkDescriptorSet>,
}

pub struct VulkanBackend {
    pub(in crate::backend::vulkan) fns: VkFns,
    handle: Arc<VulkanDeviceHandle>,
    pub(super) device: VkDevice,
    pub(super) queue: VkQueue,
    device_name: String,
    mem_props: VkPhysicalDeviceMemoryProperties,
    device_mem_is_host_visible: bool,
    pub(super) desc_layout: VkDescriptorSetLayout,
    pub(super) desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    cmd_pool: VkCommandPool,
    pub(super) cmd_buf: VkCommandBuffer,
    pub(super) fence: VkFence,
    pub(super) dummy_buf: Option<GpuBuffer>,
    pub(super) pl_matmul: (VkPipelineLayout, VkPipeline),
    pub(super) pl_matvec: (VkPipelineLayout, VkPipeline),
    pub(super) pl_matvec_quant: (VkPipelineLayout, VkPipeline),
    pub(super) pl_rmsnorm: (VkPipelineLayout, VkPipeline),
    pub(super) pl_rmsnorm_residual: (VkPipelineLayout, VkPipeline),
    pub(super) pl_rmsnorm_rope_kv: (VkPipelineLayout, VkPipeline),
    pub(super) pl_geglu: (VkPipelineLayout, VkPipeline),
    pub(super) pl_elementwise: (VkPipelineLayout, VkPipeline),
    pub(super) pl_gqa_attn: (VkPipelineLayout, VkPipeline),
    pub(super) pl_gqa_attn_gqa: (VkPipelineLayout, VkPipeline),
    pub(super) pl_gqa_attn_reduce: (VkPipelineLayout, VkPipeline),
    pub(super) pl_moe_topk: (VkPipelineLayout, VkPipeline),
    pub(super) pl_moe_gate_up: (VkPipelineLayout, VkPipeline),
    pub(super) pl_moe_down_reduce: (VkPipelineLayout, VkPipeline),
    pub(super) pl_argmax: (VkPipelineLayout, VkPipeline),
    pub(super) dispatch_lock: Mutex<ScratchBuffers>,
}

// SAFETY: All command buffer recording/submission and scratch buffer access are guarded by `dispatch_lock`.
unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    pub fn new() -> Result<Self> {
        if MATMUL_SPV.is_empty() || MATVEC_SPV.is_empty() {
            return Err(Error::Backend(
                "SPIR-V compute shaders were not compiled (glslc unavailable at build time)".into(),
            ));
        }

        unsafe {
            let fns = VkFns::load()?;

            let app_name = c"gemma4-rs";
            let app_info = VkApplicationInfo {
                sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                pNext: ptr::null(),
                pApplicationName: app_name.as_ptr(),
                applicationVersion: 1,
                pEngineName: app_name.as_ptr(),
                engineVersion: 1,
                apiVersion: (1 << 22) | (1 << 12), // Vulkan 1.1
            };
            let inst_ci = VkInstanceCreateInfo {
                sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                pApplicationInfo: &app_info,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: ptr::null(),
            };
            let mut instance: VkInstance = ptr::null_mut();
            let res = (fns.vkCreateInstance)(&inst_ci, ptr::null(), &mut instance);
            if res != VK_SUCCESS {
                return Err(Error::Backend(format!("vkCreateInstance failed: {res}")));
            }

            let mut dev_count = 0u32;
            (fns.vkEnumeratePhysicalDevices)(instance, &mut dev_count, ptr::null_mut());
            if dev_count == 0 {
                (fns.vkDestroyInstance)(instance, ptr::null());
                return Err(Error::Backend("no Vulkan physical devices found".into()));
            }
            let mut devs = vec![ptr::null_mut(); dev_count as usize];
            (fns.vkEnumeratePhysicalDevices)(instance, &mut dev_count, devs.as_mut_ptr());

            // Pick discrete GPU > integrated GPU > other
            let mut chosen = None;
            let mut best_score = -1i32;
            let mut chosen_name = String::new();
            let mut chosen_qfam = 0u32;

            for &pd in &devs {
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                (fns.vkGetPhysicalDeviceProperties)(pd, &mut props);
                let name = CStr::from_ptr(props.deviceName.as_ptr())
                    .to_string_lossy()
                    .into_owned();

                let mut qcount = 0u32;
                (fns.vkGetPhysicalDeviceQueueFamilyProperties)(pd, &mut qcount, ptr::null_mut());
                let mut qprops = vec![VkQueueFamilyProperties::default(); qcount as usize];
                (fns.vkGetPhysicalDeviceQueueFamilyProperties)(
                    pd,
                    &mut qcount,
                    qprops.as_mut_ptr(),
                );
                let compute_q = qprops
                    .iter()
                    .position(|q| (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0);
                let Some(qfam) = compute_q else { continue };

                let score = match props.deviceType {
                    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 3,
                    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 2,
                    _ => 1,
                };
                if score > best_score {
                    best_score = score;
                    chosen = Some(pd);
                    chosen_name = name;
                    chosen_qfam = qfam as u32;
                }
            }

            let phys_dev = match chosen {
                Some(pd) => pd,
                None => {
                    (fns.vkDestroyInstance)(instance, ptr::null());
                    return Err(Error::Backend("no Vulkan compute queue found".into()));
                }
            };

            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            (fns.vkGetPhysicalDeviceMemoryProperties)(phys_dev, &mut mem_props);
            let want_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let _host_mem_type = (0..mem_props.memoryTypeCount)
                .find(|&i| {
                    (mem_props.memoryTypes[i as usize].propertyFlags & want_flags) == want_flags
                })
                .ok_or_else(|| {
                    Error::Backend("no HOST_VISIBLE|HOST_COHERENT memory type found".into())
                })?;

            // Prefer pure DEVICE_LOCAL VRAM on discrete GPUs (avoids 256MB BAR1 limit);
            // fall back to DEVICE_LOCAL|HOST_VISIBLE on unified-memory GPUs, or host_mem_type.
            let pure_dev = (0..mem_props.memoryTypeCount).find(|&i| {
                let f = mem_props.memoryTypes[i as usize].propertyFlags;
                (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                    && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0
            });
            let device_mem_is_host_visible = pure_dev.is_none();

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: chosen_qfam,
                queueCount: 1,
                pQueuePriorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &qci,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: ptr::null(),
                pEnabledFeatures: ptr::null(),
            };
            let mut device: VkDevice = ptr::null_mut();
            let res = (fns.vkCreateDevice)(phys_dev, &dci, ptr::null(), &mut device);
            if res != VK_SUCCESS {
                (fns.vkDestroyInstance)(instance, ptr::null());
                return Err(Error::Backend(format!("vkCreateDevice failed: {res}")));
            }

            let mut queue: VkQueue = ptr::null_mut();
            (fns.vkGetDeviceQueue)(device, chosen_qfam, 0, &mut queue);

            // 4 storage buffer bindings (binding 0, 1, 2, 3) shared across all compute shaders
            let bindings = [0u32, 1, 2, 3].map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            });
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                bindingCount: 4,
                pBindings: bindings.as_ptr(),
            };
            let mut desc_layout: VkDescriptorSetLayout = 0;
            check_vk((fns.vkCreateDescriptorSetLayout)(
                device,
                &dsl_ci,
                ptr::null(),
                &mut desc_layout,
            ))?;

            const VK_POOL_TOTAL_SETS: u32 = 1 + 8192;
            let pool_size = VkDescriptorPoolSize {
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: VK_POOL_TOTAL_SETS * 4,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                maxSets: VK_POOL_TOTAL_SETS,
                poolSizeCount: 1,
                pPoolSizes: &pool_size,
            };
            let mut desc_pool: VkDescriptorPool = 0;
            check_vk((fns.vkCreateDescriptorPool)(
                device,
                &dp_ci,
                ptr::null(),
                &mut desc_pool,
            ))?;

            let ds_ai = VkDescriptorSetAllocateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: ptr::null(),
                descriptorPool: desc_pool,
                descriptorSetCount: 1,
                pSetLayouts: &desc_layout,
            };
            let mut desc_set: VkDescriptorSet = 0;
            check_vk((fns.vkAllocateDescriptorSets)(
                device,
                &ds_ai,
                &mut desc_set,
            ))?;

            let cp_ci = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: chosen_qfam,
            };
            let mut cmd_pool: VkCommandPool = 0;
            check_vk((fns.vkCreateCommandPool)(
                device,
                &cp_ci,
                ptr::null(),
                &mut cmd_pool,
            ))?;

            let cb_ai = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: ptr::null(),
                commandPool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
            };
            let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
            check_vk((fns.vkAllocateCommandBuffers)(device, &cb_ai, &mut cmd_buf))?;

            let fence_ci = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            check_vk((fns.vkCreateFence)(
                device,
                &fence_ci,
                ptr::null(),
                &mut fence,
            ))?;

            let pl_matmul = create_pipeline(&fns, device, desc_layout, MATMUL_SPV, 20)?;
            let pl_matvec = create_pipeline(&fns, device, desc_layout, MATVEC_SPV, 16)?;
            let pl_matvec_quant = create_pipeline(&fns, device, desc_layout, MATVEC_QUANT_SPV, 28)?;
            let pl_rmsnorm = create_pipeline(&fns, device, desc_layout, RMSNORM_SPV, 16)?;
            let pl_rmsnorm_residual =
                create_pipeline(&fns, device, desc_layout, RMSNORM_RESIDUAL_SPV, 20)?;
            let pl_rmsnorm_rope_kv =
                create_pipeline(&fns, device, desc_layout, RMSNORM_ROPE_KV_SPV, 40)?;
            let pl_geglu = create_pipeline(&fns, device, desc_layout, GEGLU_SPV, 8)?;
            let pl_elementwise = create_pipeline(&fns, device, desc_layout, ELEMENTWISE_SPV, 32)?;
            let pl_gqa_attn = create_pipeline(&fns, device, desc_layout, GQA_ATTN_SPV, 44)?;
            let pl_gqa_attn_gqa = create_pipeline(&fns, device, desc_layout, GQA_ATTN_GQA_SPV, 44)?;
            let pl_gqa_attn_reduce =
                create_pipeline(&fns, device, desc_layout, GQA_ATTN_REDUCE_SPV, 12)?;
            let pl_moe_topk = create_pipeline(&fns, device, desc_layout, MOE_TOPK_SPV, 16)?;
            let pl_moe_gate_up = create_pipeline(&fns, device, desc_layout, MOE_GATE_UP_SPV, 40)?;
            let pl_moe_down_reduce =
                create_pipeline(&fns, device, desc_layout, MOE_DOWN_REDUCE_SPV, 40)?;
            let pl_argmax = create_pipeline(&fns, device, desc_layout, ARGMAX_SPV, 20)?;

            let handle = Arc::new(VulkanDeviceHandle {
                instance,
                device,
                destroy_buf: fns.vkDestroyBuffer,
                free_mem: fns.vkFreeMemory,
                unmap_mem: fns.vkUnmapMemory,
                destroy_device: fns.vkDestroyDevice,
                destroy_instance: fns.vkDestroyInstance,
            });

            let mut vk = Self {
                fns,
                handle,
                device,
                queue,
                device_name: chosen_name,
                mem_props,
                device_mem_is_host_visible,
                desc_layout,
                desc_pool,
                desc_set,
                cmd_pool,
                cmd_buf,
                fence,
                dummy_buf: None,
                pl_matmul,
                pl_matvec,
                pl_matvec_quant,
                pl_rmsnorm,
                pl_rmsnorm_residual,
                pl_rmsnorm_rope_kv,
                pl_geglu,
                pl_elementwise,
                pl_gqa_attn,
                pl_gqa_attn_gqa,
                pl_gqa_attn_reduce,
                pl_moe_topk,
                pl_moe_gate_up,
                pl_moe_down_reduce,
                pl_argmax,
                dispatch_lock: Mutex::new(ScratchBuffers {
                    a: None,
                    b: None,
                    c: None,
                    slots: std::array::from_fn(|_| None),
                    session_desc_sets: Vec::new(),
                }),
            };
            vk.dummy_buf = Some(vk.create_buffer(64)?);
            Ok(vk)
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    fn find_memory_type(&self, type_bits: u32, prefer_device_local: bool) -> Result<u32> {
        let host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if prefer_device_local {
            // First try pure DEVICE_LOCAL matching type_bits
            if let Some(i) = (0..self.mem_props.memoryTypeCount).find(|&i| {
                let f = self.mem_props.memoryTypes[i as usize].propertyFlags;
                (type_bits & (1u32 << i)) != 0
                    && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                    && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0
            }) {
                return Ok(i);
            }
            // Fallback to any DEVICE_LOCAL matching type_bits
            if let Some(i) = (0..self.mem_props.memoryTypeCount).find(|&i| {
                let f = self.mem_props.memoryTypes[i as usize].propertyFlags;
                (type_bits & (1u32 << i)) != 0 && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
            }) {
                return Ok(i);
            }
        }
        (0..self.mem_props.memoryTypeCount)
            .find(|&i| {
                let f = self.mem_props.memoryTypes[i as usize].propertyFlags;
                (type_bits & (1u32 << i)) != 0 && (f & host_flags) == host_flags
            })
            .ok_or_else(|| {
                Error::Backend(format!(
                    "no compatible Vulkan memory type for memoryTypeBits=0x{type_bits:x}"
                ))
            })
    }

    pub fn create_buffer(&self, num_floats: usize) -> Result<GpuBuffer> {
        let cap = num_floats.max(64);
        let byte_size = (cap * 4) as VkDeviceSize;
        unsafe {
            let bci = VkBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                size: byte_size,
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
            };
            let mut buffer: VkBuffer = 0;
            check_vk((self.fns.vkCreateBuffer)(
                self.device,
                &bci,
                ptr::null(),
                &mut buffer,
            ))?;

            let mut req = VkMemoryRequirements::default();
            (self.fns.vkGetBufferMemoryRequirements)(self.device, buffer, &mut req);

            let mem_type = match self.find_memory_type(req.memoryTypeBits, false) {
                Ok(idx) => idx,
                Err(e) => {
                    (self.fns.vkDestroyBuffer)(self.device, buffer, ptr::null());
                    return Err(e);
                }
            };
            let alloc = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: ptr::null(),
                allocationSize: req.size,
                memoryTypeIndex: mem_type,
            };
            let mut memory: VkDeviceMemory = 0;
            if let Err(e) = check_vk((self.fns.vkAllocateMemory)(
                self.device,
                &alloc,
                ptr::null(),
                &mut memory,
            )) {
                (self.fns.vkDestroyBuffer)(self.device, buffer, ptr::null());
                return Err(e);
            }
            let mut gpu_buf = GpuBuffer {
                handle: Arc::clone(&self.handle),
                buffer,
                memory,
                mapped: ptr::null_mut(),
                capacity_floats: cap,
            };
            check_vk((self.fns.vkBindBufferMemory)(
                self.device,
                buffer,
                memory,
                0,
            ))?;

            let mut mapped_ptr: *mut c_void = ptr::null_mut();
            check_vk((self.fns.vkMapMemory)(
                self.device,
                memory,
                0,
                byte_size,
                0,
                &mut mapped_ptr,
            ))?;
            gpu_buf.mapped = mapped_ptr as *mut f32;

            Ok(gpu_buf)
        }
    }

    pub fn create_buffer_with_data(&self, data: &[f32]) -> Result<GpuBuffer> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.create_device_buffer_bytes(bytes)
    }

    /// Upload arbitrary bytes (F32 or packed GGML quantized blocks) into DEVICE_LOCAL GPU VRAM
    /// using a temporary staging buffer when the GPU has discrete non-host-visible VRAM.
    pub fn create_device_buffer_bytes(&self, raw: &[u8]) -> Result<GpuBuffer> {
        let padded_bytes = raw.len().max(64).div_ceil(4) * 4;
        if self.device_mem_is_host_visible {
            let buf = self.create_buffer(padded_bytes / 4)?;
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr(), buf.mapped as *mut u8, raw.len());
            }
            return Ok(buf);
        }

        // Discrete GPU path: allocate staging buffer (HOST_VISIBLE) + device buffer (DEVICE_LOCAL)
        unsafe {
            let staging = self.create_raw_buffer(
                padded_bytes as VkDeviceSize,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                false,
                true,
            )?;
            ptr::copy_nonoverlapping(raw.as_ptr(), staging.mapped as *mut u8, raw.len());

            let dev_buf = self.create_raw_buffer(
                padded_bytes as VkDeviceSize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                true,
                false,
            )?;

            let _guard = self
                .dispatch_lock
                .lock()
                .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
            check_vk((self.fns.vkResetCommandBuffer)(self.cmd_buf, 0))?;
            let begin = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            check_vk((self.fns.vkBeginCommandBuffer)(self.cmd_buf, &begin))?;
            let region = VkBufferCopy {
                srcOffset: 0,
                dstOffset: 0,
                size: padded_bytes as VkDeviceSize,
            };
            (self.fns.vkCmdCopyBuffer)(self.cmd_buf, staging.buffer, dev_buf.buffer, 1, &region);
            check_vk((self.fns.vkEndCommandBuffer)(self.cmd_buf))?;

            check_vk((self.fns.vkResetFences)(self.device, 1, &self.fence))?;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };
            check_vk((self.fns.vkQueueSubmit)(self.queue, 1, &submit, self.fence))?;
            check_vk((self.fns.vkWaitForFences)(
                self.device,
                1,
                &self.fence,
                1,
                u64::MAX,
            ))?;
            drop(staging);
            Ok(dev_buf)
        }
    }

    unsafe fn create_raw_buffer(
        &self,
        byte_size: VkDeviceSize,
        usage: VkFlags,
        prefer_device_local: bool,
        map: bool,
    ) -> Result<GpuBuffer> {
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: byte_size,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        check_vk((self.fns.vkCreateBuffer)(
            self.device,
            &bci,
            ptr::null(),
            &mut buffer,
        ))?;

        let mut req = VkMemoryRequirements::default();
        (self.fns.vkGetBufferMemoryRequirements)(self.device, buffer, &mut req);

        let mem_type = match self.find_memory_type(req.memoryTypeBits, prefer_device_local) {
            Ok(idx) => idx,
            Err(e) => {
                (self.fns.vkDestroyBuffer)(self.device, buffer, ptr::null());
                return Err(e);
            }
        };
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_type,
        };
        let mut memory: VkDeviceMemory = 0;
        if let Err(e) = check_vk((self.fns.vkAllocateMemory)(
            self.device,
            &alloc,
            ptr::null(),
            &mut memory,
        )) {
            (self.fns.vkDestroyBuffer)(self.device, buffer, ptr::null());
            return Err(e);
        }
        let mut gpu_buf = GpuBuffer {
            handle: Arc::clone(&self.handle),
            buffer,
            memory,
            mapped: ptr::null_mut(),
            capacity_floats: (byte_size / 4) as usize,
        };
        check_vk((self.fns.vkBindBufferMemory)(
            self.device,
            buffer,
            memory,
            0,
        ))?;

        if map {
            let mut mapped_ptr: *mut c_void = ptr::null_mut();
            check_vk((self.fns.vkMapMemory)(
                self.device,
                memory,
                0,
                byte_size,
                0,
                &mut mapped_ptr,
            ))?;
            gpu_buf.mapped = mapped_ptr as *mut f32;
        }

        Ok(gpu_buf)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nt_quantized_resident(
        &self,
        x: &[f32],
        w_gpu: &GpuBuffer,
        byte_offset: usize,
        qtype_id: u32,
        row_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if !matches!(qtype_id, 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30) {
            return Err(Error::Backend(format!(
                "unsupported GGML quantization type id {qtype_id} for Vulkan backend"
            )));
        }
        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch
            .a
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let (buf_c, c_ptr) = {
            let b = self.ensure_scratch(&mut scratch.c, m * n)?;
            (b.buffer, b.mapped)
        };

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            let pc = [
                m as u32,
                n as u32,
                k as u32,
                qtype_id,
                row_bytes as u32,
                0u32,
                byte_offset as u32,
            ];
            let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 28);
            let gx = (n as u32).min(65535);
            let gz = (n as u32).div_ceil(65535);
            self.dispatch_3buf(
                self.pl_matvec_quant,
                buf_a,
                w_gpu.buffer,
                buf_c,
                bytes,
                gx,
                m as u32,
                gz,
            )?;
            let mut out = vec![0.0f32; m * n];
            ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), m * n);
            Ok(out)
        }
    }

    fn ensure_scratch<'a>(
        &self,
        slot: &'a mut Option<GpuBuffer>,
        need: usize,
    ) -> Result<&'a GpuBuffer> {
        let realloc = match slot {
            Some(b) => b.capacity_floats < need,
            None => true,
        };
        if realloc {
            const LINEAR_STEP_FLOATS: usize = 4 * 1024 * 1024; // 16 MB
            let n = need.max(64);
            let cap = if n <= LINEAR_STEP_FLOATS {
                n.next_power_of_two()
            } else {
                n.div_ceil(LINEAR_STEP_FLOATS) * LINEAR_STEP_FLOATS
            };
            *slot = None;
            *slot = Some(self.create_buffer(cap)?);
        }
        slot.as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))
    }

    /// Free any cached Vulkan scratch buffers larger than `max_keep_bytes`.
    pub fn trim_scratch(&self, max_keep_bytes: usize) {
        let max_floats = max_keep_bytes / 4;
        if let Ok(mut sc) = self.dispatch_lock.lock() {
            let sc = &mut *sc;
            for slot in [&mut sc.a, &mut sc.b, &mut sc.c] {
                if slot
                    .as_ref()
                    .is_some_and(|b| b.capacity_floats > max_floats)
                {
                    *slot = None;
                }
            }
            for slot in &mut sc.slots {
                if slot
                    .as_ref()
                    .is_some_and(|b| b.capacity_floats > max_floats)
                {
                    *slot = None;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_3buf(
        &self,
        pipeline: (VkPipelineLayout, VkPipeline),
        buf0: VkBuffer,
        buf1: VkBuffer,
        buf2: VkBuffer,
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        let dummy = self.dummy_buf.as_ref().map(|b| b.buffer).unwrap_or(buf0);
        let infos = [buf0, buf1, buf2, dummy].map(|b| VkDescriptorBufferInfo {
            buffer: b,
            offset: 0,
            range: VK_WHOLE_SIZE,
        });
        let writes: [VkWriteDescriptorSet; 4] = std::array::from_fn(|i| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: self.desc_set,
            dstBinding: i as u32,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pImageInfo: ptr::null(),
            pBufferInfo: &infos[i],
            pTexelBufferView: ptr::null(),
        });
        (self.fns.vkUpdateDescriptorSets)(self.device, 4, writes.as_ptr(), 0, ptr::null());

        check_vk((self.fns.vkResetCommandBuffer)(self.cmd_buf, 0))?;
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        check_vk((self.fns.vkBeginCommandBuffer)(self.cmd_buf, &begin))?;
        (self.fns.vkCmdBindPipeline)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.1);
        (self.fns.vkCmdBindDescriptorSets)(
            self.cmd_buf,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline.0,
            0,
            1,
            &self.desc_set,
            0,
            ptr::null(),
        );
        (self.fns.vkCmdPushConstants)(
            self.cmd_buf,
            pipeline.0,
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            push_bytes.len() as u32,
            push_bytes.as_ptr() as *const c_void,
        );
        (self.fns.vkCmdDispatch)(self.cmd_buf, gx, gy, gz);
        check_vk((self.fns.vkEndCommandBuffer)(self.cmd_buf))?;

        check_vk((self.fns.vkResetFences)(self.device, 1, &self.fence))?;
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &self.cmd_buf,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        check_vk((self.fns.vkQueueSubmit)(self.queue, 1, &submit, self.fence))?;
        check_vk((self.fns.vkWaitForFences)(
            self.device,
            1,
            &self.fence,
            1,
            u64::MAX,
        ))?;
        Ok(())
    }

    pub fn matmul_nt_resident(
        &self,
        x: &[f32],
        w_gpu: &GpuBuffer,
        byte_offset: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch
            .a
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let (buf_c, c_ptr) = {
            let b = self.ensure_scratch(&mut scratch.c, m * n)?;
            (b.buffer, b.mapped)
        };

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            let w_elem_off = (byte_offset / 4) as u32;
            if m == 1 {
                let pc = [n as u32, k as u32, 0u32, w_elem_off];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16);
                let gx = (n as u32).min(65535);
                let gy = (n as u32).div_ceil(65535);
                self.dispatch_3buf(self.pl_matvec, buf_a, w_gpu.buffer, buf_c, bytes, gx, gy, 1)?;
            } else {
                let pc = [m as u32, n as u32, k as u32, 0u32, w_elem_off];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 20);
                self.dispatch_3buf(
                    self.pl_matmul,
                    buf_a,
                    w_gpu.buffer,
                    buf_c,
                    bytes,
                    (n as u32).div_ceil(16),
                    (m as u32).div_ceil(16),
                    1,
                )?;
            }
            let mut out = vec![0.0f32; m * n];
            ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), m * n);
            Ok(out)
        }
    }

    pub fn matmul_nt_host(
        &self,
        x: &[f32],
        w: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch
            .a
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let buf_b = self.ensure_scratch(&mut scratch.b, w.len())?.buffer;
        let b_ptr = scratch
            .b
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let (buf_c, c_ptr) = {
            let b = self.ensure_scratch(&mut scratch.c, m * n)?;
            (b.buffer, b.mapped)
        };

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            ptr::copy_nonoverlapping(w.as_ptr(), b_ptr, w.len());
            if m == 1 {
                let pc = [n as u32, k as u32, 0u32, 0u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16);
                let gx = (n as u32).min(65535);
                let gy = (n as u32).div_ceil(65535);
                self.dispatch_3buf(self.pl_matvec, buf_a, buf_b, buf_c, bytes, gx, gy, 1)?;
            } else {
                let pc = [m as u32, n as u32, k as u32, 0u32, 0u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 20);
                self.dispatch_3buf(
                    self.pl_matmul,
                    buf_a,
                    buf_b,
                    buf_c,
                    bytes,
                    (n as u32).div_ceil(16),
                    (m as u32).div_ceil(16),
                    1,
                )?;
            }
            let mut out = vec![0.0f32; m * n];
            ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), m * n);
            Ok(out)
        }
    }

    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch
            .a
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let buf_b = self.ensure_scratch(&mut scratch.b, dim.max(4))?.buffer;
        let b_ptr = scratch
            .b
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, x.len())?.buffer;
        let c_ptr = scratch
            .c
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;

        #[repr(C)]
        struct Pc {
            rows: u32,
            dim: u32,
            eps: f32,
            with_scale: u32,
        }
        let pc = Pc {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            with_scale: if weight.is_some() { 1 } else { 0 },
        };

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            if let Some(w) = weight {
                ptr::copy_nonoverlapping(w.as_ptr(), b_ptr, w.len());
            }
            let bytes = std::slice::from_raw_parts(&pc as *const Pc as *const u8, 16);
            let gx = (rows as u32).min(65535);
            let gy = (rows as u32).div_ceil(65535);
            self.dispatch_3buf(self.pl_rmsnorm, buf_a, buf_b, buf_c, bytes, gx, gy, 1)?;
            let mut out = vec![0.0f32; x.len()];
            ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), x.len());
            Ok(out)
        }
    }

    pub fn geglu(&self, gate: &[f32], up: &[f32], is_silu: bool) -> Result<Vec<f32>> {
        let len = gate.len();
        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let (buf_a, a_ptr) = {
            let b = self.ensure_scratch(&mut scratch.a, len)?;
            (b.buffer, b.mapped)
        };
        let (buf_b, b_ptr) = {
            let b = self.ensure_scratch(&mut scratch.b, len)?;
            (b.buffer, b.mapped)
        };
        let (buf_c, c_ptr) = {
            let b = self.ensure_scratch(&mut scratch.c, len)?;
            (b.buffer, b.mapped)
        };

        let pc = [len as u32, if is_silu { 1u32 } else { 0u32 }];
        unsafe {
            ptr::copy_nonoverlapping(gate.as_ptr(), a_ptr, len);
            ptr::copy_nonoverlapping(up.as_ptr(), b_ptr, len);
            let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
            let wgs = (len as u32).div_ceil(64);
            let gx = wgs.min(65535);
            let gy = wgs.div_ceil(65535);
            self.dispatch_3buf(self.pl_geglu, buf_a, buf_b, buf_c, bytes, gx, gy, 1)?;
            let mut out = vec![0.0f32; len];
            ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), len);
            Ok(out)
        }
    }

    /// Ensure a persistent interleaved packed-F16 KV buffer (`num_slots * kv_dim` u32s,
    /// where each `(slot, kvh)` stores `head_dim/2` u32s of K followed by `head_dim/2` u32s of V)
    /// has at least `need_u32s` capacity, growing in `min_u32s` steps.
    pub(crate) fn ensure_kv_buf(
        &self,
        slot: &mut Option<GpuBuffer>,
        old_u32s: usize,
        need_u32s: usize,
        min_u32s: usize,
    ) -> Result<()> {
        if slot
            .as_ref()
            .is_some_and(|b| b.capacity_floats >= need_u32s)
        {
            return Ok(());
        }
        let step = min_u32s.max(64);
        let new_cap = need_u32s.max(step).div_ceil(step) * step;
        let new_buf = self.create_buffer(new_cap)?;
        if old_u32s > 0 {
            if let Some(old_buf) = slot.as_ref() {
                let copy_n = old_u32s.min(old_buf.capacity_floats).min(new_cap);
                unsafe {
                    ptr::copy_nonoverlapping(old_buf.mapped, new_buf.mapped, copy_n);
                }
            }
        }
        *slot = Some(new_buf);
        Ok(())
    }

    /// Pack newly computed F32 K/V slices into interleaved F16 (`u32` pairs) directly in host-visible Vulkan KV buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_kv_f16(
        &self,
        kv_buf: &GpuBuffer,
        new_k: &[f32],
        new_v: &[f32],
        past_len: usize,
        add_tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        ring_cap: usize,
    ) {
        let half_hd = head_dim / 2;
        let kv_ptr = kv_buf.mapped as *mut u32;
        for t in 0..add_tokens {
            let slot = if ring_cap > 0 {
                (past_len + t) % ring_cap
            } else {
                past_len + t
            };
            for kvh in 0..num_kv_heads {
                let src_base = (t * num_kv_heads + kvh) * head_dim;
                let dst_base = (slot * num_kv_heads + kvh) * head_dim;
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(kv_ptr.add(dst_base), head_dim);
                    for p in 0..half_hd {
                        let k0 = crate::formats::safetensors::f32_to_f16(new_k[src_base + p * 2]);
                        let k1 =
                            crate::formats::safetensors::f32_to_f16(new_k[src_base + p * 2 + 1]);
                        dst[p] = (k0 as u32) | ((k1 as u32) << 16);

                        let v0 = crate::formats::safetensors::f32_to_f16(new_v[src_base + p * 2]);
                        let v1 =
                            crate::formats::safetensors::f32_to_f16(new_v[src_base + p * 2 + 1]);
                        dst[half_hd + p] = (v0 as u32) | ((v1 as u32) << 16);
                    }
                }
            }
        }
    }

    /// Extract separate F16 K and V byte vectors from the interleaved Vulkan KV buffer (for `KvSnapshot`).
    pub(crate) fn read_kv_f16_bytes(
        &self,
        kv_buf: &GpuBuffer,
        stored_slots: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let half_hd = head_dim / 2;
        let total_u32 = stored_slots * num_kv_heads * head_dim;
        let n_bytes = stored_slots * num_kv_heads * head_dim * 2;
        let mut k_bytes = Vec::with_capacity(n_bytes);
        let mut v_bytes = Vec::with_capacity(n_bytes);
        if total_u32 == 0 || total_u32 > kv_buf.capacity_floats {
            return (k_bytes, v_bytes);
        }
        let kv_ptr = kv_buf.mapped as *const u32;
        for slot in 0..stored_slots {
            for kvh in 0..num_kv_heads {
                let base = (slot * num_kv_heads + kvh) * head_dim;
                unsafe {
                    let src = std::slice::from_raw_parts(kv_ptr.add(base), head_dim);
                    for &w in &src[..half_hd] {
                        k_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                    for &w in &src[half_hd..head_dim] {
                        v_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        (k_bytes, v_bytes)
    }

    /// Restore separate F16 K and V byte slices into the interleaved Vulkan KV buffer.
    pub(crate) fn write_kv_f16_bytes(
        &self,
        kv_buf: &GpuBuffer,
        k_bytes: &[u8],
        v_bytes: &[u8],
        stored_slots: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) {
        let half_hd = head_dim / 2;
        let kv_ptr = kv_buf.mapped as *mut u32;
        let k_u32 = k_bytes.as_chunks::<4>().0;
        let v_u32 = v_bytes.as_chunks::<4>().0;
        for slot in 0..stored_slots {
            for kvh in 0..num_kv_heads {
                let src_idx = (slot * num_kv_heads + kvh) * half_hd;
                let dst_base = (slot * num_kv_heads + kvh) * head_dim;
                if src_idx + half_hd > k_u32.len() || src_idx + half_hd > v_u32.len() {
                    break;
                }
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(kv_ptr.add(dst_base), head_dim);
                    for p in 0..half_hd {
                        dst[p] = u32::from_le_bytes(k_u32[src_idx + p]);
                        dst[half_hd + p] = u32::from_le_bytes(v_u32[src_idx + p]);
                    }
                }
            }
        }
    }

    /// Quantize newly computed F32 K/V slices into padded-Q8_0 (9 u32s per 32 floats) interleaved in Vulkan KV buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_kv_q8_0(
        &self,
        kv_buf: &GpuBuffer,
        new_k: &[f32],
        new_v: &[f32],
        past_len: usize,
        add_tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        ring_cap: usize,
    ) {
        let nb = head_dim / 32;
        let q8_head_u32 = nb * 9;
        let stride_u32 = q8_head_u32 * 2;
        let kv_ptr = kv_buf.mapped as *mut u32;
        let mut tmp_k = vec![0u8; nb * 34];
        let mut tmp_v = vec![0u8; nb * 34];
        for t in 0..add_tokens {
            let slot = if ring_cap > 0 {
                (past_len + t) % ring_cap
            } else {
                past_len + t
            };
            for kvh in 0..num_kv_heads {
                let src_base = (t * num_kv_heads + kvh) * head_dim;
                crate::backend::cpu::quantize_row_q8_0_bytes(
                    &new_k[src_base..src_base + head_dim],
                    &mut tmp_k,
                );
                crate::backend::cpu::quantize_row_q8_0_bytes(
                    &new_v[src_base..src_base + head_dim],
                    &mut tmp_v,
                );
                let dst_base = (slot * num_kv_heads + kvh) * stride_u32;
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(kv_ptr.add(dst_base), stride_u32);
                    for b in 0..nb {
                        let kb = &tmp_k[b * 34..(b + 1) * 34];
                        let vb = &tmp_v[b * 34..(b + 1) * 34];
                        let ko = b * 9;
                        let vo = q8_head_u32 + b * 9;
                        dst[ko] = u16::from_le_bytes([kb[0], kb[1]]) as u32;
                        dst[vo] = u16::from_le_bytes([vb[0], vb[1]]) as u32;
                        for w in 0..8 {
                            dst[ko + 1 + w] = u32::from_le_bytes([
                                kb[2 + w * 4],
                                kb[3 + w * 4],
                                kb[4 + w * 4],
                                kb[5 + w * 4],
                            ]);
                            dst[vo + 1 + w] = u32::from_le_bytes([
                                vb[2 + w * 4],
                                vb[3 + w * 4],
                                vb[4 + w * 4],
                                vb[5 + w * 4],
                            ]);
                        }
                    }
                }
            }
        }
    }

    /// Extract separate standard 34-byte GGML Q8_0 K and V byte vectors from the interleaved Vulkan KV buffer.
    pub(crate) fn read_kv_q8_0_bytes(
        &self,
        kv_buf: &GpuBuffer,
        stored_slots: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let nb = head_dim / 32;
        let q8_head_u32 = nb * 9;
        let stride_u32 = q8_head_u32 * 2;
        let total_u32 = stored_slots * num_kv_heads * stride_u32;
        let n_bytes = stored_slots * num_kv_heads * nb * 34;
        let mut k_bytes = Vec::with_capacity(n_bytes);
        let mut v_bytes = Vec::with_capacity(n_bytes);
        if total_u32 == 0 || total_u32 > kv_buf.capacity_floats {
            return (k_bytes, v_bytes);
        }
        let kv_ptr = kv_buf.mapped as *const u32;
        for slot in 0..stored_slots {
            for kvh in 0..num_kv_heads {
                let base = (slot * num_kv_heads + kvh) * stride_u32;
                unsafe {
                    let src = std::slice::from_raw_parts(kv_ptr.add(base), stride_u32);
                    for b in 0..nb {
                        let ko = b * 9;
                        let vo = q8_head_u32 + b * 9;
                        k_bytes.extend_from_slice(&(src[ko] as u16).to_le_bytes());
                        v_bytes.extend_from_slice(&(src[vo] as u16).to_le_bytes());
                        for w in 0..8 {
                            k_bytes.extend_from_slice(&src[ko + 1 + w].to_le_bytes());
                            v_bytes.extend_from_slice(&src[vo + 1 + w].to_le_bytes());
                        }
                    }
                }
            }
        }
        (k_bytes, v_bytes)
    }

    /// Restore separate standard 34-byte GGML Q8_0 K and V byte slices into the interleaved Vulkan KV buffer.
    pub(crate) fn write_kv_q8_0_bytes(
        &self,
        kv_buf: &GpuBuffer,
        k_bytes: &[u8],
        v_bytes: &[u8],
        stored_slots: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) {
        let nb = head_dim / 32;
        let q8_head_u32 = nb * 9;
        let stride_u32 = q8_head_u32 * 2;
        let head_bytes = nb * 34;
        let kv_ptr = kv_buf.mapped as *mut u32;
        for slot in 0..stored_slots {
            for kvh in 0..num_kv_heads {
                let src_byte = (slot * num_kv_heads + kvh) * head_bytes;
                if src_byte + head_bytes > k_bytes.len() || src_byte + head_bytes > v_bytes.len() {
                    break;
                }
                let dst_base = (slot * num_kv_heads + kvh) * stride_u32;
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(kv_ptr.add(dst_base), stride_u32);
                    for b in 0..nb {
                        let kb = &k_bytes[src_byte + b * 34..src_byte + (b + 1) * 34];
                        let vb = &v_bytes[src_byte + b * 34..src_byte + (b + 1) * 34];
                        let ko = b * 9;
                        let vo = q8_head_u32 + b * 9;
                        dst[ko] = u16::from_le_bytes([kb[0], kb[1]]) as u32;
                        dst[vo] = u16::from_le_bytes([vb[0], vb[1]]) as u32;
                        for w in 0..8 {
                            dst[ko + 1 + w] = u32::from_le_bytes([
                                kb[2 + w * 4],
                                kb[3 + w * 4],
                                kb[4 + w * 4],
                                kb[5 + w * 4],
                            ]);
                            dst[vo + 1 + w] = u32::from_le_bytes([
                                vb[2 + w * 4],
                                vb[3 + w * 4],
                                vb[4 + w * 4],
                                vb[5 + w * 4],
                            ]);
                        }
                    }
                }
            }
        }
    }

    /// GPU-accelerated causal / sliding-window GQA attention over persistent packed-F16 or Q8_0 Vulkan KV cache.
    /// Uses FlashDecoding Split-KV for single-token decode (`seq_len == 1`) with `kv_len >= 128`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention(
        &self,
        q: &[f32],
        kv_buf: &GpuBuffer,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        kv_ring_cap: usize,
        kv_is_q8: bool,
    ) -> Result<Vec<f32>> {
        if head_dim > 512 || !head_dim.is_multiple_of(2) {
            return Err(Error::Backend(format!(
                "Vulkan gqa_attn requires even head_dim <= 512, got {head_dim}"
            )));
        }

        let kv_len = match sliding_window {
            Some(w) => (past_len + 1).min(total_kv).min(w),
            None => (past_len + 1).min(total_kv),
        };
        let kv_groups = num_heads / num_kv_heads.max(1);
        let use_gqa_group = seq_len == 1 && kv_groups >= 4 && kv_len >= 256;
        let num_splits = if use_gqa_group {
            (kv_len / 32).clamp(4, 32)
        } else if seq_len == 1 && kv_len >= 128 {
            (kv_len / 64).clamp(2, 32)
        } else {
            1
        };

        let mut scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        let buf_q = self.ensure_scratch(&mut scratch.a, q.len().max(4))?.buffer;
        let q_ptr = scratch
            .a
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
            .mapped;

        #[repr(C)]
        struct GqaPc {
            seq_len: u32,
            past_len: u32,
            total_kv: u32,
            num_heads: u32,
            num_kv_heads: u32,
            head_dim: u32,
            sliding_window: u32,
            kv_ring_cap: u32,
            num_splits: u32,
            kv_is_q8: u32,
            use_vis_bidir: u32,
        }
        let pc = GqaPc {
            seq_len: seq_len as u32,
            past_len: past_len as u32,
            total_kv: total_kv as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            sliding_window: sliding_window.unwrap_or(0) as u32,
            kv_ring_cap: kv_ring_cap as u32,
            num_splits: num_splits as u32,
            kv_is_q8: u32::from(kv_is_q8),
            use_vis_bidir: 0,
        };

        unsafe {
            ptr::copy_nonoverlapping(q.as_ptr(), q_ptr, q.len());
            let pc_bytes = std::slice::from_raw_parts(
                &pc as *const GqaPc as *const u8,
                std::mem::size_of::<GqaPc>(),
            );

            if num_splits > 1 {
                let split_floats = num_heads * num_splits * (2 + head_dim);
                let buf_sp = self.ensure_scratch(&mut scratch.b, split_floats)?.buffer;
                let buf_o = self.ensure_scratch(&mut scratch.c, q.len().max(4))?.buffer;
                let o_ptr = scratch
                    .c
                    .as_ref()
                    .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
                    .mapped;

                // Stage 1: Split-KV attention
                let (pl_stage1, grid_y) = if use_gqa_group {
                    (
                        self.pl_gqa_attn_gqa,
                        (num_kv_heads * kv_groups.div_ceil(4)) as u32,
                    )
                } else {
                    (self.pl_gqa_attn, num_heads as u32)
                };
                self.dispatch_3buf(
                    pl_stage1,
                    buf_q,
                    kv_buf.buffer,
                    buf_sp,
                    pc_bytes,
                    num_splits as u32,
                    grid_y,
                    1,
                )?;

                // Stage 2: Log-sum-exp reduction across splits
                let rpc = [num_heads as u32, head_dim as u32, num_splits as u32];
                let rpc_bytes = std::slice::from_raw_parts(rpc.as_ptr() as *const u8, 12);
                self.dispatch_3buf(
                    self.pl_gqa_attn_reduce,
                    buf_sp,
                    buf_q,
                    buf_o,
                    rpc_bytes,
                    num_heads as u32,
                    1,
                    1,
                )?;

                let mut out = vec![0.0f32; q.len()];
                ptr::copy_nonoverlapping(o_ptr, out.as_mut_ptr(), q.len());
                Ok(out)
            } else {
                let buf_o = self.ensure_scratch(&mut scratch.c, q.len().max(4))?.buffer;
                let o_ptr = scratch
                    .c
                    .as_ref()
                    .ok_or_else(|| Error::Backend("Vulkan scratch buffer missing".into()))?
                    .mapped;
                self.dispatch_3buf(
                    self.pl_gqa_attn,
                    buf_q,
                    kv_buf.buffer,
                    buf_o,
                    pc_bytes,
                    seq_len as u32,
                    num_heads as u32,
                    1,
                )?;
                let mut out = vec![0.0f32; q.len()];
                ptr::copy_nonoverlapping(o_ptr, out.as_mut_ptr(), q.len());
                Ok(out)
            }
        }
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.vkDeviceWaitIdle)(self.device);
            // Drop scratch buffers before destroying device
            if let Ok(mut s) = self.dispatch_lock.lock() {
                s.a = None;
                s.b = None;
                s.c = None;
                for slot in &mut s.slots {
                    *slot = None;
                }
            }
            self.dummy_buf = None;
            for (layout, pl) in [
                self.pl_matmul,
                self.pl_matvec,
                self.pl_matvec_quant,
                self.pl_rmsnorm,
                self.pl_rmsnorm_residual,
                self.pl_rmsnorm_rope_kv,
                self.pl_geglu,
                self.pl_elementwise,
                self.pl_gqa_attn,
                self.pl_gqa_attn_gqa,
                self.pl_gqa_attn_reduce,
                self.pl_moe_topk,
                self.pl_moe_gate_up,
                self.pl_moe_down_reduce,
                self.pl_argmax,
            ] {
                (self.fns.vkDestroyPipeline)(self.device, pl, ptr::null());
                (self.fns.vkDestroyPipelineLayout)(self.device, layout, ptr::null());
            }
            (self.fns.vkDestroyFence)(self.device, self.fence, ptr::null());
            (self.fns.vkDestroyCommandPool)(self.device, self.cmd_pool, ptr::null());
            (self.fns.vkDestroyDescriptorPool)(self.device, self.desc_pool, ptr::null());
            (self.fns.vkDestroyDescriptorSetLayout)(self.device, self.desc_layout, ptr::null());
            // `self.handle: Arc<VulkanDeviceHandle>` destroys `VkDevice` and `VkInstance`
            // only once every `GpuBuffer` referencing it has been dropped.
        }
    }
}

fn check_vk(res: VkResult) -> Result<()> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(Error::Backend(format!(
            "Vulkan call failed with code {res}"
        )))
    }
}

unsafe fn create_pipeline(
    fns: &VkFns,
    device: VkDevice,
    desc_layout: VkDescriptorSetLayout,
    spv: &[u8],
    push_size: u32,
) -> Result<(VkPipelineLayout, VkPipeline)> {
    // Copy to u32-aligned buffer for SPIR-V
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let sm_ci = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        codeSize: words.len() * 4,
        pCode: words.as_ptr(),
    };
    let mut module: VkShaderModule = 0;
    check_vk((fns.vkCreateShaderModule)(
        device,
        &sm_ci,
        ptr::null(),
        &mut module,
    ))?;

    let pcr = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: push_size,
    };
    let pl_ci = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &desc_layout,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &pcr,
    };
    let mut layout: VkPipelineLayout = 0;
    check_vk((fns.vkCreatePipelineLayout)(
        device,
        &pl_ci,
        ptr::null(),
        &mut layout,
    ))?;

    let entry = c"main";
    let cp_ci = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: entry.as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        layout,
        basePipelineHandle: 0,
        basePipelineIndex: -1,
    };
    let mut pipeline: VkPipeline = 0;
    let res = (fns.vkCreateComputePipelines)(device, 0, 1, &cp_ci, ptr::null(), &mut pipeline);
    (fns.vkDestroyShaderModule)(device, module, ptr::null());
    check_vk(res)?;

    Ok((layout, pipeline))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_gqa_attention_matches_cpu_full_and_split_kv() {
        let Ok(vk) = VulkanBackend::new() else {
            return; // No Vulkan GPU available
        };
        let num_heads = 8;
        let num_kv_heads = 2;
        let head_dim = 64;
        let total_kv = 400;
        let kv_dim = num_kv_heads * head_dim;

        let q_pre: Vec<f32> = (0..17 * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let k_f32: Vec<f32> = (0..total_kv * kv_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();
        let v_f32: Vec<f32> = (0..total_kv * kv_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();

        // Round K/V to F16 for exact CPU reference comparison
        let k_q: Vec<f32> = k_f32
            .iter()
            .map(|&x| {
                crate::formats::safetensors::f16_to_f32(crate::formats::safetensors::f32_to_f16(x))
            })
            .collect();
        let v_q: Vec<f32> = v_f32
            .iter()
            .map(|&x| {
                crate::formats::safetensors::f16_to_f32(crate::formats::safetensors::f32_to_f16(x))
            })
            .collect();

        let mut kv_buf = None;
        vk.ensure_kv_buf(&mut kv_buf, 0, total_kv * kv_dim, 512 * kv_dim)
            .unwrap();
        vk.append_kv_f16(
            kv_buf.as_ref().unwrap(),
            &k_f32,
            &v_f32,
            0,
            total_kv,
            num_kv_heads,
            head_dim,
            0,
        );

        // 1. Prefill (seq_len = 17, past_len = 0)
        let got_pre = vk
            .gqa_attention(
                &q_pre,
                kv_buf.as_ref().unwrap(),
                17,
                0,
                17,
                num_heads,
                num_kv_heads,
                head_dim,
                None,
                0,
                false,
            )
            .unwrap();
        let exp_pre = crate::backend::cpu::causal_gqa_attention(
            &q_pre,
            &k_q,
            &v_q,
            17,
            0,
            17,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            4,
        );
        let max_pre = got_pre
            .iter()
            .zip(exp_pre.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_pre < 1e-5, "vulkan prefill gqa max_diff={max_pre}");

        // 2. Split-KV decode (seq_len = 1, past_len = 399, total_kv = 400)
        let q_dec = &q_pre[..num_heads * head_dim];
        let got_dec = vk
            .gqa_attention(
                q_dec,
                kv_buf.as_ref().unwrap(),
                1,
                total_kv - 1,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                None,
                0,
                false,
            )
            .unwrap();
        let exp_dec = crate::backend::cpu::causal_gqa_attention(
            q_dec,
            &k_q,
            &v_q,
            1,
            total_kv - 1,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            4,
        );
        let max_dec = got_dec
            .iter()
            .zip(exp_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dec < 1e-5,
            "vulkan split-kv decode gqa max_diff={max_dec}"
        );

        // 3. Sliding-window ring buffer with wrap-around + Split-KV decode
        let sw = 256;
        let ring_cap = 320;
        let mut ring_buf = None;
        vk.ensure_kv_buf(&mut ring_buf, 0, ring_cap * kv_dim, ring_cap * kv_dim)
            .unwrap();
        vk.append_kv_f16(
            ring_buf.as_ref().unwrap(),
            &k_f32,
            &v_f32,
            0,
            total_kv,
            num_kv_heads,
            head_dim,
            ring_cap,
        );
        let mut k_ring = vec![0.0f32; ring_cap * kv_dim];
        let mut v_ring = vec![0.0f32; ring_cap * kv_dim];
        for ki in 0..total_kv {
            let slot = ki % ring_cap;
            k_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&k_q[ki * kv_dim..(ki + 1) * kv_dim]);
            v_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&v_q[ki * kv_dim..(ki + 1) * kv_dim]);
        }
        let got_sw = vk
            .gqa_attention(
                q_dec,
                ring_buf.as_ref().unwrap(),
                1,
                total_kv - 1,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                Some(sw),
                ring_cap,
                false,
            )
            .unwrap();
        let exp_sw = crate::backend::cpu::causal_gqa_attention(
            q_dec,
            &k_ring,
            &v_ring,
            1,
            total_kv - 1,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(sw),
            None,
            ring_cap,
            4,
        );
        let max_sw = got_sw
            .iter()
            .zip(exp_sw.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sw < 1e-5, "vulkan sliding ring gqa max_diff={max_sw}");

        // 4. Q8_0 KV cache Split-KV decode parity vs CPU Q8_0 KV attention
        let q8_tok_u32s = num_kv_heads * (head_dim / 32) * 18;
        let mut q8_buf = None;
        vk.ensure_kv_buf(
            &mut q8_buf,
            0,
            total_kv * q8_tok_u32s,
            total_kv * q8_tok_u32s,
        )
        .unwrap();
        vk.append_kv_q8_0(
            q8_buf.as_ref().unwrap(),
            &k_f32,
            &v_f32,
            0,
            total_kv,
            num_kv_heads,
            head_dim,
            0,
        );
        let got_q8 = vk
            .gqa_attention(
                q_dec,
                q8_buf.as_ref().unwrap(),
                1,
                total_kv - 1,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                None,
                0,
                true,
            )
            .unwrap();
        let (k_q8_cpu, v_q8_cpu) =
            vk.read_kv_q8_0_bytes(q8_buf.as_ref().unwrap(), total_kv, num_kv_heads, head_dim);
        let exp_q8 = crate::backend::cpu::causal_gqa_attention_kv(
            q_dec,
            crate::backend::cpu::CpuKvRef::Q8_0(&k_q8_cpu, &v_q8_cpu),
            1,
            total_kv - 1,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            4,
        );
        let max_q8 = got_q8
            .iter()
            .zip(exp_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q8 < 1e-4, "vulkan q8_0 split-kv gqa max_diff={max_q8}");
    }

    #[test]
    fn vulkan_gqa_grouped_decode_matches_cpu() {
        let Ok(vk) = VulkanBackend::new() else {
            return;
        };
        // Exercises the GQA KV-head grouped Split-KV shader (kv_groups >= 4, kv_len >= 256)
        // across Gemma 4 ratios (4, 8, 16), tail-masked non-multiple-of-4 (6), head_dim 256/512,
        // sliding-window ring wrap, and both F16 & Q8_0 KV caches.
        struct GqaCase {
            label: &'static str,
            num_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            total_kv: usize,
            sw: Option<usize>,
            ring_cap: usize,
        }
        let cases = [
            GqaCase {
                label: "gqa4_hd256",
                num_heads: 8,
                num_kv_heads: 2,
                head_dim: 256,
                total_kv: 300,
                sw: None,
                ring_cap: 0,
            },
            GqaCase {
                label: "gqa6_tail_hd256",
                num_heads: 12,
                num_kv_heads: 2,
                head_dim: 256,
                total_kv: 300,
                sw: None,
                ring_cap: 0,
            },
            GqaCase {
                label: "gqa8_hd512",
                num_heads: 16,
                num_kv_heads: 2,
                head_dim: 512,
                total_kv: 320,
                sw: None,
                ring_cap: 0,
            },
            GqaCase {
                label: "gqa16_mqa_hd512",
                num_heads: 16,
                num_kv_heads: 1,
                head_dim: 512,
                total_kv: 300,
                sw: None,
                ring_cap: 0,
            },
            GqaCase {
                label: "gqa8_ring_sw260",
                num_heads: 8,
                num_kv_heads: 1,
                head_dim: 256,
                total_kv: 400,
                sw: Some(260),
                ring_cap: 280,
            },
        ];

        for c in &cases {
            let GqaCase {
                label,
                num_heads,
                num_kv_heads,
                head_dim,
                total_kv,
                sw,
                ring_cap,
            } = *c;
            let q: Vec<f32> = (0..num_heads * head_dim)
                .map(|i| ((i as f32) * 0.017).sin() * 0.2)
                .collect();
            let k_f32: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                .collect();
            let v_f32: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();

            // 1. F16 KV cache
            let cap = if ring_cap > 0 { ring_cap } else { total_kv };
            let tok_u32s = num_kv_heads * head_dim;
            let mut f16_buf = None;
            vk.ensure_kv_buf(&mut f16_buf, 0, cap * tok_u32s, cap * tok_u32s)
                .unwrap();
            vk.append_kv_f16(
                f16_buf.as_ref().unwrap(),
                &k_f32,
                &v_f32,
                0,
                total_kv,
                num_kv_heads,
                head_dim,
                ring_cap,
            );
            let got_f16 = vk
                .gqa_attention(
                    &q,
                    f16_buf.as_ref().unwrap(),
                    1,
                    total_kv - 1,
                    total_kv,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    sw,
                    ring_cap,
                    false,
                )
                .unwrap();
            let kv_dim = num_kv_heads * head_dim;
            let k_q: Vec<f32> = k_f32
                .iter()
                .map(|&x| {
                    crate::formats::safetensors::f16_to_f32(
                        crate::formats::safetensors::f32_to_f16(x),
                    )
                })
                .collect();
            let v_q: Vec<f32> = v_f32
                .iter()
                .map(|&x| {
                    crate::formats::safetensors::f16_to_f32(
                        crate::formats::safetensors::f32_to_f16(x),
                    )
                })
                .collect();
            let (k_cpu, v_cpu) = if ring_cap > 0 {
                let mut kr = vec![0.0f32; ring_cap * kv_dim];
                let mut vr = vec![0.0f32; ring_cap * kv_dim];
                for ki in 0..total_kv {
                    let slot = ki % ring_cap;
                    kr[slot * kv_dim..(slot + 1) * kv_dim]
                        .copy_from_slice(&k_q[ki * kv_dim..(ki + 1) * kv_dim]);
                    vr[slot * kv_dim..(slot + 1) * kv_dim]
                        .copy_from_slice(&v_q[ki * kv_dim..(ki + 1) * kv_dim]);
                }
                (kr, vr)
            } else {
                (k_q, v_q)
            };
            let exp_f16 = crate::backend::cpu::causal_gqa_attention(
                &q,
                &k_cpu,
                &v_cpu,
                1,
                total_kv - 1,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                sw,
                None,
                ring_cap,
                4,
            );
            let max_f16 = got_f16
                .iter()
                .zip(exp_f16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_f16 < 1e-4,
                "vulkan grouped F16 {label}: max_diff={max_f16}"
            );

            // 2. Q8_0 KV cache
            let q8_tok_u32s = num_kv_heads * (head_dim / 32) * 18;
            let mut q8_buf = None;
            vk.ensure_kv_buf(&mut q8_buf, 0, cap * q8_tok_u32s, cap * q8_tok_u32s)
                .unwrap();
            vk.append_kv_q8_0(
                q8_buf.as_ref().unwrap(),
                &k_f32,
                &v_f32,
                0,
                total_kv,
                num_kv_heads,
                head_dim,
                ring_cap,
            );
            let got_q8 = vk
                .gqa_attention(
                    &q,
                    q8_buf.as_ref().unwrap(),
                    1,
                    total_kv - 1,
                    total_kv,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    sw,
                    ring_cap,
                    true,
                )
                .unwrap();
            let (k_q8_cpu, v_q8_cpu) =
                vk.read_kv_q8_0_bytes(q8_buf.as_ref().unwrap(), cap, num_kv_heads, head_dim);
            let exp_q8 = crate::backend::cpu::causal_gqa_attention_kv(
                &q,
                crate::backend::cpu::CpuKvRef::Q8_0(&k_q8_cpu, &v_q8_cpu),
                1,
                total_kv - 1,
                total_kv,
                num_heads,
                num_kv_heads,
                head_dim,
                sw,
                None,
                ring_cap,
                4,
            );
            let max_q8 = got_q8
                .iter()
                .zip(exp_q8.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_q8 < 1e-4,
                "vulkan grouped Q8_0 {label}: max_diff={max_q8}"
            );
        }
    }

    #[test]
    fn vulkan_session_ops_match_cpu() {
        let Ok(vk) = VulkanBackend::new() else {
            return;
        };
        // 1. rmsnorm_residual_add
        let rows = 17usize;
        let d = 64usize;
        let eps = 1e-6f32;
        let out_scale = 0.95f32;
        let x: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w: Vec<f32> = (0..d)
            .map(|i| 1.0 + ((i as f32) * 0.07).cos() * 0.1)
            .collect();
        let h_init: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.19).cos()).collect();
        let w_gpu = vk.create_buffer_with_data(&w).unwrap();
        let got_h = {
            let mut sess = vk.begin_session().unwrap();
            let bx = sess.ensure_slot(VK_SCRATCH_TMP, rows * d * 4).unwrap();
            let bh = sess.ensure_slot(VK_SCRATCH_H, rows * d * 4).unwrap();
            sess.write_f32(bx, &x);
            sess.write_f32(bh, &h_init);
            sess.rmsnorm_residual_add(bx, Some(&w_gpu), bh, rows, d, eps, out_scale)
                .unwrap();
            sess.read_f32(bh, 0, rows * d).unwrap()
        };
        let mut exp_h = h_init.clone();
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let ms: f32 = xr.iter().map(|v| v * v).sum::<f32>() / (d as f32);
            let inv = (ms + eps).sqrt().recip();
            for i in 0..d {
                exp_h[r * d + i] = (exp_h[r * d + i] + xr[i] * inv * w[i]) * out_scale;
            }
        }
        let max_rr = got_h
            .iter()
            .zip(exp_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_rr < 1e-5, "rmsnorm_residual max_diff={max_rr}");

        // 2. rmsnorm_rope_kv (Q mode=0 and KV F16 mode=1)
        let seq_len = 65usize;
        let nh = 4usize;
        let hd = 32usize;
        let inv_freq: Vec<f32> = (0..hd / 2)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / (hd as f32)))
            .collect();
        let q_in: Vec<f32> = (0..seq_len * nh * hd)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let qn: Vec<f32> = (0..hd)
            .map(|i| 1.0 + ((i as f32) * 0.05).sin() * 0.1)
            .collect();
        let qn_gpu = vk.create_buffer_with_data(&qn).unwrap();
        let freq_gpu = vk.create_buffer_with_data(&inv_freq).unwrap();
        let got_q = {
            let mut sess = vk.begin_session().unwrap();
            let bq = sess.ensure_slot(VK_SCRATCH_Q, q_in.len() * 4).unwrap();
            sess.write_f32(bq, &q_in);
            sess.rmsnorm_rope_kv(
                bq,
                Some(&qn_gpu),
                Some(&freq_gpu),
                bq.raw,
                seq_len,
                0,
                nh,
                hd,
                eps,
                0,
                false,
                0,
            )
            .unwrap();
            sess.read_f32(bq, 0, q_in.len()).unwrap()
        };
        let mut exp_q = vec![0.0f32; q_in.len()];
        for t in 0..seq_len {
            for h in 0..nh {
                let base = (t * nh + h) * hd;
                let ms: f32 =
                    q_in[base..base + hd].iter().map(|v| v * v).sum::<f32>() / (hd as f32);
                let inv = (ms + eps).sqrt().recip();
                for i in 0..hd / 2 {
                    let x0 = q_in[base + i] * inv * qn[i];
                    let x1 = q_in[base + hd / 2 + i] * inv * qn[hd / 2 + i];
                    let (s, c) = ((t as f32) * inv_freq[i]).sin_cos();
                    exp_q[base + i] = x0 * c - x1 * s;
                    exp_q[base + hd / 2 + i] = x0 * s + x1 * c;
                }
            }
        }
        let max_q = got_q
            .iter()
            .zip(exp_q.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q < 1e-4, "rmsnorm_rope_kv Q max_diff={max_q}");

        // 3. rmsnorm_rope_kv (KV F16 mode=1) + gqa_attention in a single session
        let nkvh = 2usize;
        let k_in: Vec<f32> = (0..seq_len * nkvh * hd)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect();
        let v_in: Vec<f32> = (0..seq_len * nkvh * hd)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let mut kv_sess = None;
        let got_o = {
            let mut sess = vk.begin_session().unwrap();
            let bq = sess.ensure_slot(VK_SCRATCH_Q, q_in.len() * 4).unwrap();
            let bk = sess.ensure_slot(VK_SCRATCH_K, k_in.len() * 4).unwrap();
            let bv = sess.ensure_slot(VK_SCRATCH_V, v_in.len() * 4).unwrap();
            let bo = sess
                .ensure_slot(VK_SCRATCH_ATTN_OUT, q_in.len() * 4)
                .unwrap();
            let bsp = sess
                .ensure_slot(VK_SCRATCH_ATTN_SPLIT, nh * 32 * (2 + hd) * 4)
                .unwrap();
            sess.ensure_kv_buf(&mut kv_sess, 0, seq_len * nkvh * hd, 512 * nkvh * hd)
                .unwrap();
            sess.write_f32(bq, &q_in);
            sess.write_f32(bk, &k_in);
            sess.write_f32(bv, &v_in);
            sess.rmsnorm_rope_kv(
                bq,
                Some(&qn_gpu),
                Some(&freq_gpu),
                bq.raw,
                seq_len,
                0,
                nh,
                hd,
                eps,
                0,
                false,
                0,
            )
            .unwrap();
            let kv_raw = kv_sess.as_ref().unwrap().raw();
            sess.rmsnorm_rope_kv(
                bv, None, None, kv_raw, seq_len, 0, nkvh, hd, eps, 1, true, 0,
            )
            .unwrap();
            sess.rmsnorm_rope_kv(
                bk,
                Some(&qn_gpu),
                Some(&freq_gpu),
                kv_raw,
                seq_len,
                0,
                nkvh,
                hd,
                eps,
                1,
                false,
                0,
            )
            .unwrap();
            sess.gqa_attention(
                bq,
                kv_sess.as_ref().unwrap(),
                None,
                bo,
                bsp,
                seq_len,
                0,
                seq_len,
                nh,
                nkvh,
                hd,
                Some(4),
                false,
                0,
            )
            .unwrap();
            sess.read_f32(bo, 0, q_in.len()).unwrap()
        };
        let mut exp_k = vec![0.0f32; k_in.len()];
        let mut exp_v = vec![0.0f32; v_in.len()];
        for t in 0..seq_len {
            for h in 0..nkvh {
                let base = (t * nkvh + h) * hd;
                let msk: f32 =
                    k_in[base..base + hd].iter().map(|v| v * v).sum::<f32>() / (hd as f32);
                let invk = (msk + eps).sqrt().recip();
                for i in 0..hd / 2 {
                    let x0 = k_in[base + i] * invk * qn[i];
                    let x1 = k_in[base + hd / 2 + i] * invk * qn[hd / 2 + i];
                    let (s, c) = ((t as f32) * inv_freq[i]).sin_cos();
                    exp_k[base + i] = x0 * c - x1 * s;
                    exp_k[base + hd / 2 + i] = x0 * s + x1 * c;
                }
                let msv: f32 =
                    v_in[base..base + hd].iter().map(|v| v * v).sum::<f32>() / (hd as f32);
                let invv = (msv + eps).sqrt().recip();
                for i in 0..hd {
                    exp_v[base + i] = v_in[base + i] * invv;
                }
            }
        }
        let exp_o = crate::backend::cpu::causal_gqa_attention(
            &exp_q,
            &exp_k,
            &exp_v,
            seq_len,
            0,
            seq_len,
            nh,
            nkvh,
            hd,
            Some(4),
            None,
            0,
            4,
        );
        let max_o = got_o
            .iter()
            .zip(exp_o.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_o < 5e-3, "session rope+kv+gqa max_diff={max_o}");

        // 4. Two-stage on-GPU argmax
        let vocab = 4099usize;
        let mut logits = vec![-1.0f32; vocab];
        logits[3141] = 7.25;
        let got_idx = {
            let mut sess = vk.begin_session().unwrap();
            let bl = sess.ensure_slot(VK_SCRATCH_LOGITS, vocab * 4).unwrap();
            let bt = sess.ensure_slot(VK_SCRATCH_ARGMAX_TMP, 128 * 8).unwrap();
            let bo = sess.ensure_slot(VK_SCRATCH_ARGMAX_OUT, 16).unwrap();
            sess.write_f32(bl, &logits);
            sess.argmax_launch(bl, 0, vocab, bt, bo, 0).unwrap();
            sess.read_u32_scalar(bo).unwrap()
        };
        assert_eq!(got_idx, 3141, "session argmax mismatch");
    }
}
