//! Zero-dependency Vulkan 1.1+ Compute GPU backend via dynamic `libvulkan.so.1` loading.
//!
//! Dispatches compiled SPIR-V compute shaders (`matmul`, `matvec`, `matvec_quant`, `rmsnorm`,
//! `geglu`, `gqa_attn`, `gqa_attn_reduce`) on any Vulkan-capable GPU (AMD, NVIDIA, Intel, Apple via MoltenVK).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};

const MATMUL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmul.spv"));
const MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec.spv"));
const MATVEC_QUANT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_quant.spv"));
const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
const GEGLU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/geglu.spv"));
const GQA_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa_attn.spv"));
const GQA_ATTN_REDUCE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gqa_attn_reduce.spv"));

// Vulkan primitive types (64-bit Linux ABI)
type VkResult = i32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkBool32 = u32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkPipelineCache = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkCommandBuffer = *mut c_void;
type VkFence = u64;

const VK_SUCCESS: VkResult = 0;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x1;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x2;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x1;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

#[repr(C)]
struct VkApplicationInfo {
    sType: u32,
    pNext: *const c_void,
    pApplicationName: *const c_char,
    applicationVersion: u32,
    pEngineName: *const c_char,
    engineVersion: u32,
    apiVersion: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    pApplicationInfo: *const VkApplicationInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: u32,
    deviceName: [c_char; 256],
    pipelineCacheUUID: [u8; 16],
    _padding: [u8; 1024], // covers VkPhysicalDeviceLimits + SparseProperties
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queueFlags: VkFlags,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    propertyFlags: VkFlags,
    heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memoryTypeCount: u32,
    memoryTypes: [VkMemoryType; 32],
    memoryHeapCount: u32,
    memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
    pEnabledFeatures: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharingMode: u32,
    queueFamilyIndexCount: u32,
    pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memoryTypeBits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    allocationSize: VkDeviceSize,
    memoryTypeIndex: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    codeSize: usize,
    pCode: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptorType: u32,
    descriptorCount: u32,
    stageFlags: VkFlags,
    pImmutableSamplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    bindingCount: u32,
    pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stageFlags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    setLayoutCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    pName: *const c_char,
    pSpecializationInfo: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    basePipelineHandle: VkPipeline,
    basePipelineIndex: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    descriptorType: u32,
    descriptorCount: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    maxSets: u32,
    poolSizeCount: u32,
    pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    sType: u32,
    pNext: *const c_void,
    dstSet: VkDescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32,
    descriptorCount: u32,
    descriptorType: u32,
    pImageInfo: *const c_void,
    pBufferInfo: *const VkDescriptorBufferInfo,
    pTexelBufferView: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueFamilyIndex: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    commandPool: VkCommandPool,
    level: u32,
    commandBufferCount: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    pInheritanceInfo: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    sType: u32,
    pNext: *const c_void,
    waitSemaphoreCount: u32,
    pWaitSemaphores: *const u64,
    pWaitDstStageMask: *const u32,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
    signalSemaphoreCount: u32,
    pSignalSemaphores: *const u64,
}

#[repr(C)]
struct VkBufferCopy {
    srcOffset: VkDeviceSize,
    dstOffset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkFenceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
}

// Dynamic linker FFI
extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: i32 = 2;

struct VkFns {
    vkCreateInstance: unsafe extern "C" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult,
    vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
    vkEnumeratePhysicalDevices:
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    vkGetPhysicalDeviceProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
    vkGetPhysicalDeviceQueueFamilyProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    vkGetPhysicalDeviceMemoryProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    vkCreateDevice: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
    vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    vkCreateBuffer: unsafe extern "C" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    vkGetBufferMemoryRequirements:
        unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    vkAllocateMemory: unsafe extern "C" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    vkBindBufferMemory:
        unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    vkMapMemory: unsafe extern "C" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    vkUnmapMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    vkCreateShaderModule: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    vkCreateDescriptorSetLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    vkDestroyDescriptorSetLayout:
        unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    vkCreatePipelineLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    vkDestroyPipelineLayout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    vkCreateComputePipelines: unsafe extern "C" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    vkCreateDescriptorPool: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    vkDestroyDescriptorPool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    vkAllocateDescriptorSets: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    vkUpdateDescriptorSets:
        unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    vkCreateCommandPool: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    vkAllocateCommandBuffers: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    vkBeginCommandBuffer:
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    vkResetCommandBuffer: unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult,
    vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    vkCmdBindDescriptorSets: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    vkCmdPushConstants:
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
    vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    vkCmdCopyBuffer:
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    vkCreateFence: unsafe extern "C" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult,
    vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    vkWaitForFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
    vkQueueSubmit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    vkDeviceWaitIdle: unsafe extern "C" fn(VkDevice) -> VkResult,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing Vulkan symbol {name}")));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl VkFns {
    unsafe fn load() -> Result<Self> {
        let candidates = [
            "libvulkan.so.1",
            "libvulkan.so",
            "libvulkan.1.dylib",
            "libMoltenVK.dylib",
        ];
        let mut lib = ptr::null_mut();
        for c in candidates {
            let cs = CString::new(c).unwrap();
            lib = dlopen(cs.as_ptr(), RTLD_NOW);
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err(Error::Backend("libvulkan.so.1 not found".into()));
        }
        Ok(Self {
            vkCreateInstance: load_sym(lib, "vkCreateInstance")?,
            vkDestroyInstance: load_sym(lib, "vkDestroyInstance")?,
            vkEnumeratePhysicalDevices: load_sym(lib, "vkEnumeratePhysicalDevices")?,
            vkGetPhysicalDeviceProperties: load_sym(lib, "vkGetPhysicalDeviceProperties")?,
            vkGetPhysicalDeviceQueueFamilyProperties: load_sym(
                lib,
                "vkGetPhysicalDeviceQueueFamilyProperties",
            )?,
            vkGetPhysicalDeviceMemoryProperties: load_sym(
                lib,
                "vkGetPhysicalDeviceMemoryProperties",
            )?,
            vkCreateDevice: load_sym(lib, "vkCreateDevice")?,
            vkDestroyDevice: load_sym(lib, "vkDestroyDevice")?,
            vkGetDeviceQueue: load_sym(lib, "vkGetDeviceQueue")?,
            vkCreateBuffer: load_sym(lib, "vkCreateBuffer")?,
            vkDestroyBuffer: load_sym(lib, "vkDestroyBuffer")?,
            vkGetBufferMemoryRequirements: load_sym(lib, "vkGetBufferMemoryRequirements")?,
            vkAllocateMemory: load_sym(lib, "vkAllocateMemory")?,
            vkFreeMemory: load_sym(lib, "vkFreeMemory")?,
            vkBindBufferMemory: load_sym(lib, "vkBindBufferMemory")?,
            vkMapMemory: load_sym(lib, "vkMapMemory")?,
            vkUnmapMemory: load_sym(lib, "vkUnmapMemory")?,
            vkCreateShaderModule: load_sym(lib, "vkCreateShaderModule")?,
            vkDestroyShaderModule: load_sym(lib, "vkDestroyShaderModule")?,
            vkCreateDescriptorSetLayout: load_sym(lib, "vkCreateDescriptorSetLayout")?,
            vkDestroyDescriptorSetLayout: load_sym(lib, "vkDestroyDescriptorSetLayout")?,
            vkCreatePipelineLayout: load_sym(lib, "vkCreatePipelineLayout")?,
            vkDestroyPipelineLayout: load_sym(lib, "vkDestroyPipelineLayout")?,
            vkCreateComputePipelines: load_sym(lib, "vkCreateComputePipelines")?,
            vkDestroyPipeline: load_sym(lib, "vkDestroyPipeline")?,
            vkCreateDescriptorPool: load_sym(lib, "vkCreateDescriptorPool")?,
            vkDestroyDescriptorPool: load_sym(lib, "vkDestroyDescriptorPool")?,
            vkAllocateDescriptorSets: load_sym(lib, "vkAllocateDescriptorSets")?,
            vkUpdateDescriptorSets: load_sym(lib, "vkUpdateDescriptorSets")?,
            vkCreateCommandPool: load_sym(lib, "vkCreateCommandPool")?,
            vkDestroyCommandPool: load_sym(lib, "vkDestroyCommandPool")?,
            vkAllocateCommandBuffers: load_sym(lib, "vkAllocateCommandBuffers")?,
            vkBeginCommandBuffer: load_sym(lib, "vkBeginCommandBuffer")?,
            vkEndCommandBuffer: load_sym(lib, "vkEndCommandBuffer")?,
            vkResetCommandBuffer: load_sym(lib, "vkResetCommandBuffer")?,
            vkCmdBindPipeline: load_sym(lib, "vkCmdBindPipeline")?,
            vkCmdBindDescriptorSets: load_sym(lib, "vkCmdBindDescriptorSets")?,
            vkCmdPushConstants: load_sym(lib, "vkCmdPushConstants")?,
            vkCmdDispatch: load_sym(lib, "vkCmdDispatch")?,
            vkCmdCopyBuffer: load_sym(lib, "vkCmdCopyBuffer")?,
            vkCreateFence: load_sym(lib, "vkCreateFence")?,
            vkDestroyFence: load_sym(lib, "vkDestroyFence")?,
            vkWaitForFences: load_sym(lib, "vkWaitForFences")?,
            vkResetFences: load_sym(lib, "vkResetFences")?,
            vkQueueSubmit: load_sym(lib, "vkQueueSubmit")?,
            vkDeviceWaitIdle: load_sym(lib, "vkDeviceWaitIdle")?,
        })
    }
}

/// Reference-counted Vulkan instance/device owner so `GpuBuffer`s can safely outlive
/// `VulkanBackend` without calling `vkDestroyBuffer`/`vkFreeMemory` on a destroyed `VkDevice`.
struct VulkanDeviceHandle {
    instance: VkInstance,
    device: VkDevice,
    destroy_buf: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    free_mem: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    unmap_mem: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
}

unsafe impl Send for VulkanDeviceHandle {}
unsafe impl Sync for VulkanDeviceHandle {}

impl Drop for VulkanDeviceHandle {
    fn drop(&mut self) {
        unsafe {
            (self.destroy_device)(self.device, ptr::null());
            (self.destroy_instance)(self.instance, ptr::null());
        }
    }
}

/// Persistent GPU storage buffer (host-visible + host-coherent).
pub struct GpuBuffer {
    handle: Arc<VulkanDeviceHandle>,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped: *mut f32,
    capacity_floats: usize,
}

// SAFETY: Access to Vulkan buffers is synchronized by VulkanBackend's dispatch mutex.
unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("capacity_floats", &self.capacity_floats)
            .finish()
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                (self.handle.unmap_mem)(self.handle.device, self.memory);
            }
            if self.buffer != 0 {
                (self.handle.destroy_buf)(self.handle.device, self.buffer, ptr::null());
            }
            if self.memory != 0 {
                (self.handle.free_mem)(self.handle.device, self.memory, ptr::null());
            }
        }
    }
}

struct ScratchBuffers {
    a: Option<GpuBuffer>,
    b: Option<GpuBuffer>,
    c: Option<GpuBuffer>,
}

pub struct VulkanBackend {
    fns: VkFns,
    handle: Arc<VulkanDeviceHandle>,
    device: VkDevice,
    queue: VkQueue,
    device_name: String,
    mem_props: VkPhysicalDeviceMemoryProperties,
    device_mem_is_host_visible: bool,
    desc_layout: VkDescriptorSetLayout,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    pl_matmul: (VkPipelineLayout, VkPipeline),
    pl_matvec: (VkPipelineLayout, VkPipeline),
    pl_matvec_quant: (VkPipelineLayout, VkPipeline),
    pl_rmsnorm: (VkPipelineLayout, VkPipeline),
    pl_geglu: (VkPipelineLayout, VkPipeline),
    pl_gqa_attn: (VkPipelineLayout, VkPipeline),
    pl_gqa_attn_reduce: (VkPipelineLayout, VkPipeline),
    dispatch_lock: Mutex<ScratchBuffers>,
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

            let app_name = CString::new("gemma4-rs").unwrap();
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

            // 3 storage buffer bindings (binding 0, 1, 2) shared across all compute shaders
            let bindings = [0u32, 1, 2].map(|b| VkDescriptorSetLayoutBinding {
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
                bindingCount: 3,
                pBindings: bindings.as_ptr(),
            };
            let mut desc_layout: VkDescriptorSetLayout = 0;
            check_vk((fns.vkCreateDescriptorSetLayout)(
                device,
                &dsl_ci,
                ptr::null(),
                &mut desc_layout,
            ))?;

            let pool_size = VkDescriptorPoolSize {
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 16,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                maxSets: 4,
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

            let pl_matmul = create_pipeline(&fns, device, desc_layout, MATMUL_SPV, 12)?;
            let pl_matvec = create_pipeline(&fns, device, desc_layout, MATVEC_SPV, 8)?;
            let pl_matvec_quant = create_pipeline(&fns, device, desc_layout, MATVEC_QUANT_SPV, 20)?;
            let pl_rmsnorm = create_pipeline(&fns, device, desc_layout, RMSNORM_SPV, 16)?;
            let pl_geglu = create_pipeline(&fns, device, desc_layout, GEGLU_SPV, 8)?;
            let pl_gqa_attn = create_pipeline(&fns, device, desc_layout, GQA_ATTN_SPV, 36)?;
            let pl_gqa_attn_reduce =
                create_pipeline(&fns, device, desc_layout, GQA_ATTN_REDUCE_SPV, 12)?;

            let handle = Arc::new(VulkanDeviceHandle {
                instance,
                device,
                destroy_buf: fns.vkDestroyBuffer,
                free_mem: fns.vkFreeMemory,
                unmap_mem: fns.vkUnmapMemory,
                destroy_device: fns.vkDestroyDevice,
                destroy_instance: fns.vkDestroyInstance,
            });

            Ok(Self {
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
                pl_matmul,
                pl_matvec,
                pl_matvec_quant,
                pl_rmsnorm,
                pl_geglu,
                pl_gqa_attn,
                pl_gqa_attn_reduce,
                dispatch_lock: Mutex::new(ScratchBuffers {
                    a: None,
                    b: None,
                    c: None,
                }),
            })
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

            let _guard = self.dispatch_lock.lock().unwrap();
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
        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch.a.as_ref().unwrap().mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, m * n)?.buffer;
        let c_ptr = scratch.c.as_ref().unwrap().mapped;

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            let pc = [m as u32, n as u32, k as u32, qtype_id, row_bytes as u32];
            let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 20);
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
            *slot = Some(self.create_buffer(need.next_power_of_two())?);
        }
        Ok(slot.as_ref().unwrap())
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
        let infos = [buf0, buf1, buf2].map(|b| VkDescriptorBufferInfo {
            buffer: b,
            offset: 0,
            range: VK_WHOLE_SIZE,
        });
        let writes: [VkWriteDescriptorSet; 3] = std::array::from_fn(|i| VkWriteDescriptorSet {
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
        (self.fns.vkUpdateDescriptorSets)(self.device, 3, writes.as_ptr(), 0, ptr::null());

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
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch.a.as_ref().unwrap().mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, m * n)?.buffer;
        let c_ptr = scratch.c.as_ref().unwrap().mapped;

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            if m == 1 {
                let pc = [n as u32, k as u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
                let gx = (n as u32).min(65535);
                let gy = (n as u32).div_ceil(65535);
                self.dispatch_3buf(self.pl_matvec, buf_a, w_gpu.buffer, buf_c, bytes, gx, gy, 1)?;
            } else {
                let pc = [m as u32, n as u32, k as u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 12);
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
        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch.a.as_ref().unwrap().mapped;
        let buf_b = self.ensure_scratch(&mut scratch.b, w.len())?.buffer;
        let b_ptr = scratch.b.as_ref().unwrap().mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, m * n)?.buffer;
        let c_ptr = scratch.c.as_ref().unwrap().mapped;

        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), a_ptr, x.len());
            ptr::copy_nonoverlapping(w.as_ptr(), b_ptr, w.len());
            if m == 1 {
                let pc = [n as u32, k as u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
                let gx = (n as u32).min(65535);
                let gy = (n as u32).div_ceil(65535);
                self.dispatch_3buf(self.pl_matvec, buf_a, buf_b, buf_c, bytes, gx, gy, 1)?;
            } else {
                let pc = [m as u32, n as u32, k as u32];
                let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 12);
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
        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_a = self.ensure_scratch(&mut scratch.a, x.len())?.buffer;
        let a_ptr = scratch.a.as_ref().unwrap().mapped;
        let buf_b = self.ensure_scratch(&mut scratch.b, dim.max(4))?.buffer;
        let b_ptr = scratch.b.as_ref().unwrap().mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, x.len())?.buffer;
        let c_ptr = scratch.c.as_ref().unwrap().mapped;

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
        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_a = self.ensure_scratch(&mut scratch.a, len)?.buffer;
        let a_ptr = scratch.a.as_ref().unwrap().mapped;
        let buf_b = self.ensure_scratch(&mut scratch.b, len)?.buffer;
        let b_ptr = scratch.b.as_ref().unwrap().mapped;
        let buf_c = self.ensure_scratch(&mut scratch.c, len)?.buffer;
        let c_ptr = scratch.c.as_ref().unwrap().mapped;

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

    /// GPU-accelerated causal / sliding-window GQA attention over persistent packed-F16 Vulkan KV cache.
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
        let num_splits = if seq_len == 1 && kv_len >= 128 {
            (kv_len / 64).clamp(2, 32)
        } else {
            1
        };

        let mut scratch = self.dispatch_lock.lock().unwrap();
        let buf_q = self.ensure_scratch(&mut scratch.a, q.len().max(4))?.buffer;
        let q_ptr = scratch.a.as_ref().unwrap().mapped;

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
                let o_ptr = scratch.c.as_ref().unwrap().mapped;

                // Stage 1: Split-KV attention
                self.dispatch_3buf(
                    self.pl_gqa_attn,
                    buf_q,
                    kv_buf.buffer,
                    buf_sp,
                    pc_bytes,
                    num_splits as u32,
                    num_heads as u32,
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
                let o_ptr = scratch.c.as_ref().unwrap().mapped;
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
            }
            for (layout, pl) in [
                self.pl_matmul,
                self.pl_matvec,
                self.pl_matvec_quant,
                self.pl_rmsnorm,
                self.pl_geglu,
                self.pl_gqa_attn,
                self.pl_gqa_attn_reduce,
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

    let entry = CString::new("main").unwrap();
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
    }
}
