//! Raw Vulkan 1.1+ C ABI types, constants, dynamic `libvulkan` loader, and `GpuBuffer`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::Arc;

use crate::error::{Error, Result};

// Vulkan primitive types (64-bit Linux ABI)
pub(super) type VkResult = i32;
pub(super) type VkFlags = u32;
pub(super) type VkDeviceSize = u64;
pub(super) type VkBool32 = u32;
pub(super) type VkInstance = *mut c_void;
pub(super) type VkPhysicalDevice = *mut c_void;
pub(super) type VkDevice = *mut c_void;
pub(super) type VkQueue = *mut c_void;
pub(super) type VkBuffer = u64;
pub(super) type VkDeviceMemory = u64;
pub(super) type VkShaderModule = u64;
pub(super) type VkDescriptorSetLayout = u64;
pub(super) type VkPipelineLayout = u64;
pub(super) type VkPipeline = u64;
pub(super) type VkPipelineCache = u64;
pub(super) type VkDescriptorPool = u64;
pub(super) type VkDescriptorSet = u64;
pub(super) type VkCommandPool = u64;
pub(super) type VkCommandBuffer = *mut c_void;
pub(super) type VkFence = u64;

pub(super) const VK_SUCCESS: VkResult = 0;
pub(super) const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub(super) const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(super) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(super) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(super) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(super) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub(super) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(super) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;

pub(super) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub(super) const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub(super) const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;

pub(super) const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
pub(super) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x1;
pub(super) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x2;
pub(super) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
pub(super) const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub(super) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
pub(super) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
pub(super) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(super) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
pub(super) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(super) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x2;
pub(super) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(super) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x1;
pub(super) const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

pub(super) const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub(super) const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

#[repr(C)]
pub(super) struct VkApplicationInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) pApplicationName: *const c_char,
    pub(super) applicationVersion: u32,
    pub(super) pEngineName: *const c_char,
    pub(super) engineVersion: u32,
    pub(super) apiVersion: u32,
}

#[repr(C)]
pub(super) struct VkInstanceCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) pApplicationInfo: *const VkApplicationInfo,
    pub(super) enabledLayerCount: u32,
    pub(super) ppEnabledLayerNames: *const *const c_char,
    pub(super) enabledExtensionCount: u32,
    pub(super) ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceProperties {
    pub(super) apiVersion: u32,
    pub(super) driverVersion: u32,
    pub(super) vendorID: u32,
    pub(super) deviceID: u32,
    pub(super) deviceType: u32,
    pub(super) deviceName: [c_char; 256],
    pub(super) pipelineCacheUUID: [u8; 16],
    pub(super) _padding: [u8; 1024], // covers VkPhysicalDeviceLimits + SparseProperties
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkExtent3D {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkQueueFamilyProperties {
    pub(super) queueFlags: VkFlags,
    pub(super) queueCount: u32,
    pub(super) timestampValidBits: u32,
    pub(super) minImageTransferGranularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkMemoryType {
    pub(super) propertyFlags: VkFlags,
    pub(super) heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkMemoryHeap {
    pub(super) size: VkDeviceSize,
    pub(super) flags: VkFlags,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceMemoryProperties {
    pub(super) memoryTypeCount: u32,
    pub(super) memoryTypes: [VkMemoryType; 32],
    pub(super) memoryHeapCount: u32,
    pub(super) memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub(super) struct VkDeviceQueueCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queueFamilyIndex: u32,
    pub(super) queueCount: u32,
    pub(super) pQueuePriorities: *const f32,
}

#[repr(C)]
pub(super) struct VkDeviceCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queueCreateInfoCount: u32,
    pub(super) pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub(super) enabledLayerCount: u32,
    pub(super) ppEnabledLayerNames: *const *const c_char,
    pub(super) enabledExtensionCount: u32,
    pub(super) ppEnabledExtensionNames: *const *const c_char,
    pub(super) pEnabledFeatures: *const c_void,
}

#[repr(C)]
pub(super) struct VkBufferCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) size: VkDeviceSize,
    pub(super) usage: VkFlags,
    pub(super) sharingMode: u32,
    pub(super) queueFamilyIndexCount: u32,
    pub(super) pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub(super) struct VkMemoryRequirements {
    pub(super) size: VkDeviceSize,
    pub(super) alignment: VkDeviceSize,
    pub(super) memoryTypeBits: u32,
}

#[repr(C)]
pub(super) struct VkMemoryAllocateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) allocationSize: VkDeviceSize,
    pub(super) memoryTypeIndex: u32,
}

#[repr(C)]
pub(super) struct VkShaderModuleCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) codeSize: usize,
    pub(super) pCode: *const u32,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutBinding {
    pub(super) binding: u32,
    pub(super) descriptorType: u32,
    pub(super) descriptorCount: u32,
    pub(super) stageFlags: VkFlags,
    pub(super) pImmutableSamplers: *const c_void,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) bindingCount: u32,
    pub(super) pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub(super) struct VkPushConstantRange {
    pub(super) stageFlags: VkFlags,
    pub(super) offset: u32,
    pub(super) size: u32,
}

#[repr(C)]
pub(super) struct VkPipelineLayoutCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) setLayoutCount: u32,
    pub(super) pSetLayouts: *const VkDescriptorSetLayout,
    pub(super) pushConstantRangeCount: u32,
    pub(super) pPushConstantRanges: *const VkPushConstantRange,
}

#[repr(C)]
pub(super) struct VkPipelineShaderStageCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) stage: VkFlags,
    pub(super) module: VkShaderModule,
    pub(super) pName: *const c_char,
    pub(super) pSpecializationInfo: *const c_void,
}

#[repr(C)]
pub(super) struct VkComputePipelineCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) stage: VkPipelineShaderStageCreateInfo,
    pub(super) layout: VkPipelineLayout,
    pub(super) basePipelineHandle: VkPipeline,
    pub(super) basePipelineIndex: i32,
}

#[repr(C)]
pub(super) struct VkDescriptorPoolSize {
    pub(super) descriptorType: u32,
    pub(super) descriptorCount: u32,
}

#[repr(C)]
pub(super) struct VkDescriptorPoolCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) maxSets: u32,
    pub(super) poolSizeCount: u32,
    pub(super) pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(super) struct VkDescriptorSetAllocateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) descriptorPool: VkDescriptorPool,
    pub(super) descriptorSetCount: u32,
    pub(super) pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub(super) struct VkDescriptorBufferInfo {
    pub(super) buffer: VkBuffer,
    pub(super) offset: VkDeviceSize,
    pub(super) range: VkDeviceSize,
}

#[repr(C)]
pub(super) struct VkWriteDescriptorSet {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) dstSet: VkDescriptorSet,
    pub(super) dstBinding: u32,
    pub(super) dstArrayElement: u32,
    pub(super) descriptorCount: u32,
    pub(super) descriptorType: u32,
    pub(super) pImageInfo: *const c_void,
    pub(super) pBufferInfo: *const VkDescriptorBufferInfo,
    pub(super) pTexelBufferView: *const c_void,
}

#[repr(C)]
pub(super) struct VkCommandPoolCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queueFamilyIndex: u32,
}

#[repr(C)]
pub(super) struct VkCommandBufferAllocateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) commandPool: VkCommandPool,
    pub(super) level: u32,
    pub(super) commandBufferCount: u32,
}

#[repr(C)]
pub(super) struct VkCommandBufferBeginInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) pInheritanceInfo: *const c_void,
}

#[repr(C)]
pub(super) struct VkSubmitInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) waitSemaphoreCount: u32,
    pub(super) pWaitSemaphores: *const u64,
    pub(super) pWaitDstStageMask: *const u32,
    pub(super) commandBufferCount: u32,
    pub(super) pCommandBuffers: *const VkCommandBuffer,
    pub(super) signalSemaphoreCount: u32,
    pub(super) pSignalSemaphores: *const u64,
}

#[repr(C)]
pub(super) struct VkBufferCopy {
    pub(super) srcOffset: VkDeviceSize,
    pub(super) dstOffset: VkDeviceSize,
    pub(super) size: VkDeviceSize,
}

#[repr(C)]
pub(super) struct VkMemoryBarrier {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) srcAccessMask: VkFlags,
    pub(super) dstAccessMask: VkFlags,
}

#[repr(C)]
pub(super) struct VkFenceCreateInfo {
    pub(super) sType: u32,
    pub(super) pNext: *const c_void,
    pub(super) flags: VkFlags,
}

// Dynamic linker FFI
extern "C" {
    pub(super) fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    pub(super) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
pub(super) const RTLD_NOW: i32 = 2;

pub(super) struct VkFns {
    pub(super) vkCreateInstance: unsafe extern "C" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult,
    pub(super) vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
    pub(super) vkEnumeratePhysicalDevices:
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    pub(super) vkGetPhysicalDeviceProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
    pub(super) vkGetPhysicalDeviceQueueFamilyProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    pub(super) vkGetPhysicalDeviceMemoryProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    pub(super) vkCreateDevice: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    pub(super) vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
    pub(super) vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    pub(super) vkCreateBuffer: unsafe extern "C" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    pub(super) vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    pub(super) vkGetBufferMemoryRequirements:
        unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    pub(super) vkAllocateMemory: unsafe extern "C" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    pub(super) vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub(super) vkBindBufferMemory:
        unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    pub(super) vkMapMemory: unsafe extern "C" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    pub(super) vkUnmapMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    pub(super) vkCreateShaderModule: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    pub(super) vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    pub(super) vkCreateDescriptorSetLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    pub(super) vkDestroyDescriptorSetLayout:
        unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    pub(super) vkCreatePipelineLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    pub(super) vkDestroyPipelineLayout:
        unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    pub(super) vkCreateComputePipelines: unsafe extern "C" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub(super) vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    pub(super) vkCreateDescriptorPool: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    pub(super) vkDestroyDescriptorPool:
        unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    pub(super) vkAllocateDescriptorSets: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    pub(super) vkUpdateDescriptorSets:
        unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    pub(super) vkCreateCommandPool: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    pub(super) vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    pub(super) vkAllocateCommandBuffers: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    pub(super) vkBeginCommandBuffer:
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    pub(super) vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    pub(super) vkResetCommandBuffer: unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult,
    pub(super) vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    pub(super) vkCmdBindDescriptorSets: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    pub(super) vkCmdPushConstants:
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
    pub(super) vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    pub(super) vkCmdCopyBuffer:
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    pub(super) vkCmdPipelineBarrier: unsafe extern "C" fn(
        VkCommandBuffer,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    pub(super) vkCreateFence: unsafe extern "C" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult,
    pub(super) vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    pub(super) vkWaitForFences:
        unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    pub(super) vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
    pub(super) vkQueueSubmit:
        unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    pub(super) vkDeviceWaitIdle: unsafe extern "C" fn(VkDevice) -> VkResult,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)
        .map_err(|e| Error::Backend(format!("invalid Vulkan symbol name '{name}': {e}")))?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(Error::Backend(format!("missing Vulkan symbol {name}")));
    }
    // SAFETY: `dlsym` returned a non-null symbol pointer matching the C ABI function pointer type `T`.
    Ok(std::mem::transmute_copy(&ptr))
}

impl VkFns {
    pub(super) unsafe fn load() -> Result<Self> {
        let candidates = [
            c"libvulkan.so.1",
            c"libvulkan.so",
            c"libvulkan.1.dylib",
            c"libMoltenVK.dylib",
        ];
        let mut lib = ptr::null_mut();
        for cs in candidates {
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
            vkCmdPipelineBarrier: load_sym(lib, "vkCmdPipelineBarrier")?,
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
pub(super) struct VulkanDeviceHandle {
    pub(super) instance: VkInstance,
    pub(super) device: VkDevice,
    pub(super) destroy_buf: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    pub(super) free_mem: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub(super) unmap_mem: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    pub(super) destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    pub(super) destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
}

// SAFETY: `VkDevice` is externally synchronized via `VulkanBackend::dispatch_lock` for queue/command ops
// and kept alive by `Arc<VulkanDeviceHandle>` for all child `GpuBuffer` allocations.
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
    pub(super) handle: Arc<VulkanDeviceHandle>,
    pub(super) buffer: VkBuffer,
    pub(super) memory: VkDeviceMemory,
    pub(super) mapped: *mut f32,
    pub(super) capacity_floats: usize,
}

impl GpuBuffer {
    #[inline]
    pub(crate) fn raw(&self) -> VkBuffer {
        self.buffer
    }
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
