//! Single-command-buffer GPU-resident Vulkan execution session for `Gemma4TextModel`.
//!
//! Encodes all decoder layers, RMSNorms, RoPE + interleaved F16/Q8_0 KV writes,
//! FlashDecoding Split-KV GQA attention, MLP/MoE, PLE, `lm_head`, and two-stage
//! `argmax` into a **single** `VkCommandBuffer` submitted with one `vkQueueSubmit`
//! and one `vkWaitForFences`, eliminating per-layer CPU–GPU sync overhead.

use std::ffi::c_void;
use std::ptr;
use std::sync::MutexGuard;

use crate::error::{Error, Result};

use super::ffi::*;
use super::{check_vk, ScratchBuffers, VulkanBackend};

pub(crate) const VK_SCRATCH_H: usize = 0;
pub(crate) const VK_SCRATCH_NORMED: usize = 1;
pub(crate) const VK_SCRATCH_TMP: usize = 2;
pub(crate) const VK_SCRATCH_Q: usize = 3;
pub(crate) const VK_SCRATCH_K: usize = 4;
pub(crate) const VK_SCRATCH_V: usize = 5;
pub(crate) const VK_SCRATCH_ATTN_OUT: usize = 6;
pub(crate) const VK_SCRATCH_ATTN_SPLIT: usize = 7;
pub(crate) const VK_SCRATCH_MLP_ACT: usize = 8;
pub(crate) const VK_SCRATCH_MLP_UP: usize = 9;
pub(crate) const VK_SCRATCH_FF_OUT: usize = 10;
pub(crate) const VK_SCRATCH_MOE_H1: usize = 11;
pub(crate) const VK_SCRATCH_MOE_X2: usize = 12;
pub(crate) const VK_SCRATCH_MOE_SCORES: usize = 13;
pub(crate) const VK_SCRATCH_MOE_META: usize = 14;
pub(crate) const VK_SCRATCH_PLE_ALL: usize = 15;
pub(crate) const VK_SCRATCH_PLE_TOK: usize = 16;
pub(crate) const VK_SCRATCH_VIS_BIDS: usize = 17;
pub(crate) const VK_SCRATCH_LOGITS: usize = 18;
pub(crate) const VK_SCRATCH_ARGMAX_TMP: usize = 19;
pub(crate) const VK_SCRATCH_ARGMAX_OUT: usize = 20;

/// Copyable handle to a Vulkan scratch buffer owned by `VulkanSession`'s locked scratch pool.
/// Valid for the lifetime of the session once all `ensure_slot` calls complete.
#[derive(Clone, Copy)]
pub(crate) struct VulkanBufRef {
    pub(crate) raw: VkBuffer,
    pub(crate) mapped: *mut f32,
    pub(crate) cap_floats: usize,
}

/// Weight matrix descriptor for GPU-resident Vulkan linear dispatches.
#[derive(Clone, Copy)]
pub(crate) struct VulkanWeightDesc<'a> {
    pub(crate) buf: &'a GpuBuffer,
    pub(crate) byte_offset: usize,
    pub(crate) quant: Option<(u32, usize)>,
    pub(crate) out_features: usize,
    pub(crate) in_features: usize,
}

/// Single-command-buffer Vulkan execution session.
pub(crate) struct VulkanSession<'a> {
    vk: &'a VulkanBackend,
    scratch: MutexGuard<'a, ScratchBuffers>,
    desc_cursor: usize,
    recording: bool,
    submitted: bool,
}

impl VulkanBackend {
    pub(crate) fn begin_session(&self) -> Result<VulkanSession<'_>> {
        let scratch = self
            .dispatch_lock
            .lock()
            .map_err(|_| Error::Backend("Vulkan dispatch mutex poisoned".into()))?;
        Ok(VulkanSession {
            vk: self,
            scratch,
            desc_cursor: 0,
            recording: false,
            submitted: false,
        })
    }
}

impl<'a> VulkanSession<'a> {
    #[inline]
    fn dummy_raw(&self) -> VkBuffer {
        self.vk.dummy_buf.as_ref().map(|b| b.buffer).unwrap_or(0)
    }

    fn ensure_recording(&mut self) -> Result<()> {
        if !self.recording {
            unsafe {
                check_vk((self.vk.fns.vkResetCommandBuffer)(self.vk.cmd_buf, 0))?;
                let begin = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                check_vk((self.vk.fns.vkBeginCommandBuffer)(self.vk.cmd_buf, &begin))?;
            }
            self.recording = true;
        }
        Ok(())
    }

    fn next_desc_set(&mut self) -> Result<VkDescriptorSet> {
        if self.desc_cursor >= self.scratch.session_desc_sets.len() {
            const MAX_SESSION_SETS: usize = 8192;
            const BATCH: usize = 256;
            let remaining = MAX_SESSION_SETS.saturating_sub(self.scratch.session_desc_sets.len());
            if remaining == 0 {
                return Err(Error::Backend(
                    "Vulkan session descriptor pool exhausted".into(),
                ));
            }
            let count = BATCH.min(remaining);
            let layouts = [self.vk.desc_layout; BATCH];
            let mut new_sets = [0u64; BATCH];
            let ai = VkDescriptorSetAllocateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: ptr::null(),
                descriptorPool: self.vk.desc_pool,
                descriptorSetCount: count as u32,
                pSetLayouts: layouts.as_ptr(),
            };
            unsafe {
                check_vk((self.vk.fns.vkAllocateDescriptorSets)(
                    self.vk.device,
                    &ai,
                    new_sets.as_mut_ptr(),
                ))?;
            }
            self.scratch
                .session_desc_sets
                .extend_from_slice(&new_sets[..count]);
        }
        let ds = self.scratch.session_desc_sets[self.desc_cursor];
        self.desc_cursor += 1;
        Ok(ds)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatch(
        &mut self,
        pipeline: (VkPipelineLayout, VkPipeline),
        bufs: [VkBuffer; 4],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        self.ensure_recording()?;
        let ds = self.next_desc_set()?;
        unsafe {
            let infos = bufs.map(|b| VkDescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: VK_WHOLE_SIZE,
            });
            let writes: [VkWriteDescriptorSet; 4] = std::array::from_fn(|i| VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: ds,
                dstBinding: i as u32,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &infos[i],
                pTexelBufferView: ptr::null(),
            });
            (self.vk.fns.vkUpdateDescriptorSets)(
                self.vk.device,
                4,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
            (self.vk.fns.vkCmdBindPipeline)(
                self.vk.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline.1,
            );
            (self.vk.fns.vkCmdBindDescriptorSets)(
                self.vk.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline.0,
                0,
                1,
                &ds,
                0,
                ptr::null(),
            );
            (self.vk.fns.vkCmdPushConstants)(
                self.vk.cmd_buf,
                pipeline.0,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                push_bytes.len() as u32,
                push_bytes.as_ptr() as *const c_void,
            );
            (self.vk.fns.vkCmdDispatch)(self.vk.cmd_buf, gx, gy, gz);

            // Global compute-to-compute memory barrier so the next dispatch sees writes.
            let barrier = VkMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                pNext: ptr::null(),
                srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (self.vk.fns.vkCmdPipelineBarrier)(
                self.vk.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    pub(crate) fn ensure_slot(&mut self, idx: usize, need_bytes: usize) -> Result<VulkanBufRef> {
        let need_floats = need_bytes.div_ceil(4).max(64);
        let slot = &mut self.scratch.slots[idx];
        let realloc = match slot {
            Some(b) => b.capacity_floats < need_floats,
            None => true,
        };
        if realloc {
            const LINEAR_STEP_FLOATS: usize = 4 * 1024 * 1024; // 16 MB
            let cap = if need_floats <= LINEAR_STEP_FLOATS {
                need_floats.next_power_of_two()
            } else {
                need_floats.div_ceil(LINEAR_STEP_FLOATS) * LINEAR_STEP_FLOATS
            };
            *slot = None;
            *slot = Some(self.vk.create_buffer(cap)?);
        }
        let b = slot
            .as_ref()
            .ok_or_else(|| Error::Backend("Vulkan session scratch slot missing".into()))?;
        Ok(VulkanBufRef {
            raw: b.buffer,
            mapped: b.mapped,
            cap_floats: b.capacity_floats,
        })
    }

    pub(crate) fn ensure_kv_buf(
        &self,
        slot: &mut Option<GpuBuffer>,
        old_u32s: usize,
        need_u32s: usize,
        min_u32s: usize,
    ) -> Result<()> {
        self.vk.ensure_kv_buf(slot, old_u32s, need_u32s, min_u32s)
    }

    pub(crate) fn write_f32(&self, dst: VulkanBufRef, data: &[f32]) {
        debug_assert!(data.len() <= dst.cap_floats);
        if !data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped, data.len());
            }
        }
    }

    pub(crate) fn write_i32(&self, dst: VulkanBufRef, data: &[i32]) {
        debug_assert!(data.len() <= dst.cap_floats);
        if !data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped as *mut i32, data.len());
            }
        }
    }

    fn submit_and_wait(&mut self) -> Result<()> {
        if self.submitted || !self.recording {
            return Ok(());
        }
        unsafe {
            check_vk((self.vk.fns.vkEndCommandBuffer)(self.vk.cmd_buf))?;
            check_vk((self.vk.fns.vkResetFences)(
                self.vk.device,
                1,
                &self.vk.fence,
            ))?;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.vk.cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };
            check_vk((self.vk.fns.vkQueueSubmit)(
                self.vk.queue,
                1,
                &submit,
                self.vk.fence,
            ))?;
            check_vk((self.vk.fns.vkWaitForFences)(
                self.vk.device,
                1,
                &self.vk.fence,
                1,
                u64::MAX,
            ))?;
        }
        self.submitted = true;
        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<()> {
        self.submit_and_wait()
    }

    /// Submit all recorded commands, wait for GPU completion, and reset recording state
    /// so subsequent commands can be recorded into a fresh command buffer in the same session.
    pub(crate) fn flush_and_reset(&mut self) -> Result<()> {
        self.submit_and_wait()?;
        self.recording = false;
        self.submitted = false;
        self.desc_cursor = 0;
        Ok(())
    }

    /// Read `f32` elements from a host-coherent scratch buffer after `flush_and_reset()`.
    pub(crate) fn read_f32_synced(
        &self,
        src: VulkanBufRef,
        elem_off: usize,
        len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        if len > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.mapped.add(elem_off), out.as_mut_ptr(), len);
            }
        }
        out
    }

    /// Read `u32` elements from a host-coherent scratch buffer after `flush_and_reset()`.
    pub(crate) fn read_u32_synced(
        &self,
        src: VulkanBufRef,
        elem_off: usize,
        len: usize,
    ) -> Vec<u32> {
        let mut out = vec![0u32; len];
        if len > 0 {
            unsafe {
                ptr::copy_nonoverlapping(
                    (src.mapped as *const u32).add(elem_off),
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        out
    }

    pub(crate) fn read_f32(
        &mut self,
        src: VulkanBufRef,
        elem_off: usize,
        len: usize,
    ) -> Result<Vec<f32>> {
        self.submit_and_wait()?;
        let mut out = vec![0.0f32; len];
        if len > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.mapped.add(elem_off), out.as_mut_ptr(), len);
            }
        }
        Ok(out)
    }

    pub(crate) fn read_u32_scalar(&mut self, src: VulkanBufRef) -> Result<u32> {
        self.submit_and_wait()?;
        Ok(unsafe { *(src.mapped as *const u32) })
    }

    pub(crate) fn read_u32_vec(&mut self, src: VulkanBufRef, len: usize) -> Result<Vec<u32>> {
        self.submit_and_wait()?;
        let mut out = vec![0u32; len];
        if len > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.mapped as *const u32, out.as_mut_ptr(), len);
            }
        }
        Ok(out)
    }

    // --- Recorded GPU compute operations ---

    pub(crate) fn linear(
        &mut self,
        x: VulkanBufRef,
        x_elem_off: usize,
        w: VulkanWeightDesc<'_>,
        y: VulkanBufRef,
        m: usize,
    ) -> Result<()> {
        let n = w.out_features;
        let k = w.in_features;
        let dummy = self.dummy_raw();
        if let Some((qtype_id, row_bytes)) = w.quant {
            if !matches!(qtype_id, 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30) {
                return Err(Error::Backend(format!(
                    "unsupported GGML quantization type id {qtype_id} for Vulkan session"
                )));
            }
            let pc = [
                m as u32,
                n as u32,
                k as u32,
                qtype_id,
                row_bytes as u32,
                x_elem_off as u32,
                w.byte_offset as u32,
            ];
            let bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, 28) };
            let gx = (n as u32).min(65535);
            let gz = (n as u32).div_ceil(65535);
            self.record_dispatch(
                self.vk.pl_matvec_quant,
                [x.raw, w.buf.buffer, y.raw, dummy],
                bytes,
                gx,
                m as u32,
                gz,
            )
        } else {
            let w_elem_off = (w.byte_offset / 4) as u32;
            if m == 1 {
                let pc = [n as u32, k as u32, x_elem_off as u32, w_elem_off];
                let bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16) };
                let gx = (n as u32).min(65535);
                let gy = (n as u32).div_ceil(65535);
                self.record_dispatch(
                    self.vk.pl_matvec,
                    [x.raw, w.buf.buffer, y.raw, dummy],
                    bytes,
                    gx,
                    gy,
                    1,
                )
            } else {
                let pc = [m as u32, n as u32, k as u32, x_elem_off as u32, w_elem_off];
                let bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, 20) };
                self.record_dispatch(
                    self.vk.pl_matmul,
                    [x.raw, w.buf.buffer, y.raw, dummy],
                    bytes,
                    (n as u32).div_ceil(16),
                    (m as u32).div_ceil(16),
                    1,
                )
            }
        }
    }

    pub(crate) fn rmsnorm(
        &mut self,
        x: VulkanBufRef,
        w: Option<&GpuBuffer>,
        y: VulkanBufRef,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let dummy = self.dummy_raw();
        let (w_raw, with_scale) = match w {
            Some(wb) => (wb.buffer, 1u32),
            None => (dummy, 0u32),
        };
        #[repr(C)]
        struct Pc {
            rows: u32,
            d: u32,
            eps: f32,
            with_scale: u32,
        }
        let pc = Pc {
            rows: rows as u32,
            d: d as u32,
            eps,
            with_scale,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(&pc as *const Pc as *const u8, std::mem::size_of::<Pc>())
        };
        let gx = (rows as u32).min(65535);
        let gy = (rows as u32).div_ceil(65535);
        self.record_dispatch(
            self.vk.pl_rmsnorm,
            [x.raw, w_raw, y.raw, dummy],
            bytes,
            gx,
            gy,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_residual_add(
        &mut self,
        x: VulkanBufRef,
        w: Option<&GpuBuffer>,
        h: VulkanBufRef,
        rows: usize,
        d: usize,
        eps: f32,
        out_scale: f32,
    ) -> Result<()> {
        let dummy = self.dummy_raw();
        let (w_raw, with_scale) = match w {
            Some(wb) => (wb.buffer, 1u32),
            None => (dummy, 0u32),
        };
        #[repr(C)]
        struct Pc {
            rows: u32,
            d: u32,
            eps: f32,
            with_scale: u32,
            out_scale: f32,
        }
        let pc = Pc {
            rows: rows as u32,
            d: d as u32,
            eps,
            with_scale,
            out_scale,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(&pc as *const Pc as *const u8, std::mem::size_of::<Pc>())
        };
        let gx = (rows as u32).min(65535);
        let gy = (rows as u32).div_ceil(65535);
        self.record_dispatch(
            self.vk.pl_rmsnorm_residual,
            [x.raw, w_raw, h.raw, dummy],
            bytes,
            gx,
            gy,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_rope_kv(
        &mut self,
        x: VulkanBufRef,
        w: Option<&GpuBuffer>,
        inv_freq: Option<&GpuBuffer>,
        dst_raw: VkBuffer,
        seq_len: usize,
        past_len: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        dst_mode: u32,
        is_v: bool,
        kv_ring_cap: usize,
    ) -> Result<()> {
        let dummy = self.dummy_raw();
        let (w_raw, with_scale) = match w {
            Some(wb) => (wb.buffer, 1u32),
            None => (dummy, 0u32),
        };
        let (freq_raw, apply_rope) = match inv_freq {
            Some(fb) => (fb.buffer, 1u32),
            None => (dummy, 0u32),
        };
        #[repr(C)]
        struct Pc {
            seq_len: u32,
            past_len: u32,
            num_heads: u32,
            head_dim: u32,
            eps: f32,
            with_scale: u32,
            apply_rope: u32,
            dst_mode: u32,
            is_v: u32,
            kv_ring_cap: u32,
        }
        let pc = Pc {
            seq_len: seq_len as u32,
            past_len: past_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            eps,
            with_scale,
            apply_rope,
            dst_mode,
            is_v: u32::from(is_v),
            kv_ring_cap: kv_ring_cap as u32,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(&pc as *const Pc as *const u8, std::mem::size_of::<Pc>())
        };
        self.record_dispatch(
            self.vk.pl_rmsnorm_rope_kv,
            [x.raw, w_raw, freq_raw, dst_raw],
            bytes,
            seq_len as u32,
            num_heads as u32,
            1,
        )
    }

    pub(crate) fn geglu(
        &mut self,
        gate: VulkanBufRef,
        up: VulkanBufRef,
        out: VulkanBufRef,
        len: usize,
        is_silu: bool,
    ) -> Result<()> {
        let dummy = self.dummy_raw();
        let pc = [len as u32, u32::from(is_silu)];
        let bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8) };
        let groups = (len as u32).div_ceil(64);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(65535);
        self.record_dispatch(
            self.vk.pl_geglu,
            [gate.raw, up.raw, out.raw, dummy],
            bytes,
            gx,
            gy,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn elementwise(
        &mut self,
        op: u32,
        a: VkBuffer,
        b: VkBuffer,
        out: VkBuffer,
        n: usize,
        p0: u32,
        p1: u32,
        p2: u32,
        p3: u32,
        f0: f32,
    ) -> Result<()> {
        #[repr(C)]
        struct Pc {
            op: u32,
            n: u32,
            p0: u32,
            p1: u32,
            p2: u32,
            p3: u32,
            f0: f32,
            f1: f32,
        }
        let pc = Pc {
            op,
            n: n as u32,
            p0,
            p1,
            p2,
            p3,
            f0,
            f1: 0.0,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(&pc as *const Pc as *const u8, std::mem::size_of::<Pc>())
        };
        let groups = (n as u32).div_ceil(64);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(65535);
        self.record_dispatch(
            self.vk.pl_elementwise,
            [a, b, out, self.dummy_raw()],
            bytes,
            gx,
            gy,
            1,
        )
    }

    pub(crate) fn scale_inplace(&mut self, buf: VulkanBufRef, scale: f32, n: usize) -> Result<()> {
        let dummy = self.dummy_raw();
        self.elementwise(0, dummy, dummy, buf.raw, n, 0, 0, 0, 0, scale)
    }

    pub(crate) fn ple_combine(
        &mut self,
        a: VulkanBufRef,
        b: VulkanBufRef,
        out: VulkanBufRef,
        n: usize,
        scale: f32,
    ) -> Result<()> {
        self.elementwise(1, a.raw, b.raw, out.raw, n, 0, 0, 0, 0, scale)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_gate_act_mul(
        &mut self,
        gate: VulkanBufRef,
        ple_all: VulkanBufRef,
        out: VulkanBufRef,
        seq_len: usize,
        num_layers: usize,
        layer_idx: usize,
        ple_dim: usize,
        is_silu: bool,
    ) -> Result<()> {
        self.elementwise(
            2,
            gate.raw,
            ple_all.raw,
            out.raw,
            seq_len * ple_dim,
            ple_dim as u32,
            num_layers as u32,
            layer_idx as u32,
            u32::from(is_silu),
            0.0,
        )
    }

    pub(crate) fn moe_router_scale(
        &mut self,
        x: VulkanBufRef,
        scale: &GpuBuffer,
        out: VulkanBufRef,
        seq_len: usize,
        hidden: usize,
        inv_sqrt_hidden: f32,
    ) -> Result<()> {
        self.elementwise(
            3,
            x.raw,
            scale.buffer,
            out.raw,
            seq_len * hidden,
            hidden as u32,
            0,
            0,
            0,
            inv_sqrt_hidden,
        )
    }

    pub(crate) fn softcap_inplace(&mut self, buf: VulkanBufRef, n: usize, cap: f32) -> Result<()> {
        let dummy = self.dummy_raw();
        self.elementwise(4, dummy, dummy, buf.raw, n, 0, 0, 0, 0, cap)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gqa_attention(
        &mut self,
        q: VulkanBufRef,
        kv_buf: &GpuBuffer,
        vis_bids: Option<VulkanBufRef>,
        out: VulkanBufRef,
        split_buf: VulkanBufRef,
        seq_len: usize,
        past_len: usize,
        total_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        kv_is_q8: bool,
        kv_ring_cap: usize,
    ) -> Result<()> {
        let dummy = self.dummy_raw();
        let (vis_raw, use_vis_bidir) = match vis_bids {
            Some(vb) => (vb.raw, 1u32),
            None => (dummy, 0u32),
        };
        let eff_kv_len = if let Some(sw) = sliding_window {
            total_kv.min(sw)
        } else {
            total_kv
        };
        let kv_groups = num_heads / num_kv_heads.max(1);
        let use_gqa_group =
            seq_len == 1 && use_vis_bidir == 0 && kv_groups >= 4 && eff_kv_len >= 256;
        let num_splits = if use_gqa_group {
            (eff_kv_len / 32).clamp(4, 32)
        } else if seq_len == 1 && use_vis_bidir == 0 && eff_kv_len >= 128 {
            (eff_kv_len / 64).clamp(2, 32)
        } else {
            1
        };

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
            use_vis_bidir,
        };
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(
                &pc as *const GqaPc as *const u8,
                std::mem::size_of::<GqaPc>(),
            )
        };

        if num_splits > 1 {
            let (pl_stage1, grid_y) = if use_gqa_group {
                (
                    self.vk.pl_gqa_attn_gqa,
                    (num_kv_heads * kv_groups.div_ceil(4)) as u32,
                )
            } else {
                (self.vk.pl_gqa_attn, num_heads as u32)
            };
            self.record_dispatch(
                pl_stage1,
                [q.raw, kv_buf.buffer, split_buf.raw, vis_raw],
                pc_bytes,
                num_splits as u32,
                grid_y,
                1,
            )?;
            let rpc = [num_heads as u32, head_dim as u32, num_splits as u32];
            let rpc_bytes = unsafe { std::slice::from_raw_parts(rpc.as_ptr() as *const u8, 12) };
            self.record_dispatch(
                self.vk.pl_gqa_attn_reduce,
                [split_buf.raw, dummy, out.raw, dummy],
                rpc_bytes,
                num_heads as u32,
                1,
                1,
            )
        } else {
            self.record_dispatch(
                self.vk.pl_gqa_attn,
                [q.raw, kv_buf.buffer, out.raw, vis_raw],
                pc_bytes,
                seq_len as u32,
                num_heads as u32,
                1,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_topk_softmax(
        &mut self,
        scores: VulkanBufRef,
        per_expert_scale: &GpuBuffer,
        meta: VulkanBufRef,
        wts_byte_off: usize,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<()> {
        let pc = [
            seq_len as u32,
            num_experts as u32,
            top_k as u32,
            (wts_byte_off / 4) as u32,
        ];
        let bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16) };
        self.record_dispatch(
            self.vk.pl_moe_topk,
            [
                scores.raw,
                per_expert_scale.buffer,
                meta.raw,
                self.dummy_raw(),
            ],
            bytes,
            seq_len as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_experts_batched(
        &mut self,
        x: VulkanBufRef,
        gu_buf: &GpuBuffer,
        gu_off: usize,
        gu_qt: u32,
        gu_rb: usize,
        gu_stride: usize,
        dn_buf: &GpuBuffer,
        dn_off: usize,
        dn_qt: u32,
        dn_rb: usize,
        dn_stride: usize,
        meta: VulkanBufRef,
        wts_byte_off: usize,
        act: VulkanBufRef,
        out: VulkanBufRef,
        seq_len: usize,
        top_k: usize,
        hidden: usize,
        moe_inter: usize,
        is_silu: bool,
    ) -> Result<()> {
        let pc_gu = [
            seq_len as u32,
            top_k as u32,
            hidden as u32,
            moe_inter as u32,
            gu_qt,
            gu_rb as u32,
            gu_stride as u32,
            gu_off as u32,
            u32::from(is_silu),
            0u32,
        ];
        let bytes_gu = unsafe { std::slice::from_raw_parts(pc_gu.as_ptr() as *const u8, 40) };
        self.record_dispatch(
            self.vk.pl_moe_gate_up,
            [x.raw, gu_buf.buffer, meta.raw, act.raw],
            bytes_gu,
            moe_inter as u32,
            (seq_len * top_k) as u32,
            1,
        )?;

        let pc_dn = [
            seq_len as u32,
            top_k as u32,
            hidden as u32,
            moe_inter as u32,
            dn_qt,
            dn_rb as u32,
            dn_stride as u32,
            dn_off as u32,
            (wts_byte_off / 4) as u32,
            0u32,
        ];
        let bytes_dn = unsafe { std::slice::from_raw_parts(pc_dn.as_ptr() as *const u8, 40) };
        self.record_dispatch(
            self.vk.pl_moe_down_reduce,
            [act.raw, dn_buf.buffer, meta.raw, out.raw],
            bytes_dn,
            hidden as u32,
            seq_len as u32,
            1,
        )
    }

    pub(crate) fn argmax_launch(
        &mut self,
        logits: VulkanBufRef,
        logits_elem_off: usize,
        vocab: usize,
        tmp: VulkanBufRef,
        out: VulkanBufRef,
        out_idx: usize,
    ) -> Result<()> {
        let num_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let dummy = self.dummy_raw();
        let pc0 = [
            0u32,
            logits_elem_off as u32,
            vocab as u32,
            num_blocks as u32,
            out_idx as u32,
        ];
        let bytes0 = unsafe { std::slice::from_raw_parts(pc0.as_ptr() as *const u8, 20) };
        self.record_dispatch(
            self.vk.pl_argmax,
            [logits.raw, tmp.raw, out.raw, dummy],
            bytes0,
            num_blocks as u32,
            1,
            1,
        )?;

        let pc1 = [
            1u32,
            logits_elem_off as u32,
            vocab as u32,
            num_blocks as u32,
            out_idx as u32,
        ];
        let bytes1 = unsafe { std::slice::from_raw_parts(pc1.as_ptr() as *const u8, 20) };
        self.record_dispatch(
            self.vk.pl_argmax,
            [logits.raw, tmp.raw, out.raw, dummy],
            bytes1,
            1,
            1,
            1,
        )
    }
}

impl Drop for VulkanSession<'_> {
    fn drop(&mut self) {
        if self.recording && !self.submitted {
            unsafe {
                let _ = (self.vk.fns.vkEndCommandBuffer)(self.vk.cmd_buf);
            }
        }
    }
}
