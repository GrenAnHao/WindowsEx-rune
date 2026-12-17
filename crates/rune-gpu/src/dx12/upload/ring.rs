//! Persistently mapped 4 MiB `D3D12_HEAP_TYPE_UPLOAD` slab ring recycled by completed `u64`
//! serial and pinned by RAII [`UploadSlice`] leases so no slab can be recycled or unmapped while
//! any CPU writer slice is still alive.

#![allow(unsafe_code)]

use std::collections::VecDeque;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::win_com::d3d12::*;
use crate::win_com::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC, SendCom};

use super::resource::{Dx12Buffer, Dx12Texture};
use crate::dx12::command::RetainedResources;
use crate::dx12::readback::BufferMapState;
use crate::dx12::sync::{DrainTracker, ensure_buffer_submittable};
use crate::dx12::{Dx12CommandBuffer, Dx12Error, borrow_interface_temporarily, map_texture_format};
use crate::types;

const UPLOAD_SLAB_SIZE: u64 = 4 * 1024 * 1024;
const ZERO_BUF_SIZE: u64 = 256 * 1024;

/// Shared persistently mapped slab backing one or more [`UploadSlice`]s.
pub(crate) struct UploadSlabInner {
    pub(crate) resource: ID3D12Resource,
    mapped: NonNull<u8>,
    size: u64,
    active_leases: AtomicUsize,
}

// SAFETY: `mapped` points into `resource`'s persistently mapped `UPLOAD` buffer; unmapped only in
// `Drop` once all `Arc<UploadSlabInner>` clones (including every `UploadSlice`) have dropped.
unsafe impl Send for UploadSlabInner {}
// SAFETY: disjoint bump subranges are written by `UploadSlice`s while `active_leases` prevents
// reuse or unmap until every slice drops.
unsafe impl Sync for UploadSlabInner {}

impl Drop for UploadSlabInner {
    fn drop(&mut self) {
        // SAFETY: `resource` was persistently mapped once at creation on subresource 0.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// Reference to a persistently mapped CPU-writable upload slice returned by `alloc_upload_slice`.
#[derive(Clone)]
pub struct UploadRef {
    pub resource: ID3D12Resource,
    pub offset: u64,
    pub size: u64,
}

/// Exclusive CPU-writable RAII handle into a persistently mapped 4 MiB `UPLOAD` slab.
///
/// Pins its backing `UploadSlabInner` via an `Arc` and lease counter so the slab cannot be
/// recycled or unmapped while this slice is still alive.
pub struct UploadSlice {
    pub upload_ref: UploadRef,
    slab: Arc<UploadSlabInner>,
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `UploadSlice` owns exclusive access to its disjoint byte subrange inside `self.slab`.
unsafe impl Send for UploadSlice {}
// SAFETY: `&UploadSlice` exposes only shared `&[u8]` reads over its disjoint byte subrange.
unsafe impl Sync for UploadSlice {}

/// Keeps an [`UploadSlabInner`] alive and mapped through GPU execution after its owning
/// [`UploadSlice`]'s CPU writer lease has been released at queue submission time.
pub(crate) struct UploadSlabPin(#[allow(dead_code)] Arc<UploadSlabInner>);

impl UploadSlice {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.slab` keeps the persistent mapping alive and this subrange is exclusive.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.slab` keeps the persistent mapping alive and `&mut self` grants exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub(crate) fn as_non_null(&self) -> NonNull<u8> {
        self.ptr
    }

    /// Releases this slice's active CPU lease while returning an [`UploadSlabPin`] that keeps
    /// the backing upload slab alive until the owning submission completes on the GPU.
    #[inline]
    pub(crate) fn into_slab_pin(self) -> UploadSlabPin {
        let pin = UploadSlabPin(Arc::clone(&self.slab));
        drop(self);
        pin
    }
}

impl std::ops::Deref for UploadSlice {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for UploadSlice {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for UploadSlice {
    fn drop(&mut self) {
        self.slab.active_leases.fetch_sub(1, Ordering::Release);
    }
}

struct UploadSlab {
    inner: Arc<UploadSlabInner>,
    cursor: u64,
    serial: u64,
    transient: bool,
}

impl UploadSlab {
    fn new(device: &ID3D12Device, size: u64, transient: bool) -> Result<Self, Dx12Error> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut raw: Option<ID3D12Resource> = None;
        // SAFETY: committed `UPLOAD` buffer permanently in `GENERIC_READ`.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut raw,
            )
        }
        .map_err(|e| Dx12Error::from_win("CreateCommittedResource(UploadSlab)", &e))?;
        let resource = raw.ok_or_else(|| Dx12Error::OutOfMemory("null UploadSlab".into()))?;
        let mut ptr_raw = ptr::null_mut();
        let read_none = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: persistent CPU write mapping for the lifetime of this slab.
        unsafe { resource.Map(0, Some(&read_none), Some(&mut ptr_raw)) }
            .map_err(|e| Dx12Error::from_win("Map(UploadSlab)", &e))?;
        let mapped = NonNull::new(ptr_raw.cast::<u8>())
            .ok_or_else(|| Dx12Error::OutOfMemory("Map(UploadSlab) returned null".into()))?;
        Ok(Self {
            inner: Arc::new(UploadSlabInner {
                resource,
                mapped,
                size,
                active_leases: AtomicUsize::new(0),
            }),
            cursor: 0,
            serial: 0,
            transient,
        })
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<UploadSlice> {
        let align = align.max(1);
        let offset = (self.cursor.checked_add(align - 1)?) & !(align - 1);
        let end = offset.checked_add(size)?;
        if end > self.inner.size {
            return None;
        }
        self.cursor = end;
        self.inner.active_leases.fetch_add(1, Ordering::AcqRel);
        // SAFETY: `offset < end <= self.inner.size` inside persistently mapped `self.inner.mapped`.
        let ptr = unsafe { NonNull::new_unchecked(self.inner.mapped.as_ptr().add(offset as usize)) };
        Some(UploadSlice {
            upload_ref: UploadRef {
                resource: self.inner.resource.clone(),
                offset,
                size,
            },
            slab: Arc::clone(&self.inner),
            ptr,
            len: size as usize,
        })
    }
}

enum StagedCopy {
    Buffer {
        slice: UploadSlice,
        dst: Dx12Buffer,
        dst_offset: u64,
        size: u64,
    },
    Texture {
        slice: UploadSlice,
        dst: Dx12Texture,
        mip_level: u32,
        origin: types::Origin3d,
        size: types::Extent3d,
        row_pitch: u32,
        rows_per_slice: u32,
        format: DXGI_FORMAT,
    },
    ZeroBuffer {
        dst: Dx12Buffer,
        size: u64,
    },
    ZeroTexture {
        dst: Dx12Texture,
    },
}

/// Statistics for the persistently mapped upload ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadRingStats {
    pub active_slabs: usize,
    pub in_flight_slabs: usize,
    pub recycled_slabs: usize,
    pub total_map_calls: u64,
    pub total_uploads: u64,
}

struct UploadRingInner {
    active: Vec<UploadSlab>,
    in_flight: VecDeque<UploadSlab>,
    recycled: Vec<UploadSlab>,
    staged: Vec<StagedCopy>,
    zero_buf: Option<ID3D12Resource>,
    total_map_calls: u64,
    total_uploads: u64,
}

/// Persistently mapped `D3D12_HEAP_TYPE_UPLOAD` slab ring recycled by completed `u64` serial.
pub struct UploadRing {
    inner: Mutex<UploadRingInner>,
}

impl UploadRing {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(UploadRingInner {
                active: Vec::new(),
                in_flight: VecDeque::new(),
                recycled: Vec::new(),
                staged: Vec::new(),
                zero_buf: None,
                total_map_calls: 0,
                total_uploads: 0,
            }),
        })
    }

    pub(crate) fn alloc_upload_slice(
        &self,
        device: &ID3D12Device,
        size: u64,
        align: u64,
    ) -> Result<UploadSlice, Dx12Error> {
        if size == 0 {
            return Err(Dx12Error::InvalidArgument("upload slice size must be non-zero".into()));
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.total_uploads += 1;
        if size > UPLOAD_SLAB_SIZE / 2 {
            let mut slab = UploadSlab::new(device, size.max(256), true)?;
            guard.total_map_calls += 1;
            let slice = slab
                .try_alloc(size, align)
                .ok_or_else(|| Dx12Error::OutOfMemory("transient upload alloc failed".into()))?;
            guard.active.push(slab);
            return Ok(slice);
        }

        for slab in guard.active.iter_mut().rev() {
            if !slab.transient {
                if let Some(slice) = slab.try_alloc(size, align) {
                    return Ok(slice);
                }
            }
        }
        let mut slab = if let Some(mut reused) = guard.recycled.pop() {
            reused.cursor = 0;
            reused.serial = 0;
            reused
        } else {
            guard.total_map_calls += 1;
            UploadSlab::new(device, UPLOAD_SLAB_SIZE, false)?
        };
        let slice = slab
            .try_alloc(size, align)
            .ok_or_else(|| Dx12Error::OutOfMemory("upload slab alloc failed".into()))?;
        guard.active.push(slab);
        Ok(slice)
    }

    pub(crate) fn staged_buffer_destinations(&self) -> Vec<Dx12Buffer> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .staged
            .iter()
            .filter_map(|copy| match copy {
                StagedCopy::Buffer { dst, .. } | StagedCopy::ZeroBuffer { dst, .. } => {
                    Some(dst.clone())
                }
                StagedCopy::Texture { .. } | StagedCopy::ZeroTexture { .. } => None,
            })
            .collect()
    }

    pub(crate) fn stage_buffer_zero_init(&self, dst: Dx12Buffer, size: u64) {
        if size == 0 {
            return;
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .staged
            .push(StagedCopy::ZeroBuffer { dst, size });
    }

    pub(crate) fn stage_texture_zero_init(&self, dst: Dx12Texture) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .staged
            .push(StagedCopy::ZeroTexture { dst });
    }

    fn ensure_zero_buffer(&self, device: &ID3D12Device) -> Result<ID3D12Resource, Dx12Error> {
        if let Some(existing) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .zero_buf
            .clone()
        {
            return Ok(existing);
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: ZERO_BUF_SIZE,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut raw: Option<ID3D12Resource> = None;
        // SAFETY: valid committed `UPLOAD` zero-fill source buffer permanently in `GENERIC_READ`.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut raw,
            )
        }
        .map_err(|e| Dx12Error::from_win("CreateCommittedResource(ZeroBuffer)", &e))?;
        let resource = raw.ok_or_else(|| Dx12Error::OutOfMemory("null ZeroBuffer".into()))?;
        let mut ptr_raw = ptr::null_mut();
        let read_none = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: freshly created `UPLOAD` buffer mapped temporarily for zero-initialization.
        unsafe { resource.Map(0, Some(&read_none), Some(&mut ptr_raw)) }
            .map_err(|e| Dx12Error::from_win("Map(ZeroBuffer)", &e))?;
        if ptr_raw.is_null() {
            return Err(Dx12Error::OutOfMemory("Map(ZeroBuffer) returned null".into()));
        }
        // SAFETY: `ptr_raw` points to `ZERO_BUF_SIZE` writable mapped bytes; unmapped right below.
        unsafe {
            ptr::write_bytes(ptr_raw.cast::<u8>(), 0, ZERO_BUF_SIZE as usize);
            let written = D3D12_RANGE { Begin: 0, End: ZERO_BUF_SIZE as usize };
            resource.Unmap(0, Some(&written));
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cached = guard.zero_buf.get_or_insert(resource).clone();
        Ok(cached)
    }

    fn record_zero_buffer(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        retained: &mut RetainedResources,
        dst: Dx12Buffer,
        size: u64,
    ) -> Result<(), Dx12Error> {
        let zero_buf = self.ensure_zero_buffer(device)?;
        dst.transition_on(list, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut offset = 0u64;
        while offset < size {
            let chunk = (size - offset).min(ZERO_BUF_SIZE);
            // SAFETY: valid buffer copy from shared zero-filled upload source to `dst`.
            unsafe { list.CopyBufferRegion(&dst.resource, offset, &zero_buf, 0, chunk) };
            offset += chunk;
        }
        dst.transition_on(list, D3D12_RESOURCE_STATE_COMMON);
        retained.raw_resources.push(zero_buf);
        retained.buffers.push(dst);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_zero_subresource_strips(
        list: &ID3D12GraphicsCommandList,
        dst: &Dx12Texture,
        sub: u32,
        dst_z: u32,
        src: &ID3D12Resource,
        src_offset: u64,
        format: DXGI_FORMAT,
        copy_w: u32,
        bh: u32,
        height_blocks: u32,
        rows_per_strip_blocks: u32,
        row_pitch: u32,
    ) {
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: caller pushes `dst` into `retained.textures`.
            pResource: unsafe { borrow_interface_temporarily(&dst.resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        };
        let mut yb = 0u32;
        while yb < height_blocks {
            let cur_blocks = (height_blocks - yb).min(rows_per_strip_blocks);
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: caller retains `src` through submission completion.
                pResource: unsafe { borrow_interface_temporarily(src) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: src_offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: copy_w,
                            Height: cur_blocks * bh,
                            Depth: 1,
                            RowPitch: row_pitch,
                        },
                    },
                },
            };
            // SAFETY: valid block-aligned zero-strip copy on open command list.
            unsafe { list.CopyTextureRegion(&dst_loc, 0, yb * bh, dst_z, &src_loc, None) };
            yb += cur_blocks;
        }
    }

    fn record_zero_texture(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        retained: &mut RetainedResources,
        dst: Dx12Texture,
    ) -> Result<(), Dx12Error> {
        if dst.usage.contains(types::TextureUsages::RENDER_ATTACHMENT) {
            let is_depth = dst.format.has_depth_aspect() || dst.format.has_stencil_aspect();
            let view_dim = if dst.array_layer_count > 1 {
                types::TextureViewDimension::D2Array
            } else {
                types::TextureViewDimension::D2
            };
            for layer in 0..dst.array_layer_count {
                for mip in 0..dst.mip_level_count {
                    let sub = dst.calc_subresource(mip, layer);
                    let view = dst.create_view(&types::TextureViewDescriptor {
                        label: None,
                        format: Some(dst.format),
                        dimension: Some(view_dim),
                        usage: None,
                        aspect: types::TextureAspect::All,
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                    })?;
                    if !is_depth {
                        if let Some(rtv) = view.rtv() {
                            dst.transition_subresource_on(
                                list,
                                sub,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                            );
                            // SAFETY: valid RTV handle in `RENDER_TARGET` state.
                            unsafe { list.ClearRenderTargetView(rtv, &[0.0; 4], None) };
                            dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COMMON);
                            retained.views.push(view);
                        }
                    } else if let Some(dsv) = view.dsv() {
                        let clear_flags = D3D12_CLEAR_FLAGS(
                            (i32::from(dst.format.has_depth_aspect()) * D3D12_CLEAR_FLAG_DEPTH.0)
                                | (i32::from(dst.format.has_stencil_aspect())
                                    * D3D12_CLEAR_FLAG_STENCIL.0),
                        );
                        dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                        // SAFETY: valid DSV handle in `DEPTH_WRITE` state.
                        unsafe { list.ClearDepthStencilView(dsv, clear_flags, 0.0, 0, None) };
                        dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COMMON);
                        retained.views.push(view);
                    }
                }
            }
            retained.textures.push(dst);
            return Ok(());
        }

        if let Some(bpb) = dst.format.block_copy_size(None)
            && dst.sample_count == 1
        {
            let (bw, bh) = dst.format.block_dimensions();
            let fmt = map_texture_format(dst.format);
            let mut zero_buf: Option<ID3D12Resource> = None;
            for mip in 0..dst.mip_level_count {
                let mip_ext = dst.size.mip_level_size(mip, dst.dimension);
                let copy_w = mip_ext.width.div_ceil(bw) * bw;
                let copy_h = mip_ext.height.div_ceil(bh) * bh;
                let width_blocks = copy_w / bw;
                let height_blocks = copy_h / bh;
                let dense_row = width_blocks.saturating_mul(bpb);
                let align_mask = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1;
                let row_pitch = (dense_row.saturating_add(align_mask)) & !align_mask;
                let (src_res, src_offset, rows_per_strip_blocks) =
                    if u64::from(row_pitch) <= ZERO_BUF_SIZE {
                        let buf = match &zero_buf {
                            Some(b) => b.clone(),
                            None => {
                                let b = self.ensure_zero_buffer(device)?;
                                retained.raw_resources.push(b.clone());
                                zero_buf = Some(b.clone());
                                b
                            }
                        };
                        (buf, 0u64, (ZERO_BUF_SIZE / u64::from(row_pitch)).max(1) as u32)
                    } else {
                        let mut slice = self.alloc_upload_slice(
                            device,
                            u64::from(row_pitch),
                            u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT),
                        )?;
                        slice.as_mut_slice().fill(0);
                        let buf = slice.upload_ref.resource.clone();
                        let off = slice.upload_ref.offset;
                        retained.upload_slices.push(slice);
                        (buf, off, 1u32)
                    };

                if dst.dimension == types::TextureDimension::D3 {
                    let sub = dst.calc_subresource(mip, 0);
                    dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COPY_DEST);
                    for z in 0..mip_ext.depth_or_array_layers {
                        Self::copy_zero_subresource_strips(
                            list,
                            &dst,
                            sub,
                            z,
                            &src_res,
                            src_offset,
                            fmt,
                            copy_w,
                            bh,
                            height_blocks,
                            rows_per_strip_blocks,
                            row_pitch,
                        );
                    }
                    dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COMMON);
                } else {
                    for layer in 0..dst.array_layer_count {
                        let sub = dst.calc_subresource(mip, layer);
                        dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COPY_DEST);
                        Self::copy_zero_subresource_strips(
                            list,
                            &dst,
                            sub,
                            0,
                            &src_res,
                            src_offset,
                            fmt,
                            copy_w,
                            bh,
                            height_blocks,
                            rows_per_strip_blocks,
                            row_pitch,
                        );
                        dst.transition_subresource_on(list, sub, D3D12_RESOURCE_STATE_COMMON);
                    }
                }
            }
        }
        retained.textures.push(dst);
        Ok(())
    }

    pub(crate) fn enqueue_staged_buffer_slice(
        &self,
        slice: UploadSlice,
        dst: Dx12Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .staged
            .push(StagedCopy::Buffer { slice, dst, dst_offset, size });
    }

    pub(crate) fn stage_buffer_write(
        &self,
        device: &ID3D12Device,
        dst: &Dx12Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), Dx12Error> {
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| Dx12Error::InvalidArgument("write_buffer offset overflow".into()))?;
        if end > dst.size() {
            return Err(Dx12Error::InvalidArgument("write_buffer out of bounds".into()));
        }
        if dst.heap_type == D3D12_HEAP_TYPE_UPLOAD {
            // Serialize direct host writes against other `write_buffer` calls and queue submits;
            // never hold `submit_lock` across a blocking GPU fence wait.
            let _write_guard = dst.host_write_lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let submit_guard = dst.sync.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                let map_state = dst.map_state.lock().unwrap_or_else(|e| e.into_inner());
                if *map_state != BufferMapState::Unmapped {
                    return Err(Dx12Error::InvalidArgument(
                        "cannot write_buffer into an UPLOAD buffer while mapped".into(),
                    ));
                }
                let leases = dst.map_leases.lock().unwrap_or_else(|e| e.into_inner());
                if !leases.is_empty() {
                    return Err(Dx12Error::InvalidArgument(
                        "cannot write_buffer while mapped range views are active".into(),
                    ));
                }
                let used = dst.last_used_serial.load(Ordering::Acquire);
                if used > 0 {
                    let Some(done) = dst.sync.fence.reached(device) else {
                        return Err(Dx12Error::DeviceLost(
                            "device removed during write_buffer".into(),
                        ));
                    };
                    if done < used {
                        drop(leases);
                        drop(map_state);
                        drop(submit_guard);
                        let _ = dst.sync.fence.wait(device, used, None)?;
                        continue;
                    }
                }
                if let Some(ptr) = dst.mapped_ptr {
                    // SAFETY: bounds checked with `checked_add`, serialized by `host_write_lock`
                    // and `submit_lock`, verified unmapped with zero active view leases, and GPU
                    // has reached `last_used_serial`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            ptr.as_ptr().add(offset as usize),
                            data.len(),
                        );
                    }
                    return Ok(());
                }
                break;
            }
        }
        {
            let upcoming = dst.sync.fence.last_submitted().saturating_add(1);
            ensure_buffer_submittable(dst, upcoming)?;
        }
        let mut slice = self.alloc_upload_slice(device, data.len() as u64, 4)?;
        slice.copy_from_slice(data);
        {
            let _submit_guard = dst.sync.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            let upcoming = dst.sync.fence.last_submitted().saturating_add(1);
            ensure_buffer_submittable(dst, upcoming)?;
            self.enqueue_staged_buffer_slice(slice, dst.clone(), offset, data.len() as u64);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_texture_write(
        &self,
        device: &ID3D12Device,
        dst: &Dx12Texture,
        mip_level: u32,
        origin: types::Origin3d,
        data: &[u8],
        layout: types::TexelCopyBufferLayout,
        size: types::Extent3d,
    ) -> Result<(), Dx12Error> {
        if mip_level >= dst.mip_level_count {
            return Err(Dx12Error::InvalidArgument("write_texture mip_level out of range".into()));
        }
        let (bw, bh) = dst.format.block_dimensions();
        let bpb = dst
            .format
            .block_copy_size(None)
            .ok_or_else(|| Dx12Error::InvalidArgument("unsupported texture format for copy".into()))?;
        let mip_ext = dst.size.mip_level_size(mip_level, dst.dimension);
        let end_x = origin.x.checked_add(size.width).ok_or_else(|| {
            Dx12Error::InvalidArgument("write_texture x + width overflow".into())
        })?;
        let end_y = origin.y.checked_add(size.height).ok_or_else(|| {
            Dx12Error::InvalidArgument("write_texture y + height overflow".into())
        })?;
        let end_z = origin.z.checked_add(size.depth_or_array_layers).ok_or_else(|| {
            Dx12Error::InvalidArgument("write_texture z + depth overflow".into())
        })?;
        if end_x > mip_ext.width || end_y > mip_ext.height || end_z > mip_ext.depth_or_array_layers {
            return Err(Dx12Error::InvalidArgument("write_texture region exceeds mip extent".into()));
        }
        if origin.x % bw != 0 || origin.y % bh != 0 || size.width % bw != 0 || size.height % bh != 0
        {
            return Err(Dx12Error::InvalidArgument(
                "write_texture origin/size must align to format block dimensions".into(),
            ));
        }

        let width_blocks = size.width / bw;
        let height_blocks = size.height / bh;
        let dense_row = width_blocks.checked_mul(bpb).ok_or_else(|| {
            Dx12Error::InvalidArgument("write_texture row size overflow".into())
        })?;
        let src_row_stride = layout.bytes_per_row.unwrap_or(dense_row);
        if src_row_stride < dense_row {
            return Err(Dx12Error::InvalidArgument("bytes_per_row smaller than row size".into()));
        }
        let align_mask = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1;
        let dst_row_pitch = (dense_row.checked_add(align_mask).ok_or_else(|| {
            Dx12Error::InvalidArgument("write_texture row pitch overflow".into())
        })?) & !align_mask;
        let src_rows_per_img = layout.rows_per_image.unwrap_or(height_blocks);
        if src_rows_per_img < height_blocks {
            return Err(Dx12Error::InvalidArgument("rows_per_image smaller than height blocks".into()));
        }
        let slice_bytes = u64::from(dst_row_pitch)
            .checked_mul(u64::from(height_blocks))
            .ok_or_else(|| Dx12Error::InvalidArgument("write_texture slice bytes overflow".into()))?;
        let total_bytes = slice_bytes
            .checked_mul(u64::from(size.depth_or_array_layers))
            .ok_or_else(|| Dx12Error::InvalidArgument("write_texture total bytes overflow".into()))?;

        let mut slice = self.alloc_upload_slice(
            device,
            total_bytes,
            u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT),
        )?;
        let src_base = usize::try_from(layout.offset)
            .map_err(|_| Dx12Error::InvalidArgument("layout offset overflows usize".into()))?;
        let copy_len = dense_row as usize;
        for z in 0..size.depth_or_array_layers {
            for y in 0..height_blocks {
                let s_off = src_base
                    .checked_add((z as usize).saturating_mul(src_rows_per_img as usize).saturating_mul(src_row_stride as usize))
                    .and_then(|v| v.checked_add((y as usize).saturating_mul(src_row_stride as usize)))
                    .ok_or_else(|| Dx12Error::InvalidArgument("source copy offset overflow".into()))?;
                let s_end = s_off
                    .checked_add(copy_len)
                    .ok_or_else(|| Dx12Error::InvalidArgument("source copy end overflow".into()))?;
                if s_end > data.len() {
                    return Err(Dx12Error::InvalidArgument("write_texture data slice too small".into()));
                }
                let d_off = ((z * height_blocks + y) as usize) * (dst_row_pitch as usize);
                slice[d_off..d_off + copy_len].copy_from_slice(&data[s_off..s_end]);
            }
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .staged
            .push(StagedCopy::Texture {
                slice,
                dst: dst.clone(),
                mip_level,
                origin,
                size,
                row_pitch: dst_row_pitch,
                rows_per_slice: height_blocks,
                format: map_texture_format(dst.format),
            });
        Ok(())
    }

    /// Flushes staged CPU-to-GPU copies onto a direct command list (called under `submit_lock`).
    pub(crate) fn flush_staged_copies(
        &self,
        device: &ID3D12Device,
        drain: &DrainTracker,
    ) -> Result<Option<Dx12CommandBuffer>, Dx12Error> {
        let copies: Vec<StagedCopy> = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.staged.is_empty() {
                return Ok(None);
            }
            std::mem::take(&mut guard.staged)
        };
        // SAFETY: create a direct allocator + command list for this upload batch.
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .map_err(|e| Dx12Error::from_win("CreateCommandAllocator(upload)", &e))?;
        // SAFETY: create an open direct command list using `allocator`.
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
                .map_err(|e| Dx12Error::from_win("CreateCommandList(upload)", &e))?;

        let mut retained = RetainedResources::default();
        for copy in copies {
            match copy {
                StagedCopy::Buffer {
                    slice,
                    dst,
                    dst_offset,
                    size,
                } => {
                    dst.transition_on(&list, D3D12_RESOURCE_STATE_COPY_DEST);
                    let src = &slice.upload_ref.resource;
                    let src_offset = slice.upload_ref.offset;
                    // SAFETY: valid buffer copy region inside live `src` and `dst`.
                    unsafe { list.CopyBufferRegion(&dst.resource, dst_offset, src, src_offset, size) };
                    retained.upload_slices.push(slice);
                    retained.buffers.push(dst);
                }
                StagedCopy::Texture {
                    slice,
                    dst,
                    mip_level,
                    origin,
                    size,
                    row_pitch,
                    rows_per_slice,
                    format,
                } => {
                    let src = &slice.upload_ref.resource;
                    let src_offset = slice.upload_ref.offset;
                    if dst.dimension == types::TextureDimension::D3 {
                        let sub = dst.calc_subresource(mip_level, 0);
                        dst.transition_subresource_on(&list, sub, D3D12_RESOURCE_STATE_COPY_DEST);
                        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                            // SAFETY: `src` is pinned by `slice` in `retained.upload_slices`.
                            pResource: unsafe { borrow_interface_temporarily(src) },
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: src_offset,
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                        Format: format,
                                        Width: size.width,
                                        Height: size.height,
                                        Depth: size.depth_or_array_layers,
                                        RowPitch: row_pitch,
                                    },
                                },
                            },
                        };
                        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                            // SAFETY: `dst` is kept in `retained.textures`.
                            pResource: unsafe { borrow_interface_temporarily(&dst.resource) },
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                        };
                        // SAFETY: valid 3D placed-footprint copy on open command list.
                        unsafe {
                            list.CopyTextureRegion(&dst_loc, origin.x, origin.y, origin.z, &src_loc, None);
                        }
                    } else {
                        let slice_bytes = u64::from(row_pitch) * u64::from(rows_per_slice);
                        for layer_idx in 0..size.depth_or_array_layers {
                            let sub = dst.calc_subresource(mip_level, origin.z + layer_idx);
                            dst.transition_subresource_on(&list, sub, D3D12_RESOURCE_STATE_COPY_DEST);
                            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: `src` is pinned by `slice` in `retained.upload_slices`.
                                pResource: unsafe { borrow_interface_temporarily(src) },
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                        Offset: src_offset + u64::from(layer_idx) * slice_bytes,
                                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                            Format: format,
                                            Width: size.width,
                                            Height: size.height,
                                            Depth: 1,
                                            RowPitch: row_pitch,
                                        },
                                    },
                                },
                            };
                            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: `dst` is kept in `retained.textures`.
                                pResource: unsafe { borrow_interface_temporarily(&dst.resource) },
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                            };
                            // SAFETY: valid per-array-layer copy on open command list.
                            unsafe {
                                list.CopyTextureRegion(&dst_loc, origin.x, origin.y, 0, &src_loc, None);
                            }
                        }
                    }
                    retained.upload_slices.push(slice);
                    retained.textures.push(dst);
                }
                StagedCopy::ZeroBuffer { dst, size } => {
                    self.record_zero_buffer(device, &list, &mut retained, dst, size)?;
                }
                StagedCopy::ZeroTexture { dst } => {
                    self.record_zero_texture(device, &list, &mut retained, dst)?;
                }
            }
        }
        let drain_marker = drain.record(&list);
        // SAFETY: closing open upload command list prior to submission.
        unsafe { list.Close() }.map_err(|e| Dx12Error::from_win("Close(upload)", &e))?;
        Ok(Some(Dx12CommandBuffer {
            // SAFETY: upload allocator is exclusively owned by this command buffer.
            allocator: Some(unsafe { SendCom::from_wrapper(allocator) }),
            trim_state: None,
            stats: Default::default(),
            // SAFETY: closed upload command list is exclusively owned by this command buffer.
            list: Some(unsafe { SendCom::from_wrapper(list) }),
            drain_marker,
            initial_tex_states: Vec::new(),
            initial_buf_states: Vec::new(),
            retained,
            pending_maps: Vec::new(),
            pending_work_done: Vec::new(),
        }))
    }

    /// Atomically converts all retained [`UploadSlice`]s in `submitted` into [`UploadSlabPin`]s
    /// and seals active slabs with `active_leases == 0` to `in_flight` under one lock.
    pub(crate) fn seal_submitted_and_active(
        &self,
        submitted: &mut [Dx12CommandBuffer],
        serial: u64,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for cb in submitted {
            for slice in cb.retained.upload_slices.drain(..) {
                cb.retained.upload_slab_pins.push(slice.into_slab_pin());
            }
        }
        Self::seal_active_locked(&mut guard, serial);
    }

    #[allow(dead_code)]
    pub(crate) fn seal_active_serial(&self, serial: u64) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::seal_active_locked(&mut guard, serial);
    }

    fn seal_active_locked(inner: &mut UploadRingInner, serial: u64) {
        let mut still_active = Vec::new();
        for mut slab in inner.active.drain(..) {
            slab.serial = serial;
            if slab.inner.active_leases.load(Ordering::Acquire) > 0 {
                still_active.push(slab);
            } else {
                inner.in_flight.push_back(slab);
            }
        }
        inner.active = still_active;
    }

    pub(crate) fn retire_up_to(&self, completed: u64) {
        let mut dropped_transients = Vec::new();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut keep_pinned = VecDeque::new();
            while let Some(slab) = guard.in_flight.pop_front() {
                let leases = slab.inner.active_leases.load(Ordering::Acquire);
                if slab.serial <= completed && leases == 0 {
                    if slab.transient || guard.recycled.len() >= 4 {
                        dropped_transients.push(slab);
                    } else {
                        guard.recycled.push(slab);
                    }
                } else {
                    keep_pinned.push_back(slab);
                }
            }
            guard.in_flight = keep_pinned;

            let mut still_active = Vec::new();
            for slab in std::mem::take(&mut guard.active) {
                let leases = slab.inner.active_leases.load(Ordering::Acquire);
                if slab.serial > 0 && slab.serial <= completed && leases == 0 {
                    if slab.transient || guard.recycled.len() >= 4 {
                        dropped_transients.push(slab);
                    } else {
                        guard.recycled.push(slab);
                    }
                } else {
                    still_active.push(slab);
                }
            }
            guard.active = still_active;
        }
        drop(dropped_transients);
    }

    pub fn stats(&self) -> UploadRingStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        UploadRingStats {
            active_slabs: guard.active.len(),
            in_flight_slabs: guard.in_flight.len(),
            recycled_slabs: guard.recycled.len(),
            total_map_calls: guard.total_map_calls,
            total_uploads: guard.total_uploads,
        }
    }
}