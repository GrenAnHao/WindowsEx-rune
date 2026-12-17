//! The `Send` state of a [`Renderer`] (`WarmRenderer`) and its attachment/detachment conversions.

use crate::{
    BatchBind, DeviceKey, Instance, Renderer, RunKind, backdrop_blur, breaker, damaged, dxbc,
    effect_warm, element_shader, fill, layers, pass::Backdrop, shader_check, upload, variant,
};

/// The `Send` state of a [`Renderer`]: every field except `surfaces` / `surface_importer` (the
/// lazy native surface renderer, which holds `!Send` platform handles such as macOS's
/// `CVMetalTextureCache`). Prewarm and warm-up threads construct and transfer a `WarmRenderer`
/// directly so `Send` is proved by the compiler without `unsafe`, then attach it via
/// [`Renderer::from_warm`].
#[doc(hidden)]
pub struct WarmRenderer {
    pub(crate) effect_warm: effect_warm::EffectWarm,
    #[cfg(not(any(test, feature = "test-hooks")))]
    pub(crate) pinned_building: variant::PinnedState,
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub pinned_building: variant::PinnedState,
    pub(crate) element_shader_worker: element_shader::CompileWorker,
    pub(crate) lcd: variant::Lcd,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) lcd_draining: crate::draw::compact_glyph::WorkerDrain,
    pub(crate) compact_glyphs: crate::draw::compact_glyph::CompactGlyphState,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) compact_glyph_draining: crate::draw::compact_glyph::WorkerDrain,
    pub(crate) first_frame_submitted: std::sync::atomic::AtomicBool,
    #[cfg(feature = "media")]
    pub(crate) surfaces_building: Option<rune_media::native_surface::Building>,
    pub(crate) pipeline: rune_gpu::RenderPipeline,
    pub(crate) format: rune_gpu::TextureFormat,
    pub(crate) shader: Option<dxbc::Shaders>,
    pub(crate) layout: rune_gpu::PipelineLayout,
    pub(crate) vertex_entry: &'static str,
    pub(crate) uber_key: crate::pipelines::cache::UberKey,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) pipeline_cache: Option<crate::pipelines::cache::WeakCache>,
    pub(crate) extra: Vec<(rune_gpu::TextureFormat, rune_gpu::RenderPipeline)>,
    pub(crate) bind_group: rune_gpu::BindGroup,
    pub(crate) bind_layout: rune_gpu::BindGroupLayout,
    pub(crate) globals: rune_staging::OwnedBuffer,
    pub(crate) atlas: rune_staging::OwnedTexture,
    pub(crate) uber: variant::Uber,
    pub(crate) pinned: Option<Vec<Option<rune_gpu::RenderPipeline>>>,
    pub(crate) pinned_extra: Vec<(rune_gpu::TextureFormat, Vec<Option<rune_gpu::RenderPipeline>>)>,
    pub(crate) kinds: Vec<RunKind>,
    pub(crate) lcd_frame: bool,
    pub(crate) frame_wake: Option<std::sync::Arc<rune_core::live::Wake>>,
    pub(crate) stand_in: rune_staging::OwnedTexture,
    pub(crate) image_sampler: rune_gpu::Sampler,
    pub(crate) atlas_pages: Vec<(rune_staging::OwnedTexture, rune_gpu::BindGroup)>,
    pub(crate) images: Vec<Option<(upload::ImageSlotTexture, rune_gpu::BindGroup)>>,
    pub(crate) image_batches: Vec<(std::ops::Range<u32>, BatchBind)>,
    pub(crate) instances: rune_staging::GrowBuffer,
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) compact_glyphs_enabled: bool,
    pub(crate) count: u32,
    pub(crate) span_run_policy: crate::draw::SpanRunPolicy,
    pub(crate) layers: layers::Layers,
    pub(crate) srgb_blend: bool,
    pub(crate) effects: Vec<(u32, Instance)>,
    pub(crate) backdrops: Vec<Backdrop>,
    pub(crate) backdrop_used: bool,
    pub(crate) backdrop_blur: Option<backdrop_blur::BackdropBlur>,
    pub(crate) breakers: breaker::Breakers,
    pub(crate) uber_check: shader_check::UberCheck,
    pub(crate) uber_check_seq: rune_core::machine::Seq,
    #[cfg(target_arch = "wasm32")]
    pub(crate) uber_check_wake: shader_check::WakeSlot,
    pub(crate) uploads: upload::Uploads,
    pub(crate) fills: std::sync::Mutex<Option<fill::PendingFills>>,
    #[doc(hidden)]
    pub device_key: DeviceKey,
    pub(crate) is_software_adapter: bool,
    pub(crate) cpu_atlas_fills: bool,
    pub(crate) allow_atlas_t2t_copy: bool,
    pub(crate) max_texture_dim: u32,
    pub(crate) clear_quad: std::sync::OnceLock<rune_staging::OwnedBuffer>,
    pub(crate) damage: std::sync::Mutex<damaged::DamageState>,
}

#[cfg(not(target_arch = "wasm32"))]
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<WarmRenderer>();
};

impl Renderer {
    /// Attaches a `WarmRenderer` as a `Renderer` with no native surface renderer.
    #[doc(hidden)]
    pub fn from_warm(warm: WarmRenderer) -> Renderer {
        let WarmRenderer {
            effect_warm,
            first_frame_submitted,
            #[cfg(feature = "media")]
            surfaces_building,
            pipeline,
            format,
            shader,
            layout,
            vertex_entry,
            uber_key,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache,
            extra,
            bind_group,
            bind_layout,
            globals,
            atlas,
            uber,
            lcd,
            #[cfg(not(target_arch = "wasm32"))]
            lcd_draining,
            pinned,
            pinned_extra,
            pinned_building,
            element_shader_worker,
            kinds,
            lcd_frame,
            frame_wake,
            stand_in,
            image_sampler,
            atlas_pages,
            images,
            image_batches,
            instances,
            compact_glyphs,
            #[cfg(not(target_arch = "wasm32"))]
            compact_glyph_draining,
            #[cfg(any(test, feature = "test-hooks"))]
            compact_glyphs_enabled,
            count,
            span_run_policy,
            layers,
            srgb_blend,
            effects,
            backdrops,
            backdrop_used,
            backdrop_blur,
            breakers,
            uber_check,
            uber_check_seq,
            #[cfg(target_arch = "wasm32")]
            uber_check_wake,
            uploads,
            fills,
            device_key,
            is_software_adapter,
            cpu_atlas_fills,
            allow_atlas_t2t_copy,
            max_texture_dim,
            clear_quad,
            damage,
        } = warm;
        Renderer {
            effect_warm,
            first_frame_submitted,
            #[cfg(feature = "media")]
            surfaces: None,
            #[cfg(feature = "media")]
            surface_importer: None,
            fade_stops: [0.0; 2],
            #[cfg(feature = "media")]
            surfaces_building,
            #[cfg(feature = "media")]
            surface_content_gen: 0,
            pipeline,
            format,
            shader,
            layout,
            vertex_entry,
            uber_key,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache,
            extra,
            bind_group,
            bind_layout,
            globals,
            atlas,
            uber,
            lcd,
            #[cfg(not(target_arch = "wasm32"))]
            lcd_draining,
            pinned,
            pinned_extra,
            pinned_building,
            element_shader_worker,
            kinds,
            lcd_frame,
            frame_wake,
            stand_in,
            image_sampler,
            atlas_pages,
            images,
            image_batches,
            instances,
            compact_glyphs,
            #[cfg(not(target_arch = "wasm32"))]
            compact_glyph_draining,
            #[cfg(any(test, feature = "test-hooks"))]
            compact_glyphs_enabled,
            count,
            span_run_policy,
            ground: None,
            layers,
            srgb_blend,
            effects,
            backdrops,
            backdrop_used,
            backdrop_blur,
            breakers,
            uber_check,
            uber_check_seq,
            #[cfg(target_arch = "wasm32")]
            uber_check_wake,
            uploads,
            fills,
            device_key,
            is_software_adapter,
            cpu_atlas_fills,
            allow_atlas_t2t_copy,
            prefer_backdrop_blit: cfg!(target_vendor = "apple"),
            supports_first_instance: !cfg!(target_arch = "wasm32"),
            host_hooks: None,
            max_texture_dim,
            clear_quad,
            damage,
            pose: None,
            layer_encode_passes: std::sync::atomic::AtomicU64::new(0),
            gpu_timer: None,
            frame_draw_counters: crate::gpu_timer::FrameDrawCounters::new(),
        }
    }

    /// Drops surface-specific textures and scratch buffers before parking this renderer for a
    /// future surface (`warm::park` or a released window whose shared `Gpu` stays alive on a
    /// sibling), keeping compiled pipelines and the glyph atlas.
    #[doc(hidden)]
    #[cfg(not(any(target_os = "macos", target_arch = "wasm32")))]
    pub fn clear_for_park(&mut self) {
        self.clear_images();
        self.cancel_lcd_build();
        self.layers.clear_all();
        self.backdrops.clear();
        let dropped_blur = self.backdrop_blur.take();
        drop(dropped_blur);
        self.drop_shader_modules();
        self.release_pipeline_cache();
        self.uploads.prefix_stats = upload::UploadPrefixStats::new();
        self.uploads.stats_epoch = upload::prefix::next_upload_stats_epoch();
        self.forget_instances();
        self.uploads.sync_gauge();
        self.uploads.give_back_rect();
        self.uploads.trim();
        self.image_batches.clear();
        self.count = 0;
        self.ground = None;
        self.effects.clear();
        self.disarm_pose();
        self.release_gpu_timer();
        self.frame_draw_counters.reset();
        self.release_damage_retained();
        self.sync_layers_and_staging_gauges();
        #[cfg(all(feature = "alloc-sites", not(target_arch = "wasm32")))]
        self.report_pools();
    }

    /// Extracts the `Send` core when no native surface renderer has been created; drops `self` on
    /// the calling thread and returns `None` otherwise.
    #[doc(hidden)]
    #[cfg(not(any(target_os = "macos", target_arch = "wasm32")))]
    pub fn into_warm(self) -> Option<WarmRenderer> {
        #[cfg(feature = "media")]
        if self.surfaces.is_some() || self.surface_importer.is_some() {
            return None;
        }
        let Renderer {
            effect_warm,
            first_frame_submitted,
            #[cfg(feature = "media")]
            surfaces: _,
            #[cfg(feature = "media")]
            surface_importer: _,
            fade_stops: _,
            #[cfg(feature = "media")]
            surfaces_building,
            #[cfg(feature = "media")]
            surface_content_gen: _,
            pipeline,
            format,
            shader,
            layout,
            vertex_entry,
            uber_key,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache,
            extra,
            bind_group,
            bind_layout,
            globals,
            atlas,
            uber,
            lcd,
            #[cfg(not(target_arch = "wasm32"))]
            lcd_draining,
            pinned,
            pinned_extra,
            pinned_building,
            element_shader_worker,
            kinds,
            lcd_frame,
            frame_wake,
            stand_in,
            image_sampler,
            atlas_pages,
            images,
            image_batches,
            instances,
            compact_glyphs,
            #[cfg(not(target_arch = "wasm32"))]
            compact_glyph_draining,
            #[cfg(any(test, feature = "test-hooks"))]
            compact_glyphs_enabled,
            count,
            span_run_policy,
            ground: _,
            layers,
            srgb_blend,
            effects,
            backdrops,
            backdrop_used,
            backdrop_blur,
            breakers,
            uber_check,
            uber_check_seq,
            #[cfg(target_arch = "wasm32")]
            uber_check_wake,
            uploads,
            fills,
            device_key,
            is_software_adapter,
            cpu_atlas_fills,
            allow_atlas_t2t_copy,
            prefer_backdrop_blit: _,
            supports_first_instance: _,
            host_hooks: _,
            max_texture_dim,
            clear_quad,
            damage,
            pose: _,
            layer_encode_passes: _,
            gpu_timer: _,
            frame_draw_counters: _,
        } = self;
        Some(WarmRenderer {
            effect_warm,
            first_frame_submitted,
            #[cfg(feature = "media")]
            surfaces_building,
            pipeline,
            format,
            shader,
            layout,
            vertex_entry,
            uber_key,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache,
            extra,
            bind_group,
            bind_layout,
            globals,
            atlas,
            uber,
            lcd,
            #[cfg(not(target_arch = "wasm32"))]
            lcd_draining,
            pinned,
            pinned_extra,
            pinned_building,
            element_shader_worker,
            kinds,
            lcd_frame,
            frame_wake,
            stand_in,
            image_sampler,
            atlas_pages,
            images,
            image_batches,
            instances,
            compact_glyphs,
            #[cfg(not(target_arch = "wasm32"))]
            compact_glyph_draining,
            #[cfg(any(test, feature = "test-hooks"))]
            compact_glyphs_enabled,
            count,
            span_run_policy,
            layers,
            srgb_blend,
            effects,
            backdrops,
            backdrop_used,
            backdrop_blur,
            breakers,
            uber_check,
            uber_check_seq,
            #[cfg(target_arch = "wasm32")]
            uber_check_wake,
            uploads,
            fills,
            device_key,
            is_software_adapter,
            cpu_atlas_fills,
            allow_atlas_t2t_copy,
            max_texture_dim,
            clear_quad,
            damage,
        })
    }
}

#[cfg(all(test, not(target_os = "macos"), not(target_arch = "wasm32")))]
mod park_tests {
    use bytemuck::Zeroable;

    use crate::{Atlas, Instance, KIND_GLYPH, KIND_RECT, NO_CLIP, OFFSCREEN_FORMAT, Offscreen, Renderer};

    fn test_device_and_queue() -> Option<(rune_gpu::Device, rune_gpu::Queue)> {
        let instance = rune_gpu::Instance::new(rune_gpu::InstanceDescriptor::new_without_display_handle());
        let adapter = rune_core::task::block_on(
            instance.request_adapter(&rune_gpu::RequestAdapterOptions::default()),
        )
        .ok()?;
        rune_core::task::block_on(adapter.request_device(&rune_gpu::DeviceDescriptor::default())).ok()
    }

    #[test]
    fn clear_for_park_forgets_compact_glyphs_and_reprepares_with_backdrop() {
        let Some((device, queue)) = test_device_and_queue() else {
            return;
        };
        let size = (256u32, 128u32);
        let mut renderer = Renderer::new(&device, OFFSCREEN_FORMAT);
        let mut atlas = Atlas::new();
        atlas.data = vec![255u8; (crate::ATLAS_SIZE * 16) as usize];
        atlas.dirty = Some((0, 16));

        let mut instances = Vec::new();
        instances.push(Instance {
            rect: [8.0, 8.0, 240.0, 48.0],
            fill: [0.12, 0.24, 0.56, 1.0],
            params: [0.0, KIND_RECT, 0.0, 1.0],
            clip: NO_CLIP,
            ..Zeroable::zeroed()
        });
        for i in 0..12 {
            instances.push(Instance {
                rect: [16.0 + (i as f32) * 14.0, 72.0, 10.0, 12.0],
                fill: [1.0, 1.0, 1.0, 1.0],
                params: [0.0, KIND_GLYPH, 0.0, 1.0],
                uv: [0.0, 0.0, 0.0, 0.0],
                clip: NO_CLIP,
                ..Zeroable::zeroed()
            });
        }

        let target = Offscreen::new(&device, size.0, size.1).with_readback(&device);
        let clear = [0.0, 0.0, 0.0, 1.0];

        // Pump frames via `renderer.submit` so `first_frame_submitted` arms compact-glyph building.
        for _ in 0..60 {
            renderer.prepare(&device, &queue, &mut atlas, &instances, size);
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.draw_with_backdrop(&mut enc, &target.view, clear, &mut |_, _| {});
            let _ = renderer.submit(&queue, enc);
            if renderer
                .compact_glyphs
                .active()
                .is_some_and(|cg| cg.sync.is_synced())
            {
                break;
            }
            renderer.wait_compact_glyphs();
        }
        assert!(
            renderer
                .compact_glyphs
                .active()
                .is_some_and(|cg| cg.sync.is_synced()),
            "compact_glyphs must become active and synced before park"
        );

        renderer.clear_for_park();
        if let Some(cg) = renderer.compact_glyphs.active() {
            assert!(
                !cg.sync.is_synced(),
                "clear_for_park must unsync compact_glyphs when active, got {:?}",
                cg.sync
            );
            assert!(
                cg.wide_skipped.is_empty(),
                "clear_for_park must clear wide_skipped, got {:?}",
                cg.wide_skipped
            );
            assert!(
                cg.plan.runs.is_empty(),
                "clear_for_park must clear compact plan runs, got {:?}",
                cg.plan.runs
            );
        }

        // Reopen on a freshly recreated target: Frame 1 must already draw both the rect and the
        // glyphs cleanly via wide fallback even while compact glyphs rebuild asynchronously without
        // a DevicePipelineGuard.
        renderer.prepare(&device, &queue, &mut atlas, &instances, size);
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.draw_with_backdrop(&mut enc, &target.view, clear, &mut |_, _| {});
        target.copy(&mut enc);
        let _ = renderer.submit(&queue, enc);
        let frame1_rgba = target.read(&device);
        let rect_idx = ((20 * size.0 + 20) * 4) as usize;
        assert!(
            frame1_rgba[rect_idx + 2] > 100,
            "rect must draw immediately on Frame 1 after reopen, got {:?}",
            &frame1_rgba[rect_idx..rect_idx + 4]
        );
        let glyph_idx = ((78 * size.0 + 20) * 4) as usize;
        assert!(
            frame1_rgba[glyph_idx] > 200
                && frame1_rgba[glyph_idx + 1] > 200
                && frame1_rgba[glyph_idx + 2] > 200,
            "glyphs must draw immediately on Frame 1 after reopen, got {:?}",
            &frame1_rgba[glyph_idx..glyph_idx + 4]
        );

        // Pump until compact_glyphs completes Inactive -> Building -> Active and re-syncs.
        let mut synced_rgba = frame1_rgba;
        for _ in 0..60 {
            if renderer
                .compact_glyphs
                .active()
                .is_some_and(|cg| cg.sync.is_synced())
            {
                break;
            }
            renderer.wait_compact_glyphs();
            renderer.prepare(&device, &queue, &mut atlas, &instances, size);
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.draw_with_backdrop(&mut enc, &target.view, clear, &mut |_, _| {});
            target.copy(&mut enc);
            let _ = renderer.submit(&queue, enc);
            synced_rgba = target.read(&device);
        }
        assert!(
            renderer
                .compact_glyphs
                .active()
                .is_some_and(|cg| cg.sync.is_synced()),
            "compact_glyphs must re-sync after clear_for_park reopen"
        );
        assert!(
            synced_rgba[rect_idx + 2] > 100,
            "rect must draw after compact_glyphs re-sync, got {:?}",
            &synced_rgba[rect_idx..rect_idx + 4]
        );
        assert!(
            synced_rgba[glyph_idx] > 200
                && synced_rgba[glyph_idx + 1] > 200
                && synced_rgba[glyph_idx + 2] > 200,
            "compact glyph must draw after re-sync, got {:?}",
            &synced_rgba[glyph_idx..glyph_idx + 4]
        );
    }
}
