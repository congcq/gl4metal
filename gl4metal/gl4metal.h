#pragma once

#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>

#import "framebuffer.h"
#import "texture.h"
#import "shaders.h"
#import "sync.h"
#import "vertexarray.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <memory>
#include <deque>
#include <condition_variable>
#include <os/proc.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <GL/gl.h>
#include <GL/glcorearb.h>
#include <GL/glext.h>

#include "config.h"

#include "shadertranslator.h"

// MARK: - Vertex arrays

struct VertexAttrib {
	bool enabled = false;
	GLuint binding_index = 0;
	GLuint relative_offset = 0;
	GLint size = 4;
	GLenum type = GL_FLOAT;
	GLboolean normalized = GL_FALSE;
	bool integer = false; // glVertexAttribIFormat / glVertexAttribIPointer
};

// OpenGL 4.3 separates a generic attribute's format from the buffer stream it
// consumes. A single binding can feed several attributes with different relative
// offsets while sharing the same buffer, stride and instance divisor.
struct VertexBufferBinding {
	GLuint buffer = 0;
	GLintptr offset = 0;
	GLsizei stride = 0;
	GLuint divisor = 0;

	// Non-current VAOs can keep the old MTLBuffer alive after its GL name is
	// deleted and subsequently reused for a different buffer object.
	bool retains_deleted_buffer = false;
	__strong id<MTLBuffer> retained_deleted_buffer = nil;
	NSUInteger retained_deleted_buffer_size = 0;
};

struct VertexArray {
	VertexAttrib attribs[16];
	VertexBufferBinding vertex_bindings[16];
	GLuint element_array_buffer_id = 0;
	bool retains_deleted_element_buffer = false;
	__strong id<MTLBuffer> retained_deleted_element_buffer = nil;
	NSUInteger retained_deleted_element_buffer_size = 0;

	VertexArray() {
		// The default vertex-attrib-binding state associates attribute N with
		// binding N, matching the legacy glVertexAttribPointer convention.
		for (GLuint attrib_index = 0; attrib_index < 16; ++attrib_index)
			attribs[attrib_index].binding_index = attrib_index;
	}
};

// MARK: - Shaders

struct CompiledShaderStage; // opaque glslang stage retained between glCompileShader and glLinkProgram

struct ShaderObject {
	GLenum type = 0;
	// Immutable source is shared with CompiledShaderStage so compilation does not
	// duplicate the full original GLSL string for every attached program.
	std::shared_ptr<const std::string> source;
	std::string info_log;
	std::shared_ptr<CompiledShaderStage> compiled_stage;
	GLboolean compiled = GL_FALSE;
	GLboolean deleted = GL_FALSE; // glDeleteShader on a shader that is still attached to a program
};

// glGenSamplers objects: they override the sampling parameters of the texture bound to the same unit.
struct SamplerObject {
	GLenum min_filter = GL_NEAREST_MIPMAP_LINEAR;
	GLenum mag_filter = GL_LINEAR;
	GLenum wrap_s = GL_REPEAT, wrap_t = GL_REPEAT, wrap_r = GL_REPEAT;
	GLfloat min_lod = -1000.0f, max_lod = 1000.0f, lod_bias = 0.0f;
	GLfloat max_anisotropy = 1.0f;
	GLenum compare_mode = GL_NONE, compare_func = GL_LEQUAL;
	GLfloat border_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

// glBindBufferBase / glBindBufferRange on GL_UNIFORM_BUFFER
struct UniformBufferBinding {
	GLuint buffer = 0;
	GLintptr offset = 0;
	GLsizeiptr size = 0; // 0 = the whole buffer
};

// GL_ARB_draw_buffers_blend / GL 4.0: parameters are independent per draw buffer.
struct BlendBufferState {
	GLenum src_rgb = GL_ONE;
	GLenum dst_rgb = GL_ZERO;
	GLenum src_alpha = GL_ONE;
	GLenum dst_alpha = GL_ZERO;
	GLenum equation_rgb = GL_FUNC_ADD;
	GLenum equation_alpha = GL_FUNC_ADD;
};

// MARK: - Programs

struct ProgramAttrib {
	std::string name;
	GLint gl_index;         // what glGetAttribLocation returns / glVertexAttribPointer indexes
	uint32_t msl_location;  // [[attribute(n)]] of the MSL vertex function
	GLint vecsize;
	bool is_integer;        // integer vertex format needed
	bool is_unsigned;       // uint/uvec vertex input
};

struct ProgramUniform {
	TranslatedUniform info; // name, type, per-stage layout in the default uniform block
	GLint base_location;    // an array of N elements owns N consecutive locations
	std::vector<GLint> units; // samplers: texture unit set with glUniform1i
	bool is_image = false;   // opaque image uniforms are reflected and location-addressable, but have no UBO storage
	GLenum opaque_gl_type = 0; // exact GL_IMAGE_* type reported by glGetActiveUniform
	uint32_t image_index = 0;  // first flattened ProgramObject::storage_images / image_units element
};

struct ProgramBlock {
	TranslatedBlock info;
	GLuint binding_point = 0; // glUniformBlockBinding: GL_UNIFORM_BUFFER binding point the block reads from
	std::vector<GLuint> active_uniform_indices;
};

struct ActiveUniformInfo {
	std::string name;
	GLenum type = GL_FLOAT;
	GLint size = 1;
	GLint block_index = -1;
	GLint offset = -1;
	GLint array_stride = 0;
	GLint matrix_stride = 0;
	GLboolean row_major = GL_FALSE;
};

struct ProgramObject {
	std::vector<GLuint> shaders; // attached
	GLboolean linked = GL_FALSE, validated = GL_FALSE, deleted = GL_FALSE;
	bool has_executable = false; // may remain true while a failed relinked program is still current
	std::string info_log;
	std::unordered_map<std::string, GLuint> attrib_bindings; // glBindAttribLocation, applied at link time
	std::unordered_map<std::string, uint32_t> frag_data_bindings; // glBindFragDataLocation, applied at link time
	std::unordered_map<std::string, uint32_t> frag_data_binding_indices; // glBindFragDataLocationIndexed, applied at link time

	// results of the last successful link
	id<MTLFunction> vertex_function = nil;
	id<MTLFunction> fragment_function = nil;
	id<MTLFunction> task_function = nil;       // Metal object stage
	id<MTLFunction> mesh_function = nil;
	id<MTLFunction> mesh_function_flipped = nil;
	id<MTLFunction> vertex_function_flipped = nil; // vertex_function with gl_Position.y negated (texture targets)
	std::vector<ProgramAttrib> attribs;
	std::vector<ProgramUniform> uniforms; // default-block uniforms, samplers, and opaque image uniforms with locations
	// Stable indices into uniforms for the draw-time feedback-loop check; avoid
	// rescanning unrelated scalar/vector uniforms on every chunk draw.
	std::vector<uint32_t> sampler_uniform_indices;
	std::vector<ActiveUniformInfo> active_uniforms; // GL_ACTIVE_UNIFORMS includes named-block members too
	std::vector<std::pair<GLint, GLint>> locations; // GL uniform location -> (index in uniforms, array element)
	std::vector<uint8_t> uniform_data[5];           // default uniforms: vertex, fragment, compute, task/object, mesh
	std::unordered_map<std::string, GLint> frag_outputs;
	std::unordered_map<std::string, GLint> frag_output_indices;
	std::vector<ProgramBlock> blocks;
	std::vector<TranslatedStorageBuffer> storage_buffers;
	std::vector<TranslatedImage> storage_images;
	bool needs_buffer_size_buffer[5] = {false, false, false, false, false};
	std::vector<GLint> image_units; // GL image-unit uniform values, parallel to flattened storage_images
	id<MTLComputePipelineState> compute_pipeline = nil;
	uint32_t compute_workgroup_size[3] = {1, 1, 1};
	uint32_t task_workgroup_size[3] = {1, 1, 1};
	uint32_t mesh_workgroup_size[3] = {1, 1, 1};
	uint32_t task_payload_size = 0;
	uint32_t mesh_vertices_out = 0;
	uint32_t mesh_primitives_out = 0;
	GLenum mesh_output_type = 0;
	// Stable identities are assigned by the process-lifetime MSL stage cache.
	// They let render-pipeline cache keys ignore transient GL program names.
	uint64_t vertex_stage_cache_id = 0;
	uint64_t fragment_stage_cache_id = 0;
	uint64_t task_stage_cache_id = 0;
	uint64_t mesh_stage_cache_id = 0;
	bool is_compute = false;
	bool is_mesh = false;
	bool uses_gl_frag_coord = false; // fragment MSL needs the per-render-pass coordinate parameters

	// Large default-uniform blocks use a per-command-buffer arena slice while
	// changing, then an immutable GPU snapshot when stable across command buffers.
	// Arena generations prevent a recycled upload buffer from being reused by a
	// later command buffer. Appended to preserve the established member layout.
	uint64_t uniform_data_revision[5] = {1, 1, 1, 1, 1};
	uint64_t uniform_gpu_revision[5] = {0, 0, 0, 0, 0};
	uintptr_t uniform_gpu_device_identity[5] = {0, 0, 0, 0, 0};
	uint64_t uniform_gpu_arena_generation[5] = {0, 0, 0, 0, 0};
	NSUInteger uniform_gpu_offset[5] = {0, 0, 0, 0, 0};
	bool uniform_gpu_is_transient[5] = {false, false, false, false, false};
	__strong id<MTLBuffer> uniform_gpu_buffer[5] = {nil, nil, nil, nil, nil};

};

struct ShaderStorageBufferBinding {
	GLuint buffer = 0;
	GLintptr offset = 0;
	GLsizeiptr size = 0; // 0 = whole store
};

// Immutable GL storage and CPU mapping metadata. Metal shared buffers provide a
// stable CPU address, so persistent/coherent mappings can be represented without
// a staging allocation. The application remains responsible for fences when it
// accesses ranges concurrently with GPU work.
struct BufferStorageInfo {
	GLbitfield flags = 0;
};

struct BufferMappingInfo {
	void *pointer = nullptr;
	// Keep the exact backing allocation alive for the full mapping lifetime.
	// The raw pointer returned to GL clients must never outlive this MTLBuffer.
	__strong id<MTLBuffer> storage = nil;
	GLintptr offset = 0;
	GLsizeiptr length = 0;
	GLbitfield access = 0;
	bool persistent = false;
	bool coherent = false;
};

struct ImageUnitBinding {
	GLuint texture = 0;
	GLint level = 0;
	GLboolean layered = GL_FALSE;
	GLint layer = 0;
	GLenum access = GL_READ_ONLY;
	GLenum format = GL_RGBA8;
};

struct RenderPipelineCacheEntry {
	__strong id<MTLRenderPipelineState> pipeline = nil;
	uint64_t last_used = 0;
};

struct GLQueryAsyncResult {
	std::mutex mutex;
	std::condition_variable condition;
	GLuint64 result = 0;
	GLuint64 start_timestamp = 0;
	GLuint64 end_timestamp = 0;
	bool timestamp_available = false;
	bool start_available = false;
	bool end_available = false;
	bool available = false;
	bool failed = false;
};

struct GLQueryObject {
	GLenum target = 0;
	GLuint64 result = 0;
	bool active = false;
	bool available = false;
	bool delete_pending = false;
	// Timer queries complete asynchronously on Metal's GPU queue. This separately
	// owned state remains valid even if the GL query name is deleted before completion.
	std::shared_ptr<GLQueryAsyncResult> async_result;
};

// Retain everything referenced through an MTL4 argument table until the GPU has
// completed the command buffer that snapshots those bindings. A residency set
// makes allocations resident but does not replace application lifetime tracking.
struct Metal4InFlightSubmission {
	uint64_t event_value = 0;
	__strong id<MTL4CommandBuffer> command_buffer = nil;
	__strong id<MTLResidencySet> residency_set = nil;
	std::vector<id<MTLResource>> resources;
	std::vector<id<MTLSamplerState>> samplers;
	std::vector<id<MTLComputePipelineState>> compute_pipelines;
};

struct MTLContext {
	id<MTLDevice> device;
	id<MTLCommandQueue> commandQueue;
	CAMetalLayer *metalLayer;

	id<CAMetalDrawable> currentDrawable;
	id<MTLCommandBuffer> currentCommandBuffer;
	id<MTLRenderCommandEncoder> currentEncoder; // open render pass of the current draw framebuffer, nil if none
	id<MTLRenderPipelineState> pipelineState;
	id<MTLDepthStencilState> depthStencilState;
	id<MTLTexture> depthTexture; // depth/stencil of the default framebuffer
	NSUInteger render_target_width, render_target_height; // size of the open render pass

	GLuint current_vao;
	GLuint next_buffer_id;
	GLuint next_vao_id;
	GLuint next_texture_id;
	GLuint next_fbo_id;
	GLuint next_shader_id; // shared with programs later (GL uses one name space for both)

	std::unordered_map<GLenum, GLuint> bound_buffers;
	std::unordered_map<GLuint, id<MTLBuffer>> buffer_objects;
	// Appended buffer metadata tracks GL immutable stores and map lifetime; it is
	// kept separate from MTLBuffer so texture/vertex views can retain the resource.
	std::unordered_map<GLuint, BufferStorageInfo> buffer_storage_info;
	std::unordered_map<GLuint, BufferMappingInfo> buffer_mapping_info;
	std::unordered_map<GLuint, VertexArray> vao_objects;
	std::unordered_map<GLuint, TextureObject> texture_objects;
	std::unordered_map<GLuint, FBO> fbo_objects;
	std::unordered_map<GLuint, ShaderObject> shader_objects;

	// texture bindings: [texture unit][target] -> texture name
	GLuint active_texture_unit;
	std::unordered_map<GLenum, GLuint> bound_textures[GL4METAL_MAX_TEXTURE_UNITS];
	struct {
		GLsizei w, h;
		GLenum internalformat;
	} proxy_texture_2d; // result of the last glTexImage2D(GL_PROXY_TEXTURE_2D)

	// framebuffer bindings (0 = the CAMetalLayer drawable)
	GLuint draw_fbo, read_fbo;

	// pixel storage
	GLint unpack_alignment, unpack_row_length, unpack_skip_pixels, unpack_skip_rows;
	GLint pack_alignment, pack_row_length, pack_skip_pixels, pack_skip_rows;

	// enable/disable caps that have no dedicated field below
	std::unordered_map<GLenum, GLboolean> caps;

	GLboolean depth_test_enabled, depth_write_enabled;
	GLenum depth_func;

	MTLClearColor clear_color;
	double clear_depth;
	GLint clear_stencil;
	GLbitfield clear_flags;

	struct {
		GLint x, y;
		GLsizei w, h;
	} viewport, scissor;

	GLboolean scissor_test_enabled;

	// Programs. Kept at the very end on purpose: members added in the middle of this class shift every member after
	// them, and any .mm that is not recompiled against the new header would silently read/write the wrong fields.
	std::unordered_map<GLuint, ProgramObject> program_objects;
	GLuint current_program; // glUseProgram, 0 = none

	// Draw state, also appended at the end (see the note above).
	GLenum blend_src_rgb, blend_dst_rgb, blend_src_alpha, blend_dst_alpha;
	GLenum blend_eq_rgb, blend_eq_alpha;
	GLfloat blend_color[4];
	GLboolean color_mask[4];
	GLenum cull_face_mode, front_face, polygon_mode;
	GLfloat polygon_offset_factor, polygon_offset_units;
	GLfloat depth_range_near, depth_range_far;

	// Attachments of the open render pass (pipelines have to be created for exactly these formats).
	MTLPixelFormat pass_color_format[GL4METAL_MAX_COLOR_ATTACHMENTS];
	MTLPixelFormat pass_depth_format, pass_stencil_format;
	bool pass_flipped; // the pass renders to a texture: Y is flipped so rows are bottom-first like GL

	id<MTLDepthStencilState> no_depth_state;  // used when the pass has no depth attachment
	id<MTLBuffer> constant_attrib_buffer;     // 32 bytes: float (0,0,0,1) then int (0,0,0,1), GL's default generic attribute
	id<MTLTexture> fallback_texture;          // what an unbound/incomplete texture samples: (0,0,0,1)
	std::unordered_map<std::string, RenderPipelineCacheEntry> pipeline_cache;
	std::unordered_map<std::string, id<MTLSamplerState>> sampler_cache;

	// Sampler objects, uniform buffer bindings, fences (appended at the end, see the note above).
	GLuint next_sampler_id;
	std::unordered_map<GLuint, SamplerObject> sampler_objects;
	GLuint bound_samplers[GL4METAL_MAX_TEXTURE_UNITS]; // glBindSampler, 0 = none
	UniformBufferBinding uniform_buffer_bindings[GL4METAL_MAX_UNIFORM_BUFFER_BINDINGS];
	ShaderStorageBufferBinding shader_storage_buffer_bindings[GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS];
	ImageUnitBinding image_unit_bindings[GL4METAL_MAX_IMAGE_UNITS];
	std::unordered_set<const void *> sync_objects;
	id<MTLCommandBuffer> last_committed_buffer;
	GLboolean pack_swap_bytes = GL_FALSE; // GL_PACK_SWAP_BYTES; appended to preserve existing member offsets

	// Renderbuffer state is appended to keep offsets of older members stable across the ObjC++ translation units.
	GLuint next_renderbuffer_id = 0;
	GLuint bound_renderbuffer = 0;
	std::unordered_map<GLuint, RenderbufferObject> renderbuffer_objects;
	NSUInteger pass_sample_count = 1;

	// GL stencil state is stored per face; appended to preserve all older member offsets.
	struct StencilFaceState {
		GLenum func = GL_ALWAYS;
		GLint ref = 0;
		GLuint value_mask = 0xFFFFFFFFu;
		GLuint write_mask = 0xFFFFFFFFu;
		GLenum fail = GL_KEEP;
		GLenum depth_fail = GL_KEEP;
		GLenum depth_pass = GL_KEEP;
	};
	StencilFaceState stencil_front;
	StencilFaceState stencil_back;
	GLuint primitive_restart_index = 0xFFFFFFFFu;

	// Per-draw-buffer state from GL 3.0+. Metal stores write masks and blend enable
	// in each render-pipeline color attachment descriptor. Appended to preserve layout.
	GLboolean color_masks[GL4METAL_MAX_COLOR_ATTACHMENTS][4] = {};
	GLboolean blend_enabled[GL4METAL_MAX_COLOR_ATTACHMENTS] = {};

	// Last command buffer that encoded a draw using each GL buffer object. This lets
	// CPU updates rename storage instead of stalling the entire render thread.
	std::unordered_map<GLuint, id<MTLCommandBuffer>> buffer_last_use;

	// Independent blend factors/equations for GL draw-buffer indices 0...7.
	// Appended to keep the offsets of older MTLContext members stable.
	BlendBufferState blend_buffers[GL4METAL_MAX_COLOR_ATTACHMENTS];

	// Exact GL buffer-store sizes. Metal storage may include small native texture-buffer alignment slack.
	std::unordered_map<GLuint, NSUInteger> buffer_sizes;

	// Default drawable depth/stencil contents are transient between presents. Appended to preserve layout.
	bool default_color_has_contents = false;
	bool default_depth_has_contents = false;
	bool default_stencil_has_contents = false;
	bool pass_uses_default_framebuffer = false;
	bool discard_default_depth_stencil_on_end = false;
	// Fragment gl_FragCoord parameters are constant for the lifetime of one render encoder.
	bool fragcoord_params_bound = false;

	// Compute encoder is appended to preserve all existing MTLContext member offsets.
	id<MTLComputeCommandEncoder> currentComputeEncoder = nil;
	uint64_t render_pass_serial = 0; // logical pass identity; feedback blits may split Metal encoders

	// GL_UNPACK_IMAGE_HEIGHT / GL_UNPACK_SKIP_IMAGES are used only by 3D uploads.
	// Appended so adding pixel-store state does not shift established context offsets.
	GLint unpack_image_height = 0;
	GLint unpack_skip_images = 0;
	GLint pack_image_height = 0;
	GLint pack_skip_images = 0;
	GLboolean unpack_swap_bytes = GL_FALSE;
	struct { GLsizei w = 0, h = 0, d = 0; GLenum internalformat = 0; } proxy_texture_3d;

	// TBDR load/store hints for the currently encoded render pass. Appended to preserve
	// all established MTLContext member offsets across Objective-C++ translation units.
	uint32_t pass_color_attachment_mask = 0;
	uint32_t pass_discard_color_store_mask = 0;
	bool pass_discard_depth_store = false;
	bool pass_discard_stencil_store = false;

	// Active render-pass identity and per-frame counters. Keep these appended so
	// every Objective-C++ translation unit retains the established MTLContext layout.
	GLuint pass_draw_fbo = UINT32_MAX;
	uint64_t frame_render_pass_created_count = 0;
	uint64_t frame_render_pass_reused_count = 0;
	uint64_t frame_merged_blit_draw_count = 0;
	// FBO names may differ while their physical Metal attachment set is identical.
	// These counters report render-encoder retargeting without creating a new pass.
	uint64_t frame_render_pass_alias_candidates = 0;
	uint64_t frame_render_pass_alias_reuses = 0;
	uint64_t frame_render_pass_alias_misses = 0;
	// 2D-array proxy state is appended to preserve established MTLContext offsets.
	struct { GLsizei w = 0, h = 0, layers = 0; GLenum internalformat = 0; } proxy_texture_2d_array;
	struct { GLsizei w = 0; GLenum internalformat = 0; } proxy_texture_1d;

	// GL query objects are context state. Keep them appended so existing ObjC++
	// translation units retain all established MTLContext member offsets.
	GLuint next_query_name = 0;
	std::unordered_set<GLuint> query_names;
	std::unordered_map<GLuint, GLQueryObject> query_objects;
	std::unordered_map<GLenum, GLuint> active_queries;
	bool conditional_render_active = false;
	bool conditional_render_should_draw = true;
	GLuint conditional_render_query = 0;

	// Metal 4 is adopted incrementally: compute/transfer dispatches use a dedicated
	// MTL4 queue while rasterization and CAMetalLayer presentation remain classic.
	// Classic and Metal 4 queues are serialized with this monotonic shared-event timeline.
	bool metal4Enabled = false;
	__strong id<MTL4Compiler> metal4Compiler = nil;
	__strong id<MTL4CommandQueue> metal4CommandQueue = nil;
	__strong id<MTLSharedEvent> metal4InteropEvent = nil;
	__strong id<MTL4ArgumentTable> metal4ComputeArgumentTable = nil;
	__strong id<MTL4CommandBuffer> currentMetal4CommandBuffer = nil;
	__strong id<MTL4ComputeCommandEncoder> currentMetal4ComputeEncoder = nil;
	__strong id<MTLResidencySet> currentMetal4ResidencySet = nil;
	__strong id<MTL4CommandAllocator> metal4CommandAllocators[3] = { nil, nil, nil };
	__strong id<MTL4CommandBuffer> metal4CommandBuffers[3] = { nil, nil, nil };
	__strong id<MTLResidencySet> metal4ResidencySets[3] = { nil, nil, nil };
	__strong id<MTLBuffer> metal4TransientBuffers[3] = { nil, nil, nil };
	NSUInteger metal4TransientBufferOffsets[3] = { 0, 0, 0 };
	uint64_t metal4AllocatorEventValues[3] = { 0, 0, 0 };
	uint32_t metal4AllocatorCursor = 0;
	uint32_t metal4CurrentAllocatorIndex = 0;
	uint64_t metal4NextEventValue = 0;
	uint64_t metal4CurrentEventValue = 0;
	uint64_t metal4LastClassicEventValue = 0;
	uint64_t metal4LastComputeEventValue = 0;
	uint64_t classicWaitEventValue = 0;
	// MTL4ComputeCommandEncoder also records blit operations. Track the last stage
	// so dispatch<->blit hazards get an explicit intra-encoder visibility barrier.
	uint8_t metal4LastWorkStage = 0; // 0=none, 1=dispatch, 2=blit
	// Blit resources are untracked on Metal 4. Track resource-level reads/writes so
	// independent copies can remain unordered while dependent copies get a barrier.
	std::vector<const void *> metal4BlitReadResourceKeys;
	std::vector<const void *> metal4BlitWriteResourceKeys;
	std::vector<id<MTLResource>> metal4CurrentResources;
	std::vector<id<MTLSamplerState>> metal4CurrentSamplers;
	std::vector<id<MTLComputePipelineState>> metal4CurrentComputePipelines;
	std::unordered_set<const void *> metal4CurrentResourceKeys;
	std::deque<Metal4InFlightSubmission> metal4InFlightSubmissions;
	std::unordered_map<GLuint, uint64_t> buffer_last_use_event_value;
	// Metal 4 resources are untracked. Keep stage masks for explicit hazards
	// between successive encoders on the same MTL4CommandQueue. These are
	// appended to preserve the established MTLContext member layout.
	uint32_t metal4CurrentEncoderStages = 0;
	uint32_t metal4PendingQueueBarrierStages = 0;
	// Buffers that have been exposed to shader-storage writes or GPU blit destinations.
	// A pending read-only buffer may be copy-on-write renamed in shared memory; a buffer
	// that a GPU stage may write must be synchronized before preserving its contents.
	std::unordered_set<GLuint> buffer_may_be_gpu_written;
	std::array<GenericAttrib, 16> generic_attrib_values = [] {
		std::array<GenericAttrib, 16> values{};
		values[1].f[0] = values[1].f[1] = values[1].f[2] = values[1].f[3] = 1.0f;
		values[2].f[0] = values[2].f[1] = 0.0f;
		values[2].f[2] = 1.0f;
		values[2].f[3] = 0.0f;
		return values;
	}();
};

extern thread_local MTLContext ctx;

// Apple2 and newer GPU families expose Metal's secondary fragment color output
// and Source1 blend factors. Keep the GL capability tied to the active device.
inline bool gl4metalSupportsDualSourceBlend(void) {
	return ctx.device && [ctx.device supportsFamily:MTLGPUFamilyApple2];
}

static inline uint64_t gl4metalRecommendedWorkingSetSize(id<MTLDevice> device) {
	if (!device) return 0;

	if (@available(iOS 16.0, *)) {
		return device.recommendedMaxWorkingSetSize;
	}

	const uint64_t total_memory = [NSProcessInfo processInfo].physicalMemory;
	return (total_memory <= 2ULL * 1024 * 1024 *1024) ? (total_memory / 2) : (total_memory - total_memory / 3);
}

static inline NSUInteger gl4metalScaleCacheBudget(NSUInteger normalCount, NSUInteger minimumCount) {
	if (!ctx.device || normalCount == 0) return normalCount;

	const uint64_t recommended = gl4metalRecommendedWorkingSetSize(ctx.device);
	if (recommended == 0) return normalCount;

	const uint64_t allocated = ctx.device.currentAllocatedSize;
	if (allocated >= recommended - recommended / 8) {
		return std::max(minimumCount, normalCount / 4);
	}

	if (allocated >= recommended - recommended / 4) {
		return std::max(minimumCount, normalCount / 2);
	}

	return normalCount;
}

// Bound retained Metal state caches to the device's recommended working set.
// The count shrinks as app-owned Metal allocations approach the device budget;
// zero/unknown recommendations preserve the conservative normal limit.
static inline NSUInteger gl4metalCacheEntryBudget(NSUInteger normalCount, NSUInteger minimumCount) {
	return gl4metalScaleCacheBudget(normalCount, minimumCount);
}

static inline NSUInteger gl4metalCacheByteBudget(NSUInteger normalBytes, NSUInteger minimumBytes) {
	return gl4metalScaleCacheBudget(normalBytes, minimumBytes);
}

// CPU-side source/metadata caches consume the same iOS process footprint as
// shared Metal buffers. os_proc_available_memory is advisory and must be queried
// at use time rather than cached across frames.
static inline NSUInteger gl4metalCPUCacheByteBudget(NSUInteger normalBytes, NSUInteger minimumBytes) {
	if (normalBytes == 0) return normalBytes;
	if (@available(iOS 13.0, *)) {
		const size_t available = os_proc_available_memory();
		if (available == 0 || available < 96u * 1024u * 1024u)
			return minimumBytes;
		if (available < 192u * 1024u * 1024u)
			return std::max(minimumBytes, normalBytes / 4);
		if (available < 384u * 1024u * 1024u)
			return std::max(minimumBytes, normalBytes / 2);
	}
	return normalBytes;
}

static inline void traceFramebufferMap(const char *operation) {
	static const bool enabled = [] {
		const char *diagnostics = std::getenv("GL4METAL_DIAGNOSTICS");
		if (!diagnostics || diagnostics[0] != '1') return false;
		const char *value = std::getenv("GL4METAL_TRACE_FBO_MAP");
		return value && value[0] == '1';
	}();
	if (!enabled) return;
	GL4METAL_LOG("FBO map before %s: ctx=%p map=%p size=%zu buckets=%zu load=%.3f draw=%u read=%u",
		operation ? operation : "unknown", (void *)&ctx, (void *)&ctx.fbo_objects,
		ctx.fbo_objects.size(), ctx.fbo_objects.bucket_count(), (double)ctx.fbo_objects.load_factor(),
		ctx.draw_fbo, ctx.read_fbo);
}
#define GL4METAL_FBO_FIND(framebufferName) (traceFramebufferMap(__func__), ctx.fbo_objects.find(framebufferName))

// Runtime-gated capability helpers (gl4metal.mm).
bool gl4metalSupportsComputeShaders(void);
NSUInteger gl4metalMaxComputeWorkGroupInvocations(void);
bool gl4metalSupportsMeshShaders(void);
bool gl4metalSupportsIndirectMeshDraw(void);
NSUInteger gl4metalMaxMeshThreadgroupsPerGrid(void);
NSUInteger gl4metalMaxMeshWorkgroupInvocations(void);
MTLLanguageVersion gl4metalMetalLanguageVersion(void);


// Buffer-size metadata is queried by several GL entry points and may be touched
// during late JVM/renderer teardown. Keep its registry and mutex alive for the
// process lifetime, and protect every lookup/update/erase independently of the
// Objective-C Metal buffer objects. The legacy MTLContext::buffer_sizes member
// remains in place to preserve the established context layout, but is unused.
struct GL4MetalBufferSizeRegistry {
	std::mutex mutex;
	std::unordered_map<GLuint, NSUInteger> sizes;
};

static inline GL4MetalBufferSizeRegistry &gl4metalBufferSizeRegistry() {
	static GL4MetalBufferSizeRegistry *registry = new GL4MetalBufferSizeRegistry();
	return *registry;
}

static inline NSUInteger glBufferLogicalSize(GLuint bufferName) {
	GL4MetalBufferSizeRegistry &registry = gl4metalBufferSizeRegistry();
	std::lock_guard<std::mutex> lock(registry.mutex);
	const auto sizeIt = registry.sizes.find(bufferName);
	return sizeIt != registry.sizes.end() ? sizeIt->second : 0;
}

static inline void gl4metalSetBufferLogicalSize(GLuint bufferName, NSUInteger size) {
	GL4MetalBufferSizeRegistry &registry = gl4metalBufferSizeRegistry();
	std::lock_guard<std::mutex> lock(registry.mutex);
	registry.sizes[bufferName] = size;
}

static inline void gl4metalEraseBufferLogicalSize(GLuint bufferName) {
	GL4MetalBufferSizeRegistry &registry = gl4metalBufferSizeRegistry();
	std::lock_guard<std::mutex> lock(registry.mutex);
	registry.sizes.erase(bufferName);
}

static inline GLuint boundBuffer(GLenum target) {
	auto it = ctx.bound_buffers.find(target);
	return it == ctx.bound_buffers.end() ? 0 : it->second;
}

#ifdef __cplusplus
extern "C" {
#endif

GLboolean gl4metalInit();
void updateDepthStencilState();

#ifdef __cplusplus
}
#endif

// MARK: - Internal helpers (C++ linkage, not part of the GL API)

bool gl4metalEnsureClassicCommandBuffer(void);
GLint gl4metalMaxTextureDimension2D(void);
void gl4metalCommitClassicCommandBuffer(void);
void gl4metalCommitMetal4Compute(void);
// draw.mm owns the transient vertex/uniform upload arena; command-buffer submit
// notifies it here so the arena can be recycled only after GPU completion.
void resetDrawTransientUploadArena(id<MTLCommandBuffer> commandBuffer);
void resetTextureUploadArenaMetal4(id<MTL4CommandBuffer> command_buffer);
void gl4metalReapMetal4Submissions(void);
bool gl4metalWaitForMetal4Event(uint64_t target_value, uint64_t timeout_milliseconds);
bool gl4metalWaitForMetal4EventNanoseconds(id<MTLSharedEvent> shared_event, uint64_t target_value, uint64_t timeout_nanoseconds);
bool gl4metalBeginMetal4Compute(void);
bool gl4metalMetal4PrepareDispatch(void);
bool gl4metalMetal4StageBytes(const void *bytes, NSUInteger length, id<MTLBuffer> __strong *out_buffer, NSUInteger *out_offset);
bool gl4metalMetal4CopyBuffer(id<MTLBuffer> source_buffer, NSUInteger source_offset,
	id<MTLBuffer> destination_buffer, NSUInteger destination_offset, NSUInteger size);
bool gl4metalMetal4CopyBufferToTexture(id<MTLBuffer> source_buffer, NSUInteger source_offset,
	NSUInteger source_bytes_per_row, NSUInteger source_bytes_per_image, MTLSize source_size,
	id<MTLTexture> destination_texture, NSUInteger destination_slice, NSUInteger destination_level, MTLOrigin destination_origin);
bool gl4metalMetal4CopyBufferToTextureOptions(id<MTLBuffer> source_buffer, NSUInteger source_offset,
	NSUInteger source_bytes_per_row, NSUInteger source_bytes_per_image, MTLSize source_size,
	id<MTLTexture> destination_texture, NSUInteger destination_slice, NSUInteger destination_level,
	MTLOrigin destination_origin, MTLBlitOption options);
bool gl4metalMetal4CopyTextureRegion(id<MTLTexture> source_texture, NSUInteger source_slice, NSUInteger source_level,
	MTLOrigin source_origin, MTLSize source_size, id<MTLTexture> destination_texture,
	NSUInteger destination_slice, NSUInteger destination_level, MTLOrigin destination_origin);
bool gl4metalMetal4GenerateMipmaps(id<MTLTexture> texture);
bool gl4metalMetal4CopyTextureToBuffer(id<MTLTexture> source_texture, NSUInteger source_slice, NSUInteger source_level,
	MTLOrigin source_origin, MTLSize source_size, id<MTLBuffer> destination_buffer,
	NSUInteger destination_offset, NSUInteger destination_bytes_per_row, NSUInteger destination_bytes_per_image, MTLBlitOption options);
bool gl4metalMetal4BindBuffer(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot);
bool gl4metalMetal4BindTexture(id<MTLTexture> texture, NSUInteger slot);
bool gl4metalMetal4UseBuffer(id<MTLBuffer> buffer);
bool gl4metalMetal4BindSampler(id<MTLSamplerState> sampler, NSUInteger slot);
bool gl4metalMetal4BindBytes(const void *bytes, NSUInteger length, NSUInteger slot);
void gl4metalMetal4UseComputePipeline(id<MTLComputePipelineState> pipeline);
void gl4metalMarkMetal4BufferUsed(GLuint buffer_id);

MTLCompareFunction getMetalCompareFunc(GLenum func);                // gl4metal.mm
void gl4metalSetErrorImpl(GLenum error, const char *function, const char *file, int line); // getter.mm
#define gl4metalSetError(error) gl4metalSetErrorImpl((error), __func__, __FILE__, __LINE__)
void genericAttribValue(GLuint index, bool integer, void *out16);   // vertexarray.mm: glVertexAttrib* current value
void invalidateConvertedVertexBuffers(GLuint buffer);               // draw.mm: invalidate cached integer attribute repacks
void markBufferUsed(GLuint buffer);                                 // buffers.mm: record one GPU buffer use
void markBuffersUsed(const GLuint *buffers, size_t count);          // buffers.mm: batch GPU buffer-use tracking per draw

#include "exports.h"
