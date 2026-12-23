#import "draw.h"
#import "buffers.h"

#include <mutex>
#include <atomic>
#include <limits>
#include <new>
#include <exception>
#include <array>

// Keep fallback-object locks separate from the thread-local encoder cache.
static std::mutex *feedbackLoopSetMutex = new std::mutex();
static std::mutex *fallbackTextureMutex = new std::mutex();
static std::mutex *fallbackSamplerMutex = new std::mutex();

// Transient draw uploads are CPU-write/GPU-read; regular GL buffers remain CPU-readable.
static constexpr MTLResourceOptions kDrawTransientUploadBufferOptions =
	(MTLResourceOptions)(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined);

struct DrawTransientUploadArena {
	id<MTLCommandBuffer> commandBuffer = nil;
	id<MTLBuffer> buffer = nil;
	NSUInteger used = 0;
	uint64_t generation = 0;
	bool submitted = false;
};

static uint64_t nextDrawTransientArenaGeneration(void) {
	static thread_local uint64_t generation = 0;
	++generation;
	if (generation == 0) ++generation;
	return generation;
}

// Keep one arena per in-flight command buffer. A buffer is recycled only after
// Metal reports that its previous command buffer completed, avoiding CPU writes
// racing GPU reads while reusing allocations across successive frames.
static thread_local std::vector<DrawTransientUploadArena> drawTransientUploadArenas;

void resetDrawTransientUploadArena(id<MTLCommandBuffer> commandBuffer) {
	if (!commandBuffer) return;
	for (DrawTransientUploadArena &arena : drawTransientUploadArenas) {
		if (arena.commandBuffer == commandBuffer) {
			arena.submitted = true;
			return;
		}
	}
}

static DrawTransientUploadArena *drawTransientUploadArenaForCommandBuffer(id<MTLCommandBuffer> commandBuffer) {
	for (DrawTransientUploadArena &arena : drawTransientUploadArenas) {
		if (arena.commandBuffer == commandBuffer) return &arena;
	}
	const NSUInteger arenaBudget = std::min(gl4metalCacheByteBudget(16u * 1024u * 1024u, 2u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(16u * 1024u * 1024u, 2u * 1024u * 1024u));
	auto prepareArena = [&](DrawTransientUploadArena &arena) -> DrawTransientUploadArena * {
		if (arena.buffer && arena.buffer.length > arenaBudget) arena.buffer = nil;
		arena.commandBuffer = commandBuffer;
		arena.used = 0;
		arena.generation = nextDrawTransientArenaGeneration();
		arena.submitted = false;
		return &arena;
	};
	for (DrawTransientUploadArena &arena : drawTransientUploadArenas) {
		const MTLCommandBufferStatus status = arena.commandBuffer ? arena.commandBuffer.status : MTLCommandBufferStatusCompleted;
		if (!arena.commandBuffer || (arena.submitted &&
			(status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError))) {
			return prepareArena(arena);
		}
	}

	// Bound the pool to a few in-flight command buffers; recycle the oldest if needed.
	const NSUInteger arenaCountLimit = gl4metalCacheEntryBudget(3, 2);
	if (drawTransientUploadArenas.size() >= arenaCountLimit) {
		DrawTransientUploadArena *oldestSubmittedArena = nullptr;
		for (DrawTransientUploadArena &arena : drawTransientUploadArenas) {
			if (!arena.commandBuffer || !arena.submitted) continue;
			if (!oldestSubmittedArena || arena.generation < oldestSubmittedArena->generation)
				oldestSubmittedArena = &arena;
		}
		if (oldestSubmittedArena) {
			[oldestSubmittedArena->commandBuffer waitUntilCompleted];
			return prepareArena(*oldestSubmittedArena);
		}
		return nullptr;
	}
	try {
		drawTransientUploadArenas.emplace_back();
	} catch (const std::bad_alloc &) {
		return nullptr;
	}
	DrawTransientUploadArena &arena = drawTransientUploadArenas.back();
	arena.commandBuffer = commandBuffer;
	arena.generation = nextDrawTransientArenaGeneration();
	return &arena;
}

static bool allocateDrawTransientBuffer(NSUInteger length, NSUInteger alignment, NSUInteger minimumCapacity,
	__strong id<MTLBuffer> &destinationBuffer, NSUInteger &destinationOffset, void **destinationContents) {
	destinationBuffer = nil;
	destinationOffset = 0;
	if (destinationContents) *destinationContents = nullptr;
	if (length == 0 || !ctx.device || !ctx.currentCommandBuffer || length > ctx.device.maxBufferLength) return false;
	const NSUInteger arenaBudget = std::min(
		gl4metalCacheByteBudget(16u * 1024u * 1024u, 2u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(16u * 1024u * 1024u, 2u * 1024u * 1024u));
	// A large transient upload must not inflate every in-flight command-buffer arena.
	if (length > arenaBudget) return false;
	if (alignment == 0) alignment = 1;
	DrawTransientUploadArena *arena = drawTransientUploadArenaForCommandBuffer(ctx.currentCommandBuffer);
	if (!arena) return false;
	if (arena->buffer && arena->buffer.length > arenaBudget) {
		arena->buffer = nil;
		arena->used = 0;
	}
	if (arena->used > std::numeric_limits<NSUInteger>::max() - (alignment - 1)) return false;
	NSUInteger offset = ((arena->used + alignment - 1) / alignment) * alignment;
	if (offset > arenaBudget || length > arenaBudget - offset ||
		offset > ctx.device.maxBufferLength || length > ctx.device.maxBufferLength - offset) return false;
	NSUInteger requiredEnd = offset + length;
	if (!arena->buffer || requiredEnd > arena->buffer.length) {
		NSUInteger capacity = std::max<NSUInteger>(requiredEnd, std::min(minimumCapacity, arenaBudget));
		if (arena->buffer && arena->buffer.length <= arenaBudget / 2)
			capacity = std::max(capacity, std::min(arena->buffer.length * 2, arenaBudget));
		capacity = std::min<NSUInteger>(capacity, arenaBudget);
		if (capacity < requiredEnd) return false;
		id<MTLBuffer> expanded = [ctx.device newBufferWithLength:capacity options:kDrawTransientUploadBufferOptions];
		if (!expanded) return false;
		// Earlier encoders retain the previous allocation until this command buffer
		// completes. The replacement is used only by subsequent draw commands.
		arena->buffer = expanded;
		arena->used = 0;
		offset = 0;
		requiredEnd = length;
	}
	destinationBuffer = arena->buffer;
	destinationOffset = offset;
	void *contents = destinationBuffer.contents;
	if (!contents) return false;
	if (destinationContents) *destinationContents = (uint8_t *)contents + destinationOffset;
	arena->used = requiredEnd;
	return true;
}

bool programUniformBufferForStage(ProgramObject &program, NSUInteger stage,
	__strong id<MTLBuffer> &destinationBuffer, NSUInteger &destinationOffset) {
	destinationBuffer = nil;
	destinationOffset = 0;
	if (stage >= 5 || !ctx.device) return false;
	const std::vector<uint8_t> &uniformBytes = program.uniform_data[stage];
	if (uniformBytes.empty() || uniformBytes.size() > ctx.device.maxBufferLength) return false;
	const uintptr_t deviceIdentity = (uintptr_t)(__bridge void *)ctx.device;
	const uint64_t revision = program.uniform_data_revision[stage];
	DrawTransientUploadArena *currentArena = ctx.currentCommandBuffer
		? drawTransientUploadArenaForCommandBuffer(ctx.currentCommandBuffer) : nullptr;
	const uint64_t currentArenaGeneration = currentArena ? currentArena->generation : 0;
	const bool cachedRevisionMatches = program.uniform_gpu_buffer[stage] &&
		program.uniform_gpu_revision[stage] == revision &&
		program.uniform_gpu_device_identity[stage] == deviceIdentity &&
		program.uniform_gpu_buffer[stage].length >= program.uniform_gpu_offset[stage] &&
		uniformBytes.size() <= program.uniform_gpu_buffer[stage].length - program.uniform_gpu_offset[stage];
	if (cachedRevisionMatches) {
		if (!program.uniform_gpu_is_transient[stage] ||
			(currentArenaGeneration != 0 &&
			 program.uniform_gpu_arena_generation[stage] == currentArenaGeneration)) {
			destinationBuffer = program.uniform_gpu_buffer[stage];
			destinationOffset = program.uniform_gpu_offset[stage];
			return true;
		}

		// The transient slice belonged to another command buffer. Promote it to
		// an immutable snapshot before the old arena can be recycled/overwritten.
		id<MTLBuffer> replacement = [ctx.device newBufferWithBytes:uniformBytes.data()
			length:uniformBytes.size() options:MTLResourceStorageModeShared];
		if (!replacement) return false;
		replacement.label = [NSString stringWithFormat:@"GL4Metal default uniforms stage %lu revision %llu",
			(unsigned long)stage, (unsigned long long)revision];
		program.uniform_gpu_buffer[stage] = replacement;
		program.uniform_gpu_offset[stage] = 0;
		program.uniform_gpu_is_transient[stage] = false;
		program.uniform_gpu_arena_generation[stage] = 0;
		destinationBuffer = replacement;
		return true;
	}

	// A changed block is copied once into the current command-buffer arena. Further
	// draws/dispatches with the same revision bind the same immutable slice. If the
	// revision survives into another command buffer, the slice is promoted above.
	bool storedInArena = false;
	if (ctx.currentCommandBuffer && currentArena) {
		void *destinationContents = nullptr;
		__strong id<MTLBuffer> arenaBuffer = nil;
		NSUInteger arenaOffset = 0;
		if (allocateDrawTransientBuffer(uniformBytes.size(), 256, 64 * 1024,
			arenaBuffer, arenaOffset, &destinationContents) && destinationContents) {
			memcpy(destinationContents, uniformBytes.data(), uniformBytes.size());
			program.uniform_gpu_buffer[stage] = arenaBuffer;
			program.uniform_gpu_offset[stage] = arenaOffset;
			program.uniform_gpu_is_transient[stage] = true;
			program.uniform_gpu_arena_generation[stage] = currentArenaGeneration;
			storedInArena = true;
		}
	}
	if (!storedInArena) {
		id<MTLBuffer> replacement = [ctx.device newBufferWithBytes:uniformBytes.data()
			length:uniformBytes.size() options:MTLResourceStorageModeShared];
		if (!replacement) return false;
		replacement.label = [NSString stringWithFormat:@"GL4Metal default uniforms stage %lu revision %llu",
			(unsigned long)stage, (unsigned long long)revision];
		program.uniform_gpu_buffer[stage] = replacement;
		program.uniform_gpu_offset[stage] = 0;
		program.uniform_gpu_is_transient[stage] = false;
		program.uniform_gpu_arena_generation[stage] = 0;
	}
	program.uniform_gpu_revision[stage] = revision;
	program.uniform_gpu_device_identity[stage] = deviceIdentity;
	destinationBuffer = program.uniform_gpu_buffer[stage];
	destinationOffset = program.uniform_gpu_offset[stage];
	return destinationBuffer != nil;
}

static bool diagnosticsMasterEnabled() {
	static const bool enabled = [] {
		const char *value = getenv("GL4METAL_DIAGNOSTICS");
		return value && value[0] == '1';
	}();
	return enabled;
}

static bool vertexFetchValidationEnabled() {
	// Full validation scans all indices on the CPU for every indexed draw. Keep it opt-in
	// for diagnostics; EBO byte-range validation remains enabled unconditionally.
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_VALIDATE_VERTEX_FETCH");
		return value && value[0] == '1';
	}();
	return enabled;
}

static bool drawLabelingEnabled() {
	// Formatting an NSString for every draw adds CPU and autorelease-pool pressure.
	// Enable only while diagnosing a specific GPU command-buffer fault.
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_TRACE_DRAW_LABELS");
		return value && value[0] == '1';
	}();
	return enabled;
}

static bool vertexBindingTraceEnabled() {
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_TRACE_VERTEX_BINDINGS");
		return value && value[0] && value[0] != '0';
	}();
	return enabled;
}

static bool vertexSamplerTraceEnabled() {
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_TRACE_VERTEX_SAMPLERS");
		return value && value[0] && value[0] != '0';
	}();
	return enabled;
}

static bool vertexFetchTraceEnabled() {
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_TRACE_VERTEX_FETCH");
		return value && value[0] && value[0] != '0';
	}();
	return enabled;
}

static bool fragmentSamplerTraceEnabled() {
	static const bool enabled = [] {
		if (!diagnosticsMasterEnabled()) return false;
		const char *value = getenv("GL4METAL_TRACE_FRAGMENT_SAMPLERS");
		return value && value[0] && value[0] != '0';
	}();
	return enabled;
}

// MARK: - Helpers

static bool capOn(GLenum cap) {
	auto it = ctx.caps.find(cap);
	return it != ctx.caps.end() && it->second;
}

static MTLBlendFactor blendFactor(GLenum f) {
	switch (f) {
		case GL_ZERO:                     return MTLBlendFactorZero;
		case GL_ONE:                      return MTLBlendFactorOne;
		case GL_SRC_COLOR:                return MTLBlendFactorSourceColor;
		case GL_ONE_MINUS_SRC_COLOR:      return MTLBlendFactorOneMinusSourceColor;
		case GL_DST_COLOR:                return MTLBlendFactorDestinationColor;
		case GL_ONE_MINUS_DST_COLOR:      return MTLBlendFactorOneMinusDestinationColor;
		case GL_SRC_ALPHA:                return MTLBlendFactorSourceAlpha;
		case GL_ONE_MINUS_SRC_ALPHA:      return MTLBlendFactorOneMinusSourceAlpha;
		case GL_DST_ALPHA:                return MTLBlendFactorDestinationAlpha;
		case GL_ONE_MINUS_DST_ALPHA:      return MTLBlendFactorOneMinusDestinationAlpha;
		case GL_CONSTANT_COLOR:           return MTLBlendFactorBlendColor;
		case GL_ONE_MINUS_CONSTANT_COLOR: return MTLBlendFactorOneMinusBlendColor;
		case GL_CONSTANT_ALPHA:           return MTLBlendFactorBlendAlpha;
		case GL_ONE_MINUS_CONSTANT_ALPHA: return MTLBlendFactorOneMinusBlendAlpha;
		case GL_SRC_ALPHA_SATURATE:       return MTLBlendFactorSourceAlphaSaturated;
		case GL_SRC1_COLOR:               return MTLBlendFactorSource1Color;
		case GL_ONE_MINUS_SRC1_COLOR:     return MTLBlendFactorOneMinusSource1Color;
		case GL_SRC1_ALPHA:               return MTLBlendFactorSource1Alpha;
		case GL_ONE_MINUS_SRC1_ALPHA:     return MTLBlendFactorOneMinusSource1Alpha;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("unsupported blend factor 0x%X, using GL_ONE", f);
			return MTLBlendFactorOne;
	}
}

static MTLBlendOperation blendOperation(GLenum e) {
	switch (e) {
		case GL_FUNC_ADD:              return MTLBlendOperationAdd;
		case GL_FUNC_SUBTRACT:         return MTLBlendOperationSubtract;
		case GL_FUNC_REVERSE_SUBTRACT: return MTLBlendOperationReverseSubtract;
		case GL_MIN:                   return MTLBlendOperationMin;
		case GL_MAX:                   return MTLBlendOperationMax;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("unsupported blend equation 0x%X, using GL_FUNC_ADD", e);
			return MTLBlendOperationAdd;
	}
}

// Vertex formats by component count (index 1...4).
static const MTLVertexFormat kFloat[5]  = { MTLVertexFormatInvalid, MTLVertexFormatFloat, MTLVertexFormatFloat2, MTLVertexFormatFloat3, MTLVertexFormatFloat4 };
static const MTLVertexFormat kHalf[5]   = { MTLVertexFormatInvalid, MTLVertexFormatHalf, MTLVertexFormatHalf2, MTLVertexFormatHalf3, MTLVertexFormatHalf4 };
static const MTLVertexFormat kChar[5]   = { MTLVertexFormatInvalid, MTLVertexFormatChar, MTLVertexFormatChar2, MTLVertexFormatChar3, MTLVertexFormatChar4 };
static const MTLVertexFormat kCharN[5]  = { MTLVertexFormatInvalid, MTLVertexFormatCharNormalized, MTLVertexFormatChar2Normalized, MTLVertexFormatChar3Normalized, MTLVertexFormatChar4Normalized };
static const MTLVertexFormat kUChar[5]  = { MTLVertexFormatInvalid, MTLVertexFormatUChar, MTLVertexFormatUChar2, MTLVertexFormatUChar3, MTLVertexFormatUChar4 };
static const MTLVertexFormat kUCharN[5] = { MTLVertexFormatInvalid, MTLVertexFormatUCharNormalized, MTLVertexFormatUChar2Normalized, MTLVertexFormatUChar3Normalized, MTLVertexFormatUChar4Normalized };
static const MTLVertexFormat kShort[5]  = { MTLVertexFormatInvalid, MTLVertexFormatShort, MTLVertexFormatShort2, MTLVertexFormatShort3, MTLVertexFormatShort4 };
static const MTLVertexFormat kShortN[5] = { MTLVertexFormatInvalid, MTLVertexFormatShortNormalized, MTLVertexFormatShort2Normalized, MTLVertexFormatShort3Normalized, MTLVertexFormatShort4Normalized };
static const MTLVertexFormat kUShort[5] = { MTLVertexFormatInvalid, MTLVertexFormatUShort, MTLVertexFormatUShort2, MTLVertexFormatUShort3, MTLVertexFormatUShort4 };
static const MTLVertexFormat kUShortN[5]= { MTLVertexFormatInvalid, MTLVertexFormatUShortNormalized, MTLVertexFormatUShort2Normalized, MTLVertexFormatUShort3Normalized, MTLVertexFormatUShort4Normalized };
static const MTLVertexFormat kInt[5]    = { MTLVertexFormatInvalid, MTLVertexFormatInt, MTLVertexFormatInt2, MTLVertexFormatInt3, MTLVertexFormatInt4 };
static const MTLVertexFormat kUInt[5]   = { MTLVertexFormatInvalid, MTLVertexFormatUInt, MTLVertexFormatUInt2, MTLVertexFormatUInt3, MTLVertexFormatUInt4 };

static NSUInteger componentBytes(GLenum type) {
	switch (type) {
		case GL_BYTE:
		case GL_UNSIGNED_BYTE:  return 1;
		case GL_SHORT:
		case GL_UNSIGNED_SHORT:
		case GL_HALF_FLOAT:     return 2;
		default:                return 4;
	}
}

// `tight` receives the size of one element in bytes (the stride when GL's stride is 0).
static MTLVertexFormat vertexFormatFor(const VertexAttrib &a, NSUInteger &tight) {
	int n = (a.size >= 1 && a.size <= 4) ? a.size : 4; // GL_BGRA (0x80E1) is treated as 4 components
	bool norm = a.normalized;
	tight = (NSUInteger)n * componentBytes(a.type);
	switch (a.type) {
		case GL_FLOAT:          return kFloat[n];
		case GL_HALF_FLOAT:     return kHalf[n];
		case GL_BYTE:           return (norm ? kCharN : kChar)[n];
		case GL_UNSIGNED_BYTE:  return (norm ? kUCharN : kUChar)[n];
		case GL_SHORT:          return (norm ? kShortN : kShort)[n];
		case GL_UNSIGNED_SHORT: return (norm ? kUShortN : kUShort)[n];
		case GL_INT:            return kInt[n];
		case GL_UNSIGNED_INT:   return kUInt[n];
		case GL_INT_2_10_10_10_REV:
			tight = 4;
			return MTLVertexFormatInt1010102Normalized;
		case GL_UNSIGNED_INT_2_10_10_10_REV:
			tight = 4;
			return MTLVertexFormatUInt1010102Normalized;
		default:
			return MTLVertexFormatInvalid;
	}
}


// Metal can widen a short/ushort vertex format to a shader integer of the SAME signedness,
// but it rejects a signedness change (for example UShort3 -> int3). Preserve the GL source
// value by extending each component to 32 bits only for that mismatched case.
static bool integerVertexTypeInfo(GLenum type, bool &isUnsigned, NSUInteger &componentSize) {
	switch (type) {
		case GL_BYTE:           isUnsigned = false; componentSize = 1; return true;
		case GL_UNSIGNED_BYTE:  isUnsigned = true;  componentSize = 1; return true;
		case GL_SHORT:          isUnsigned = false; componentSize = 2; return true;
		case GL_UNSIGNED_SHORT: isUnsigned = true;  componentSize = 2; return true;
		case GL_INT:            isUnsigned = false; componentSize = 4; return true;
		case GL_UNSIGNED_INT:   isUnsigned = true;  componentSize = 4; return true;
		default: return false;
	}
}

static uint32_t loadExtendedIntegerComponent(const uint8_t *src, GLenum type) {
	switch (type) {
		case GL_BYTE: {
			int8_t value; memcpy(&value, src, sizeof(value));
			return (uint32_t)(int32_t)value;
		}
		case GL_UNSIGNED_BYTE: {
			uint8_t value; memcpy(&value, src, sizeof(value));
			return (uint32_t)value;
		}
		case GL_SHORT: {
			int16_t value; memcpy(&value, src, sizeof(value));
			return (uint32_t)(int32_t)value;
		}
		case GL_UNSIGNED_SHORT: {
			uint16_t value; memcpy(&value, src, sizeof(value));
			return (uint32_t)value;
		}
		case GL_INT: {
			int32_t value; memcpy(&value, src, sizeof(value));
			return (uint32_t)value;
		}
		case GL_UNSIGNED_INT: {
			uint32_t value; memcpy(&value, src, sizeof(value));
			return value;
		}
		default: return 0;
	}
}

struct ConvertedVertexCacheEntry {
	__strong id<MTLBuffer> buffer = nil;
	NSUInteger bytes = 0;
	uint64_t last_used = 0;
};

static thread_local std::unordered_map<GLuint, std::unordered_map<std::string, ConvertedVertexCacheEntry>> convertedVertexBufferCache;
static thread_local uint64_t convertedVertexCacheClock = 0;

static uint64_t nextConvertedVertexCacheUse(void) {
	++convertedVertexCacheClock;
	if (convertedVertexCacheClock == 0) ++convertedVertexCacheClock;
	return convertedVertexCacheClock;
}

static void trimConvertedVertexBufferCache(void) {
	const NSUInteger maxEntries = gl4metalCacheEntryBudget(64, 8);
	const NSUInteger maxBytes = std::min(gl4metalCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u));
	for (;;) {
		NSUInteger entryCount = 0;
		NSUInteger totalBytes = 0;
		for (const auto &bufferEntry : convertedVertexBufferCache) {
			for (const auto &convertedEntry : bufferEntry.second) {
				++entryCount;
				totalBytes += convertedEntry.second.bytes;
			}
		}
		if (entryCount <= maxEntries && totalBytes <= maxBytes) break;
		auto victimBuffer = convertedVertexBufferCache.end();
		std::unordered_map<std::string, ConvertedVertexCacheEntry>::iterator victimEntry;
		uint64_t oldestUse = UINT64_MAX;
		for (auto bufferIt = convertedVertexBufferCache.begin(); bufferIt != convertedVertexBufferCache.end(); ++bufferIt) {
			for (auto entryIt = bufferIt->second.begin(); entryIt != bufferIt->second.end(); ++entryIt) {
				if (entryIt->second.last_used < oldestUse) {
					oldestUse = entryIt->second.last_used;
					victimBuffer = bufferIt;
					victimEntry = entryIt;
				}
			}
		}
		if (victimBuffer == convertedVertexBufferCache.end()) break;
		victimBuffer->second.erase(victimEntry);
		if (victimBuffer->second.empty()) convertedVertexBufferCache.erase(victimBuffer);
	}
}

void invalidateConvertedVertexBuffers(GLuint buffer) {
	convertedVertexBufferCache.erase(buffer);
}

static bool makeSignednessConvertedVertexBuffer(GLuint bufferId, const VertexAttrib &va, const VertexBufferBinding &binding,
		__unsafe_unretained id<MTLBuffer> source, NSUInteger &convertedStride, __strong id<MTLBuffer> &converted) {
	if (!source || !source.contents || va.size < 1 || va.size > 4) return false;
	const NSUInteger sourceLength = source.length;
	bool sourceUnsigned = false;
	NSUInteger componentSize = 0;
	if (!integerVertexTypeInfo(va.type, sourceUnsigned, componentSize)) return false;
	(void)sourceUnsigned;
	const NSUInteger components = (NSUInteger)va.size;
	const NSUInteger sourceElementSize = components * componentSize;
	if (binding.offset < 0 || (uint64_t)binding.offset > (uint64_t)NSUIntegerMax - va.relative_offset) return false;
	const NSUInteger sourceOffset = (NSUInteger)binding.offset + (NSUInteger)va.relative_offset;
	const NSUInteger sourceStride = binding.stride > 0 ? (NSUInteger)binding.stride : 0;
	if ((sourceStride != 0 && sourceStride < sourceElementSize) || sourceOffset > source.length ||
		source.length - sourceOffset < sourceElementSize) return false;
	convertedStride = components * sizeof(uint32_t);
	std::string cacheKey;
	bool cacheKeyReady = true;
	const uintptr_t sourceIdentity = (uintptr_t)(__bridge void *)source;
	try {
		cacheKey.append((const char *)&va.type, sizeof(va.type));
		cacheKey.append((const char *)&va.size, sizeof(va.size));
		cacheKey.append((const char *)&binding.stride, sizeof(binding.stride));
		cacheKey.append((const char *)&va.relative_offset, sizeof(va.relative_offset));
		cacheKey.append((const char *)&sourceOffset, sizeof(sourceOffset));
		cacheKey.append((const char *)&sourceLength, sizeof(sourceLength));
		cacheKey.append((const char *)&sourceIdentity, sizeof(sourceIdentity));
	} catch (const std::bad_alloc &) {
		// The conversion itself does not depend on optional cache metadata. Continue
		// with an uncached buffer without reporting OOM for a successful draw.
		cacheKeyReady = false;
	}
	bool cacheAllowed = bufferId != 0;
	const auto mappingIt = ctx.buffer_mapping_info.find(bufferId);
	if (mappingIt != ctx.buffer_mapping_info.end() &&
		(mappingIt->second.access & GL_MAP_WRITE_BIT) != 0) {
		cacheAllowed = false;
	}
	if (bufferId != 0 && ctx.buffer_may_be_gpu_written.find(bufferId) != ctx.buffer_may_be_gpu_written.end()) {
		cacheAllowed = false;
	}
	if (cacheKeyReady && cacheAllowed) {
		auto bufferCacheIt = convertedVertexBufferCache.find(bufferId);
		if (bufferCacheIt != convertedVertexBufferCache.end()) {
			auto cached = bufferCacheIt->second.find(cacheKey);
			if (cached != bufferCacheIt->second.end() && cached->second.buffer) {
				cached->second.last_used = nextConvertedVertexCacheUse();
				converted = cached->second.buffer;
				return true;
			}
		}
	}
	const NSUInteger records = sourceStride == 0
		? 1u : (source.length - sourceOffset - sourceElementSize) / sourceStride + 1u;
	if (records > SIZE_MAX / convertedStride) return false;
	const NSUInteger convertedSize = records * convertedStride;
	if (convertedSize == 0 || convertedSize > ctx.device.maxBufferLength) return false;

	// Convert directly into the destination shared Metal buffer. Building a
	// same-sized std::vector first and then passing it to newBufferWithBytes
	// temporarily doubled the peak memory for large vertex streams.
	__strong id<MTLBuffer> createdBuffer = [ctx.device newBufferWithLength:convertedSize
		options:kDrawTransientUploadBufferOptions];
	if (!createdBuffer || !createdBuffer.contents) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("vertex conversion: Metal buffer allocation/mapping failed (%llu bytes)", (unsigned long long)convertedSize);
		return false;
	}
	const uint8_t *sourceBytes = (const uint8_t *)source.contents + sourceOffset;
	uint8_t *convertedBytes = (uint8_t *)createdBuffer.contents;
	for (NSUInteger record = 0; record < records; ++record) {
		const uint8_t *srcRecord = sourceBytes + record * sourceStride;
		uint8_t *dstRecord = convertedBytes + record * convertedStride;
		for (NSUInteger component = 0; component < components; ++component) {
			const uint32_t value = loadExtendedIntegerComponent(srcRecord + component * componentSize, va.type);
			memcpy(dstRecord + component * sizeof(value), &value, sizeof(value));
		}
	}
	converted = createdBuffer;
	// A large conversion remains alive for this draw through the strong out-parameter,
	// but is not retained by the cache when it would exceed the current memory budget.
	const NSUInteger cacheBudget = std::min(gl4metalCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u));
	if (cacheAllowed && cacheKeyReady && convertedSize <= cacheBudget) {
		try {
			ConvertedVertexCacheEntry entry;
			entry.buffer = createdBuffer;
			entry.bytes = convertedSize;
			entry.last_used = nextConvertedVertexCacheUse();
			auto &perBuffer = convertedVertexBufferCache[bufferId];
			auto inserted = perBuffer.emplace(cacheKey, std::move(entry));
			if (!inserted.second) {
				inserted.first->second.last_used = nextConvertedVertexCacheUse();
				converted = inserted.first->second.buffer;
			}
			trimConvertedVertexBufferCache();
		} catch (const std::bad_alloc &) {
			// Caching is optional; keep the freshly created buffer strong for this draw.
			auto emptyBufferIt = convertedVertexBufferCache.find(bufferId);
			if (emptyBufferIt != convertedVertexBufferCache.end() && emptyBufferIt->second.empty())
				convertedVertexBufferCache.erase(emptyBufferIt);
			GL4METAL_LOG("vertex conversion: cache metadata allocation failed; using uncached buffer");
		}
	}
	return converted != nil;
}

// Metal requires vertex-layout strides to be four-byte aligned. GL permits
// tightly packed and arbitrarily aligned attribute streams, so copy only the
// active attribute into a Metal-compatible stream without changing the GL VBO.
static bool makeStrideConvertedVertexBuffer(GLuint bufferId, const VertexAttrib &va,
		const VertexBufferBinding &binding, NSUInteger elementBytes, NSUInteger sourceLength,
		NSUInteger requestedRecords, __unsafe_unretained id<MTLBuffer> source,
		NSUInteger &convertedStride, NSUInteger &convertedOffset, NSUInteger &convertedLength,
		__strong id<MTLBuffer> &converted) {
	converted = nil;
	convertedOffset = 0;
	convertedLength = 0;
	if (!ctx.device || !source || !source.contents || va.size < 1 || va.size > 4 ||
		elementBytes == 0 || elementBytes > 4u * sizeof(uint32_t) ||
		sourceLength == 0 || sourceLength > source.length) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	if (binding.offset < 0 || binding.stride <= 0 ||
		(uint64_t)binding.offset > (uint64_t)NSUIntegerMax - va.relative_offset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	const NSUInteger sourceOffset = (NSUInteger)binding.offset + (NSUInteger)va.relative_offset;
	const NSUInteger sourceStride = (NSUInteger)binding.stride;
	if (sourceOffset > sourceLength || elementBytes > sourceLength - sourceOffset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	if (elementBytes > NSUIntegerMax - 3u) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	convertedStride = (elementBytes + 3u) & ~(NSUInteger)3u;
	if (convertedStride == 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	const NSUInteger availableRecords = (sourceLength - sourceOffset - elementBytes) / sourceStride + 1u;
	const NSUInteger records = requestedRecords == 0
		? availableRecords : std::min(availableRecords, requestedRecords);
	if (records == 0 || records > NSUIntegerMax / convertedStride) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	const NSUInteger convertedSize = records * convertedStride;
	if (convertedSize == 0 || convertedSize > ctx.device.maxBufferLength) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}

	// A persistent writable mapping may be changed through a client pointer
	// without another GL entry point. A GPU-writable store can likewise change
	// without changing its MTLBuffer identity. Neither source is safe to cache.
	bool cacheAllowed = bufferId != 0;
	const auto mappingIt = ctx.buffer_mapping_info.find(bufferId);
	if (mappingIt != ctx.buffer_mapping_info.end() &&
		(mappingIt->second.access & GL_MAP_WRITE_BIT) != 0) {
		cacheAllowed = false;
	}
	if (bufferId != 0 && ctx.buffer_may_be_gpu_written.find(bufferId) != ctx.buffer_may_be_gpu_written.end()) {
		cacheAllowed = false;
	}

	std::string cacheKey;
	bool cacheKeyReady = true;
	const uintptr_t sourceIdentity = (uintptr_t)(__bridge void *)source;
	try {
		static const char cacheTag[] = "stride";
		cacheKey.append(cacheTag, sizeof(cacheTag) - 1);
		cacheKey.append((const char *)&va.type, sizeof(va.type));
		cacheKey.append((const char *)&va.size, sizeof(va.size));
		cacheKey.append((const char *)&elementBytes, sizeof(elementBytes));
		cacheKey.append((const char *)&sourceStride, sizeof(sourceStride));
		cacheKey.append((const char *)&sourceOffset, sizeof(sourceOffset));
		cacheKey.append((const char *)&sourceLength, sizeof(sourceLength));
		cacheKey.append((const char *)&records, sizeof(records));
		cacheKey.append((const char *)&sourceIdentity, sizeof(sourceIdentity));
	} catch (const std::bad_alloc &) {
		cacheKeyReady = false;
	}
	const NSUInteger cacheBudget = std::min(
		gl4metalCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(64u * 1024u * 1024u, 8u * 1024u * 1024u));
	const bool retainInCache = cacheAllowed && cacheKeyReady && convertedSize <= cacheBudget;
	if (retainInCache) {
		auto bufferCacheIt = convertedVertexBufferCache.find(bufferId);
		if (bufferCacheIt != convertedVertexBufferCache.end()) {
			auto cached = bufferCacheIt->second.find(cacheKey);
			if (cached != bufferCacheIt->second.end() && cached->second.buffer) {
				cached->second.last_used = nextConvertedVertexCacheUse();
				converted = cached->second.buffer;
				convertedLength = converted.length;
				return true;
			}
		}
	}

	uint8_t *convertedBytes = nullptr;
	__strong id<MTLBuffer> createdBuffer = nil;
	if (retainInCache) {
		createdBuffer = [ctx.device newBufferWithLength:convertedSize options:kDrawTransientUploadBufferOptions];
		if (createdBuffer && createdBuffer.contents) {
			converted = createdBuffer;
			convertedBytes = (uint8_t *)createdBuffer.contents;
		}
	}
	if (!convertedBytes) {
		void *arenaContents = nullptr;
		if (allocateDrawTransientBuffer(convertedSize, alignof(uint32_t), 32u * 1024u,
				converted, convertedOffset, &arenaContents) && arenaContents) {
			convertedBytes = (uint8_t *)arenaContents;
		} else {
			createdBuffer = [ctx.device newBufferWithLength:convertedSize options:kDrawTransientUploadBufferOptions];
			if (!createdBuffer || !createdBuffer.contents) {
				converted = nil;
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("vertex stride conversion: Metal buffer allocation/mapping failed (%llu bytes)",
					(unsigned long long)convertedSize);
				return false;
			}
			converted = createdBuffer;
			convertedOffset = 0;
			convertedBytes = (uint8_t *)createdBuffer.contents;
		}
	}

	const uint8_t *sourceBytes = (const uint8_t *)source.contents + sourceOffset;
	for (NSUInteger record = 0; record < records; ++record) {
		memcpy(convertedBytes + record * convertedStride,
			sourceBytes + record * sourceStride, (size_t)elementBytes);
	}
	if (convertedOffset > NSUIntegerMax - convertedSize) {
		converted = nil;
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	convertedLength = convertedOffset + convertedSize;

	if (retainInCache && createdBuffer && converted == createdBuffer) {
		try {
			ConvertedVertexCacheEntry entry;
			entry.buffer = createdBuffer;
			entry.bytes = convertedSize;
			entry.last_used = nextConvertedVertexCacheUse();
			auto &perBuffer = convertedVertexBufferCache[bufferId];
			auto inserted = perBuffer.emplace(cacheKey, std::move(entry));
			if (!inserted.second) {
				inserted.first->second.last_used = nextConvertedVertexCacheUse();
				converted = inserted.first->second.buffer;
				convertedOffset = 0;
				convertedLength = converted.length;
			}
			trimConvertedVertexBufferCache();
		} catch (const std::bad_alloc &) {
			auto emptyBufferIt = convertedVertexBufferCache.find(bufferId);
			if (emptyBufferIt != convertedVertexBufferCache.end() && emptyBufferIt->second.empty())
				convertedVertexBufferCache.erase(emptyBufferIt);
			GL4METAL_LOG("vertex stride conversion: cache metadata allocation failed; using uncached buffer");
		}
	}
	return converted != nil;
}

static MTLSamplerAddressMode addressMode(GLenum wrap) {
	switch (wrap) {
		case GL_CLAMP_TO_EDGE:
			return MTLSamplerAddressModeClampToEdge;
		case GL_CLAMP_TO_BORDER:
			return MTLSamplerAddressModeClampToBorderColor;
		case GL_MIRRORED_REPEAT:
			return MTLSamplerAddressModeMirrorRepeat;
		default:
			return MTLSamplerAddressModeRepeat;
	}
}

static void putBytes(std::string &key, const void *data, size_t size) {
	key.append((const char *)data, size);
}

// Check only attachments installed in the active Metal pass; other FBO images are
// not render targets for this encoder and must not trigger a feedback hazard.
static bool textureIsAttachedToDrawFramebuffer(GLuint textureName,
	GLenum *attachmentOut = nullptr, GLint *levelOut = nullptr, GLint *drawBufferOut = nullptr) {
	if (textureName == 0 || ctx.draw_fbo == 0) return false;
	auto fbo = GL4METAL_FBO_FIND(ctx.draw_fbo);
	if (fbo == ctx.fbo_objects.end()) return false;
	const FBO &attachments = fbo->second;

	// The i-th fragment output writes to the attachment named by draw_buffers[i].
	// Ignore GL_NONE and attachments that are present but not selected for drawing.
	for (GLint outputIndex = 0; outputIndex < GL4METAL_MAX_COLOR_ATTACHMENTS; ++outputIndex) {
		const GLenum drawBuffer = attachments.draw_buffers[outputIndex];
		if (drawBuffer < GL_COLOR_ATTACHMENT0 ||
			drawBuffer >= GL_COLOR_ATTACHMENT0 + GL4METAL_MAX_COLOR_ATTACHMENTS) continue;
		const GLenum attachment = drawBuffer;
		const FBOAttachment &image = attachments.color[attachment - GL_COLOR_ATTACHMENT0];
		if (image.texture == textureName) {
			if (attachmentOut) *attachmentOut = attachment;
			if (levelOut) *levelOut = image.level;
			if (drawBufferOut) *drawBufferOut = outputIndex;
			return true;
		}
	}

	// Unlike color attachments, depth/stencil are installed independently of
	// glDrawBuffers. Only classify them as write targets when their tests and
	// write masks can actually modify the attached image.
	if (ctx.depth_test_enabled && ctx.depth_write_enabled &&
		attachments.depth.texture == textureName) {
		if (attachmentOut) *attachmentOut = GL_DEPTH_ATTACHMENT;
		if (levelOut) *levelOut = attachments.depth.level;
		if (drawBufferOut) *drawBufferOut = -1;
		return true;
	}
	const bool stencilWrites = capOn(GL_STENCIL_TEST) && (
		(ctx.stencil_front.write_mask != 0 &&
		 (ctx.stencil_front.fail != GL_KEEP || ctx.stencil_front.depth_fail != GL_KEEP || ctx.stencil_front.depth_pass != GL_KEEP)) ||
		(ctx.stencil_back.write_mask != 0 &&
		 (ctx.stencil_back.fail != GL_KEEP || ctx.stencil_back.depth_fail != GL_KEEP || ctx.stencil_back.depth_pass != GL_KEEP)));
	if (stencilWrites && attachments.stencil.texture == textureName) {
		if (attachmentOut) *attachmentOut = GL_STENCIL_ATTACHMENT;
		if (levelOut) *levelOut = attachments.stencil.level;
		if (drawBufferOut) *drawBufferOut = -1;
		return true;
	}
	return false;
}

static std::unordered_set<uint64_t> reportedFeedbackLoops;

struct FeedbackSnapshotRequest {
	GLuint textureName = 0;
	GLenum attachment = GL_NONE;
	GLint level = 0;
	GLint drawBufferIndex = -1;
	GLint unit = -1;
	const char *samplerName = nullptr;
	id<MTLTexture> source = nil;
	id<MTLTexture> snapshot = nil;
};

// End the render pass once, snapshot all feedback aliases in one blit, then resume it.
static bool prepareFeedbackSnapshots(const ProgramObject &program, const char *caller,
	__strong id<MTLRenderCommandEncoder> &encoder,
	std::unordered_map<GLuint, id<MTLTexture>> &snapshotsByTexture) {
	static thread_local std::vector<FeedbackSnapshotRequest> requests;
	static thread_local std::unordered_set<GLuint> seenTextures;
	// Requests contain strong Metal texture references. Clear them on every exit,
	// including default-framebuffer and sampler-free fast paths, while retaining
	// vector/hash-table capacity for subsequent feedback checks.
	requests.clear();
	seenTextures.clear();
	struct ScratchReset {
		std::vector<FeedbackSnapshotRequest> &requests;
		std::unordered_set<GLuint> &seenTextures;
		~ScratchReset() { requests.clear(); seenTextures.clear(); }
	} scratchReset{requests, seenTextures};
	if (ctx.draw_fbo == 0 || program.sampler_uniform_indices.empty()) {
		return true; // drawable or sampler-free programs cannot form feedback loops
	}
	for (uint32_t uniformIndex : program.sampler_uniform_indices) {
		if (uniformIndex >= program.uniforms.size()) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: linked sampler-uniform index is out of range; draw skipped", caller);
			return false;
		}
		const ProgramUniform &uniform = program.uniforms[uniformIndex];
		if (uniform.info.array_size <= 0 || (size_t)uniform.info.array_size > uniform.units.size()) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: sampler '%s' has an invalid unit array; draw skipped", caller, uniform.info.name.c_str());
			return false;
		}
		if (uniform.info.dim == TranslatedUniform::DimBuffer) continue;

		for (int element = 0; element < uniform.info.array_size; ++element) {
			const GLint unit = uniform.units[(size_t)element];
			if (unit < 0 || unit >= GL4METAL_MAX_TEXTURE_UNITS) continue; // validated in the normal binding path
			auto bound = ctx.bound_textures[unit].find(targetForDim(uniform.info.dim));
			if (bound == ctx.bound_textures[unit].end() || bound->second == 0) continue;

			const GLuint textureName = bound->second;
			GLenum attachment = GL_NONE;
			GLint level = -1;
			GLint drawBufferIndex = -1;
			if (!textureIsAttachedToDrawFramebuffer(textureName, &attachment, &level, &drawBufferIndex)) continue;
			if (!seenTextures.insert(textureName).second) continue; // one snapshot per GL texture, even if bound on several units

			// Only single-sample 2D color aliases are supported by this snapshot path.
			if (attachment < GL_COLOR_ATTACHMENT0 ||
				attachment >= GL_COLOR_ATTACHMENT0 + GL4METAL_MAX_COLOR_ATTACHMENTS || level < 0) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: unsupported feedback image (texture=%u attachment=0x%X level=%d); draw skipped",
					caller, textureName, attachment, level);
				return false;
			}
			auto textureObject = ctx.texture_objects.find(textureName);
			if (textureObject == ctx.texture_objects.end() || !textureObject->second.texture) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: feedback texture %u has no Metal storage; draw skipped", caller, textureName);
				return false;
			}
			id<MTLTexture> source = textureObject->second.texture;
			if (source.textureType != MTLTextureType2D || source.sampleCount != 1 ||
				source.storageMode == MTLStorageModeMemoryless ||
				(source.usage & MTLTextureUsageShaderRead) == 0 ||
				source.pixelFormat == MTLPixelFormatInvalid || source.width == 0 || source.height == 0) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: feedback texture %u cannot be snapshotted (type=%lu samples=%lu usage=0x%lx storage=%lu); draw skipped",
					caller, textureName, (unsigned long)source.textureType, (unsigned long)source.sampleCount,
					(unsigned long)source.usage, (unsigned long)source.storageMode);
				return false;
			}

			TextureObject &object = textureObject->second;
			id<MTLTexture> snapshot = object.feedback_snapshot;
			if (!snapshot || snapshot.textureType != MTLTextureType2D ||
				snapshot.width != source.width || snapshot.height != source.height ||
				snapshot.mipmapLevelCount != source.mipmapLevelCount ||
				snapshot.pixelFormat != source.pixelFormat || snapshot.sampleCount != 1 ||
				(snapshot.usage & MTLTextureUsageShaderRead) == 0) {
				MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:source.pixelFormat
					width:source.width height:source.height mipmapped:(source.mipmapLevelCount > 1)];
				descriptor.mipmapLevelCount = source.mipmapLevelCount;
				descriptor.storageMode = MTLStorageModePrivate;
				descriptor.usage = MTLTextureUsageShaderRead;
				object.feedback_sampled_view = nil;
				object.feedback_sampled_view_source_identity = nullptr;
				snapshot = [ctx.device newTextureWithDescriptor:descriptor];
				if (!snapshot) {
					gl4metalSetError(GL_OUT_OF_MEMORY);
					GL4METAL_LOG("%s: failed to allocate %lux%lu feedback snapshot for texture %u (format=%lu); draw skipped",
						caller, (unsigned long)source.width, (unsigned long)source.height, textureName, (unsigned long)source.pixelFormat);
					return false;
				}
				snapshot.label = [NSString stringWithFormat:@"GL4Metal feedback snapshot texture %u", textureName];
				object.feedback_snapshot = snapshot;
			}

			snapshotsByTexture.emplace(textureName, snapshot);
			if (object.feedback_snapshot_pass_serial != ctx.render_pass_serial) {
				FeedbackSnapshotRequest request;
				request.textureName = textureName;
				request.attachment = attachment;
				request.level = level;
				request.drawBufferIndex = drawBufferIndex;
				request.unit = unit;
				request.samplerName = uniform.info.name.c_str();
				request.source = source;
				request.snapshot = snapshot;
				requests.push_back(std::move(request));
			}
		}
	}

	if (requests.empty()) return true;
	if (!ctx.currentCommandBuffer) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: feedback snapshot requested without an active Metal command buffer; draw skipped", caller);
		return false;
	}

	// Finish earlier writes to the active render targets before reading them in a blit.
	endRenderEncoder();
	bool snapshotsCopiedByMetal4 = false;

	if (ctx.metal4Enabled) {
		snapshotsCopiedByMetal4 = true;
		for (const FeedbackSnapshotRequest &request : requests) {
			// Copy every mip level, not just the attached level: a shader may issue
			// explicit-LOD samples from other levels of the same GL texture object.
			for (NSUInteger level = 0; level < request.source.mipmapLevelCount; ++level) {
				const NSUInteger width = std::max<NSUInteger>(1, request.source.width >> level);
				const NSUInteger height = std::max<NSUInteger>(1, request.source.height >> level);
				if (!gl4metalMetal4CopyTextureRegion(request.source, 0, level,
					MTLOriginMake(0, 0, 0), MTLSizeMake(width, height, 1),
					request.snapshot, 0, level, MTLOriginMake(0, 0, 0))) {
					snapshotsCopiedByMetal4 = false;
					break;
				}
			}
			if (!snapshotsCopiedByMetal4) break;
		}
	}

	if (!snapshotsCopiedByMetal4) {
		if (!gl4metalEnsureClassicCommandBuffer()) {
			gl4metalSetError(GL_OUT_OF_MEMORY);
			GL4METAL_LOG("%s: failed to create ordered command buffer for %zu feedback snapshot(s)", caller, requests.size());
			encoder = beginRenderPass(0, true);
			return false;
		}
		id<MTLBlitCommandEncoder> blit = [ctx.currentCommandBuffer blitCommandEncoder];
		if (!blit) {
			gl4metalSetError(GL_OUT_OF_MEMORY);
			GL4METAL_LOG("%s: failed to create Metal blit encoder for %zu feedback snapshot(s)", caller, requests.size());
			encoder = beginRenderPass(0, true); // restore the same logical pass for subsequent GL commands
			return false;
		}
		for (const FeedbackSnapshotRequest &request : requests) {
			for (NSUInteger level = 0; level < request.source.mipmapLevelCount; ++level) {
				const NSUInteger width = std::max<NSUInteger>(1, request.source.width >> level);
				const NSUInteger height = std::max<NSUInteger>(1, request.source.height >> level);
				const MTLSize size = MTLSizeMake(width, height, 1);
				[blit copyFromTexture:request.source sourceSlice:0 sourceLevel:level
					sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size
					toTexture:request.snapshot destinationSlice:0 destinationLevel:level
					destinationOrigin:MTLOriginMake(0, 0, 0)];
			}
		}
		[blit endEncoding];
	}
	for (const FeedbackSnapshotRequest &request : requests) {
		auto textureObject = ctx.texture_objects.find(request.textureName);
		if (textureObject != ctx.texture_objects.end()) {
			textureObject->second.feedback_snapshot_pass_serial = ctx.render_pass_serial;
		}
	}

	// Re-open every selected color/depth attachment with LOAD so the snapshot operation
	// is transparent to subsequent draws in the same GL render pass. No pipeline or
	// per-draw resource bindings have been issued yet at this point.
	encoder = beginRenderPass(0, true);
	if (!encoder) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("%s: failed to resume framebuffer %u after feedback snapshot", caller, ctx.draw_fbo);
		return false;
	}

	for (const FeedbackSnapshotRequest &request : requests) {
		const uint64_t key = ((uint64_t)ctx.draw_fbo << 32) | request.textureName;
		bool firstReport = false;
		{
			std::lock_guard<std::mutex> lock(*feedbackLoopSetMutex);
			firstReport = reportedFeedbackLoops.insert(key).second;
		}
		if (firstReport) {
			GL4METAL_LOG("draw: snapshotting feedback image (program=%u framebuffer=%u texture=%u sampler='%s' unit=%d attachment=0x%X level=%d drawBufferIndex=%d snapshot=%p size=%lux%lu format=%lu)",
				ctx.current_program, ctx.draw_fbo, request.textureName, (request.samplerName ? request.samplerName : ""), request.unit,
				request.attachment, request.level, request.drawBufferIndex, (__bridge void *)request.snapshot,
				(unsigned long)request.source.width, (unsigned long)request.source.height, (unsigned long)request.source.pixelFormat);
		}
	}
	return true;
}

static std::mutex *vertexSamplerTraceMutex = new std::mutex();
static std::unordered_set<std::string> reportedVertexSamplerBindings;
static std::mutex *fragmentSamplerTraceMutex = new std::mutex();
static std::unordered_set<std::string> reportedFragmentSamplerBindings;
static std::mutex *vertexFetchTraceMutex = new std::mutex();
static std::unordered_set<std::string> reportedVertexFetchBindings;

static bool firstVertexSamplerTrace(const std::string &key) {
	std::lock_guard<std::mutex> lock(*vertexSamplerTraceMutex);
	return reportedVertexSamplerBindings.insert(key).second;
}

static bool firstFragmentSamplerTrace(const std::string &key) {
	std::lock_guard<std::mutex> lock(*fragmentSamplerTraceMutex);
	return reportedFragmentSamplerBindings.insert(key).second;
}

static bool firstVertexFetchTrace(const std::string &key) {
	std::lock_guard<std::mutex> lock(*vertexFetchTraceMutex);
	return reportedVertexFetchBindings.insert(key).second;
}

static id<MTLSamplerState> samplerFor(const TextureObject &t, GLuint textureUnit) {
	// Snapshot sampler-object state on the owning GL thread; this context is thread-local.
	GLenum minFilter = t.min_filter, magFilter = t.mag_filter;
	GLenum wrapS = t.wrap_s, wrapT = t.wrap_t, wrapR = t.wrap_r;
	GLfloat minLod = t.min_lod, maxLod = t.max_lod, lodBias = t.lod_bias, anisotropy = t.max_anisotropy;
	GLenum compareMode = t.compare_mode, compareFunc = t.compare_func;
	GLfloat borderColor[4] = { t.border_color[0], t.border_color[1], t.border_color[2], t.border_color[3] };
	const GLuint samplerName = ctx.bound_samplers[textureUnit];
	if (samplerName != 0) {
		auto found = ctx.sampler_objects.find(samplerName);
		if (found != ctx.sampler_objects.end()) {
			const SamplerObject &so = found->second;
			minFilter = so.min_filter; magFilter = so.mag_filter;
			wrapS = so.wrap_s; wrapT = so.wrap_t; wrapR = so.wrap_r;
			minLod = so.min_lod; maxLod = so.max_lod; lodBias = so.lod_bias; anisotropy = so.max_anisotropy;
			compareMode = so.compare_mode; compareFunc = so.compare_func;
			for (int component = 0; component < 4; ++component) borderColor[component] = so.border_color[component];
		}
	}
	// Reuse thread-local key storage; samplerFor is called for every active sampler on every draw.
	static thread_local std::string samplerKeyScratch;
	std::string &key = samplerKeyScratch;
	key.clear();
	if (key.capacity() < 128) key.reserve(128);
	// Cache keys are device-scoped: a context may be reinitialized on a different
	// device, and an MTL sampler state cannot be reused across devices.
	const uintptr_t deviceIdentity = (uintptr_t)(__bridge void *)ctx.device;
	putBytes(key, &deviceIdentity, sizeof(deviceIdentity));
	// Parameters of the texture, overridden by the sampler object bound to the unit (glBindSampler) when there is one.
	putBytes(key, &minFilter, sizeof(minFilter));
	putBytes(key, &magFilter, sizeof(magFilter));
	putBytes(key, &wrapS, sizeof(wrapS));
	putBytes(key, &wrapT, sizeof(wrapT));
	putBytes(key, &wrapR, sizeof(wrapR));
	putBytes(key, &minLod, sizeof(minLod));
	putBytes(key, &maxLod, sizeof(maxLod));
	putBytes(key, &lodBias, sizeof(lodBias));
	putBytes(key, &t.base_level, sizeof(t.base_level));
	putBytes(key, &t.max_level, sizeof(t.max_level));
	putBytes(key, &anisotropy, sizeof(anisotropy));
	putBytes(key, &compareMode, sizeof(compareMode));
	putBytes(key, &compareFunc, sizeof(compareFunc));
	putBytes(key, borderColor, sizeof(borderColor));

	struct LastSamplerCache {
		std::string key;
		uintptr_t device_identity = 0;
		__strong id<MTLSamplerState> sampler = nil;
		bool valid = false;
	};
	static thread_local LastSamplerCache lastSamplerCache;
	static thread_local std::unordered_map<std::string, uint64_t> samplerCacheLastUsed;
	static thread_local uint64_t samplerCacheUseClock = 0;
	if (lastSamplerCache.valid && lastSamplerCache.device_identity == deviceIdentity && key == lastSamplerCache.key)
		return lastSamplerCache.sampler;
	auto cachedSampler = ctx.sampler_cache.find(key);
	if (cachedSampler != ctx.sampler_cache.end()) {
		uint64_t useValue = ++samplerCacheUseClock;
		if (useValue == 0) useValue = ++samplerCacheUseClock;
		try {
			samplerCacheLastUsed[key] = useValue;
		} catch (const std::bad_alloc &) {
			// The sampler itself remains valid; absent LRU metadata is treated as
			// the oldest entry during the next cache trim.
		}
		lastSamplerCache.key = key;
		lastSamplerCache.device_identity = deviceIdentity;
		lastSamplerCache.sampler = cachedSampler->second;
		lastSamplerCache.valid = true;
		return cachedSampler->second;
	}

	bool mipmapped = minFilter == GL_NEAREST_MIPMAP_NEAREST || minFilter == GL_LINEAR_MIPMAP_NEAREST ||
					 minFilter == GL_NEAREST_MIPMAP_LINEAR || minFilter == GL_LINEAR_MIPMAP_LINEAR;
	bool minLinear = minFilter == GL_LINEAR || minFilter == GL_LINEAR_MIPMAP_NEAREST || minFilter == GL_LINEAR_MIPMAP_LINEAR;
	bool mipLinear = minFilter == GL_NEAREST_MIPMAP_LINEAR || minFilter == GL_LINEAR_MIPMAP_LINEAR;

	MTLSamplerDescriptor *d = [[MTLSamplerDescriptor alloc] init];
	d.minFilter = minLinear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
	d.magFilter = magFilter == GL_NEAREST ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
	d.mipFilter = !mipmapped ? MTLSamplerMipFilterNotMipmapped : (mipLinear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest);
	d.sAddressMode = addressMode(wrapS);
	d.tAddressMode = addressMode(wrapT);
	d.rAddressMode = addressMode(wrapR);
	if (borderColor[0] == 0.0f && borderColor[1] == 0.0f && borderColor[2] == 0.0f && borderColor[3] == 0.0f) {
		d.borderColor = MTLSamplerBorderColorTransparentBlack;
	} else if (borderColor[0] == 0.0f && borderColor[1] == 0.0f && borderColor[2] == 0.0f && borderColor[3] == 1.0f) {
		d.borderColor = MTLSamplerBorderColorOpaqueBlack;
	} else {
		d.borderColor = MTLSamplerBorderColorOpaqueWhite;
	} // setters restrict stored colors to Metal's three supported border values
	float lodMin = std::max(std::max(minLod, (float)t.base_level), 0.0f);
	float lodMax = std::max(std::min(maxLod, (float)t.max_level), lodMin);
	d.lodMinClamp = lodMin;
	d.lodMaxClamp = lodMax;
	// MTLSamplerDescriptor.lodBias is available on iOS/iPadOS 26 and later;
	// older deployment targets must not message a selector that their OS lacks.
	if (@available(iOS 26.0, *)) {
		// Metal stores LOD bias in S4.6 fixed-point.
		d.lodBias = std::min(std::max(lodBias, -16.0f), 15.999f);
	}
	d.maxAnisotropy = (NSUInteger)std::min(std::max(anisotropy, 1.0f), 16.0f);
	if (compareMode == GL_COMPARE_REF_TO_TEXTURE) {
		d.compareFunction = getMetalCompareFunc(compareFunc);
	}

	id<MTLSamplerState> sampler = [ctx.device newSamplerStateWithDescriptor:d];
	if (!sampler) {
		GL4METAL_LOG("samplerFor: Metal sampler allocation failed (min=0x%X mag=0x%X wrap=%X/%X/%X)",
			minFilter, magFilter, wrapS, wrapT, wrapR);
		return nil;
	}
	auto inserted = ctx.sampler_cache.end();
	try {
		inserted = ctx.sampler_cache.emplace(key, sampler).first;
	} catch (const std::bad_alloc &) {
		GL4METAL_LOG("sampler cache: metadata allocation failed; returning an uncached sampler");
		lastSamplerCache.key = key;
		lastSamplerCache.device_identity = deviceIdentity;
		lastSamplerCache.sampler = sampler;
		lastSamplerCache.valid = true;
		return sampler;
	}
	uint64_t useValue = ++samplerCacheUseClock;
	if (useValue == 0) useValue = ++samplerCacheUseClock;
	try {
		samplerCacheLastUsed[key] = useValue;
	} catch (const std::bad_alloc &) {
		GL4METAL_LOG("sampler cache: unable to allocate LRU metadata; sampler remains usable");
	}
	const NSUInteger samplerCacheLimit = gl4metalCacheEntryBudget(64, 16);
	while (ctx.sampler_cache.size() > samplerCacheLimit) {
		auto victim = ctx.sampler_cache.end();
		uint64_t oldestUse = UINT64_MAX;
		for (auto candidate = ctx.sampler_cache.begin(); candidate != ctx.sampler_cache.end(); ++candidate) {
			auto useIt = samplerCacheLastUsed.find(candidate->first);
			const uint64_t candidateUse = useIt == samplerCacheLastUsed.end() ? 0 : useIt->second;
			if (candidateUse < oldestUse) { oldestUse = candidateUse; victim = candidate; }
		}
		if (victim == ctx.sampler_cache.end()) break;
		samplerCacheLastUsed.erase(victim->first);
		ctx.sampler_cache.erase(victim);
	}
	lastSamplerCache.key = key;
	lastSamplerCache.device_identity = deviceIdentity;
	lastSamplerCache.sampler = inserted->second;
	lastSamplerCache.valid = true;
	return inserted->second;
}

// What GL samples from a texture unit with nothing (usable) bound: (0, 0, 0, 1).
static GLenum targetForDim(TranslatedUniform::Dim dim) {
	switch (dim) {
		case TranslatedUniform::Dim1D:      return GL_TEXTURE_1D;
		case TranslatedUniform::DimCube:    return GL_TEXTURE_CUBE_MAP;
		case TranslatedUniform::Dim3D:      return GL_TEXTURE_3D;
		case TranslatedUniform::Dim2DArray: return GL_TEXTURE_2D_ARRAY;
		case TranslatedUniform::DimBuffer:   return GL_TEXTURE_BUFFER;
		default:                            return GL_TEXTURE_2D;
	}
}

static MTLTextureType typeForDim(TranslatedUniform::Dim dim) {
	switch (dim) {
		case TranslatedUniform::Dim1D:      return MTLTextureType1D;
		case TranslatedUniform::DimCube:    return MTLTextureTypeCube;
		case TranslatedUniform::Dim3D:      return MTLTextureType3D;
		case TranslatedUniform::Dim2DArray: return MTLTextureType2DArray;
		case TranslatedUniform::DimBuffer:  return MTLTextureTypeTextureBuffer;
		default:                            return MTLTextureType2D;
	}
}

// What GL samples from a texture unit with nothing (usable) bound: (0, 0, 0, 1). The shader decides the texture type,
// and Metal wants exactly that type bound, so there is one fallback per sampler dimensionality.
static id<MTLTexture> fallbackTexture(const TranslatedUniform &uniform) {
	const TranslatedUniform::Dim dim = uniform.dim;
	if (!ctx.device) return nil;
	std::lock_guard<std::mutex> lock(*fallbackTextureMutex);
	if (dim == TranslatedUniform::DimBuffer) {
		static id<MTLTexture> bufferFallbacks[3] = { nil, nil, nil }; // float, signed int, unsigned int
		static id<MTLBuffer> bufferFallbackStorage[3] = { nil, nil, nil };
		const NSUInteger formatIndex = uniform.sampler_gl_type == 0x8DD0u ? 1 :
			(uniform.sampler_gl_type == 0x8DD8u ? 2 : 0);
		__strong id<MTLTexture> &slot = bufferFallbacks[formatIndex];
		if (!slot) {
			const MTLPixelFormat pixelFormat = formatIndex == 1 ? MTLPixelFormatR32Sint :
				(formatIndex == 2 ? MTLPixelFormatR32Uint : MTLPixelFormatR32Float);
			const NSUInteger alignment = [ctx.device minimumTextureBufferAlignmentForPixelFormat:pixelFormat];
			if (alignment == 0 || alignment > NSUIntegerMax - sizeof(uint32_t)) return nil;
			const NSUInteger rowBytes = ((sizeof(uint32_t) + alignment - 1) / alignment) * alignment;
			if (rowBytes > ctx.device.maxBufferLength) return nil;
			id<MTLBuffer> storage = [ctx.device newBufferWithLength:rowBytes options:MTLResourceStorageModeShared];
			if (!storage || !storage.contents) return nil;
			memset(storage.contents, 0, (size_t)rowBytes);
			MTLTextureDescriptor *descriptor = [[MTLTextureDescriptor alloc] init];
			descriptor.textureType = MTLTextureTypeTextureBuffer;
			descriptor.pixelFormat = pixelFormat;
			descriptor.width = 1;
			descriptor.height = 1;
			descriptor.depth = 1;
			descriptor.mipmapLevelCount = 1;
			descriptor.sampleCount = 1;
			descriptor.arrayLength = 1;
			descriptor.usage = MTLTextureUsageShaderRead;
			descriptor.storageMode = storage.storageMode;
			slot = [storage newTextureWithDescriptor:descriptor offset:0 bytesPerRow:rowBytes];
			if (!slot) return nil;
			bufferFallbackStorage[formatIndex] = storage;
		}
		return slot;
	}
	const int dimensionIndex = (int)dim;
	if (dimensionIndex < 0 || dimensionIndex >= 5) return nil;
	static id<MTLTexture> textures[5] = { nil, nil, nil, nil, nil };
	__strong id<MTLTexture> &slot = textures[dimensionIndex];
	if (!slot) {
		MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
		d.textureType = typeForDim(dim);
		d.pixelFormat = MTLPixelFormatRGBA8Unorm;
		d.width = 1;
		d.height = 1;
		d.depth = 1;
		d.arrayLength = 1;
		d.usage = MTLTextureUsageShaderRead;
		d.storageMode = MTLStorageModeShared;
		slot = [ctx.device newTextureWithDescriptor:d];
		if (!slot) return nil;
		const uint8_t black[4] = { 0, 0, 0, 255 };
		if (dim == TranslatedUniform::Dim1D) {
			[slot replaceRegion:MTLRegionMake1D(0, 1) mipmapLevel:0 withBytes:black bytesPerRow:0];
		} else {
			NSUInteger slices = dim == TranslatedUniform::DimCube ? 6 : 1;
			for (NSUInteger slice = 0; slice < slices; slice++) {
				[slot replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1) mipmapLevel:0 slice:slice withBytes:black bytesPerRow:4 bytesPerImage:4];
			}
		}
	}
	return slot;
}

static id<MTLSamplerState> fallbackSampler() {
	if (!ctx.device) return nil;
	std::lock_guard<std::mutex> lock(*fallbackSamplerMutex);
	static id<MTLSamplerState> sampler = nil;
	if (!sampler) {
		MTLSamplerDescriptor *d = [[MTLSamplerDescriptor alloc] init];
		d.minFilter = d.magFilter = MTLSamplerMinMagFilterNearest;
		sampler = [ctx.device newSamplerStateWithDescriptor:d];
	}
	return sampler;
}

// Shared with the compute dispatch path so graphics and compute use the same
// sampler-state cache and the same dimension-correct zero texture fallback.
id<MTLTexture> gl4metalFallbackTextureForUniform(const TranslatedUniform &uniform) {
	return fallbackTexture(uniform);
}

id<MTLSamplerState> gl4metalFallbackSampler(void) {
	return fallbackSampler();
}

id<MTLSamplerState> gl4metalSamplerForTexture(const TextureObject &texture, GLuint textureUnit) {
	return samplerFor(texture, textureUnit);
}

// One entry per vertex attribute the program uses. Every attribute gets its own Metal buffer slot (0...15), so the
// byte offset of the attribute inside its GL buffer is simply the binding offset and Metal's "attribute must fit in the
// stride" rule can't be violated by separate streams that live in the same GL buffer.
struct ActiveAttrib {
	const ProgramAttrib *pa = nullptr;
	bool constant = true;  // no usable array: GL's default (0, 0, 0, 1)
	MTLVertexFormat format = MTLVertexFormatInvalid;
	// Strong ownership spans CPU-side draw setup and the Metal binding calls. This
	// also keeps uncached/evicted conversion buffers alive until the encoder retains them.
	__strong id<MTLBuffer> buffer = nil;
	NSUInteger offset = 0;
	NSUInteger stride = 0;
	NSUInteger elementBytes = 0; // bytes consumed by one vertex/instance attribute element
	GLuint divisor = 0;
	bool constant_step = false; // GL vertex binding stride == 0: reuse one element
	GLuint source_buffer = 0; // zero when buffer is retained after deletion or internally converted
	NSUInteger source_buffer_length = 0; // GL-visible byte length captured for this binding
	NSUInteger slot = 0;
};

// Return borrowed pointers through out-parameters: the VAO or context buffer map is
// the strong owner, and the render-thread GL call cannot mutate it before binding.
static bool metalBufferForVertexBinding(const VertexBufferBinding &binding, __unsafe_unretained id<MTLBuffer> &bufferRef) {
	bufferRef = nil;
	if (binding.retains_deleted_buffer) {
		bufferRef = binding.retained_deleted_buffer;
		return bufferRef != nil;
	}
	auto storage = ctx.buffer_objects.find(binding.buffer);
	if (storage == ctx.buffer_objects.end() || !storage->second) return false;
	bufferRef = storage->second; // borrowed from ctx.buffer_objects
	return true;
}

static NSUInteger logicalLengthForVertexBinding(const VertexBufferBinding &binding) {
	return binding.retains_deleted_buffer
		? binding.retained_deleted_buffer_size
		: glBufferLogicalSize(binding.buffer);
}

static bool metalBufferForElementArray(const VertexArray &vao, __unsafe_unretained id<MTLBuffer> &bufferRef) {
	bufferRef = nil;
	if (vao.retains_deleted_element_buffer) {
		bufferRef = vao.retained_deleted_element_buffer;
		return bufferRef != nil;
	}
	auto storage = ctx.buffer_objects.find(vao.element_array_buffer_id);
	if (storage == ctx.buffer_objects.end() || !storage->second) return false;
	bufferRef = storage->second; // borrowed from ctx.buffer_objects
	return true;
}

static NSUInteger logicalLengthForElementArray(const VertexArray &vao) {
	return vao.retains_deleted_element_buffer
		? vao.retained_deleted_element_buffer_size
		: glBufferLogicalSize(vao.element_array_buffer_id);
}


// Object parameters on the setter helpers below are borrowed: executeDraw/MTLContext or the
// per-encoder cache keeps each resource alive. Cache slots take strong references only
// when an effective binding changes.
// Metal command encoders retain their last bindings. GL4Metal previously resent
// practically every state item on every draw, even when a shader pack rendered
// thousands of objects with identical state. Keep a per-thread shadow of the active
// encoder and emit Metal setters only when their effective value changes.
// MTLContext/currentEncoder are thread-local, so this cache requires no mutex.
static constexpr NSUInteger kDrawVertexBufferSlots = GL4METAL_UNIFORM_BUFFER_INDEX + 1;
static constexpr NSUInteger kDrawTextureSlots = GL4METAL_MAX_VERTEX_TEXTURE_UNITS;

struct DrawEncoderBufferSlot {
	uint8_t kind = 0; // 0 unknown, 1 MTLBuffer, 2 cached 16-byte generic attribute
	__strong id<MTLBuffer> buffer = nil;
	NSUInteger offset = 0;
	uint8_t constantBytes[16] = {};
};

struct DrawEncoderTextureSlot {
	bool valid = false;
	__strong id<MTLTexture> texture = nil;
};

struct DrawEncoderSamplerSlot {
	bool valid = false;
	__strong id<MTLSamplerState> sampler = nil;
};

// Small default-uniform blocks are keyed by the program's mutation revision,
// avoiding a 4 KiB memcmp/copy on every draw. The byte slots below are retained
// only for compact OpArrayLength metadata, whose values are derived per draw.
struct DrawEncoderRevisionSlot {
	bool valid = false;
	NSUInteger length = 0;
	GLuint source_program = 0;
	uint64_t source_revision = 0;
};

struct DrawEncoderBytesSlot {
	bool valid = false;
	NSUInteger length = 0;
	uint8_t bytes[4096] = {};
};

struct DrawEncoderStateCache {
	__weak id<MTLRenderCommandEncoder> encoder = nil;
	bool pipelineValid = false;
	__strong id<MTLRenderPipelineState> pipeline = nil;
	bool depthStateValid = false;
	__strong id<MTLDepthStencilState> depthState = nil;
	bool stencilReferenceValid = false;
	uint32_t stencilFrontReference = 0;
	uint32_t stencilBackReference = 0;
	bool windingValid = false;
	MTLWinding winding = MTLWindingClockwise;
	bool cullValid = false;
	MTLCullMode cull = MTLCullModeNone;
	bool fillValid = false;
	MTLTriangleFillMode fill = MTLTriangleFillModeFill;
	bool depthBiasValid = false;
	float depthBiasUnits = 0.0f;
	float depthBiasSlope = 0.0f;
	bool depthClipModeValid = false;
	MTLDepthClipMode depthClipMode = MTLDepthClipModeClip;
	bool blendColorValid = false;
	float blendColor[4] = {};
	DrawEncoderBufferSlot vertexBuffers[kDrawVertexBufferSlots];
	DrawEncoderBufferSlot fragmentBuffers[kDrawVertexBufferSlots];
	DrawEncoderTextureSlot vertexTextures[kDrawTextureSlots];
	DrawEncoderTextureSlot fragmentTextures[kDrawTextureSlots];
	DrawEncoderSamplerSlot vertexSamplers[kDrawTextureSlots];
	DrawEncoderSamplerSlot fragmentSamplers[kDrawTextureSlots];
	DrawEncoderRevisionSlot vertexDefaultBytes;
	DrawEncoderRevisionSlot fragmentDefaultBytes;
	DrawEncoderBytesSlot vertexBufferSizeBytes;
	DrawEncoderBytesSlot fragmentBufferSizeBytes;

	void resetForEncoder(__unsafe_unretained id<MTLRenderCommandEncoder> newEncoder) {
		pipelineValid = depthStateValid = stencilReferenceValid = false;
		vertexDefaultBytes.valid = fragmentDefaultBytes.valid = false;
		vertexBufferSizeBytes.valid = fragmentBufferSizeBytes.valid = false;
		vertexDefaultBytes.length = fragmentDefaultBytes.length = 0;
		vertexBufferSizeBytes.length = fragmentBufferSizeBytes.length = 0;
		windingValid = cullValid = fillValid = depthBiasValid = depthClipModeValid = blendColorValid = false;
		pipeline = nil;
		depthState = nil;
		for (NSUInteger slot = 0; slot < kDrawVertexBufferSlots; ++slot) {
			vertexBuffers[slot].kind = fragmentBuffers[slot].kind = 0;
			vertexBuffers[slot].buffer = fragmentBuffers[slot].buffer = nil;
			vertexBuffers[slot].offset = fragmentBuffers[slot].offset = 0;
		}
		for (NSUInteger slot = 0; slot < kDrawTextureSlots; ++slot) {
			vertexTextures[slot].valid = fragmentTextures[slot].valid = false;
			vertexTextures[slot].texture = fragmentTextures[slot].texture = nil;
			vertexSamplers[slot].valid = fragmentSamplers[slot].valid = false;
			vertexSamplers[slot].sampler = fragmentSamplers[slot].sampler = nil;
		}
		encoder = newEncoder;
	}
};

static DrawEncoderStateCache &threadDrawEncoderStateCache(void) {
	static thread_local DrawEncoderStateCache cache;
	return cache;
}

static DrawEncoderStateCache &drawEncoderStateFor(__unsafe_unretained id<MTLRenderCommandEncoder> encoder) {
	DrawEncoderStateCache &cache = threadDrawEncoderStateCache();
	if (cache.encoder != encoder) cache.resetForEncoder(encoder);
	return cache;
}

// Called whenever framebuffer.mm ends the active render encoder. Releasing the
// shadow references here prevents the cache from extending texture/buffer lifetimes
// across idle frames or after a framebuffer switch.
void invalidateDrawEncoderStateCache(void) {
	threadDrawEncoderStateCache().resetForEncoder(nil);
}

static inline void bindVertexBufferCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
	if (slot >= kDrawVertexBufferSlots) {
		[encoder setVertexBuffer:buffer offset:offset atIndex:slot];
		return;
	}
	DrawEncoderBufferSlot &binding = cache.vertexBuffers[slot];
	if (slot == GL4METAL_UNIFORM_BUFFER_INDEX) cache.vertexDefaultBytes.valid = false;
	if (binding.kind == 1 && binding.buffer == buffer && binding.offset == offset) return;
	[encoder setVertexBuffer:buffer offset:offset atIndex:slot];
	binding.kind = 1;
	binding.buffer = buffer;
	binding.offset = offset;
}

static inline void bindFragmentBufferCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
	if (slot >= kDrawVertexBufferSlots) {
		[encoder setFragmentBuffer:buffer offset:offset atIndex:slot];
		return;
	}
	DrawEncoderBufferSlot &binding = cache.fragmentBuffers[slot];
	if (slot == GL4METAL_UNIFORM_BUFFER_INDEX) cache.fragmentDefaultBytes.valid = false;
	if (binding.kind == 1 && binding.buffer == buffer && binding.offset == offset) return;
	[encoder setFragmentBuffer:buffer offset:offset atIndex:slot];
	binding.kind = 1;
	binding.buffer = buffer;
	binding.offset = offset;
}

static inline void bindVertexDefaultBytesCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, GLuint programId, uint64_t revision,
	const uint8_t *bytes, NSUInteger length) {
	DrawEncoderRevisionSlot &binding = cache.vertexDefaultBytes;
	if (binding.valid && binding.length == length && binding.source_program == programId &&
		binding.source_revision == revision) return;
	[encoder setVertexBytes:bytes length:length atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
	binding.length = length;
	binding.source_program = programId;
	binding.source_revision = revision;
	binding.valid = true;
	cache.vertexBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].kind = 0;
	cache.vertexBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].buffer = nil;
	cache.vertexBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].offset = 0;
}

static inline void bindFragmentDefaultBytesCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, GLuint programId, uint64_t revision,
	const uint8_t *bytes, NSUInteger length) {
	DrawEncoderRevisionSlot &binding = cache.fragmentDefaultBytes;
	if (binding.valid && binding.length == length && binding.source_program == programId &&
		binding.source_revision == revision) return;
	[encoder setFragmentBytes:bytes length:length atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
	binding.length = length;
	binding.source_program = programId;
	binding.source_revision = revision;
	binding.valid = true;
	cache.fragmentBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].kind = 0;
	cache.fragmentBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].buffer = nil;
	cache.fragmentBuffers[GL4METAL_UNIFORM_BUFFER_INDEX].offset = 0;
}

static inline void bindVertexBufferSizesCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, const uint8_t *bytes, NSUInteger length) {
	DrawEncoderBytesSlot &binding = cache.vertexBufferSizeBytes;
	if (binding.valid && binding.length == length && memcmp(binding.bytes, bytes, length) == 0) return;
	[encoder setVertexBytes:bytes length:length atIndex:GL4METAL_BUFFER_SIZE_BUFFER_INDEX];
	if (length != 0) memcpy(binding.bytes, bytes, length);
	binding.length = length;
	binding.valid = true;
}

static inline void bindFragmentBufferSizesCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, const uint8_t *bytes, NSUInteger length) {
	DrawEncoderBytesSlot &binding = cache.fragmentBufferSizeBytes;
	if (binding.valid && binding.length == length && memcmp(binding.bytes, bytes, length) == 0) return;
	[encoder setFragmentBytes:bytes length:length atIndex:GL4METAL_BUFFER_SIZE_BUFFER_INDEX];
	if (length != 0) memcpy(binding.bytes, bytes, length);
	binding.length = length;
	binding.valid = true;
}

static inline void bindVertexConstantCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, const uint8_t *bytes, NSUInteger slot) {
	if (slot >= 16) {
		[encoder setVertexBytes:bytes length:16 atIndex:slot];
		return;
	}
	DrawEncoderBufferSlot &binding = cache.vertexBuffers[slot];
	if (binding.kind == 2 && memcmp(binding.constantBytes, bytes, 16) == 0) return;
	[encoder setVertexBytes:bytes length:16 atIndex:slot];
	binding.kind = 2;
	binding.buffer = nil;
	memcpy(binding.constantBytes, bytes, 16);
}

static inline void bindVertexTextureCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLTexture> texture, NSUInteger slot) {
	if (slot >= kDrawTextureSlots) { [encoder setVertexTexture:texture atIndex:slot]; return; }
	DrawEncoderTextureSlot &binding = cache.vertexTextures[slot];
	if (binding.valid && binding.texture == texture) return;
	[encoder setVertexTexture:texture atIndex:slot];
	binding.texture = texture;
	binding.valid = true;
}

static inline void bindFragmentTextureCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLTexture> texture, NSUInteger slot) {
	if (slot >= kDrawTextureSlots) { [encoder setFragmentTexture:texture atIndex:slot]; return; }
	DrawEncoderTextureSlot &binding = cache.fragmentTextures[slot];
	if (binding.valid && binding.texture == texture) return;
	[encoder setFragmentTexture:texture atIndex:slot];
	binding.texture = texture;
	binding.valid = true;
}

static inline void bindVertexSamplerCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLSamplerState> sampler, NSUInteger slot) {
	if (slot >= kDrawTextureSlots) { [encoder setVertexSamplerState:sampler atIndex:slot]; return; }
	DrawEncoderSamplerSlot &binding = cache.vertexSamplers[slot];
	if (binding.valid && binding.sampler == sampler) return;
	[encoder setVertexSamplerState:sampler atIndex:slot];
	binding.sampler = sampler;
	binding.valid = true;
}

static inline void bindFragmentSamplerCached(DrawEncoderStateCache &cache,
	__unsafe_unretained id<MTLRenderCommandEncoder> encoder, __unsafe_unretained id<MTLSamplerState> sampler, NSUInteger slot) {
	if (slot >= kDrawTextureSlots) { [encoder setFragmentSamplerState:sampler atIndex:slot]; return; }
	DrawEncoderSamplerSlot &binding = cache.fragmentSamplers[slot];
	if (binding.valid && binding.sampler == sampler) return;
	[encoder setFragmentSamplerState:sampler atIndex:slot];
	binding.sampler = sampler;
	binding.valid = true;
}

static uint64_t nextPipelineCacheUse(void) {
	static thread_local uint64_t clock = 0;
	++clock;
	if (clock == 0) ++clock;
	return clock;
}

static bool meshWorkgroupInvocationCount(const uint32_t dimensions[3], uint64_t &count) {
	count = 1;
	for (size_t dimensionIndex = 0; dimensionIndex < 3; ++dimensionIndex) {
		const uint64_t dimension = dimensions[dimensionIndex];
		if (dimension == 0 || count > UINT64_MAX / dimension) return false;
		count *= dimension;
	}
	return true;
}

static bool meshWorkgroupSizeWithinDeviceLimits(const uint32_t dimensions[3],
	const MTLSize &deviceMax, uint64_t invocationLimit, uint64_t &count) {
	if (!meshWorkgroupInvocationCount(dimensions, count) || !invocationLimit || count > invocationLimit)
		return false;
	return dimensions[0] <= deviceMax.width && dimensions[1] <= deviceMax.height &&
		dimensions[2] <= deviceMax.depth;
}

static id<MTLRenderPipelineState> meshPipelineFor(GLuint programId, ProgramObject &p, const char *caller) {
	try {
	if (!gl4metalSupportsMeshShaders() || !p.mesh_function) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: mesh pipeline requested without a supported Metal mesh function", caller);
		return nil;
	}
	// Mesh MSL currently uses the Metal position convention emitted by SPIRV-Cross.
	// Until a mesh-output-aware Y-flip specialization is generated, reject flipped
	// render targets instead of silently placing every mesh upside-down.
	if (ctx.pass_flipped) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: GL_EXT_mesh_shader on vertically flipped render targets is not supported by this MSL specialization", caller);
		return nil;
	}

	static thread_local std::string meshPipelineKeyScratch;
	std::string &key = meshPipelineKeyScratch;
	key.clear();
	key.reserve(256);
	key.append("mesh:", 5);
	auto put = [&key](uint64_t value) { putBytes(key, &value, sizeof(value)); };
	put((uint64_t)(uintptr_t)(__bridge void *)ctx.device);
	put(p.task_stage_cache_id);
	put(p.mesh_stage_cache_id);
	put(p.fragment_stage_cache_id);
	put(0); // mesh Y-flip specialization (not generated yet)
	for (int i = 0; i < GL4METAL_MAX_COLOR_ATTACHMENTS; ++i) put((uint64_t)ctx.pass_color_format[i]);
	put((uint64_t)ctx.pass_depth_format);
	put((uint64_t)ctx.pass_stencil_format);
	put((uint64_t)ctx.pass_sample_count);
	put(capOn(GL_SAMPLE_ALPHA_TO_COVERAGE) ? 1 : 0);
	put(capOn(GL_SAMPLE_ALPHA_TO_ONE) ? 1 : 0);
	for (int attachment = 0; attachment < GL4METAL_MAX_COLOR_ATTACHMENTS; ++attachment) {
		if (ctx.pass_color_format[attachment] == MTLPixelFormatInvalid) continue;
		const BlendBufferState &state = ctx.blend_buffers[attachment];
		put(ctx.blend_enabled[attachment] ? 1 : 0);
		put((uint64_t)ctx.color_masks[attachment][0] | ((uint64_t)ctx.color_masks[attachment][1] << 1) |
			((uint64_t)ctx.color_masks[attachment][2] << 2) | ((uint64_t)ctx.color_masks[attachment][3] << 3));
		if (ctx.blend_enabled[attachment]) {
			put(state.src_rgb); put(state.dst_rgb); put(state.src_alpha); put(state.dst_alpha);
			put(state.equation_rgb); put(state.equation_alpha);
		}
	}

	struct LastMeshPipelineCache {
		std::string key;
		__strong id<MTLRenderPipelineState> pipeline = nil;
		bool valid = false;
	};
	static thread_local LastMeshPipelineCache lastCache;
	if (lastCache.valid && lastCache.pipeline && lastCache.key == key) return lastCache.pipeline;
	auto cached = ctx.pipeline_cache.find(key);
	if (cached != ctx.pipeline_cache.end()) {
		cached->second.last_used = nextPipelineCacheUse();
		lastCache.key = key;
		lastCache.pipeline = cached->second.pipeline;
		lastCache.valid = true;
		return cached->second.pipeline;
	}

	if (@available(iOS 16.0, *)) {
		MTLMeshRenderPipelineDescriptor *descriptor = [[MTLMeshRenderPipelineDescriptor alloc] init];
		descriptor.objectFunction = p.task_function;
		descriptor.meshFunction = p.mesh_function;
		descriptor.fragmentFunction = p.fragment_function;
		descriptor.alphaToCoverageEnabled = capOn(GL_SAMPLE_ALPHA_TO_COVERAGE);
		descriptor.alphaToOneEnabled = capOn(GL_SAMPLE_ALPHA_TO_ONE);
		auto usesSecondaryBlendSource = [](GLenum factor) {
			return factor == GL_SRC1_COLOR || factor == GL_ONE_MINUS_SRC1_COLOR ||
				factor == GL_SRC1_ALPHA || factor == GL_ONE_MINUS_SRC1_ALPHA;
		};
		for (NSUInteger attachmentIndex = 0; attachmentIndex < GL4METAL_MAX_COLOR_ATTACHMENTS; ++attachmentIndex) {
			if (ctx.pass_color_format[attachmentIndex] == MTLPixelFormatInvalid || !ctx.blend_enabled[attachmentIndex]) continue;
			const BlendBufferState &blendState = ctx.blend_buffers[attachmentIndex];
			const bool usesSource1 = usesSecondaryBlendSource(blendState.src_rgb) ||
				usesSecondaryBlendSource(blendState.dst_rgb) || usesSecondaryBlendSource(blendState.src_alpha) ||
				usesSecondaryBlendSource(blendState.dst_alpha);
			if (usesSource1 && (!gl4metalSupportsDualSourceBlend() || attachmentIndex != 0)) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: dual-source blend factors require Metal Apple2+ and color attachment 0 only", caller);
				return nil;
			}
		}
		for (int i = 0; i < GL4METAL_MAX_COLOR_ATTACHMENTS; ++i) {
			if (ctx.pass_color_format[i] == MTLPixelFormatInvalid) continue;
			MTLColorWriteMask mask = 0;
			if (ctx.color_masks[i][0]) mask |= MTLColorWriteMaskRed;
			if (ctx.color_masks[i][1]) mask |= MTLColorWriteMaskGreen;
			if (ctx.color_masks[i][2]) mask |= MTLColorWriteMaskBlue;
			if (ctx.color_masks[i][3]) mask |= MTLColorWriteMaskAlpha;
			MTLRenderPipelineColorAttachmentDescriptor *attachment = descriptor.colorAttachments[i];
			attachment.pixelFormat = ctx.pass_color_format[i];
			attachment.writeMask = mask;
			const bool integerColorAttachment = ctx.pass_color_format[i] == MTLPixelFormatR16Uint ||
				ctx.pass_color_format[i] == MTLPixelFormatR32Sint ||
				ctx.pass_color_format[i] == MTLPixelFormatR32Uint ||
				ctx.pass_color_format[i] == MTLPixelFormatRG16Uint ||
				ctx.pass_color_format[i] == MTLPixelFormatRG32Uint;
			if (ctx.blend_enabled[i] && !integerColorAttachment) {
				const BlendBufferState &state = ctx.blend_buffers[i];
				attachment.blendingEnabled = YES;
				attachment.sourceRGBBlendFactor = blendFactor(state.src_rgb);
				attachment.destinationRGBBlendFactor = blendFactor(state.dst_rgb);
				attachment.sourceAlphaBlendFactor = blendFactor(state.src_alpha);
				attachment.destinationAlphaBlendFactor = blendFactor(state.dst_alpha);
				attachment.rgbBlendOperation = blendOperation(state.equation_rgb);
				attachment.alphaBlendOperation = blendOperation(state.equation_alpha);
			}
		}
		descriptor.depthAttachmentPixelFormat = ctx.pass_depth_format;
		descriptor.stencilAttachmentPixelFormat = ctx.pass_stencil_format;
		descriptor.rasterSampleCount = std::max<NSUInteger>(1, ctx.pass_sample_count);

		uint64_t meshThreadCount = 0;
		uint64_t objectThreadCount = 0;
		const uint64_t invocationLimit = (uint64_t)gl4metalMaxMeshWorkgroupInvocations();
		const MTLSize deviceMax = ctx.device.maxThreadsPerThreadgroup;
		if (!meshWorkgroupSizeWithinDeviceLimits(p.mesh_workgroup_size, deviceMax,
			invocationLimit, meshThreadCount) ||
			(p.task_function && !meshWorkgroupSizeWithinDeviceLimits(p.task_workgroup_size,
				deviceMax, invocationLimit, objectThreadCount))) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: task/mesh local invocation count exceeds the Metal device limit (%llu)",
				caller, (unsigned long long)invocationLimit);
			return nil;
		}
		descriptor.requiredThreadsPerMeshThreadgroup = MTLSizeMake(
			p.mesh_workgroup_size[0], p.mesh_workgroup_size[1], p.mesh_workgroup_size[2]);
		descriptor.maxTotalThreadsPerMeshThreadgroup = (NSUInteger)meshThreadCount;
		if (p.task_function) {
			descriptor.requiredThreadsPerObjectThreadgroup = MTLSizeMake(
				p.task_workgroup_size[0], p.task_workgroup_size[1], p.task_workgroup_size[2]);
			descriptor.maxTotalThreadsPerObjectThreadgroup = (NSUInteger)objectThreadCount;
			descriptor.payloadMemoryLength = p.task_payload_size;
		} else {
			descriptor.requiredThreadsPerObjectThreadgroup = MTLSizeMake(0, 0, 0);
			descriptor.maxTotalThreadsPerObjectThreadgroup = 0;
			descriptor.payloadMemoryLength = 0;
		}
		descriptor.maxTotalThreadgroupsPerMeshGrid = gl4metalMaxMeshThreadgroupsPerGrid();
		NSError *error = nil;
		id<MTLRenderPipelineState> pipeline = [ctx.device newRenderPipelineStateWithMeshDescriptor:descriptor
			options:MTLPipelineOptionNone reflection:nil error:&error];
		if (!pipeline) {
			GL4METAL_LOG("%s: mesh render pipeline creation failed for program %u: %s", caller, programId,
				error.localizedDescription.UTF8String ?: "unknown Metal mesh-pipeline error");
		}
		// Do not pin failed pipeline creation in the cache: a transient Metal
		// allocation failure may recover on a later draw after memory pressure drops.
		if (pipeline) {
			RenderPipelineCacheEntry entry;
			entry.pipeline = pipeline;
			entry.last_used = nextPipelineCacheUse();
			try {
				auto inserted = ctx.pipeline_cache.emplace(key, entry);
				if (!inserted.second) {
					inserted.first->second.last_used = entry.last_used;
					pipeline = inserted.first->second.pipeline;
				}
			} catch (const std::bad_alloc &) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("mesh pipeline cache: metadata allocation failed; retaining the pipeline only for this draw");
			}
			const NSUInteger pipelineCacheLimit = gl4metalCacheEntryBudget(256, 24);
			if (ctx.pipeline_cache.size() > pipelineCacheLimit) {
				auto victim = ctx.pipeline_cache.begin();
				for (auto candidate = ctx.pipeline_cache.begin(); candidate != ctx.pipeline_cache.end(); ++candidate) {
					if (candidate->second.last_used < victim->second.last_used) victim = candidate;
				}
				if (victim != ctx.pipeline_cache.end()) ctx.pipeline_cache.erase(victim);
			}
		}
		lastCache.key = key;
		lastCache.pipeline = pipeline;
		lastCache.valid = true;
		return pipeline;
	}
	gl4metalSetError(GL_INVALID_OPERATION);
	return nil;
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("%s: mesh render pipeline metadata allocation failed", caller);
		return nil;
	} catch (const std::exception &exception) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: mesh render pipeline setup failed: %s", caller, exception.what());
		return nil;
	}
}

static id<MTLRenderPipelineState> pipelineFor(GLuint programId, ProgramObject &p, std::vector<ActiveAttrib> &attribs, const char *caller) {
	if (p.is_mesh) return meshPipelineFor(programId, p, caller);
	bool flip = ctx.pass_flipped;

	auto usesSecondaryBlendSource = [](GLenum factor) {
		return factor == GL_SRC1_COLOR || factor == GL_ONE_MINUS_SRC1_COLOR ||
			factor == GL_SRC1_ALPHA || factor == GL_ONE_MINUS_SRC1_ALPHA;
	};
	for (NSUInteger attachment = 0; attachment < GL4METAL_MAX_COLOR_ATTACHMENTS; ++attachment) {
		if (ctx.pass_color_format[attachment] == MTLPixelFormatInvalid || !ctx.blend_enabled[attachment]) continue;
		const BlendBufferState &blendState = ctx.blend_buffers[attachment];
		const bool usesSource1 = usesSecondaryBlendSource(blendState.src_rgb) ||
			usesSecondaryBlendSource(blendState.dst_rgb) ||
			usesSecondaryBlendSource(blendState.src_alpha) ||
			usesSecondaryBlendSource(blendState.dst_alpha);
		if (usesSource1 && (!gl4metalSupportsDualSourceBlend() || attachment != 0)) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: dual-source blend factors require Metal Apple2+ and color attachment 0 only", caller);
			return nil;
		}
	}

	NSUInteger slot = 0;
	for (ActiveAttrib &aa : attribs) {
		if (!aa.pa || aa.pa->msl_location >= 31 || slot >= 16 || aa.format == MTLVertexFormatInvalid) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: invalid MSL vertex attribute location/slot/format (location=%u slot=%lu format=%lu)",
				caller, aa.pa ? aa.pa->msl_location : UINT32_MAX, (unsigned long)slot, (unsigned long)aa.format);
			return nil;
		}
		aa.slot = slot++;
	}

	// Reuse key storage across draws. The unordered_map copies keys on insertion.
	static thread_local std::string pipelineKeyScratch;
	std::string &key = pipelineKeyScratch;
	key.clear();
	if (key.capacity() < 1024) key.reserve(1024);
	auto put = [&key](uint64_t v) { putBytes(key, &v, sizeof(v)); };
	const uintptr_t deviceIdentity = (uintptr_t)(__bridge void *)ctx.device;
	put((uint64_t)deviceIdentity);
	put(p.vertex_stage_cache_id);
	put(p.fragment_stage_cache_id);
	put(flip ? 1 : 0);
	for (int i = 0; i < GL4METAL_MAX_COLOR_ATTACHMENTS; i++) {
		put((uint64_t)ctx.pass_color_format[i]);
	}
	put((uint64_t)ctx.pass_depth_format);
	put((uint64_t)ctx.pass_stencil_format);
	put((uint64_t)ctx.pass_sample_count);
	put(capOn(GL_SAMPLE_ALPHA_TO_COVERAGE) ? 1 : 0);
	put(capOn(GL_SAMPLE_ALPHA_TO_ONE) ? 1 : 0);
	// State on absent attachments cannot affect the Metal pipeline. Omitting it
	// avoids cache variants when shader packs change blend/mask state for draw
	// buffers that are not attached to the current framebuffer.
	for (int attachment = 0; attachment < GL4METAL_MAX_COLOR_ATTACHMENTS; ++attachment) {
		if (ctx.pass_color_format[attachment] == MTLPixelFormatInvalid) continue;
		const BlendBufferState &blendState = ctx.blend_buffers[attachment];
		put(ctx.blend_enabled[attachment] ? 1 : 0);
		put((uint64_t)ctx.color_masks[attachment][0] | ((uint64_t)ctx.color_masks[attachment][1] << 1) |
			((uint64_t)ctx.color_masks[attachment][2] << 2) | ((uint64_t)ctx.color_masks[attachment][3] << 3));
		if (ctx.blend_enabled[attachment]) {
			put(blendState.src_rgb); put(blendState.dst_rgb);
			put(blendState.src_alpha); put(blendState.dst_alpha);
			put(blendState.equation_rgb); put(blendState.equation_alpha);
		}
	}
	for (const ActiveAttrib &aa : attribs) {
		put(aa.pa->msl_location);
		put((uint64_t)aa.format);
		put(aa.slot);
		put(aa.stride);
		put(aa.divisor);
		put(aa.constant ? 1 : 0);
		put(aa.constant_step ? 1 : 0);
	}

	// MTLContext is thread-local and render encoders are owned by the GL submission
	// thread. The pipeline map is therefore context-local too; a process-wide mutex
	// here only serialized otherwise independent iPhone/iPad contexts on every draw.
	struct LastPipelineCache {
		std::string key;
		__strong id<MTLRenderPipelineState> pipeline = nil;
		bool valid = false;
	};
	static thread_local LastPipelineCache lastPipelineCache;
	if (lastPipelineCache.valid && lastPipelineCache.pipeline && key == lastPipelineCache.key) return lastPipelineCache.pipeline;

	auto cached = ctx.pipeline_cache.find(key);
	if (cached != ctx.pipeline_cache.end()) {
		cached->second.last_used = nextPipelineCacheUse();
		lastPipelineCache.key = key;
		lastPipelineCache.pipeline = cached->second.pipeline;
		lastPipelineCache.valid = true;
		return cached->second.pipeline; // may be nil: a combination that already failed was reported once
	}

	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
	for (const ActiveAttrib &aa : attribs) {
		MTLVertexAttributeDescriptor *ad = vd.attributes[aa.pa->msl_location];
		ad.format = aa.format;
		ad.offset = 0;
		ad.bufferIndex = aa.slot;

		MTLVertexBufferLayoutDescriptor *ld = vd.layouts[aa.slot];
		if (aa.constant || aa.constant_step) {
			ld.stepFunction = MTLVertexStepFunctionConstant;
			ld.stepRate = 0;
			// Metal serializes the layout even for constant/zero-step attributes; zero stride is rejected.
			ld.stride = 16;
		} else if (aa.divisor == 0) {
			ld.stepFunction = MTLVertexStepFunctionPerVertex;
			ld.stepRate = 1;
			ld.stride = aa.stride;
		} else {
			ld.stepFunction = MTLVertexStepFunctionPerInstance;
			ld.stepRate = aa.divisor;
			ld.stride = aa.stride;
		}
	}

	MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
	d.vertexFunction = flip ? p.vertex_function_flipped : p.vertex_function;
	d.fragmentFunction = p.fragment_function;
	d.vertexDescriptor = vd;
	d.alphaToCoverageEnabled = capOn(GL_SAMPLE_ALPHA_TO_COVERAGE);
	d.alphaToOneEnabled = capOn(GL_SAMPLE_ALPHA_TO_ONE);

	for (int i = 0; i < GL4METAL_MAX_COLOR_ATTACHMENTS; i++) {
		if (ctx.pass_color_format[i] == MTLPixelFormatInvalid) {
			continue;
		}
		MTLColorWriteMask mask = 0;
		if (ctx.color_masks[i][0]) mask |= MTLColorWriteMaskRed;
		if (ctx.color_masks[i][1]) mask |= MTLColorWriteMaskGreen;
		if (ctx.color_masks[i][2]) mask |= MTLColorWriteMaskBlue;
		if (ctx.color_masks[i][3]) mask |= MTLColorWriteMaskAlpha;
		MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[i];
		ca.pixelFormat = ctx.pass_color_format[i];
		ca.writeMask = mask;
		const bool integerColorAttachment = ca.pixelFormat == MTLPixelFormatR16Uint ||
			ca.pixelFormat == MTLPixelFormatR32Sint ||
			ca.pixelFormat == MTLPixelFormatR32Uint ||
			ca.pixelFormat == MTLPixelFormatRG16Uint ||
			ca.pixelFormat == MTLPixelFormatRG32Uint;
		if (ctx.blend_enabled[i] && !integerColorAttachment) {
			const BlendBufferState &blendState = ctx.blend_buffers[i];
			ca.blendingEnabled = YES;
			ca.sourceRGBBlendFactor = blendFactor(blendState.src_rgb);
			ca.destinationRGBBlendFactor = blendFactor(blendState.dst_rgb);
			ca.sourceAlphaBlendFactor = blendFactor(blendState.src_alpha);
			ca.destinationAlphaBlendFactor = blendFactor(blendState.dst_alpha);
			ca.rgbBlendOperation = blendOperation(blendState.equation_rgb);
			ca.alphaBlendOperation = blendOperation(blendState.equation_alpha);
		}
	}
	d.depthAttachmentPixelFormat = ctx.pass_depth_format;
	d.stencilAttachmentPixelFormat = ctx.pass_stencil_format;
	d.rasterSampleCount = std::max<NSUInteger>(1, ctx.pass_sample_count);

	NSError *error = nil;
	id<MTLRenderPipelineState> pipeline = [ctx.device newRenderPipelineStateWithDescriptor:d error:&error];
	if (!pipeline) {
		GL4METAL_LOG("%s: pipeline creation failed for program %u: %s", caller, programId,
			error ? error.localizedDescription.UTF8String : "unknown Metal pipeline error");
	}
	// Pipeline cache belongs to this thread-local context; no shared lock is needed.
	RenderPipelineCacheEntry cacheEntry;
	cacheEntry.pipeline = pipeline;
	cacheEntry.last_used = nextPipelineCacheUse();
	try {
		auto inserted = ctx.pipeline_cache.emplace(key, cacheEntry);
		if (!inserted.second) {
			inserted.first->second.last_used = cacheEntry.last_used;
			pipeline = inserted.first->second.pipeline;
		}
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("pipeline cache: metadata allocation failed; retaining the pipeline only for this draw");
	}
	const NSUInteger pipelineCacheLimit = gl4metalCacheEntryBudget(256, 24);
	if (ctx.pipeline_cache.size() > pipelineCacheLimit) {
		auto victim = ctx.pipeline_cache.begin();
		for (auto candidate = ctx.pipeline_cache.begin(); candidate != ctx.pipeline_cache.end(); ++candidate) {
			if (candidate->second.last_used < victim->second.last_used) victim = candidate;
		}
		if (victim != ctx.pipeline_cache.end()) ctx.pipeline_cache.erase(victim);
	}
	lastPipelineCache.key = key;
	lastPipelineCache.pipeline = pipeline;
	lastPipelineCache.valid = true;
	return pipeline;
}

// Resolve the range of vertex indices consumed by a draw. GLDrawRangeElements
// supplies the range directly; ordinary indexed draws scan the CPU-visible shared
// element store. Very large/unreadable index streams conservatively fall back to
// whole-buffer tracking rather than risking an under-reported hazard range.
static VertexIndexRange vertexIndexRangeForDraw(const DrawCall &dc, id<MTLBuffer> elementBuffer,
		NSUInteger indexSize, bool allowIndexCPUScan) {
	VertexIndexRange range;
	if (!dc.indexed) {
		if (dc.first < 0) return range;
		const uint64_t firstIndex = (uint64_t)dc.first;
		const uint64_t lastIndex = firstIndex + (uint64_t)dc.count - 1u;
		if (lastIndex < firstIndex) return range;
		range.minIndex = firstIndex;
		range.maxIndex = lastIndex;
		range.known = true;
		return range;
	}

	if (dc.hasRangeHint) {
		if (dc.rangeHintEnd < dc.rangeHintStart) return range;
		const int64_t minEffective = (int64_t)dc.rangeHintStart + (int64_t)dc.baseVertex;
		const int64_t maxEffective = (int64_t)dc.rangeHintEnd + (int64_t)dc.baseVertex;
		if (minEffective < 0 || maxEffective < minEffective) return range;
		range.minIndex = (uint64_t)minEffective;
		range.maxIndex = (uint64_t)maxEffective;
		range.known = true;
		return range;
	}

	// Keep release-path CPU inspection bounded on iPhone/iPad. Larger index streams
	// are conservatively treated as whole-buffer vertex hazards instead of scanning
	// several megabytes of shared memory on the render thread for every draw.
	constexpr GLsizei kMaximumIndexScanCount = 1 * 1024 * 1024;
	if (!allowIndexCPUScan || !elementBuffer || !elementBuffer.contents || indexSize == 0 || dc.count > kMaximumIndexScanCount ||
		(dc.indexType != GL_UNSIGNED_BYTE && dc.indexType != GL_UNSIGNED_SHORT && dc.indexType != GL_UNSIGNED_INT)) {
		return range;
	}
	const uint8_t *raw = (const uint8_t *)elementBuffer.contents + (NSUInteger)dc.indexOffset;
	const bool primitiveRestart = capOn(GL_PRIMITIVE_RESTART);
	const uint32_t restartIndex = dc.indexType == GL_UNSIGNED_BYTE
		? (ctx.primitive_restart_index & 0xFFu)
		: (dc.indexType == GL_UNSIGNED_SHORT ? (ctx.primitive_restart_index & 0xFFFFu) : ctx.primitive_restart_index);
	uint64_t minIndex = UINT64_MAX;
	uint64_t maxIndex = 0;
	for (GLsizei indexPosition = 0; indexPosition < dc.count; ++indexPosition) {
		uint32_t indexValue = 0;
		const uint8_t *entry = raw + (NSUInteger)indexPosition * indexSize;
		if (dc.indexType == GL_UNSIGNED_INT) {
			memcpy(&indexValue, entry, sizeof(uint32_t));
		} else if (dc.indexType == GL_UNSIGNED_SHORT) {
			uint16_t value = 0;
			memcpy(&value, entry, sizeof(value));
			indexValue = value;
		} else {
			indexValue = *entry;
		}
		if (primitiveRestart && indexValue == restartIndex) continue;
		const int64_t effectiveIndex = (int64_t)indexValue + (int64_t)dc.baseVertex;
		if (effectiveIndex < 0) return VertexIndexRange();
		const uint64_t unsignedIndex = (uint64_t)effectiveIndex;
		minIndex = std::min(minIndex, unsignedIndex);
		maxIndex = std::max(maxIndex, unsignedIndex);
	}
	range.known = true;
	if (minIndex == UINT64_MAX) {
		range.empty = true; // All indices were primitive-restart markers.
		return range;
	}
	range.minIndex = minIndex;
	range.maxIndex = maxIndex;
	return range;
}

static bool allocateTemporaryIndexBuffer(uint64_t indexCount, const char *caller,
	__strong id<MTLBuffer> &buffer, NSUInteger &bufferOffset, uint32_t **outIndices) {
	buffer = nil;
	bufferOffset = 0;
	if (outIndices) *outIndices = nullptr;
	if (!ctx.device || indexCount == 0 || indexCount > SIZE_MAX / sizeof(uint32_t) ||
		indexCount > (uint64_t)ctx.device.maxBufferLength / sizeof(uint32_t)) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("%s: converted index count exceeds Metal limits", caller);
		return false;
	}
	const NSUInteger byteLength = (NSUInteger)(indexCount * sizeof(uint32_t));
	void *destination = nullptr;
	if (!allocateDrawTransientBuffer(byteLength, alignof(uint32_t), 32 * 1024,
		buffer, bufferOffset, &destination) || !destination) {
		buffer = [ctx.device newBufferWithLength:byteLength options:kDrawTransientUploadBufferOptions];
		bufferOffset = 0;
		destination = buffer ? buffer.contents : nullptr;
		if (!buffer || !destination) {
			gl4metalSetError(GL_OUT_OF_MEMORY);
			GL4METAL_LOG("%s: could not reserve %llu bytes for converted indices", caller,
				(unsigned long long)byteLength);
			return false;
		}
	}
	if (outIndices) *outIndices = (uint32_t *)destination;
	return true;
}

static bool validateVertexFetchRanges(const DrawCall &dc, const char *caller,
		const std::vector<ActiveAttrib> &attribs, id<MTLBuffer> elementBuffer,
		NSUInteger indexSize, const VertexIndexRange *knownRange = nullptr) {
	// The draw path already computes a bounded index range for hazard tracking.
	// Validate it on release builds too; only the expensive fallback CPU scan
	// remains behind the diagnostics switch.
	if (!knownRange && !vertexFetchValidationEnabled()) return true;

	VertexIndexRange range;
	if (knownRange) {
		// The caller already attempted the bounded release-path range calculation.
		// If it could not prove a range, do not repeat an unbounded CPU index scan
		// in debug validation; the draw path will use whole-buffer hazard tracking.
		if (!knownRange->known) return true;
		range = *knownRange;
		if (range.empty) return true;
	} else if (!dc.indexed) {
		if (dc.first < 0) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("%s: negative first vertex %lld; draw skipped", caller, (long long)dc.first);
			return false;
		}
		const uint64_t first = (uint64_t)dc.first;
		const uint64_t last = first + (uint64_t)dc.count - 1;
		if (last < first) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("%s: vertex range overflows; draw skipped", caller);
			return false;
		}
		range.minIndex = first;
		range.maxIndex = last;
		range.known = true;
	} else {
		if (!elementBuffer || !elementBuffer.contents || indexSize == 0) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: cannot validate vertex range because the element buffer is not CPU-readable; draw skipped", caller);
			return false;
		}
		const uint8_t *raw = (const uint8_t *)elementBuffer.contents + (NSUInteger)dc.indexOffset;
		uint64_t minIndex = UINT64_MAX;
		uint64_t maxIndex = 0;
		for (GLsizei i = 0; i < dc.count; ++i) {
			uint32_t index = 0;
			const uint8_t *entry = raw + (NSUInteger)i * indexSize;
			if (dc.indexType == GL_UNSIGNED_INT) {
				memcpy(&index, entry, sizeof(uint32_t));
			} else if (dc.indexType == GL_UNSIGNED_SHORT) {
				uint16_t value = 0;
				memcpy(&value, entry, sizeof(value));
				index = value;
			} else {
				index = *entry;
			}
			if (capOn(GL_PRIMITIVE_RESTART) && index == (dc.indexType == GL_UNSIGNED_BYTE ? (ctx.primitive_restart_index & 0xFFu) :
				(dc.indexType == GL_UNSIGNED_SHORT ? (ctx.primitive_restart_index & 0xFFFFu) : ctx.primitive_restart_index))) {
				continue;
			}
			const int64_t effective = (int64_t)index + (int64_t)dc.baseVertex;
			if (effective < 0) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: index %u plus baseVertex %d is negative; draw skipped", caller, index, dc.baseVertex);
				return false;
			}
			const uint64_t adjusted = (uint64_t)effective;
			minIndex = std::min(minIndex, adjusted);
			maxIndex = std::max(maxIndex, adjusted);
		}
		if (minIndex == UINT64_MAX) return true;
		range.minIndex = minIndex;
		range.maxIndex = maxIndex;
		range.known = true;
	}

	for (const ActiveAttrib &aa : attribs) {
		if (aa.constant || !aa.buffer) continue;
		uint64_t elementIndex = range.maxIndex;
		if (aa.divisor != 0) {
			// baseInstance is already represented in aa.offset; Metal's instance_id
			// starts at zero so only the per-draw instance span remains here.
			elementIndex = ((uint64_t)dc.instances - 1u) / (uint64_t)aa.divisor;
		}
		const NSUInteger visibleLength = aa.source_buffer_length;
		if (aa.elementBytes == 0 || aa.offset > visibleLength ||
			(aa.stride == 0 && aa.offset > visibleLength - std::min(visibleLength, aa.elementBytes))) {
			GL4METAL_LOG("%s: invalid vertex binding for '%s' (offset=%lu stride=%lu element=%lu length=%lu); draw skipped",
				caller, aa.pa ? aa.pa->name.c_str() : "?", (unsigned long)aa.offset,
				(unsigned long)aa.stride, (unsigned long)aa.elementBytes, (unsigned long)visibleLength);
			gl4metalSetError(GL_INVALID_OPERATION);
			return false;
		}
		const uint64_t length = (uint64_t)visibleLength;
		const uint64_t offset = (uint64_t)aa.offset;
		const uint64_t stride = (uint64_t)aa.stride;
		const uint64_t bytes = (uint64_t)aa.elementBytes;
		if (bytes > UINT64_MAX - offset ||
			(aa.stride == 0 ? offset + bytes > length :
			 (elementIndex > (UINT64_MAX - offset - bytes) / stride || offset + elementIndex * stride + bytes > length))) {
			GL4METAL_LOG("%s: vertex fetch out of range: program=%u attribute='%s' index=%llu offset=%llu stride=%llu element=%llu buffer=%llu; draw skipped",
				caller, ctx.current_program, aa.pa ? aa.pa->name.c_str() : "?",
				(unsigned long long)elementIndex, (unsigned long long)offset,
				(unsigned long long)stride, (unsigned long long)bytes, (unsigned long long)length);
			gl4metalSetError(GL_INVALID_OPERATION);
			return false;
		}
	}
	return true;
}

void executeDraw(const DrawCall &dc, const char *caller) {
	if (!dc.mesh_dispatch && (dc.count < 0 || dc.instances < 0)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: negative count (%d) or instance count (%d)", caller, dc.count, dc.instances);
		return;
	}
	if (!dc.mesh_dispatch && (dc.count == 0 || dc.instances == 0)) return;
	if (dc.mesh_dispatch && !dc.mesh_indirect &&
		(!dc.mesh_groups_x || !dc.mesh_groups_y || !dc.mesh_groups_z)) return;
	if (ctx.conditional_render_active && !ctx.conditional_render_should_draw) return;
	if (capOn(GL_RASTERIZER_DISCARD)) return;
	if (!dc.mesh_dispatch && !dc.indexed && dc.first < 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: negative first vertex %lld (GL_INVALID_VALUE)", caller, (long long)dc.first);
		return;
	}

	auto pit = ctx.program_objects.find(ctx.current_program);
	if (ctx.current_program == 0 || pit == ctx.program_objects.end() || !pit->second.has_executable) {
		static bool warned = false;
		if (!warned) {
			warned = true;
			GL4METAL_LOG("%s: no executable program in use, draw skipped (reported once)", caller);
		}
		return;
	}
	ProgramObject &p = pit->second;
	if (p.is_compute || (dc.mesh_dispatch != p.is_mesh)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: draw command does not match the linked program execution model (mesh=%d programMesh=%d compute=%d)",
			caller, dc.mesh_dispatch ? 1 : 0, p.is_mesh ? 1 : 0, p.is_compute ? 1 : 0);
		return;
	}
	if (dc.mesh_dispatch && (!gl4metalSupportsMeshShaders() || !p.mesh_function)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: mesh shaders are not supported by this Metal device", caller);
		return;
	}

	MTLPrimitiveType prim = MTLPrimitiveTypeTriangle;
	bool fan = false;
	bool triangles = true;
	if (!dc.mesh_dispatch) switch (dc.mode) {
		case GL_POINTS:         prim = MTLPrimitiveTypePoint; triangles = false; break;
		case GL_LINES:          prim = MTLPrimitiveTypeLine; triangles = false; break;
		case GL_LINE_STRIP:     prim = MTLPrimitiveTypeLineStrip; triangles = false; break;
		case GL_TRIANGLES:      prim = MTLPrimitiveTypeTriangle; break;
		case GL_TRIANGLE_STRIP: prim = MTLPrimitiveTypeTriangleStrip; break;
		case GL_TRIANGLE_FAN:   prim = MTLPrimitiveTypeTriangle; fan = true; break; // Metal has no fans: re-indexed below
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("%s: unsupported primitive mode 0x%X", caller, dc.mode);
			return;
	}
	// A triangle fan with fewer than three vertices produces no primitives. Return before
	// expanding (count - 2), which is unsigned and would otherwise underflow.
	if (fan && dc.count < 3) return;

	const bool primitiveRestart = capOn(GL_PRIMITIVE_RESTART);
	bool elementBufferPreparedForCPURead = false;
	VertexIndexRange repackVertexRange;
	bool needsCPUVertexConversion = false;
	const bool requiresCPUIndexConversion = dc.indexed &&
		(dc.indexType == GL_UNSIGNED_BYTE || primitiveRestart || fan);
	if (requiresCPUIndexConversion) {
		auto earlyVaoIt = ctx.vao_objects.find(ctx.current_vao);
		if (earlyVaoIt != ctx.vao_objects.end()) {
			const VertexArray &earlyVao = earlyVaoIt->second;
			const GLuint earlyElementBufferName = earlyVao.element_array_buffer_id;
			const bool earlyElementBufferMayBeGPUWritten = !earlyVao.retains_deleted_element_buffer &&
				earlyElementBufferName != 0 &&
				ctx.buffer_may_be_gpu_written.find(earlyElementBufferName) != ctx.buffer_may_be_gpu_written.end();
			if (earlyElementBufferMayBeGPUWritten) {
				// Conversion must inspect the EBO on the CPU. Wait before acquiring or
				// configuring the render encoder, since waiting may submit/end its current pass.
				waitForBufferGPUUse(earlyElementBufferName);
				elementBufferPreparedForCPURead = true;
			}
		}
	}

	// Repacking and integer signedness conversion read vertex bytes on the CPU.
	// If a prior compute/draw operation may have written one of these buffers,
	// complete that GPU use before reading shared Metal storage. This must happen
	// before beginRenderPass because waiting may submit the current command buffer.
	if (!dc.mesh_dispatch) {
		auto earlyVaoIt = ctx.vao_objects.find(ctx.current_vao);
		if (earlyVaoIt != ctx.vao_objects.end()) {
			const VertexArray &earlyVao = earlyVaoIt->second;
			std::array<GLuint, 16> preparedVertexBuffers{};
			size_t preparedCount = 0;
			for (const ProgramAttrib &programAttrib : p.attribs) {
				if (programAttrib.gl_index < 0 || programAttrib.gl_index >= 16) continue;
				const VertexAttrib &vertexAttrib = earlyVao.attribs[programAttrib.gl_index];
				if (!vertexAttrib.enabled || vertexAttrib.binding_index >= 16) continue;
				const VertexBufferBinding &vertexBinding = earlyVao.vertex_bindings[vertexAttrib.binding_index];
				if (vertexBinding.retains_deleted_buffer || vertexBinding.buffer == 0 ||
					vertexBinding.offset < 0 || vertexBinding.stride < 0 ||
					(uint64_t)vertexBinding.offset > (uint64_t)NSUIntegerMax - vertexAttrib.relative_offset) continue;
				const NSUInteger attributeOffset = (NSUInteger)vertexBinding.offset + (NSUInteger)vertexAttrib.relative_offset;
				const bool needsStrideConversion = vertexBinding.stride > 0 &&
					((((NSUInteger)vertexBinding.stride & 3u) != 0) || ((attributeOffset & 3u) != 0));
				bool needsSignednessConversion = false;
				if (programAttrib.is_integer && vertexAttrib.integer) {
					bool sourceUnsigned = false;
					NSUInteger sourceComponentSize = 0;
					if (integerVertexTypeInfo(vertexAttrib.type, sourceUnsigned, sourceComponentSize) &&
						sourceUnsigned != programAttrib.is_unsigned) {
						needsSignednessConversion = true;
					}
				}
				if (!needsStrideConversion && !needsSignednessConversion) continue;
				needsCPUVertexConversion = true;
				if (ctx.buffer_may_be_gpu_written.find(vertexBinding.buffer) == ctx.buffer_may_be_gpu_written.end()) continue;
				bool alreadyPrepared = false;
				for (size_t preparedIndex = 0; preparedIndex < preparedCount; ++preparedIndex) {
					if (preparedVertexBuffers[preparedIndex] == vertexBinding.buffer) {
						alreadyPrepared = true;
						break;
					}
				}
				if (alreadyPrepared) continue;
				waitForBufferGPUUse(vertexBinding.buffer);
				if (preparedCount < preparedVertexBuffers.size())
					preparedVertexBuffers[preparedCount++] = vertexBinding.buffer;
			}

			// Bound the repack to the highest vertex/instance record this draw can
			// fetch. If an indexed draw has no range hint, inspect its CPU-visible
			// index stream only when a conversion is actually needed.
			if (!dc.indexed) {
				repackVertexRange = vertexIndexRangeForDraw(dc, nil, 0, true);
			} else if (dc.hasRangeHint) {
				repackVertexRange = vertexIndexRangeForDraw(dc, nil, 0, false);
			} else if (needsCPUVertexConversion && !earlyVao.retains_deleted_element_buffer) {
				const GLuint elementBufferName = earlyVao.element_array_buffer_id;
				__unsafe_unretained id<MTLBuffer> elementBufferRef = nil;
				const NSUInteger indexSize = dc.indexType == GL_UNSIGNED_INT ? 4u :
					(dc.indexType == GL_UNSIGNED_SHORT ? 2u : (dc.indexType == GL_UNSIGNED_BYTE ? 1u : 0u));
				if (indexSize != 0 && metalBufferForElementArray(earlyVao, elementBufferRef) && elementBufferRef &&
					dc.indexOffset >= 0) {
					const NSUInteger elementLength = logicalLengthForElementArray(earlyVao);
					const NSUInteger elementOffset = (NSUInteger)dc.indexOffset;
					const bool rangeFits = elementOffset <= elementLength &&
						(NSUInteger)dc.count <= (elementLength - elementOffset) / indexSize &&
						(elementOffset % indexSize) == 0;
					if (rangeFits) {
						const bool elementMayBeGPUWritten = !earlyVao.retains_deleted_element_buffer &&
							elementBufferName != 0 &&
							ctx.buffer_may_be_gpu_written.find(elementBufferName) != ctx.buffer_may_be_gpu_written.end();
						if (elementMayBeGPUWritten && !elementBufferPreparedForCPURead) {
							waitForBufferGPUUse(elementBufferName);
							elementBufferPreparedForCPURead = true;
						}
						const bool canReadIndices = !elementMayBeGPUWritten || elementBufferPreparedForCPURead;
						if (canReadIndices)
							repackVertexRange = vertexIndexRangeForDraw(dc, elementBufferRef, indexSize, true);
					}
				}
			}
		}
	}

	// Avoid a function call for the common same-FBO draw, but resolve a pending
	// framebuffer bind before using an encoder created for a different GL FBO.
	id<MTLRenderCommandEncoder> enc = ctx.currentEncoder;
	if (!enc || ctx.pass_draw_fbo != ctx.draw_fbo) enc = beginRenderPass(0);
	if (!enc) {
		return;
	}

	// Vertex attributes of the current VAO, for the attributes this program reads.
	VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	// Reuse the active-attribute vector on the render thread; its capacity is stable for
	// a linked program and avoids one heap allocation per GL draw call.
	static thread_local std::vector<ActiveAttrib> attribScratch;
	std::vector<ActiveAttrib> &attribs = attribScratch;
	attribs.clear();
	if (attribs.capacity() < p.attribs.size()) attribs.reserve(p.attribs.size());
	if (!dc.mesh_dispatch) for (const ProgramAttrib &pa : p.attribs) {
		if (pa.gl_index < 0 || pa.gl_index >= 16) continue;
		const VertexAttrib &va = vao.attribs[pa.gl_index];
		ActiveAttrib aa;
		aa.pa = &pa;
		if (va.enabled) {
			if (va.binding_index >= 16) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: attribute '%s' references invalid vertex binding %u", caller, pa.name.c_str(), va.binding_index);
				return;
			}
			const VertexBufferBinding &vertexBinding = vao.vertex_bindings[va.binding_index];
			if (vertexBinding.buffer == 0 && !vertexBinding.retains_deleted_buffer) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: enabled attribute '%s' has no buffer attached to VAO %u binding %u; draw skipped",
					caller, pa.name.c_str(), ctx.current_vao, va.binding_index);
				return;
			}
			if (vertexBinding.offset < 0 || (uint64_t)vertexBinding.offset > (uint64_t)NSUIntegerMax - va.relative_offset) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: invalid vertex binding offset/relative offset for '%s'", caller, pa.name.c_str());
				return;
			}
			// The VAO binding offset is a GpuBufferSlice base; the attribute's
			// relative offset is added only when constructing the Metal fetch address.
			__unsafe_unretained id<MTLBuffer> attributeBufferRef = nil;
			if (!metalBufferForVertexBinding(vertexBinding, attributeBufferRef)) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: enabled attribute '%s' references VBO %u without retained Metal storage; draw skipped",
					caller, pa.name.c_str(), vertexBinding.buffer);
				return;
			}
			NSUInteger tight = 0;
			MTLVertexFormat format = vertexFormatFor(va, tight);
			if (format == MTLVertexFormatInvalid) {
				GL4METAL_LOG("%s: attribute '%s' has an unsupported type 0x%X/size %d", caller, pa.name.c_str(), va.type, va.size);
				return;
			}
			aa.constant = false;
			aa.constant_step = vertexBinding.stride == 0;
			aa.format = format;
			aa.buffer = attributeBufferRef;
			aa.source_buffer = vertexBinding.retains_deleted_buffer ? 0 : vertexBinding.buffer;
			aa.source_buffer_length = logicalLengthForVertexBinding(vertexBinding);
			aa.offset = (NSUInteger)vertexBinding.offset + (NSUInteger)va.relative_offset;
			aa.stride = (NSUInteger)vertexBinding.stride;
			aa.elementBytes = tight;
			aa.divisor = vertexBinding.divisor;

			if (pa.is_integer && va.integer) {
				bool sourceUnsigned = false;
				NSUInteger sourceComponentSize = 0;
				const bool hasIntegerStorageType = integerVertexTypeInfo(va.type, sourceUnsigned, sourceComponentSize);
				(void)sourceComponentSize;
				if (hasIntegerStorageType && sourceUnsigned != pa.is_unsigned) {
					NSUInteger convertedStride = 0;
					__strong id<MTLBuffer> converted = nil;
					if (!makeSignednessConvertedVertexBuffer(vertexBinding.buffer, va, vertexBinding, attributeBufferRef, convertedStride, converted)) {
						GL4METAL_LOG("%s: cannot convert integer vertex attribute '%s' from GL type 0x%X for the shader's %s input", caller, pa.name.c_str(), va.type, pa.is_unsigned ? "unsigned" : "signed");
						return;
					}
					static const MTLVertexFormat signedFormats[5] = { MTLVertexFormatInvalid, MTLVertexFormatInt, MTLVertexFormatInt2, MTLVertexFormatInt3, MTLVertexFormatInt4 };
					static const MTLVertexFormat unsignedFormats[5] = { MTLVertexFormatInvalid, MTLVertexFormatUInt, MTLVertexFormatUInt2, MTLVertexFormatUInt3, MTLVertexFormatUInt4 };
					aa.format = pa.is_unsigned ? unsignedFormats[va.size] : signedFormats[va.size];
					aa.buffer = converted;
					aa.source_buffer = 0;
					aa.source_buffer_length = converted.length;
					aa.offset = 0;
					aa.stride = aa.constant_step ? 0 : convertedStride;
					aa.elementBytes = (NSUInteger)va.size * sizeof(uint32_t);
				}
			}
			if (!aa.constant_step && aa.stride != 0 &&
				(((NSUInteger)aa.stride & 3u) != 0 || (aa.offset & 3u) != 0)) {
				NSUInteger requestedRecords = 0;
				if (aa.divisor != 0) {
					const uint64_t lastInstanceRecord = (uint64_t)dc.baseInstance +
						((uint64_t)dc.instances - 1u) / (uint64_t)aa.divisor;
					if (lastInstanceRecord < (uint64_t)NSUIntegerMax)
						requestedRecords = (NSUInteger)lastInstanceRecord + 1u;
				} else if (repackVertexRange.known) {
					if (repackVertexRange.empty) {
						requestedRecords = 1u;
					} else if (repackVertexRange.maxIndex < (uint64_t)NSUIntegerMax) {
						requestedRecords = (NSUInteger)repackVertexRange.maxIndex + 1u;
					}
				}
				NSUInteger repackedStride = 0;
				NSUInteger repackedOffset = 0;
				NSUInteger repackedLength = 0;
				__strong id<MTLBuffer> repacked = nil;
				if (!makeStrideConvertedVertexBuffer(vertexBinding.buffer, va, vertexBinding,
						aa.elementBytes, aa.source_buffer_length, requestedRecords, aa.buffer, repackedStride,
						repackedOffset, repackedLength, repacked)) {
					GL4METAL_LOG("%s: cannot repack vertex attribute '%s' for Metal's 4-byte stride requirement (type=0x%X size=%d stride=%lu offset=%lu)",
						caller, pa.name.c_str(), va.type, va.size, (unsigned long)aa.stride, (unsigned long)aa.offset);
					return;
				}
				aa.buffer = repacked;
				aa.source_buffer = 0;
				aa.source_buffer_length = repackedLength;
				aa.offset = repackedOffset;
				aa.stride = repackedStride;
			}
			// GL baseInstance biases instanced attributes but leaves gl_InstanceID unchanged.
			// Apply the byte bias here and pass baseInstance=0 to Metal.
			if (aa.divisor != 0 && aa.stride != 0 && dc.baseInstance != 0) {
				const uint64_t stride64 = (uint64_t)aa.stride;
				if (stride64 != 0 && (uint64_t)dc.baseInstance > UINT64_MAX / stride64) {
					gl4metalSetError(GL_INVALID_OPERATION);
					GL4METAL_LOG("%s: baseInstance multiplication overflows the vertex-buffer byte offset for '%s'", caller, pa.name.c_str());
					return;
				}
				const uint64_t instanceByteBias = (uint64_t)dc.baseInstance * stride64;
				if (instanceByteBias > (uint64_t)NSUIntegerMax - (uint64_t)aa.offset) {
					gl4metalSetError(GL_INVALID_OPERATION);
					GL4METAL_LOG("%s: baseInstance overflows the vertex-buffer byte offset for '%s'", caller, pa.name.c_str());
					return;
				}
				aa.offset += (NSUInteger)instanceByteBias;
			}
		} else {
			aa.constant = true;
			aa.format = pa.is_integer ? (pa.is_unsigned ? MTLVertexFormatUInt4 : MTLVertexFormatInt4) : MTLVertexFormatFloat4;
		}
		attribs.push_back(aa);
	}

	if (vertexBindingTraceEnabled()) {
		for (const ActiveAttrib &aa : attribs) {
			if (aa.constant || !aa.pa) continue;
			const GLuint attrib_index = (GLuint)aa.pa->gl_index;
			const VertexAttrib &va = vao.attribs[attrib_index];
			const VertexBufferBinding &binding = vao.vertex_bindings[va.binding_index];
			GL4METAL_LOG("[VertexBinding] %s attrib=%u name=%s vao=%u bind=%u buf=%u bindingOffset=%lld relativeOffset=%u fetchOffset=%lu stride=%lu divisor=%u baseInstance=%u instances=%d elementBytes=%lu",
				caller, attrib_index, aa.pa->name.c_str(), ctx.current_vao, va.binding_index, binding.buffer,
				(long long)binding.offset, va.relative_offset, (unsigned long)aa.offset,
				(unsigned long)aa.stride, aa.divisor, dc.baseInstance, dc.instances,
				(unsigned long)aa.elementBytes);
		}
	}

	// pipelineFor pins successful PSOs in the context cache and its per-thread
	// last-entry cache. This draw only borrows the cached object.
	__unsafe_unretained id<MTLRenderPipelineState> pipelineRef = pipelineFor(ctx.current_program, p, attribs, caller);
	if (!pipelineRef) {
		return;
	}

	// Resolve active sampler/attachment aliases before setting any render state. The
	// snapshot helper may end and recreate the encoder, so it must run before pipeline,
	// vertex, uniform, or sampler bindings are recorded on the current encoder.
	static thread_local std::unordered_map<GLuint, id<MTLTexture>> feedbackSnapshots;
	feedbackSnapshots.clear();
	struct FeedbackSnapshotMapReset {
		std::unordered_map<GLuint, id<MTLTexture>> &snapshots;
		~FeedbackSnapshotMapReset() { snapshots.clear(); }
	} feedbackSnapshotMapReset{feedbackSnapshots};
	if (!prepareFeedbackSnapshots(p, caller, enc, feedbackSnapshots)) {
		return;
	}
	DrawEncoderStateCache &encoderCache = drawEncoderStateFor(enc);

	// Fixed-function state.
	MTLCullMode cull = MTLCullModeNone;
	if (capOn(GL_CULL_FACE) && triangles) {
		if (ctx.cull_face_mode == GL_FRONT_AND_BACK) {
			return; // every triangle is culled
		}
		cull = ctx.cull_face_mode == GL_FRONT ? MTLCullModeFront : MTLCullModeBack;
	}
	// Texture targets are drawn Y-flipped, which reverses the winding as seen by Metal.
	bool ccw = (ctx.front_face == GL_CCW) != ctx.pass_flipped;

	// Per-draw NSString formatting and autorelease traffic are disabled in normal builds.
	// The label remains available as an opt-in diagnostic when investigating GPU faults.
	if (drawLabelingEnabled()) {
		static std::atomic<uint64_t> drawSequence{0};
		const uint64_t sequence = drawSequence.fetch_add(1, std::memory_order_relaxed) + 1;
		NSString *drawLabel = [NSString stringWithFormat:
			@"GL4Metal last-draw#%llu %s program=%u FBO=%u mode=0x%X indexed=%d count=%d instances=%d first=%lld baseVertex=%d baseInstance=%u indexType=0x%X indexOffset=%lld",
			(unsigned long long)sequence, caller, ctx.current_program, ctx.draw_fbo, dc.mode,
			dc.indexed ? 1 : 0, dc.count, dc.instances, (long long)dc.first, dc.baseVertex, dc.baseInstance, dc.indexType, (long long)dc.indexOffset];
		if (ctx.currentCommandBuffer) ctx.currentCommandBuffer.label = drawLabel;
		enc.label = drawLabel;
	}
	// Both choices are owned by MTLContext for the whole GL call.
	__unsafe_unretained id<MTLDepthStencilState> activeDepthStateRef =
		((ctx.pass_depth_format != MTLPixelFormatInvalid || ctx.pass_stencil_format != MTLPixelFormatInvalid)
			? ctx.depthStencilState : ctx.no_depth_state);
	if (!activeDepthStateRef) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("%s: no valid Metal depth-stencil state; draw skipped", caller);
		return;
	}
	if (!encoderCache.pipelineValid || encoderCache.pipeline != pipelineRef) {
		[enc setRenderPipelineState:pipelineRef];
		encoderCache.pipeline = pipelineRef;
		encoderCache.pipelineValid = true;
	}
	if (p.uses_gl_frag_coord && !ctx.fragcoord_params_bound) {
		struct alignas(8) FragmentCoordFixupParams {
			uint32_t target_height;
			uint32_t flip_y;
		};
		static_assert(sizeof(FragmentCoordFixupParams) == 8, "MSL fragment-coordinate parameter layout changed");
		if (ctx.render_target_height == 0 || ctx.render_target_height > (NSUInteger)UINT32_MAX) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: invalid render-target height for gl_FragCoord conversion (%llu); draw skipped",
				caller, (unsigned long long)ctx.render_target_height);
			return;
		}
		FragmentCoordFixupParams fragCoordParams = {
			(uint32_t)ctx.render_target_height,
			ctx.pass_flipped ? 0u : 1u
		};
		[enc setFragmentBytes:&fragCoordParams length:sizeof(fragCoordParams) atIndex:GL4METAL_FRAGCOORD_BUFFER_INDEX];
		ctx.fragcoord_params_bound = true;
	}
	if (!encoderCache.depthStateValid || encoderCache.depthState != activeDepthStateRef) {
		[enc setDepthStencilState:activeDepthStateRef];
		encoderCache.depthState = activeDepthStateRef;
		encoderCache.depthStateValid = true;
	}
	const uint32_t stencilFrontReference = (uint32_t)ctx.stencil_front.ref;
	const uint32_t stencilBackReference = (uint32_t)ctx.stencil_back.ref;
	if (!encoderCache.stencilReferenceValid ||
		encoderCache.stencilFrontReference != stencilFrontReference ||
		encoderCache.stencilBackReference != stencilBackReference) {
		[enc setStencilFrontReferenceValue:stencilFrontReference backReferenceValue:stencilBackReference];
		encoderCache.stencilFrontReference = stencilFrontReference;
		encoderCache.stencilBackReference = stencilBackReference;
		encoderCache.stencilReferenceValid = true;
	}
	const MTLWinding activeWinding = ccw ? MTLWindingCounterClockwise : MTLWindingClockwise;
	if (!encoderCache.windingValid || encoderCache.winding != activeWinding) {
		[enc setFrontFacingWinding:activeWinding];
		encoderCache.winding = activeWinding;
		encoderCache.windingValid = true;
	}
	if (!encoderCache.cullValid || encoderCache.cull != cull) {
		[enc setCullMode:cull];
		encoderCache.cull = cull;
		encoderCache.cullValid = true;
	}
	const MTLTriangleFillMode activeFillMode = ctx.polygon_mode == GL_LINE ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
	if (!encoderCache.fillValid || encoderCache.fill != activeFillMode) {
		[enc setTriangleFillMode:activeFillMode];
		encoderCache.fill = activeFillMode;
		encoderCache.fillValid = true;
	}
	const float activeDepthBiasUnits = capOn(GL_POLYGON_OFFSET_FILL) ? ctx.polygon_offset_units : 0.0f;
	const float activeDepthBiasSlope = capOn(GL_POLYGON_OFFSET_FILL) ? ctx.polygon_offset_factor : 0.0f;
	if (!encoderCache.depthBiasValid || encoderCache.depthBiasUnits != activeDepthBiasUnits ||
		encoderCache.depthBiasSlope != activeDepthBiasSlope) {
		[enc setDepthBias:activeDepthBiasUnits slopeScale:activeDepthBiasSlope clamp:0.0f];
		encoderCache.depthBiasUnits = activeDepthBiasUnits;
		encoderCache.depthBiasSlope = activeDepthBiasSlope;
		encoderCache.depthBiasValid = true;
	}
	const MTLDepthClipMode activeDepthClipMode = capOn(GL_DEPTH_CLAMP)
		? MTLDepthClipModeClamp : MTLDepthClipModeClip;
	if (!encoderCache.depthClipModeValid || encoderCache.depthClipMode != activeDepthClipMode) {
		[enc setDepthClipMode:activeDepthClipMode];
		encoderCache.depthClipMode = activeDepthClipMode;
		encoderCache.depthClipModeValid = true;
	}
	if (!encoderCache.blendColorValid || memcmp(encoderCache.blendColor, ctx.blend_color, sizeof(encoderCache.blendColor)) != 0) {
		[enc setBlendColorRed:ctx.blend_color[0] green:ctx.blend_color[1] blue:ctx.blend_color[2] alpha:ctx.blend_color[3]];
		memcpy(encoderCache.blendColor, ctx.blend_color, sizeof(encoderCache.blendColor));
		encoderCache.blendColorValid = true;
	}

	// Traditional vertex buffers are absent for EXT mesh programs; task/object and
	// mesh inputs are bound in their dedicated Metal namespaces below.
	if (!dc.mesh_dispatch) for (const ActiveAttrib &aa : attribs) {
		if (aa.constant) {
			uint8_t value[16]; // glVertexAttrib*: the attribute's current value
			genericAttribValue((GLuint)aa.pa->gl_index, aa.pa->is_integer, value);
			bindVertexConstantCached(encoderCache, enc, value, aa.slot);
		} else {
			bindVertexBufferCached(encoderCache, enc, aa.buffer, aa.offset, aa.slot);
		}
	}

	// Record vertex/index byte ranges separately from whole-buffer UBO/SSBO uses.
	// This is the key to avoiding a 32-256 MiB COW snapshot when Minecraft updates
	// one chunk slice that does not overlap the vertex/index bytes already in flight.
	auto markActiveDrawBuffers = [&](const VertexIndexRange &trackedVertexRange,
			GLuint elementBuffer, NSUInteger elementOffset, NSUInteger elementLength, bool elementGPURead) {
		for (const ActiveAttrib &aa : attribs) {
			if (aa.constant || !aa.pa || aa.source_buffer == 0) continue;
			if (!trackedVertexRange.known) {
				markBufferUsedConservatively(aa.source_buffer);
				continue;
			}
			if (trackedVertexRange.empty) continue;
			const uint64_t firstElement = aa.divisor == 0 ? trackedVertexRange.minIndex : 0u;
			const uint64_t lastElement = aa.divisor == 0
				? trackedVertexRange.maxIndex
				: ((uint64_t)dc.instances - 1u) / (uint64_t)aa.divisor;
			const uint64_t byteOffset = (uint64_t)aa.offset;
			const uint64_t strideBytes = (uint64_t)aa.stride;
			const uint64_t elementBytes = (uint64_t)aa.elementBytes;
			if (elementBytes == 0) { markBufferUsedConservatively(aa.source_buffer); continue; }
			if (strideBytes == 0) {
				if (elementBytes > UINT64_MAX - byteOffset) { markBufferUsedConservatively(aa.source_buffer); continue; }
				const uint64_t rangeEnd = byteOffset + elementBytes;
				if (rangeEnd > aa.source_buffer_length) markBufferUsedConservatively(aa.source_buffer);
				else markBufferRangeUsed(aa.source_buffer, (NSUInteger)byteOffset, (NSUInteger)elementBytes);
				continue;
			}
			if (firstElement > (UINT64_MAX - byteOffset) / strideBytes ||
				lastElement > (UINT64_MAX - byteOffset) / strideBytes) {
				markBufferUsedConservatively(aa.source_buffer);
				continue;
			}
			const uint64_t rangeBegin = byteOffset + firstElement * strideBytes;
			const uint64_t lastElementOffset = byteOffset + lastElement * strideBytes;
			if (elementBytes > UINT64_MAX - lastElementOffset) {
				markBufferUsedConservatively(aa.source_buffer);
				continue;
			}
			const uint64_t rangeEnd = lastElementOffset + elementBytes;
			if (rangeEnd > aa.source_buffer_length || rangeEnd <= rangeBegin ||
				rangeBegin > (uint64_t)std::numeric_limits<NSUInteger>::max() ||
				rangeEnd - rangeBegin > (uint64_t)std::numeric_limits<NSUInteger>::max()) {
				// Invalid/unsupported fetch calculations are never allowed to weaken
				// synchronization; keep the previous whole-object behavior.
				markBufferUsedConservatively(aa.source_buffer);
				continue;
			}
			markBufferRangeUsed(aa.source_buffer, (NSUInteger)rangeBegin, (NSUInteger)(rangeEnd - rangeBegin));
		}

		std::array<GLuint, 128> wholeBufferNames{}; // UBOs + SSBOs; access ranges are not always statically known.
		size_t wholeBufferCount = 0;
		auto appendWholeUnique = [&](GLuint drawBufferName) {
			if (drawBufferName == 0) return;
			for (size_t index = 0; index < wholeBufferCount; ++index) {
				if (wholeBufferNames[index] == drawBufferName) return;
			}
			if (wholeBufferCount < wholeBufferNames.size()) wholeBufferNames[wholeBufferCount++] = drawBufferName;
		};
		for (const ProgramBlock &block : p.blocks) {
			if (block.info.stage[0].present || block.info.stage[1].present ||
				block.info.stage[3].present || block.info.stage[4].present) {
				appendWholeUnique(ctx.uniform_buffer_bindings[block.binding_point].buffer);
			}
		}
		for (const TranslatedStorageBuffer &storageInfo : p.storage_buffers) {
			if (storageInfo.stage[0].present || storageInfo.stage[1].present ||
				storageInfo.stage[3].present || storageInfo.stage[4].present) {
				const GLuint storageBufferName = ctx.shader_storage_buffer_bindings[storageInfo.binding].buffer;
				appendWholeUnique(storageBufferName);
				markBufferMayBeGPUWritten(storageBufferName);
			}
		}
		markBuffersUsed(wholeBufferNames.data(), wholeBufferCount);
		if (elementGPURead && elementBuffer != 0 && elementLength != 0)
			markBufferRangeUsed(elementBuffer, elementOffset, elementLength);
	};

	// Default uniform block, one CPU copy per stage (see glUniform*).
	for (int s = 0; s < 2; s++) {
		const std::vector<uint8_t> &data = p.uniform_data[s];
		if (data.empty()) {
			continue;
		}
		if (data.size() <= 4096) { // setBytes limit
			if (s == 0) {
				bindVertexDefaultBytesCached(encoderCache, enc, ctx.current_program, p.uniform_data_revision[s], data.data(), (NSUInteger)data.size());
			} else {
				bindFragmentDefaultBytesCached(encoderCache, enc, ctx.current_program, p.uniform_data_revision[s], data.data(), (NSUInteger)data.size());
			}
		} else {
			if (data.size() > ctx.device.maxBufferLength) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("%s: default uniform block (%lu bytes) exceeds Metal maxBufferLength; draw skipped", caller, (unsigned long)data.size());
				return;
			}
			id<MTLBuffer> buffer = nil;
			NSUInteger offset = 0;
			if (!programUniformBufferForStage(p, (NSUInteger)s, buffer, offset)) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("%s: failed to allocate %lu-byte immutable default-uniform snapshot for stage %d; draw skipped", caller, (unsigned long)data.size(), s);
				return;
			}
			if (s == 0) {
				bindVertexBufferCached(encoderCache, enc, buffer, offset, GL4METAL_UNIFORM_BUFFER_INDEX);
			} else {
				bindFragmentBufferCached(encoderCache, enc, buffer, offset, GL4METAL_UNIFORM_BUFFER_INDEX);
			}
		}
	}

	// Object/task and mesh default uniform blocks use their own Metal resource namespaces.
	for (NSUInteger stage = 3; stage <= 4; ++stage) {
		const std::vector<uint8_t> &data = p.uniform_data[stage];
		if (data.empty()) continue;
		if (data.size() <= 4096) {
			if (stage == 3) [enc setObjectBytes:data.data() length:(NSUInteger)data.size() atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
			else [enc setMeshBytes:data.data() length:(NSUInteger)data.size() atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
		} else {
			id<MTLBuffer> buffer = nil;
			NSUInteger offset = 0;
			if (!programUniformBufferForStage(p, stage, buffer, offset)) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("%s: failed to allocate %lu-byte default uniform snapshot for mesh stage %lu",
					caller, (unsigned long)data.size(), (unsigned long)stage);
				return;
			}
			if (stage == 3) [enc setObjectBuffer:buffer offset:offset atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
			else [enc setMeshBuffer:buffer offset:offset atIndex:GL4METAL_UNIFORM_BUFFER_INDEX];
		}
	}

	// SSBOs and named UBOs share the Metal buffer namespace. The translator
	// reserves vertex slots 0...15 for attributes, fragment slot 15 for gl_FragCoord,
	// slot 29 for SPIRV-Cross OpArrayLength, and slot 30 for loose uniforms.
	std::array<uint32_t, GL4METAL_BUFFER_SIZE_BUFFER_INDEX + 1> vertexBufferSizes{};
	std::array<uint32_t, GL4METAL_BUFFER_SIZE_BUFFER_INDEX + 1> fragmentBufferSizes{};
	std::array<uint32_t, GL4METAL_BUFFER_SIZE_BUFFER_INDEX + 1> objectBufferSizes{};
	std::array<uint32_t, GL4METAL_BUFFER_SIZE_BUFFER_INDEX + 1> meshBufferSizes{};
	std::array<bool, GL4METAL_UNIFORM_BUFFER_INDEX> usedVertexBufferSlots{};
	std::array<bool, GL4METAL_UNIFORM_BUFFER_INDEX> usedFragmentBufferSlots{};
	std::array<bool, GL4METAL_UNIFORM_BUFFER_INDEX> usedObjectBufferSlots{};
	std::array<bool, GL4METAL_UNIFORM_BUFFER_INDEX> usedMeshBufferSlots{};
	for (size_t slot = 0; slot < 16; ++slot) usedVertexBufferSlots[slot] = true;
	usedFragmentBufferSlots[GL4METAL_FRAGCOORD_BUFFER_INDEX] = true;

	for (const TranslatedStorageBuffer &storageInfo : p.storage_buffers) {
		if (storageInfo.binding >= GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: SSBO '%s' has invalid GL binding point %u; draw skipped",
				caller, storageInfo.name.c_str(), storageInfo.binding);
			return;
		}
		const ShaderStorageBufferBinding &binding = ctx.shader_storage_buffer_bindings[storageInfo.binding];
		auto bound = ctx.buffer_objects.find(binding.buffer);
		if (binding.buffer == 0 || bound == ctx.buffer_objects.end() || !bound->second) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: active shader storage block '%s' has no buffer at binding point %u; draw skipped",
				caller, storageInfo.name.c_str(), storageInfo.binding);
			return;
		}
		if (binding.offset < 0 || (binding.offset & 15) != 0) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: SSBO '%s' has invalid 16-byte-aligned offset %lld; draw skipped",
				caller, storageInfo.name.c_str(), (long long)binding.offset);
			return;
		}
		const NSUInteger logicalLength = glBufferLogicalSize(binding.buffer);
		const NSUInteger offset = (NSUInteger)binding.offset;
		if (offset > logicalLength) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: SSBO '%s' offset exceeds its buffer store; draw skipped", caller, storageInfo.name.c_str());
			return;
		}
		const NSUInteger available = logicalLength - offset;
		const NSUInteger rangeSize = binding.size == 0 ? available :
			(binding.size < 0 ? 0 : (NSUInteger)binding.size);
		if (binding.size < 0 || rangeSize > available || rangeSize < storageInfo.required_size ||
			offset > bound->second.length || rangeSize > bound->second.length - offset) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: SSBO '%s' needs at least %u bytes but binding %u exposes %llu bytes; draw skipped",
				caller, storageInfo.name.c_str(), storageInfo.required_size, storageInfo.binding,
				(unsigned long long)rangeSize);
			return;
		}
		if (storageInfo.stage[0].present) {
			const uint32_t slot = storageInfo.stage[0].slot;
			if (slot < 16 || slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX || usedVertexBufferSlots[slot]) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: SSBO '%s' collides with a vertex-stage Metal buffer slot %u; draw skipped",
					caller, storageInfo.name.c_str(), slot);
				return;
			}
			usedVertexBufferSlots[slot] = true;
			if (p.needs_buffer_size_buffer[0]) {
				if (rangeSize > (NSUInteger)UINT32_MAX) {
					gl4metalSetError(GL_INVALID_OPERATION);
					GL4METAL_LOG("%s: SSBO '%s' range exceeds SPIRV-Cross 32-bit OpArrayLength size limits; draw skipped", caller, storageInfo.name.c_str());
					return;
				}
				vertexBufferSizes[slot] = (uint32_t)rangeSize;
			}
			bindVertexBufferCached(encoderCache, enc, bound->second, offset, slot);
		}
		if (storageInfo.stage[1].present) {
			const uint32_t slot = storageInfo.stage[1].slot;
			if (slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX || slot == GL4METAL_FRAGCOORD_BUFFER_INDEX || usedFragmentBufferSlots[slot]) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: SSBO '%s' collides with a fragment-stage Metal buffer slot %u; draw skipped",
					caller, storageInfo.name.c_str(), slot);
				return;
			}
			usedFragmentBufferSlots[slot] = true;
			if (p.needs_buffer_size_buffer[1]) {
				if (rangeSize > (NSUInteger)UINT32_MAX) {
					gl4metalSetError(GL_INVALID_OPERATION);
					GL4METAL_LOG("%s: SSBO '%s' range exceeds SPIRV-Cross 32-bit OpArrayLength size limits; draw skipped", caller, storageInfo.name.c_str());
					return;
				}
				fragmentBufferSizes[slot] = (uint32_t)rangeSize;
			}
			bindFragmentBufferCached(encoderCache, enc, bound->second, offset, slot);
		}
		for (NSUInteger stage = 3; stage <= 4; ++stage) {
			if (!storageInfo.stage[stage].present) continue;
			const uint32_t slot = storageInfo.stage[stage].slot;
			auto &usedSlots = stage == 3 ? usedObjectBufferSlots : usedMeshBufferSlots;
			if (slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX || usedSlots[slot]) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: SSBO '%s' collides with a task/mesh Metal buffer slot %u", caller, storageInfo.name.c_str(), slot);
				return;
			}
			usedSlots[slot] = true;
			if (p.needs_buffer_size_buffer[stage]) {
				if (rangeSize > (NSUInteger)UINT32_MAX) { gl4metalSetError(GL_INVALID_OPERATION); return; }
				(stage == 3 ? objectBufferSizes : meshBufferSizes)[slot] = (uint32_t)rangeSize;
			}
			if (stage == 3) [enc setObjectBuffer:bound->second offset:offset atIndex:slot];
			else [enc setMeshBuffer:bound->second offset:offset atIndex:slot];
		}
	}


	if (p.needs_buffer_size_buffer[0]) {
		bindVertexBufferSizesCached(encoderCache, enc,
			(const uint8_t *)vertexBufferSizes.data(), sizeof(vertexBufferSizes));
	}
	if (p.needs_buffer_size_buffer[1]) {
		bindFragmentBufferSizesCached(encoderCache, enc,
			(const uint8_t *)fragmentBufferSizes.data(), sizeof(fragmentBufferSizes));
	}
	if (p.needs_buffer_size_buffer[3]) [enc setObjectBytes:objectBufferSizes.data() length:sizeof(objectBufferSizes) atIndex:GL4METAL_BUFFER_SIZE_BUFFER_INDEX];
	if (p.needs_buffer_size_buffer[4]) [enc setMeshBytes:meshBufferSizes.data() length:sizeof(meshBufferSizes) atIndex:GL4METAL_BUFFER_SIZE_BUFFER_INDEX];

	// Uniform blocks: never leave an active MSL buffer slot unset or reuse a stale binding.
	// SSBO and UBO slots are dynamically allocated per stage, with slot 30 reserved for default uniforms.
	for (const ProgramBlock &block : p.blocks) {
		if (!block.info.stage[0].present && !block.info.stage[1].present &&
			!block.info.stage[3].present && !block.info.stage[4].present) continue;
		if (block.binding_point >= GL4METAL_MAX_UNIFORM_BUFFER_BINDINGS) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: uniform block '%s' uses invalid GL binding point %u; draw skipped",
				caller, block.info.name.c_str(), block.binding_point);
			return;
		}
		if ((block.info.stage[0].present && (block.info.stage[0].slot < 16 || block.info.stage[0].slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX)) ||
			(block.info.stage[1].present && (block.info.stage[1].slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX || block.info.stage[1].slot == GL4METAL_FRAGCOORD_BUFFER_INDEX)) ||
			(block.info.stage[3].present && block.info.stage[3].slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX) ||
			(block.info.stage[4].present && block.info.stage[4].slot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX)) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: uniform block '%s' maps to a reserved/out-of-range Metal buffer slot (VS=%u FS=%u); draw skipped",
				caller, block.info.name.c_str(), block.info.stage[0].slot, block.info.stage[1].slot);
			return;
		}
		if ((block.info.stage[0].present && usedVertexBufferSlots[block.info.stage[0].slot]) ||
			(block.info.stage[1].present && usedFragmentBufferSlots[block.info.stage[1].slot]) ||
			(block.info.stage[3].present && usedObjectBufferSlots[block.info.stage[3].slot]) ||
			(block.info.stage[4].present && usedMeshBufferSlots[block.info.stage[4].slot])) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: multiple uniform blocks collide on a Metal buffer slot; block '%s' draw skipped",
				caller, block.info.name.c_str());
			return;
		}
		if (block.info.stage[0].present) usedVertexBufferSlots[block.info.stage[0].slot] = true;
		if (block.info.stage[1].present) usedFragmentBufferSlots[block.info.stage[1].slot] = true;
		if (block.info.stage[3].present) usedObjectBufferSlots[block.info.stage[3].slot] = true;
		if (block.info.stage[4].present) usedMeshBufferSlots[block.info.stage[4].slot] = true;
		const UniformBufferBinding &binding = ctx.uniform_buffer_bindings[block.binding_point];
		auto bound = ctx.buffer_objects.find(binding.buffer);
		if (binding.buffer == 0 || bound == ctx.buffer_objects.end() || !bound->second) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: active uniform block '%s' has no buffer bound at GL binding point %u; draw skipped",
				caller, block.info.name.c_str(), block.binding_point);
			return;
		}
		if (binding.offset < 0 || (binding.offset % 256) != 0) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: uniform block '%s' has invalid/alignment-mismatched offset %lld; draw skipped",
				caller, block.info.name.c_str(), (long long)binding.offset);
			return;
		}
		const NSUInteger length = glBufferLogicalSize(binding.buffer);
		const NSUInteger offset = (NSUInteger)binding.offset;
		if (offset > length) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: uniform block '%s' offset %llu exceeds buffer length %llu; draw skipped",
				caller, block.info.name.c_str(), (unsigned long long)offset, (unsigned long long)length);
			return;
		}
		const NSUInteger available = length - offset;
		const NSUInteger boundSize = binding.size == 0 ? available : (binding.size < 0 ? 0 : (NSUInteger)binding.size);
		if (binding.size < 0 || boundSize > available || boundSize < block.info.required_size) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: uniform block '%s' needs %u bytes of member data (std140 block size %u) but binding %u provides %llu bytes (buffer=%u offset=%llu length=%llu); draw skipped",
				caller, block.info.name.c_str(), block.info.required_size, block.info.size, block.binding_point,
				(unsigned long long)boundSize, binding.buffer, (unsigned long long)offset, (unsigned long long)length);
			return;
		}
		if (block.info.stage[0].present) {
			bindVertexBufferCached(encoderCache, enc, bound->second, offset, block.info.stage[0].slot);
		}
		if (block.info.stage[1].present) {
			bindFragmentBufferCached(encoderCache, enc, bound->second, offset, block.info.stage[1].slot);
		}
		if (block.info.stage[3].present) [enc setObjectBuffer:bound->second offset:offset atIndex:block.info.stage[3].slot];
		if (block.info.stage[4].present) [enc setMeshBuffer:bound->second offset:offset atIndex:block.info.stage[4].slot];
	}

	// Textures: direct Metal bindings are the fastest compatible path here. The
	// GL combined unit index selects the source texture; the MSL slot stays dense
	// and stage-local (0...15), independent of the GL unit number.
	for (uint32_t samplerUniformIndex : p.sampler_uniform_indices) {
		if (samplerUniformIndex >= p.uniforms.size()) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: linked sampler-uniform index is out of range; draw skipped", caller);
			return;
		}
		const ProgramUniform &u = p.uniforms[samplerUniformIndex];
		if (u.info.kind != TranslatedUniform::Sampler) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: linked sampler-uniform index references a non-sampler; draw skipped", caller);
			return;
		}
		if (u.info.array_size <= 0 || (size_t)u.info.array_size > u.units.size() ||
			(u.info.stage[0].present && (u.info.stage[0].slot >= GL4METAL_MAX_VERTEX_TEXTURE_UNITS ||
			 (uint64_t)u.info.stage[0].slot + (uint64_t)u.info.array_size > GL4METAL_MAX_VERTEX_TEXTURE_UNITS)) ||
			(u.info.stage[1].present && (u.info.stage[1].slot >= GL4METAL_MAX_FRAGMENT_TEXTURE_UNITS ||
			 (uint64_t)u.info.stage[1].slot + (uint64_t)u.info.array_size > GL4METAL_MAX_FRAGMENT_TEXTURE_UNITS)) ||
			(u.info.stage[3].present && ((uint64_t)u.info.stage[3].slot + (uint64_t)u.info.array_size > GL4METAL_MAX_FRAGMENT_TEXTURE_UNITS)) ||
			(u.info.stage[4].present && ((uint64_t)u.info.stage[4].slot + (uint64_t)u.info.array_size > GL4METAL_MAX_FRAGMENT_TEXTURE_UNITS))) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: sampler '%s' has invalid MSL texture/sampler slot range (VS=%u FS=%u count=%d); draw skipped",
				caller, u.info.name.c_str(), u.info.stage[0].slot, u.info.stage[1].slot, u.info.array_size);
			return;
		}
		for (int e = 0; e < u.info.array_size; e++) {
			GLint unit = u.units[(size_t)e];
			// Sampler uniforms index the combined texture-unit namespace. The per-stage
			// limits constrain the number of active samplers, not the numeric unit ID.
			if ((u.info.stage[0].present || u.info.stage[1].present || u.info.stage[3].present || u.info.stage[4].present) &&
				(unit < 0 || unit >= GL4METAL_MAX_TEXTURE_UNITS)) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: sampler '%s' references combined texture unit %d outside 0...%d; draw skipped",
					caller, u.info.name.c_str(), unit, GL4METAL_MAX_TEXTURE_UNITS - 1);
				return;
			}
			// Borrow from TextureObject/feedbackSnapshots/static fallbacks and the
			// context sampler cache. Those owners outlive this binding loop; the
			// encoder/cache retain resources needed by the encoded draw.
			__unsafe_unretained id<MTLTexture> textureRef = nil;
			__unsafe_unretained id<MTLSamplerState> samplerRef = nil;
			const bool isBufferSampler = u.info.dim == TranslatedUniform::DimBuffer;
			GLuint textureNameForTrace = 0;
			bool usedFallbackTexture = false;
			if (unit >= 0 && unit < GL4METAL_MAX_TEXTURE_UNITS) {
				auto bound = ctx.bound_textures[unit].find(targetForDim(u.info.dim));
				if (bound != ctx.bound_textures[unit].end() && bound->second != 0) {
					const GLuint textureName = bound->second;
					textureNameForTrace = textureName;
					auto feedbackSnapshot = feedbackSnapshots.find(textureName);
					auto to = ctx.texture_objects.find(textureName);
					if (feedbackSnapshot != feedbackSnapshots.end()) {
						if (to != ctx.texture_objects.end()) {
							textureRef = gl4metalTextureForSampling(to->second, feedbackSnapshot->second);
							if (!textureRef) return;
						} else {
							gl4metalSetError(GL_INVALID_OPERATION);
							GL4METAL_LOG("%s: feedback snapshot %u has no live GL texture object", caller, textureName);
							return;
						}
						if (to != ctx.texture_objects.end() && !isBufferSampler) {
							samplerRef = samplerFor(to->second, (GLuint)unit);
						}
					} else {
						if (to != ctx.texture_objects.end() && isBufferSampler &&
							to->second.buffer_sampler_type != 0 &&
							to->second.buffer_sampler_type != u.info.sampler_gl_type) {
							gl4metalSetError(GL_INVALID_OPERATION);
							GL4METAL_LOG("%s: buffer texture '%s' format class 0x%X is incompatible with sampler type 0x%X; draw skipped",
								caller, u.info.name.c_str(), to->second.buffer_sampler_type, u.info.sampler_gl_type);
							return;
						}
						if (to != ctx.texture_objects.end() && to->second.texture &&
							to->second.texture.textureType == typeForDim(u.info.dim) &&
							(to->second.texture.usage & MTLTextureUsageShaderRead) != 0) {
							textureRef = gl4metalTextureForSampling(to->second, to->second.texture);
							if (!textureRef) return;
							if (isBufferSampler) {
								markBufferUsed(to->second.buffer_object);
							} else {
								samplerRef = samplerFor(to->second, (GLuint)unit);
							}
						}
					}
				}
			}
			if (!textureRef) {
				usedFallbackTexture = true;
				textureRef = fallbackTexture(u.info);
				if (!isBufferSampler) samplerRef = fallbackSampler();
			}
			// Never encode a shader read against a nil or non-readable Metal resource.
			// A nil texture can surface later as an asynchronous GPU page fault at address zero.
			if (!textureRef || (textureRef.usage & MTLTextureUsageShaderRead) == 0) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("%s: sampler '%s' (unit=%d, program=%u) has no valid ShaderRead texture; fallback allocation failed; draw skipped",
					caller, u.info.name.c_str(), unit, ctx.current_program);
				return;
			}
			if (!isBufferSampler && !samplerRef) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				GL4METAL_LOG("%s: sampler state creation failed for '%s' (unit=%d, program=%u); draw skipped",
					caller, u.info.name.c_str(), unit, ctx.current_program);
				return;
			}
			if (vertexSamplerTraceEnabled() && u.info.stage[0].present && textureRef) {
				std::string traceKey = std::to_string(ctx.current_program) + ":" + u.info.name + ":" +
					std::to_string(unit) + ":" + std::to_string(textureNameForTrace) + ":" +
					std::to_string((uintptr_t)(__bridge void *)textureRef);
				if (firstVertexSamplerTrace(traceKey)) {
					GL4METAL_LOG("VS sampler binding: program=%u uniform='%s' unit=%d GLtexture=%u fallback=%d MetalTexture=%p type=%lu size=%lux%lux%lu mips=%lu format=%lu usage=0x%lx storage=%lu slot=%lu",
						ctx.current_program, u.info.name.c_str(), unit, textureNameForTrace, usedFallbackTexture ? 1 : 0,
						(__bridge void *)textureRef, (unsigned long)textureRef.textureType,
						(unsigned long)textureRef.width, (unsigned long)textureRef.height, (unsigned long)textureRef.depth,
						(unsigned long)textureRef.mipmapLevelCount, (unsigned long)textureRef.pixelFormat,
						(unsigned long)textureRef.usage, (unsigned long)textureRef.storageMode,
						(unsigned long)u.info.stage[0].slot);
				}
			}
			if (fragmentSamplerTraceEnabled() && u.info.stage[1].present && textureRef) {
				std::string traceKey = std::to_string(ctx.current_program) + ":" + u.info.name + ":" +
					std::to_string(unit) + ":" + std::to_string(textureNameForTrace) + ":" +
					std::to_string((uintptr_t)(__bridge void *)textureRef);
				if (firstFragmentSamplerTrace(traceKey)) {
					GL4METAL_LOG("FS sampler binding: program=%u uniform='%s' unit=%d GLtexture=%u fallback=%d MetalTexture=%p type=%lu size=%lux%lux%lu mips=%lu format=%lu usage=0x%lx storage=%lu slot=%lu",
						ctx.current_program, u.info.name.c_str(), unit, textureNameForTrace, usedFallbackTexture ? 1 : 0,
						(__bridge void *)textureRef, (unsigned long)textureRef.textureType,
						(unsigned long)textureRef.width, (unsigned long)textureRef.height, (unsigned long)textureRef.depth,
						(unsigned long)textureRef.mipmapLevelCount, (unsigned long)textureRef.pixelFormat,
						(unsigned long)textureRef.usage, (unsigned long)textureRef.storageMode,
						(unsigned long)u.info.stage[1].slot);
				}
			}
			if (u.info.stage[0].present) {
				NSUInteger index = u.info.stage[0].slot + (NSUInteger)e;
				bindVertexTextureCached(encoderCache, enc, textureRef, index);
				if (!isBufferSampler) bindVertexSamplerCached(encoderCache, enc, samplerRef, index);
			}
			if (u.info.stage[1].present) {
				NSUInteger index = u.info.stage[1].slot + (NSUInteger)e;
				bindFragmentTextureCached(encoderCache, enc, textureRef, index);
				if (!isBufferSampler) bindFragmentSamplerCached(encoderCache, enc, samplerRef, index);
			}
				if (u.info.stage[3].present) {
				NSUInteger index = u.info.stage[3].slot + (NSUInteger)e;
				[enc setObjectTexture:textureRef atIndex:index];
				if (!isBufferSampler) [enc setObjectSamplerState:samplerRef atIndex:index];
			}
			if (u.info.stage[4].present) {
				NSUInteger index = u.info.stage[4].slot + (NSUInteger)e;
				[enc setMeshTexture:textureRef atIndex:index];
				if (!isBufferSampler) [enc setMeshSamplerState:samplerRef atIndex:index];
			}
		}
	}

	auto markDefaultFramebufferAttachmentsWritten = [&]() {
		if (!ctx.pass_uses_default_framebuffer || capOn(GL_RASTERIZER_DISCARD)) return;
		if (ctx.pass_color_format[0] != MTLPixelFormatInvalid &&
			(ctx.color_masks[0][0] || ctx.color_masks[0][1] || ctx.color_masks[0][2] || ctx.color_masks[0][3])) {
			ctx.default_color_has_contents = true;
		}
		if (ctx.depth_test_enabled && ctx.depth_write_enabled) ctx.default_depth_has_contents = true;
		auto stencilTest = ctx.caps.find(GL_STENCIL_TEST);
		if (stencilTest != ctx.caps.end() && stencilTest->second &&
			(ctx.stencil_front.write_mask != 0 || ctx.stencil_back.write_mask != 0)) {
			ctx.default_stencil_has_contents = true;
		}
	};

	// Metal mesh shaders are submitted on the same graphics command encoder as
	// classic raster draws. Metal 4 compute/transfer work is ordered against this
	// encoder by the existing shared-event interop; rasterization stays on the
	// proven classic render-encoder path for both backend modes.
	if (dc.mesh_dispatch) {
		// A zero-dimensional mesh dispatch launches no work, matching GL's draw no-op semantics.
		if (!dc.mesh_indirect && (!dc.mesh_groups_x || !dc.mesh_groups_y || !dc.mesh_groups_z)) return;
		uint64_t meshThreads = 0;
		uint64_t objectThreads = 0;
		const MTLSize deviceMax = ctx.device.maxThreadsPerThreadgroup;
		const uint64_t meshInvocationLimit = gl4metalMaxMeshWorkgroupInvocations();
		if (!meshWorkgroupSizeWithinDeviceLimits(p.mesh_workgroup_size, deviceMax,
			meshInvocationLimit, meshThreads) ||
			(p.task_function && !meshWorkgroupSizeWithinDeviceLimits(p.task_workgroup_size,
				deviceMax, meshInvocationLimit, objectThreads))) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: task/mesh local workgroup size exceeds Metal device limits", caller);
			return;
		}
		const MTLSize objectGroupSize = p.task_function
			? MTLSizeMake(p.task_workgroup_size[0], p.task_workgroup_size[1], p.task_workgroup_size[2])
			: MTLSizeMake(0, 0, 0);
		const MTLSize meshGroupSize = MTLSizeMake(p.mesh_workgroup_size[0], p.mesh_workgroup_size[1], p.mesh_workgroup_size[2]);
		// Mesh/object dispatches do not fetch traditional vertex attributes. Pass a
		// known-empty vertex range so the hazard tracker still records UBO/SSBO use
		// without conservatively pinning unrelated VAO buffers.
		const VertexIndexRange noVertexFetchRange{0, 0, true, true};
		if (dc.mesh_indirect) {
			if (!gl4metalSupportsIndirectMeshDraw()) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: native indirect mesh dispatch requires Apple9; use CPU fallback path on this device", caller);
				return;
			}
			auto indirectFound = ctx.buffer_objects.find(dc.mesh_indirect_buffer);
			if (indirectFound == ctx.buffer_objects.end() || !indirectFound->second ||
				dc.mesh_indirect_offset > indirectFound->second.length ||
				12u > indirectFound->second.length - dc.mesh_indirect_offset) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: indirect mesh command buffer %u is unavailable or too small", caller, dc.mesh_indirect_buffer);
				return;
			}
			id<MTLBuffer> indirectBuffer = indirectFound->second;
			markBuffersUsed(&dc.mesh_indirect_buffer, 1);
			markActiveDrawBuffers(noVertexFetchRange, 0, 0, 0, false);
			if (@available(iOS 17.0, *)) {
				[enc drawMeshThreadgroupsWithIndirectBuffer:indirectBuffer
					indirectBufferOffset:dc.mesh_indirect_offset
					threadsPerObjectThreadgroup:objectGroupSize threadsPerMeshThreadgroup:meshGroupSize];
			} else {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: indirect mesh draw selector is unavailable on this OS version", caller);
				return;
			}
		} else {
			const uint64_t maxMeshGrid = (uint64_t)gl4metalMaxMeshThreadgroupsPerGrid();
			const uint64_t groupsX = dc.mesh_groups_x;
			const uint64_t groupsY = dc.mesh_groups_y;
			const uint64_t groupsZ = dc.mesh_groups_z;
			const uint64_t groupsXY = groupsX * groupsY;
			if (!maxMeshGrid || groupsX > maxMeshGrid || groupsY > maxMeshGrid || groupsZ > maxMeshGrid ||
				groupsXY > maxMeshGrid || groupsXY * groupsZ > maxMeshGrid) {
				gl4metalSetError(GL_INVALID_VALUE);
				GL4METAL_LOG("%s: mesh threadgroup grid exceeds this GPU family's limit (%llu groups)",
					caller, (unsigned long long)maxMeshGrid);
				return;
			}
			markActiveDrawBuffers(noVertexFetchRange, 0, 0, 0, false);
			[enc drawMeshThreadgroups:MTLSizeMake(dc.mesh_groups_x, dc.mesh_groups_y, dc.mesh_groups_z)
				threadsPerObjectThreadgroup:objectGroupSize threadsPerMeshThreadgroup:meshGroupSize];
		}
		markDefaultFramebufferAttachmentsWritten();
		return;
	}

	// The draw itself.
	if (!dc.indexed) {
		const VertexIndexRange vertexRange = repackVertexRange.known
			? repackVertexRange : vertexIndexRangeForDraw(dc, nil, 0, true);
		if (!validateVertexFetchRanges(dc, caller, attribs, nil, 0, &vertexRange)) return;
		if (!fan) {
			markActiveDrawBuffers(vertexRange, 0, 0, 0, false);
			[enc drawPrimitives:prim vertexStart:(NSUInteger)dc.first vertexCount:(NSUInteger)dc.count
				  instanceCount:(NSUInteger)dc.instances baseInstance:0];
			markDefaultFramebufferAttachmentsWritten();
			return;
		}
		const uint64_t triangleCount = (uint64_t)dc.count - 2u;
		const uint64_t fanFirst = (uint64_t)dc.first;
		if (fanFirst > UINT32_MAX || triangleCount + 1u > UINT32_MAX - fanFirst) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: triangle-fan vertex indices exceed the 32-bit temporary index range", caller);
			return;
		}
		const uint64_t outputIndexCount = triangleCount * 3u;
		__strong id<MTLBuffer> tmp = nil;
		NSUInteger tmpOffset = 0;
		uint32_t *convertedIndices = nullptr;
		if (!allocateTemporaryIndexBuffer(outputIndexCount, caller, tmp, tmpOffset, &convertedIndices)) return;
		uint64_t outputIndex = 0;
		for (uint64_t vertex = 1; vertex + 1 < (uint64_t)dc.count; ++vertex) {
			convertedIndices[outputIndex++] = (uint32_t)fanFirst;
			convertedIndices[outputIndex++] = (uint32_t)(fanFirst + vertex);
			convertedIndices[outputIndex++] = (uint32_t)(fanFirst + vertex + 1u);
		}
		markActiveDrawBuffers(vertexRange, 0, 0, 0, false);
		[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)outputIndex indexType:MTLIndexTypeUInt32 indexBuffer:tmp indexBufferOffset:tmpOffset
					 instanceCount:(NSUInteger)dc.instances baseVertex:0 baseInstance:0];
		markDefaultFramebufferAttachmentsWritten();
		return;
	}

	// The VAO or ctx.buffer_objects owns this element buffer until the GL draw
	// finishes encoding; avoid a per-draw strong retain/release pair.
	__unsafe_unretained id<MTLBuffer> elementBufferRef = nil;
	if (vao.element_array_buffer_id == 0 || !metalBufferForElementArray(vao, elementBufferRef)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no element array buffer with storage is attached to the current VAO", caller);
		return;
	}
	NSUInteger indexSize = dc.indexType == GL_UNSIGNED_INT ? 4 : (dc.indexType == GL_UNSIGNED_SHORT ? 2 : 1);
	if (dc.indexType != GL_UNSIGNED_INT && dc.indexType != GL_UNSIGNED_SHORT && dc.indexType != GL_UNSIGNED_BYTE) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: invalid index type 0x%X", caller, dc.indexType);
		return;
	}
	const NSUInteger eboLogicalLength = logicalLengthForElementArray(vao);
	if (dc.indexOffset < 0 || (NSUInteger)dc.indexOffset > eboLogicalLength ||
		(NSUInteger)dc.count > (eboLogicalLength - (NSUInteger)dc.indexOffset) / indexSize) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: %d indices at offset %ld do not fit the element buffer (%lu bytes)", caller, dc.count, (long)dc.indexOffset, (unsigned long)eboLogicalLength);
		return;
	}
	if (((NSUInteger)dc.indexOffset % indexSize) != 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: index offset %ld is not aligned to %lu bytes; draw skipped", caller, (long)dc.indexOffset, (unsigned long)indexSize);
		return;
	}
	// If this EBO has ever been exposed to GPU writes, do not inspect its shared
	// CPU mapping while a prior GPU operation could still own the bytes. The range
	// hint remains usable; otherwise use whole-buffer vertex protection.
	const bool elementBufferMayBeGPUWritten = !vao.retains_deleted_element_buffer &&
		ctx.buffer_may_be_gpu_written.find(vao.element_array_buffer_id) != ctx.buffer_may_be_gpu_written.end();
	const bool canReadElementIndicesOnCPU = !elementBufferMayBeGPUWritten || elementBufferPreparedForCPURead;
	const VertexIndexRange vertexRange = repackVertexRange.known
		? repackVertexRange
		: vertexIndexRangeForDraw(dc, elementBufferRef, indexSize, canReadElementIndicesOnCPU);
	if (!validateVertexFetchRanges(dc, caller, attribs, elementBufferRef, indexSize, &vertexRange)) return;
	if (requiresCPUIndexConversion && !canReadElementIndicesOnCPU) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: cannot CPU-convert an element buffer that may still be GPU-written", caller);
		return;
	}

	const GLuint elementBufferName = vao.retains_deleted_element_buffer ? 0 : vao.element_array_buffer_id;
	const NSUInteger elementByteLength = (NSUInteger)dc.count * indexSize;
	if (dc.indexType != GL_UNSIGNED_BYTE && !fan && !primitiveRestart) {
		markActiveDrawBuffers(vertexRange, elementBufferName, (NSUInteger)dc.indexOffset, elementByteLength, true);
		[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)dc.count
						 indexType:(dc.indexType == GL_UNSIGNED_INT ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16)
					   indexBuffer:elementBufferRef indexBufferOffset:(NSUInteger)dc.indexOffset
					 instanceCount:(NSUInteger)dc.instances baseVertex:dc.baseVertex baseInstance:0];
		markDefaultFramebufferAttachmentsWritten();
		return;
	}

	// Metal has no 8-bit index type. Convert the selected draw into a transient UInt32 stream.
	const uint8_t *raw = (const uint8_t *)elementBufferRef.contents + (NSUInteger)dc.indexOffset;
	auto indexAt = [&](uint64_t elementIndex) -> uint32_t {
		const uint8_t *entry = raw + (size_t)elementIndex * indexSize;
		if (dc.indexType == GL_UNSIGNED_INT) {
			uint32_t value = 0;
			memcpy(&value, entry, sizeof(value));
			return value;
		}
		if (dc.indexType == GL_UNSIGNED_SHORT) {
			uint16_t value = 0;
			memcpy(&value, entry, sizeof(value));
			return value;
		}
		return *entry;
	};
	const uint32_t restartIndex = dc.indexType == GL_UNSIGNED_BYTE ? (ctx.primitive_restart_index & 0xFFu) :
		(dc.indexType == GL_UNSIGNED_SHORT ? (ctx.primitive_restart_index & 0xFFFFu) : ctx.primitive_restart_index);
	uint64_t outputCapacity = fan ? ((uint64_t)dc.count - 2u) * 3u : (uint64_t)dc.count;
	if (primitiveRestart) {
		outputCapacity = 0;
		if (fan) {
			uint64_t segmentVertices = 0;
			for (uint64_t sourceIndex = 0; sourceIndex <= (uint64_t)dc.count; ++sourceIndex) {
				const bool atEnd = sourceIndex == (uint64_t)dc.count;
				const uint32_t current = atEnd ? restartIndex : indexAt(sourceIndex);
				if (atEnd || current == restartIndex) {
					if (segmentVertices > 2u) {
						const uint64_t segmentIndices = (segmentVertices - 2u) * 3u;
						if (segmentIndices > UINT64_MAX - outputCapacity) {
							gl4metalSetError(GL_OUT_OF_MEMORY);
							return;
						}
						outputCapacity += segmentIndices;
					}
					segmentVertices = 0;
				} else {
					++segmentVertices;
				}
			}
		} else {
			for (uint64_t sourceIndex = 0; sourceIndex < (uint64_t)dc.count; ++sourceIndex)
				if (indexAt(sourceIndex) != restartIndex) ++outputCapacity;
		}
	}
	if (outputCapacity == 0) return;
	__strong id<MTLBuffer> tmp = nil;
	NSUInteger tmpOffset = 0;
	uint32_t *convertedIndices = nullptr;
	if (!allocateTemporaryIndexBuffer(outputCapacity, caller, tmp, tmpOffset, &convertedIndices)) return;
	markActiveDrawBuffers(vertexRange, 0, 0, 0, false);

	uint64_t written = 0;
	if (fan && primitiveRestart) {
		uint32_t fanFirst = 0;
		uint32_t previous = 0;
		uint64_t segmentStart = 0;
		uint64_t segmentVertices = 0;
		for (uint64_t sourceIndex = 0; sourceIndex <= (uint64_t)dc.count; ++sourceIndex) {
			const bool atEnd = sourceIndex == (uint64_t)dc.count;
			const uint32_t current = atEnd ? restartIndex : indexAt(sourceIndex);
			if (atEnd || current == restartIndex) {
				const uint64_t segmentCount = written - segmentStart;
				if (segmentCount != 0) {
					[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)segmentCount indexType:MTLIndexTypeUInt32
						indexBuffer:tmp indexBufferOffset:tmpOffset + (NSUInteger)segmentStart * sizeof(uint32_t)
						instanceCount:(NSUInteger)dc.instances baseVertex:dc.baseVertex baseInstance:0];
				}
				segmentStart = written;
				segmentVertices = 0;
				continue;
			}
			if (segmentVertices == 0) fanFirst = current;
			else if (segmentVertices == 1) previous = current;
			else {
				convertedIndices[written++] = fanFirst;
				convertedIndices[written++] = previous;
				convertedIndices[written++] = current;
				previous = current;
			}
			++segmentVertices;
		}
	} else if (fan) {
		const uint32_t fanFirst = indexAt(0);
		uint32_t previous = indexAt(1);
		for (uint64_t sourceIndex = 2; sourceIndex < (uint64_t)dc.count; ++sourceIndex) {
			const uint32_t current = indexAt(sourceIndex);
			convertedIndices[written++] = fanFirst;
			convertedIndices[written++] = previous;
			convertedIndices[written++] = current;
			previous = current;
		}
		[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)written indexType:MTLIndexTypeUInt32
			indexBuffer:tmp indexBufferOffset:tmpOffset instanceCount:(NSUInteger)dc.instances
			baseVertex:dc.baseVertex baseInstance:0];
	} else if (primitiveRestart) {
		uint64_t segmentStart = 0;
		for (uint64_t sourceIndex = 0; sourceIndex <= (uint64_t)dc.count; ++sourceIndex) {
			const bool atEnd = sourceIndex == (uint64_t)dc.count;
			const uint32_t current = atEnd ? restartIndex : indexAt(sourceIndex);
			if (atEnd || current == restartIndex) {
				const uint64_t segmentCount = written - segmentStart;
				if (segmentCount != 0) {
					[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)segmentCount indexType:MTLIndexTypeUInt32
						indexBuffer:tmp indexBufferOffset:tmpOffset + (NSUInteger)segmentStart * sizeof(uint32_t)
						instanceCount:(NSUInteger)dc.instances baseVertex:dc.baseVertex baseInstance:0];
				}
				segmentStart = written;
			} else {
				convertedIndices[written++] = current;
			}
		}
	} else {
		for (uint64_t sourceIndex = 0; sourceIndex < (uint64_t)dc.count; ++sourceIndex)
			convertedIndices[written++] = indexAt(sourceIndex);
		[enc drawIndexedPrimitives:prim indexCount:(NSUInteger)written indexType:MTLIndexTypeUInt32
			indexBuffer:tmp indexBufferOffset:tmpOffset instanceCount:(NSUInteger)dc.instances
			baseVertex:dc.baseVertex baseInstance:0];
	}
	if (written == 0) return;
	markDefaultFramebufferAttachmentsWritten();
}


void glDrawArrays(GLenum mode, GLint first, GLsizei count) {
	DrawCall dc = { mode, first, count, false, 0, 0, 1, 0 };
	executeDraw(dc, "glDrawArrays");
}

void glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, 1, 0 };
	executeDraw(dc, "glDrawElements");
}

void glDrawRangeElements(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, 1, 0 };
	dc.hasRangeHint = true;
	dc.rangeHintStart = start;
	dc.rangeHintEnd = end;
	executeDraw(dc, "glDrawRangeElements");
}

void glMultiDrawArrays(GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount) {
	for (GLsizei i = 0; i < drawcount; i++) {
		glDrawArrays(mode, first[i], count[i]);
	}
}

void glMultiDrawElements(GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount) {
	for (GLsizei i = 0; i < drawcount; i++) {
		glDrawElements(mode, count[i], type, indices[i]);
	}
}

// MARK: - Indirect draw command decoding

struct DrawArraysIndirectCommandGL4Metal {
	GLuint count;
	GLuint instance_count;
	GLuint first;
	GLuint base_instance;
};

struct DrawElementsIndirectCommandGL4Metal {
	GLuint count;
	GLuint instance_count;
	GLuint first_index;
	GLint base_vertex;
	GLuint base_instance;
};

static_assert(sizeof(DrawArraysIndirectCommandGL4Metal) == 16, "OpenGL DrawArraysIndirectCommand layout must be 16 bytes");
static_assert(sizeof(DrawElementsIndirectCommandGL4Metal) == 20, "OpenGL DrawElementsIndirectCommand layout must be 20 bytes");

static bool indirectCommandStorage(const char *caller, const void *indirect,
		NSUInteger commandSize, GLsizei drawcount, GLsizei requestedStride,
		__unsafe_unretained id<MTLBuffer> &bufferRef, NSUInteger &byteOffset, NSUInteger &effectiveStride) {
	bufferRef = nil;
	byteOffset = 0;
	effectiveStride = 0;
	if (drawcount < 0 || requestedStride < 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: negative drawcount/stride", caller);
		return false;
	}
	if (drawcount == 0) return true;
	if (requestedStride != 0 && (requestedStride & 3) != 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: indirect stride %d must be zero or a multiple of four", caller, requestedStride);
		return false;
	}
	const GLuint indirectBufferName = boundBuffer(GL_DRAW_INDIRECT_BUFFER);
	if (indirectBufferName == 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no GL_DRAW_INDIRECT_BUFFER is bound", caller);
		return false;
	}
	const uintptr_t rawOffset = (uintptr_t)indirect;
	if ((rawOffset & 3u) != 0 || rawOffset > (uintptr_t)NSUIntegerMax) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect command offset must be four-byte aligned", caller);
		return false;
	}
	if (ctx.buffer_may_be_gpu_written.find(indirectBufferName) != ctx.buffer_may_be_gpu_written.end()) {
		// The CPU fallback below reads command words from shared storage. If a prior
		// compute/SSBO operation could have written this buffer, wait before reading.
		waitForBufferGPUUse(indirectBufferName);
	}
	auto storageIt = ctx.buffer_objects.find(indirectBufferName);
	if (storageIt == ctx.buffer_objects.end() || !storageIt->second || !storageIt->second.contents) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect buffer %u has no CPU-readable Metal storage", caller, indirectBufferName);
		return false;
	}
	const NSUInteger logicalLength = glBufferLogicalSize(indirectBufferName);
	byteOffset = (NSUInteger)rawOffset;
	effectiveStride = requestedStride == 0 ? commandSize : (NSUInteger)requestedStride;
	const NSUInteger drawSpan = (NSUInteger)(drawcount - 1);
	if (drawSpan != 0 && effectiveStride > (NSUIntegerMax - commandSize) / drawSpan) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect command byte range overflows", caller);
		return false;
	}
	const NSUInteger totalBytes = drawSpan * effectiveStride + commandSize;
	if (byteOffset > logicalLength || totalBytes > logicalLength - byteOffset ||
		byteOffset > storageIt->second.length || totalBytes > storageIt->second.length - byteOffset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect commands [%lu, %lu) exceed buffer %u logical size %lu", caller,
			(unsigned long)byteOffset, (unsigned long)(byteOffset + totalBytes), indirectBufferName,
			(unsigned long)logicalLength);
		return false;
	}
	bufferRef = storageIt->second;
	return true;
}

static bool validIndirectDrawMode(GLenum mode, const char *caller) {
	switch (mode) {
		case GL_POINTS:
		case GL_LINES:
		case GL_LINE_STRIP:
		case GL_TRIANGLES:
		case GL_TRIANGLE_STRIP:
		case GL_TRIANGLE_FAN:
			return true;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("%s: unsupported primitive mode 0x%X", caller, mode);
			return false;
	}
}

static bool indirectCountsFitGLsizei(GLuint vertexCount, GLuint instanceCount, const char *caller) {
	if (vertexCount > (GLuint)std::numeric_limits<GLsizei>::max() ||
		instanceCount > (GLuint)std::numeric_limits<GLsizei>::max()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect count/instanceCount exceeds GLsizei", caller);
		return false;
	}
	return true;
}

void glDrawArraysIndirect(GLenum mode, const void *indirect) {
	if (!validIndirectDrawMode(mode, "glDrawArraysIndirect")) return;
	__unsafe_unretained id<MTLBuffer> commandBufferRef = nil;
	NSUInteger commandOffset = 0, commandStride = 0;
	if (!indirectCommandStorage("glDrawArraysIndirect", indirect,
		sizeof(DrawArraysIndirectCommandGL4Metal), 1, 0, commandBufferRef, commandOffset, commandStride)) return;
	DrawArraysIndirectCommandGL4Metal command = {};
	memcpy(&command, (const uint8_t *)commandBufferRef.contents + commandOffset, sizeof(command));
	if (!indirectCountsFitGLsizei(command.count, command.instance_count, "glDrawArraysIndirect")) return;
	DrawCall dc = { mode, (int64_t)command.first, (GLsizei)command.count, false, 0, 0,
		(GLsizei)command.instance_count, 0 };
	dc.baseInstance = command.base_instance;
	executeDraw(dc, "glDrawArraysIndirect");
}

void glDrawElementsIndirect(GLenum mode, GLenum type, const void *indirect) {
	if (!validIndirectDrawMode(mode, "glDrawElementsIndirect")) return;
	const VertexArray &drawVao = ctx.vao_objects[ctx.current_vao];
	if (drawVao.element_array_buffer_id == 0 && !drawVao.retains_deleted_element_buffer) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (type != GL_UNSIGNED_BYTE && type != GL_UNSIGNED_SHORT && type != GL_UNSIGNED_INT) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	__unsafe_unretained id<MTLBuffer> commandBufferRef = nil;
	NSUInteger commandOffset = 0, commandStride = 0;
	if (!indirectCommandStorage("glDrawElementsIndirect", indirect,
		sizeof(DrawElementsIndirectCommandGL4Metal), 1, 0, commandBufferRef, commandOffset, commandStride)) return;
	DrawElementsIndirectCommandGL4Metal command = {};
	memcpy(&command, (const uint8_t *)commandBufferRef.contents + commandOffset, sizeof(command));
	if (!indirectCountsFitGLsizei(command.count, command.instance_count, "glDrawElementsIndirect")) return;
	const NSUInteger indexSize = type == GL_UNSIGNED_INT ? 4u : (type == GL_UNSIGNED_SHORT ? 2u : 1u);
	if ((uint64_t)command.first_index > (uint64_t)std::numeric_limits<GLintptr>::max() / indexSize) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glDrawElementsIndirect: firstIndex byte offset overflows GLintptr");
		return;
	}
	DrawCall dc = { mode, 0, (GLsizei)command.count, true, type,
		(GLintptr)((uint64_t)command.first_index * indexSize), (GLsizei)command.instance_count,
		command.base_vertex };
	dc.baseInstance = command.base_instance;
	executeDraw(dc, "glDrawElementsIndirect");
}

void glMultiDrawArraysIndirect(GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride) {
	if (!validIndirectDrawMode(mode, "glMultiDrawArraysIndirect")) return;
	if (drawcount < 0 || stride < 0) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (drawcount == 0) return;
	__unsafe_unretained id<MTLBuffer> commandBufferRef = nil;
	NSUInteger commandOffset = 0, commandStride = 0;
	if (!indirectCommandStorage("glMultiDrawArraysIndirect", indirect,
		sizeof(DrawArraysIndirectCommandGL4Metal), drawcount, stride,
		commandBufferRef, commandOffset, commandStride)) return;
	const uint8_t *commandBytes = (const uint8_t *)commandBufferRef.contents + commandOffset;
	for (GLsizei drawIndex = 0; drawIndex < drawcount; ++drawIndex) {
		DrawArraysIndirectCommandGL4Metal command = {};
		memcpy(&command, commandBytes + (NSUInteger)drawIndex * commandStride, sizeof(command));
		if (!indirectCountsFitGLsizei(command.count, command.instance_count, "glMultiDrawArraysIndirect")) return;
		DrawCall dc = { mode, (int64_t)command.first, (GLsizei)command.count, false, 0, 0,
			(GLsizei)command.instance_count, 0 };
		dc.baseInstance = command.base_instance;
		executeDraw(dc, "glMultiDrawArraysIndirect");
	}
}

void glMultiDrawElementsIndirect(GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride) {
	if (!validIndirectDrawMode(mode, "glMultiDrawElementsIndirect")) return;
	const VertexArray &drawVao = ctx.vao_objects[ctx.current_vao];
	if (drawVao.element_array_buffer_id == 0 && !drawVao.retains_deleted_element_buffer) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (type != GL_UNSIGNED_BYTE && type != GL_UNSIGNED_SHORT && type != GL_UNSIGNED_INT) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (drawcount < 0 || stride < 0) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (drawcount == 0) return;
	__unsafe_unretained id<MTLBuffer> commandBufferRef = nil;
	NSUInteger commandOffset = 0, commandStride = 0;
	if (!indirectCommandStorage("glMultiDrawElementsIndirect", indirect,
		sizeof(DrawElementsIndirectCommandGL4Metal), drawcount, stride,
		commandBufferRef, commandOffset, commandStride)) return;
	const uint8_t *commandBytes = (const uint8_t *)commandBufferRef.contents + commandOffset;
	const NSUInteger indexSize = type == GL_UNSIGNED_INT ? 4u : (type == GL_UNSIGNED_SHORT ? 2u : 1u);
	for (GLsizei drawIndex = 0; drawIndex < drawcount; ++drawIndex) {
		DrawElementsIndirectCommandGL4Metal command = {};
		memcpy(&command, commandBytes + (NSUInteger)drawIndex * commandStride, sizeof(command));
		if (!indirectCountsFitGLsizei(command.count, command.instance_count, "glMultiDrawElementsIndirect") ||
			(uint64_t)command.first_index > (uint64_t)std::numeric_limits<GLintptr>::max() / indexSize) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return;
		}
		DrawCall dc = { mode, 0, (GLsizei)command.count, true, type,
			(GLintptr)((uint64_t)command.first_index * indexSize), (GLsizei)command.instance_count,
			command.base_vertex };
		dc.baseInstance = command.base_instance;
		executeDraw(dc, "glMultiDrawElementsIndirect");
	}
}

// MARK: - Instanced

void glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei instancecount) {
	DrawCall dc = { mode, first, count, false, 0, 0, instancecount, 0 };
	executeDraw(dc, "glDrawArraysInstanced");
}

void glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, instancecount, 0 };
	executeDraw(dc, "glDrawElementsInstanced");
}

void glDrawArraysInstancedBaseInstance(GLenum mode, GLint first, GLsizei count,
		GLsizei instancecount, GLuint baseinstance) {
	DrawCall dc = { mode, first, count, false, 0, 0, instancecount, 0 };
	dc.baseInstance = baseinstance;
	executeDraw(dc, "glDrawArraysInstancedBaseInstance");
}

void glDrawElementsInstancedBaseInstance(GLenum mode, GLsizei count, GLenum type,
		const void *indices, GLsizei instancecount, GLuint baseinstance) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, instancecount, 0 };
	dc.baseInstance = baseinstance;
	executeDraw(dc, "glDrawElementsInstancedBaseInstance");
}

// MARK: - Base vertex

void glDrawElementsBaseVertex(GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, 1, basevertex };
	executeDraw(dc, "glDrawElementsBaseVertex");
}

void glDrawRangeElementsBaseVertex(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices, GLint basevertex) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, 1, basevertex };
	dc.hasRangeHint = true;
	dc.rangeHintStart = start;
	dc.rangeHintEnd = end;
	executeDraw(dc, "glDrawRangeElementsBaseVertex");
}

void glDrawElementsInstancedBaseVertex(GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, instancecount, basevertex };
	executeDraw(dc, "glDrawElementsInstancedBaseVertex");
}

void glDrawElementsInstancedBaseVertexBaseInstance(GLenum mode, GLsizei count, GLenum type,
		const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance) {
	DrawCall dc = { mode, 0, count, true, type, (GLintptr)(uintptr_t)indices, instancecount, basevertex };
	dc.baseInstance = baseinstance;
	executeDraw(dc, "glDrawElementsInstancedBaseVertexBaseInstance");
}

void glMultiDrawElementsBaseVertex(GLenum mode, const GLsizei *count, GLenum type, const void *const *indices, GLsizei drawcount, const GLint *basevertex) {
	if (drawcount < 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (drawcount == 0) return;
	if (!count || !indices || !basevertex) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glMultiDrawElementsBaseVertex: null parameter array");
		return;
	}
	for (GLsizei draw_index = 0; draw_index < drawcount; ++draw_index) {
		DrawCall dc = { mode, 0, count[draw_index], true, type,
			(GLintptr)(uintptr_t)indices[draw_index], 1, basevertex[draw_index] };
		executeDraw(dc, "glMultiDrawElementsBaseVertex");
	}
}
