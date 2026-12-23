//
// buffers.mm
// gl4metal
//
// Created by congcq on 17.10.26.
//

#import "buffers.h"

#import "sync.h"
#import "texture.h"

#include <limits>
#include <new>


// MARK: - Buffer objects

static bool isBufferTarget(GLenum target) {
	return target == GL_ARRAY_BUFFER || target == GL_ELEMENT_ARRAY_BUFFER ||
		target == GL_UNIFORM_BUFFER || target == GL_SHADER_STORAGE_BUFFER || target == GL_COPY_READ_BUFFER ||
		target == GL_COPY_WRITE_BUFFER || target == GL_PIXEL_PACK_BUFFER ||
		target == GL_PIXEL_UNPACK_BUFFER || target == GL_TEXTURE_BUFFER ||
		target == GL_DISPATCH_INDIRECT_BUFFER || target == GL_DRAW_INDIRECT_BUFFER;
}

// Track buffer use on the GL thread; completion callbacks must not touch MTLContext.
static uint32_t bufferUsePruneCounter = 0;
static bool commandBufferPending(id<MTLCommandBuffer> commandBuffer);

// Reuse retired shared buffers only after every recorded GPU use has completed.
struct BufferUseRange {
	NSUInteger begin = 0;
	NSUInteger end = 0; // exclusive
	id<MTLCommandBuffer> command_buffer = nil;
	id<MTLSharedEvent> event = nil;
	uint64_t event_value = 0;
};

static bool bufferUseRangePending(const BufferUseRange &range);

struct RetiredBufferStorage {
	id<MTLBuffer> buffer = nil;
	id<MTLCommandBuffer> command_buffer = nil;
	id<MTLSharedEvent> event = nil;
	uint64_t event_value = 0;
	uintptr_t device_identity = 0;
	// A GL buffer can be referenced by several in-flight command buffers, each
	// reading a different byte range. Keep all range fences with the retired store.
	std::vector<BufferUseRange> range_uses;
};

struct ReusableBufferStorage {
	id<MTLBuffer> buffer = nil;
	uintptr_t device_identity = 0;
};

struct BufferUploadFrameStats {
	uint64_t buffer_data_calls = 0;
	uint64_t buffer_sub_data_calls = 0;
	uint64_t bytes_uploaded = 0;
	uint64_t copy_on_write_renames = 0;
	uint64_t reused_allocations = 0;
	uint64_t partial_snapshot_bytes = 0;
	uint64_t gpu_waits = 0;
	uint64_t disjoint_range_writes = 0;
	uint64_t range_conflicts = 0;
	uint64_t whole_buffer_fallbacks = 0;
};

static thread_local std::vector<RetiredBufferStorage> retiredBufferStoragePool;
static thread_local std::unordered_map<GLuint, std::vector<BufferUseRange>> buffer_range_uses;
static thread_local std::vector<ReusableBufferStorage> reusableBufferStoragePool;
static thread_local NSUInteger bufferStoragePoolBytes = 0;
static thread_local BufferUploadFrameStats bufferUploadFrameStats;

static bool bufferUploadTraceEnabled(void) {
	static const bool enabled = [] {
		const char *value = std::getenv("GL4METAL_TRACE_BUFFER_UPLOADS");
		return value && value[0] == '1';
	}();
	return enabled;
}

static uintptr_t currentBufferDeviceIdentity(void) {
	return ctx.device ? (uintptr_t)(__bridge const void *)ctx.device : 0;
}

static NSUInteger bufferStoragePoolBudget(void) {
	return std::min(gl4metalCacheByteBudget(16u * 1024u * 1024u, 1u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(16u * 1024u * 1024u, 1u * 1024u * 1024u));
}

static NSUInteger bufferStoragePoolEntryLimit(void) {
	return gl4metalCacheEntryBudget(96, 8);
}

static bool bufferUseRangePending(const BufferUseRange &range) {
	if (commandBufferPending(range.command_buffer)) return true;
	if (range.event_value == 0) return false;
	return !range.event || range.event.signaledValue < range.event_value;
}

static bool bufferStorageRecordReady(const RetiredBufferStorage &entry) {
	const bool commandBufferReady = !commandBufferPending(entry.command_buffer);
	if (entry.event_value != 0 && !entry.event) return false;
	const bool eventReady = entry.event_value == 0 || entry.event.signaledValue >= entry.event_value;
	if (!commandBufferReady || !eventReady) return false;
	for (const BufferUseRange &range : entry.range_uses) {
		if (bufferUseRangePending(range)) return false;
	}
	return true;
}

static bool bufferHasTextureViews(GLuint buf_id) {
	for (const auto &entry : ctx.texture_objects) {
		const TextureObject &textureObject = entry.second;
		if (textureObject.target == GL_TEXTURE_BUFFER && textureObject.buffer_object == buf_id) return true;
	}
	return false;
}

// Deleted buffers can remain attached to non-current VAOs. Do not recycle their
// backing store while one of those VAOs still owns the old allocation.
static bool bufferHasRetainedVertexArrayStorage(GLuint buf_id) {
	for (const auto &vaoEntry : ctx.vao_objects) {
		const VertexArray &vao = vaoEntry.second;
		if (vao.retains_deleted_element_buffer && vao.element_array_buffer_id == buf_id) return true;
		for (const VertexBufferBinding &binding : vao.vertex_bindings) {
			if (binding.retains_deleted_buffer && binding.buffer == buf_id) return true;
		}
	}
	return false;
}

static void cacheReusableBufferStorage(id<MTLBuffer> buffer, uintptr_t device_identity) {
	if (!buffer || !ctx.device || device_identity != currentBufferDeviceIdentity() ||
		buffer.storageMode != MTLStorageModeShared) return;
	const NSUInteger allocationBytes = buffer.length;
	const NSUInteger budget = bufferStoragePoolBudget();
	const NSUInteger entryLimit = bufferStoragePoolEntryLimit();
	if (allocationBytes == 0 || allocationBytes > budget || bufferStoragePoolBytes > budget - allocationBytes ||
		reusableBufferStoragePool.size() + retiredBufferStoragePool.size() >= entryLimit) return;
	try {
		ReusableBufferStorage entry;
		entry.buffer = buffer;
		entry.device_identity = device_identity;
		reusableBufferStoragePool.push_back(std::move(entry));
		bufferStoragePoolBytes += allocationBytes;
	} catch (const std::bad_alloc &) {
		// Reuse is opportunistic; dropping the allocation is always safe.
	}
}

static void pruneBufferStoragePool(void) {
	const uintptr_t device_identity = currentBufferDeviceIdentity();
	for (auto it = retiredBufferStoragePool.begin(); it != retiredBufferStoragePool.end();) {
		if (it->device_identity != device_identity || !ctx.device) {
			bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, it->buffer ? it->buffer.length : 0);
			it = retiredBufferStoragePool.erase(it);
			continue;
		}
		if (bufferStorageRecordReady(*it)) {
			id<MTLBuffer> completedBuffer = it->buffer;
			const uintptr_t completedDevice = it->device_identity;
			bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, completedBuffer ? completedBuffer.length : 0);
			it = retiredBufferStoragePool.erase(it);
			cacheReusableBufferStorage(completedBuffer, completedDevice);
		} else {
			++it;
		}
	}
	for (auto it = reusableBufferStoragePool.begin(); it != reusableBufferStoragePool.end();) {
		if (it->device_identity != device_identity || !ctx.device) {
			bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, it->buffer ? it->buffer.length : 0);
			it = reusableBufferStoragePool.erase(it);
		} else {
			++it;
		}
	}
	const NSUInteger budget = bufferStoragePoolBudget();
	while (bufferStoragePoolBytes > budget && !reusableBufferStoragePool.empty()) {
		auto oldestEntry = reusableBufferStoragePool.begin();
		bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, oldestEntry->buffer ? oldestEntry->buffer.length : 0);
		reusableBufferStoragePool.erase(oldestEntry);
	}
	// If memory pressure grows while buffers are still in flight, stop retaining
	// those buffers for reuse. The command buffer/residency set still owns them until
	// GPU completion, so releasing our extra strong reference is safe.
	while (bufferStoragePoolBytes > budget && !retiredBufferStoragePool.empty()) {
		auto oldestEntry = retiredBufferStoragePool.begin();
		bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, oldestEntry->buffer ? oldestEntry->buffer.length : 0);
		retiredBufferStoragePool.erase(oldestEntry);
	}
	const NSUInteger entryLimit = bufferStoragePoolEntryLimit();
	while (reusableBufferStoragePool.size() + retiredBufferStoragePool.size() > entryLimit &&
		!reusableBufferStoragePool.empty()) {
		auto oldestEntry = reusableBufferStoragePool.begin();
		bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, oldestEntry->buffer ? oldestEntry->buffer.length : 0);
		reusableBufferStoragePool.erase(oldestEntry);
	}
	while (reusableBufferStoragePool.size() + retiredBufferStoragePool.size() > entryLimit &&
		!retiredBufferStoragePool.empty()) {
		auto oldestEntry = retiredBufferStoragePool.begin();
		bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, oldestEntry->buffer ? oldestEntry->buffer.length : 0);
		retiredBufferStoragePool.erase(oldestEntry);
	}
}

static id<MTLBuffer> acquireReusableBufferStorage(NSUInteger requiredLength) {
	if (!ctx.device || requiredLength == 0) return nil;
	pruneBufferStoragePool();
	auto bestEntry = reusableBufferStoragePool.end();
	const NSUInteger maximumReusableLength = requiredLength > std::numeric_limits<NSUInteger>::max() / 2
		? std::numeric_limits<NSUInteger>::max() : requiredLength * 2;
	for (auto it = reusableBufferStoragePool.begin(); it != reusableBufferStoragePool.end(); ++it) {
		if (!it->buffer || it->buffer.length < requiredLength || it->buffer.length > maximumReusableLength) continue;
		if (bestEntry == reusableBufferStoragePool.end() || it->buffer.length < bestEntry->buffer.length) bestEntry = it;
	}
	if (bestEntry == reusableBufferStoragePool.end()) return nil;
	id<MTLBuffer> buffer = bestEntry->buffer;
	bufferStoragePoolBytes -= std::min(bufferStoragePoolBytes, buffer.length);
	reusableBufferStoragePool.erase(bestEntry);
	++bufferUploadFrameStats.reused_allocations;
	return buffer;
}

static void retireBufferStorage(GLuint buf_id, id<MTLBuffer> buffer) {
	if (!buffer || !ctx.device) return;
	RetiredBufferStorage entry;
	entry.buffer = buffer;
	entry.device_identity = currentBufferDeviceIdentity();
	auto useIt = ctx.buffer_last_use.find(buf_id);
	if (useIt != ctx.buffer_last_use.end()) entry.command_buffer = useIt->second;
	auto eventIt = ctx.buffer_last_use_event_value.find(buf_id);
	if (eventIt != ctx.buffer_last_use_event_value.end()) {
		entry.event = ctx.metal4InteropEvent;
		entry.event_value = eventIt->second;
	}
	auto rangeIt = buffer_range_uses.find(buf_id);
	if (rangeIt != buffer_range_uses.end()) {
		entry.range_uses = std::move(rangeIt->second);
		buffer_range_uses.erase(rangeIt);
	}
	// Texture-buffer views and detached VAOs can still retain the old allocation.
	// In that case it is intentionally not pooled, but its range fences must not be
	// left attached to the GL name after that name receives a new backing store.
	if (bufferHasTextureViews(buf_id) || bufferHasRetainedVertexArrayStorage(buf_id)) return;
	const bool pending = commandBufferPending(entry.command_buffer) ||
		(entry.event_value != 0 && (!entry.event || entry.event.signaledValue < entry.event_value)) ||
		std::any_of(entry.range_uses.begin(), entry.range_uses.end(), [](const BufferUseRange &range) {
			return bufferUseRangePending(range);
		});
	if (!pending) {
		cacheReusableBufferStorage(buffer, entry.device_identity);
		return;
	}
	const NSUInteger allocationBytes = buffer.length;
	const NSUInteger budget = bufferStoragePoolBudget();
	const NSUInteger entryLimit = bufferStoragePoolEntryLimit();
	if (allocationBytes == 0 || allocationBytes > budget || bufferStoragePoolBytes > budget - allocationBytes ||
		reusableBufferStoragePool.size() + retiredBufferStoragePool.size() >= entryLimit) return;
	try {
		retiredBufferStoragePool.push_back(std::move(entry));
		bufferStoragePoolBytes += allocationBytes;
	} catch (const std::bad_alloc &) {
		// The in-flight command buffer retains its resource; do not propagate an OOM.
	}
}

void reportBufferUploadStats(void) {
	if (!bufferUploadTraceEnabled()) {
		bufferUploadFrameStats = BufferUploadFrameStats();
		return;
	}
	if (bufferUploadFrameStats.buffer_data_calls || bufferUploadFrameStats.buffer_sub_data_calls) {
		GL4METAL_LOG("[BufferUpload] glBufferData=%llu glBufferSubData=%llu uploaded=%lluKiB renames=%llu poolReuse=%llu partialSnapshot=%lluKiB gpuWaits=%llu pool=%lluKiB retired=%zu reusable=%zu",
			(unsigned long long)bufferUploadFrameStats.buffer_data_calls,
			(unsigned long long)bufferUploadFrameStats.buffer_sub_data_calls,
			(unsigned long long)(bufferUploadFrameStats.bytes_uploaded / 1024u),
			(unsigned long long)bufferUploadFrameStats.copy_on_write_renames,
			(unsigned long long)bufferUploadFrameStats.reused_allocations,
			(unsigned long long)(bufferUploadFrameStats.partial_snapshot_bytes / 1024u),
			(unsigned long long)bufferUploadFrameStats.gpu_waits,
			(unsigned long long)(bufferStoragePoolBytes / 1024u),
			retiredBufferStoragePool.size(), reusableBufferStoragePool.size());
	}
	if (bufferUploadFrameStats.disjoint_range_writes || bufferUploadFrameStats.range_conflicts ||
		bufferUploadFrameStats.whole_buffer_fallbacks) {
		GL4METAL_LOG("[BufferRange] disjointWrites=%llu conflicts=%llu wholeFallbacks=%llu trackedBuffers=%zu",
			(unsigned long long)bufferUploadFrameStats.disjoint_range_writes,
			(unsigned long long)bufferUploadFrameStats.range_conflicts,
			(unsigned long long)bufferUploadFrameStats.whole_buffer_fallbacks,
			buffer_range_uses.size());
	}
	bufferUploadFrameStats = BufferUploadFrameStats();
}

void markBufferMayBeGPUWritten(GLuint buf_id) {
	if (buf_id == 0) return;
	ctx.buffer_may_be_gpu_written.insert(buf_id);
	// Any cached CPU-derived vertex stream may no longer match GPU-written bytes.
	invalidateConvertedVertexBuffers(buf_id);
}

static bool commandBufferPending(id<MTLCommandBuffer> commandBuffer) {
	if (!commandBuffer) return false;
	const MTLCommandBufferStatus status = commandBuffer.status;
	return status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError;
}

static void pruneBufferUseRanges(GLuint buf_id) {
	auto it = buffer_range_uses.find(buf_id);
	if (it == buffer_range_uses.end()) return;
	auto &ranges = it->second;
	ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const BufferUseRange &range) {
		return !bufferUseRangePending(range);
	}), ranges.end());
	if (ranges.empty()) buffer_range_uses.erase(it);
}

static bool bufferHasPendingWholeGPUUse(GLuint buf_id) {
	auto eventIt = ctx.buffer_last_use_event_value.find(buf_id);
	if (eventIt != ctx.buffer_last_use_event_value.end()) {
		// A missing event cannot be interpreted as completion. Keep this path
		// conservative until the context/event association is restored or retired.
		if (!ctx.metal4InteropEvent) return true;
		if (eventIt->second > ctx.metal4InteropEvent.signaledValue) return true;
		ctx.buffer_last_use_event_value.erase(eventIt);
	}
	auto useIt = ctx.buffer_last_use.find(buf_id);
	if (useIt == ctx.buffer_last_use.end()) return false;
	if (commandBufferPending(useIt->second)) return true;
	ctx.buffer_last_use.erase(useIt);
	return false;
}

static bool bufferHasPendingRangeOverlap(GLuint buf_id, NSUInteger writeBegin, NSUInteger writeEnd) {
	if (writeBegin >= writeEnd) return false;
	pruneBufferUseRanges(buf_id);
	auto it = buffer_range_uses.find(buf_id);
	if (it == buffer_range_uses.end()) return false;
	for (const BufferUseRange &range : it->second) {
		if (range.begin < writeEnd && writeBegin < range.end) return true;
	}
	return false;
}

static bool bufferHasPendingGPUUse(GLuint buf_id) {
	if (bufferHasPendingWholeGPUUse(buf_id)) return true;
	pruneBufferUseRanges(buf_id);
	auto it = buffer_range_uses.find(buf_id);
	return it != buffer_range_uses.end() && !it->second.empty();
}

// Metal completion handlers are intentionally not used for GL state. Metal may invoke
// them on an arbitrary queue, including during GL context teardown. Prune completed
// command buffers lazily on the GL submission thread instead.
void pruneCompletedBufferUses(void) {
	for (auto it = ctx.buffer_last_use.begin(); it != ctx.buffer_last_use.end();) {
		if (!commandBufferPending(it->second)) it = ctx.buffer_last_use.erase(it);
		else ++it;
	}

	if (ctx.metal4InteropEvent) {
		const uint64_t completedValue = ctx.metal4InteropEvent.signaledValue;
		for (auto it = ctx.buffer_last_use_event_value.begin(); it != ctx.buffer_last_use_event_value.end();) {
			if (it->second <= completedValue) it = ctx.buffer_last_use_event_value.erase(it);
			else ++it;
		}
	}
	for (auto it = buffer_range_uses.begin(); it != buffer_range_uses.end();) {
		auto &ranges = it->second;
		ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const BufferUseRange &range) {
			return !bufferUseRangePending(range);
		}), ranges.end());
		if (ranges.empty()) it = buffer_range_uses.erase(it);
		else ++it;
	}
	pruneBufferStoragePool();
}

void waitForBufferGPUUse(GLuint buf_id);

static void markBufferUsedLegacy(GLuint buf_id) {
	if (buf_id == 0) return;
	if (ctx.metal4Enabled && ctx.currentMetal4CommandBuffer) {
		gl4metalMarkMetal4BufferUsed(buf_id);
		return;
	}
	id<MTLCommandBuffer> activeBuffer = ctx.currentCommandBuffer;
	if (!activeBuffer) return;
	auto useIt = ctx.buffer_last_use.find(buf_id);
	if (useIt == ctx.buffer_last_use.end() || !commandBufferPending(useIt->second) || useIt->second == activeBuffer) {
		ctx.buffer_last_use[buf_id] = activeBuffer;
	}
	// Do not replace a still-pending fence with a newer command buffer. The
	// range table below retains every in-flight whole-buffer use; this map remains
	// a conservative emergency fence if range metadata allocation fails.
}

static void markBufferUseFallback(GLuint buf_id) {
	if (buf_id == 0) return;
	++bufferUploadFrameStats.whole_buffer_fallbacks;
	// Keep this emergency path non-blocking: it can run while a draw/dispatch
	// encoder is being prepared. The ordinary path records every fence in the
	// range table; this legacy fence is only the last-resort metadata-OOM guard.
	markBufferUsedLegacy(buf_id);
}

void markBuffersUsed(const GLuint *buf_ids, size_t objectCount) {
	if (!buf_ids || objectCount == 0) return;
	const NSUInteger wholeLength = std::numeric_limits<NSUInteger>::max();
	for (size_t index = 0; index < objectCount; ++index) {
		const GLuint buf_id = buf_ids[index];
		if (buf_id == 0) continue;
		markBufferUsedLegacy(buf_id);
		// Keep whole-object consumers (UBO, SSBO, buffer textures, compute and
		// conservative fallbacks) in the same multi-command-buffer fence tracker.
		// A full interval overlaps every later CPU write to this GL buffer name.
		markBufferRangeUsed(buf_id, 0, wholeLength);
	}
	if (++bufferUsePruneCounter >= 128 || ctx.buffer_last_use.size() > 2048 ||
		ctx.buffer_last_use_event_value.size() > 2048 || buffer_range_uses.size() > 2048) {
		bufferUsePruneCounter = 0;
		pruneCompletedBufferUses();
	}
}

void markBufferUsed(GLuint buf_id) {
	markBuffersUsed(&buf_id, 1);
}

void markBufferUsedConservatively(GLuint buf_id) {
	if (buf_id == 0) return;
	++bufferUploadFrameStats.whole_buffer_fallbacks;
	// Represent an unknown fetch as a whole-buffer interval so multiple in-flight
	// command buffers remain visible to the hazard tracker. The range allocator's
	// own failure path falls back directly to markBufferUsedLegacy (no recursion).
	markBufferRangeUsed(buf_id, 0, std::numeric_limits<NSUInteger>::max());
}

void markBufferRangeUsed(GLuint buf_id, NSUInteger offset, NSUInteger length) {
	if (buf_id == 0 || length == 0) return;
	if (offset > std::numeric_limits<NSUInteger>::max() - length) {
		// An unrepresentable range must never make an overlapping write look safe.
		markBufferUseFallback(buf_id);
		return;
	}
	const NSUInteger unalignedEnd = offset + length;
	// Pad tracked reads to the common 64-byte CPU/GPU cache-line granularity.
	// The actual GL write remains byte-precise; this only makes hazard detection
	// conservative around neighbouring bytes that may share a hardware line.
	constexpr NSUInteger kHazardGranularity = 64;
	const NSUInteger rangeBegin = offset & ~(kHazardGranularity - 1u);
	const NSUInteger rangeEnd = unalignedEnd > std::numeric_limits<NSUInteger>::max() - (kHazardGranularity - 1u)
		? std::numeric_limits<NSUInteger>::max()
		: (unalignedEnd + (kHazardGranularity - 1u)) & ~(kHazardGranularity - 1u);
	BufferUseRange incoming;
	if (ctx.metal4Enabled && ctx.currentMetal4CommandBuffer) {
		incoming.event = ctx.metal4InteropEvent;
		incoming.event_value = ctx.metal4CurrentEventValue;
		if (!incoming.event || incoming.event_value == 0) {
			markBufferUseFallback(buf_id);
			return;
		}
	} else {
		incoming.command_buffer = ctx.currentCommandBuffer;
	}
	if (!incoming.command_buffer && incoming.event_value == 0) {
		// The resource is not attached to a submitted GPU workload yet. Do not
		// fabricate a fence; the caller will mark it again when a command buffer exists.
		return;
	}
	incoming.begin = rangeBegin;
	incoming.end = rangeEnd;
	pruneBufferUseRanges(buf_id);
	std::vector<BufferUseRange> *rangeList = nullptr;
	try {
		rangeList = &buffer_range_uses[buf_id];
	} catch (const std::bad_alloc &) {
		markBufferUseFallback(buf_id);
		return;
	}
	auto &ranges = *rangeList;
	// Coalesce overlapping/adjacent byte intervals belonging to the same fence.
	for (auto it = ranges.begin(); it != ranges.end();) {
		const bool sameCommandBuffer = it->command_buffer == incoming.command_buffer;
		const bool sameEvent = it->event == incoming.event && it->event_value == incoming.event_value;
		const bool touches = it->begin <= incoming.end && incoming.begin <= it->end;
		if (sameCommandBuffer && sameEvent && touches) {
			incoming.begin = std::min(incoming.begin, it->begin);
			incoming.end = std::max(incoming.end, it->end);
			it = ranges.erase(it);
		} else {
			++it;
		}
	}
	// Bound per-buffer metadata. Once there are too many disjoint intervals for
	// the same command buffer, conservatively collapse that fence to whole-store use.
	constexpr size_t kMaxRangesPerBuffer = 48;
	if (ranges.size() >= kMaxRangesPerBuffer) {
		ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [&](const BufferUseRange &range) {
			return range.command_buffer == incoming.command_buffer && range.event == incoming.event &&
				range.event_value == incoming.event_value;
		}), ranges.end());
		incoming.begin = 0;
		incoming.end = std::numeric_limits<NSUInteger>::max();
		++bufferUploadFrameStats.whole_buffer_fallbacks;
	}
	try {
		ranges.push_back(std::move(incoming));
	} catch (const std::bad_alloc &) {
		// Allocation failure falls back to the established whole-object fence.
		markBufferUseFallback(buf_id);
	}
	if (++bufferUsePruneCounter >= 128 || buffer_range_uses.size() > 2048) {
		bufferUsePruneCounter = 0;
		pruneCompletedBufferUses();
	}
}

static bool makeBufferWritableWithoutStall(GLuint buf_id, __strong id<MTLBuffer> &buffer,
	NSUInteger writeOffset, NSUInteger writeLength, bool preserveContents = true) {
	if (writeLength == 0) return true;
	// Never rename a mapped store: clients retain the address returned by
	// glMapBufferRange for the entire mapping lifetime. If an uncommon path reaches
	// this helper while persistently mapped, wait for outstanding GPU use and keep
	// the original allocation instead of invalidating that address.
	auto mappingIt = ctx.buffer_mapping_info.find(buf_id);
	if (mappingIt != ctx.buffer_mapping_info.end()) {
		const BufferMappingInfo &mapping = mappingIt->second;
		auto objectIt = ctx.buffer_objects.find(buf_id);
		if (!mapping.persistent || !(mapping.access & GL_MAP_WRITE_BIT) ||
			!mapping.storage || objectIt == ctx.buffer_objects.end() || objectIt->second != mapping.storage) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return false;
		}
		waitForBufferGPUUse(buf_id);
		objectIt = ctx.buffer_objects.find(buf_id);
		if (objectIt == ctx.buffer_objects.end() || objectIt->second != mapping.storage ||
			bufferHasPendingGPUUse(buf_id)) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("buffer update: could not safely update persistently mapped buffer %u", buf_id);
			return false;
		}
		buffer = mapping.storage;
		return true;
	}
	// A CPU update that is disjoint from all pending GPU-read intervals can share
	// the allocation safely. Only a real overlap (or a whole-object consumer) needs COW.
	if (writeOffset > std::numeric_limits<NSUInteger>::max() - writeLength) {
		++bufferUploadFrameStats.whole_buffer_fallbacks;
		if (!bufferHasPendingGPUUse(buf_id)) return true;
	} else {
		const bool wholeUsePending = bufferHasPendingWholeGPUUse(buf_id);
		const bool rangeOverlap = bufferHasPendingRangeOverlap(buf_id, writeOffset, writeOffset + writeLength);
		if (!wholeUsePending && !rangeOverlap) {
			auto pendingRanges = buffer_range_uses.find(buf_id);
			if (pendingRanges != buffer_range_uses.end() && !pendingRanges->second.empty())
				++bufferUploadFrameStats.disjoint_range_writes;
			return true;
		}
		if (rangeOverlap) ++bufferUploadFrameStats.range_conflicts;
	}
	// Rename read-only stores while prior draws use the old allocation. Keep the
	// synchronized path for buffers that may also be written by the GPU.
	const bool mayBeGPUWritten = ctx.buffer_may_be_gpu_written.find(buf_id) !=
		ctx.buffer_may_be_gpu_written.end();
	if (preserveContents && mayBeGPUWritten) {
		waitForBufferGPUUse(buf_id);
		if (!bufferHasPendingGPUUse(buf_id)) return true;
		// Never clone a store while an untracked GPU write could still be in flight.
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("buffer update: refusing to rename potentially GPU-written buffer %u while its last use is pending", buf_id);
		return false;
	}
	if (!ctx.device || !buffer || buffer.length > ctx.device.maxBufferLength) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	// GL exposes only the logical store size. A reused Metal allocation may have
	// extra capacity, so snapshot just the bytes GL can address instead of copying
	// allocator slack on every partial update.
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	const NSUInteger replacementLength = gl4metalBufferStorageAllocationLength(logicalLength);
	if (replacementLength > buffer.length) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("buffer update: logical size %llu exceeds Metal storage %llu for buffer %u",
			(unsigned long long)logicalLength, (unsigned long long)buffer.length, buf_id);
		return false;
	}
	id<MTLBuffer> oldBuffer = buffer;
	id<MTLBuffer> replacement = acquireReusableBufferStorage(replacementLength);
	if (!replacement) {
		replacement = [ctx.device newBufferWithLength:replacementLength options:MTLResourceStorageModeShared];
	}
	if (!replacement) {
		// Under memory pressure, avoid failing a small update solely because a
		// second copy of the whole store cannot be allocated. Waiting is the
		// last-resort path; it is reached only after the zero-stall COW path fails.
		waitForBufferGPUUse(buf_id);
		if (!bufferHasPendingGPUUse(buf_id)) return true;
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("buffer update: failed to rename or safely wait for in-flight buffer %u (%llu bytes)",
			buf_id, (unsigned long long)replacementLength);
		return false;
	}
	if (preserveContents && logicalLength != 0) {
		memcpy(replacement.contents, buffer.contents, (size_t)logicalLength);
		bufferUploadFrameStats.partial_snapshot_bytes += logicalLength;
	}
	retireBufferStorage(buf_id, oldBuffer);
	++bufferUploadFrameStats.copy_on_write_renames;
	ctx.buffer_objects[buf_id] = replacement;
	ctx.buffer_last_use.erase(buf_id);
	ctx.buffer_last_use_event_value.erase(buf_id);
	buffer_range_uses.erase(buf_id);
	buffer = replacement;
	refreshTextureBufferViews(buf_id);
	// Rebuild texture-buffer views against the new shared backing store before the
	// following CPU write so every texture view aliases the same storage allocation.
	auto refreshed = ctx.buffer_objects.find(buf_id);
	if (refreshed == ctx.buffer_objects.end() || !refreshed->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	buffer = refreshed->second;
	return true;
}

void waitForBufferGPUUse(GLuint buf_id) {
	// The whole-object fence is used by UBO/SSBO/texture-buffer paths and remains
	// deliberately conservative. Vertex/index draw ranges are waited independently.
	auto eventIt = ctx.buffer_last_use_event_value.find(buf_id);
	if (eventIt != ctx.buffer_last_use_event_value.end()) {
		const uint64_t targetValue = eventIt->second;
		if (targetValue > (ctx.metal4InteropEvent ? ctx.metal4InteropEvent.signaledValue : 0)) {
			++bufferUploadFrameStats.gpu_waits;
			if (ctx.currentMetal4CommandBuffer && ctx.metal4CurrentEventValue == targetValue) {
				gl4metalCommitMetal4Compute();
			}
			gl4metalWaitForMetal4Event(targetValue, UINT64_MAX);
		}
		auto completedIt = ctx.buffer_last_use_event_value.find(buf_id);
		if (completedIt != ctx.buffer_last_use_event_value.end() && completedIt->second == targetValue)
			ctx.buffer_last_use_event_value.erase(completedIt);
	}

	auto rangeIt = buffer_range_uses.find(buf_id);
	if (rangeIt != buffer_range_uses.end()) {
		std::vector<BufferUseRange> rangeUses = std::move(rangeIt->second);
		buffer_range_uses.erase(rangeIt);
		for (BufferUseRange &range : rangeUses) {
			if (range.event_value != 0 && (!range.event || range.event.signaledValue < range.event_value)) {
				++bufferUploadFrameStats.gpu_waits;
				if (ctx.currentMetal4CommandBuffer && ctx.metal4CurrentEventValue == range.event_value)
					gl4metalCommitMetal4Compute();
				gl4metalWaitForMetal4Event(range.event_value, UINT64_MAX);
			}
			if (commandBufferPending(range.command_buffer)) {
				++bufferUploadFrameStats.gpu_waits;
				if (range.command_buffer == ctx.currentCommandBuffer) flushCommandBuffer(false);
				[range.command_buffer waitUntilCompleted];
			}
		}
	}

	id<MTLCommandBuffer> lastUse = nil;
	auto useIt = ctx.buffer_last_use.find(buf_id);
	if (useIt == ctx.buffer_last_use.end()) return;
	lastUse = useIt->second;
	if (!commandBufferPending(lastUse)) {
		ctx.buffer_last_use.erase(useIt);
		return;
	}
	// If this is the still-open command buffer, submit it before waiting. Do not flush
	// unrelated work when the buffer was last used by an already committed command buffer.
	++bufferUploadFrameStats.gpu_waits;
	if (lastUse == ctx.currentCommandBuffer) flushCommandBuffer(false);
	[lastUse waitUntilCompleted];
	auto it = ctx.buffer_last_use.find(buf_id);
	if (it != ctx.buffer_last_use.end() && it->second == lastUse) ctx.buffer_last_use.erase(it);
}


void glGenBuffers(GLsizei n, GLuint *buffers) {
	if (n < 0 || (n > 0 && !buffers)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	GLsizei generated = 0;
	GLuint pendingName = 0;
	try {
		for (; generated < n; ++generated) {
			pendingName = ++ctx.next_buffer_id; // names start at 1, 0 is "no buffer"
			ctx.buffer_objects[pendingName] = nil; // name exists, storage comes with glBufferData
			gl4metalSetBufferLogicalSize(pendingName, 0);
			buffers[generated] = pendingName;
			pendingName = 0;
		}
	} catch (const std::bad_alloc &) {
		if (pendingName != 0) {
			ctx.buffer_objects.erase(pendingName);
			gl4metalEraseBufferLogicalSize(pendingName);
		}
		for (GLsizei i = generated; i < n; ++i) buffers[i] = 0;
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glGenBuffers: CPU name allocation failed after %d of %d names", generated, n);
	}
}

void glDeleteBuffers(GLsizei n, const GLuint *buffers) {
	if (n < 0 || (n > 0 && !buffers)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	for (GLsizei i = 0; i < n; i++) {
		const GLuint buf_id = buffers[i];
		if (buf_id == 0) continue;

		auto storageIt = ctx.buffer_objects.find(buf_id);
		__strong id<MTLBuffer> deletedStorage =
			(storageIt != ctx.buffer_objects.end()) ? storageIt->second : nil;
		const NSUInteger deletedLogicalSize = glBufferLogicalSize(buf_id);
		const GLuint currentVaoId = ctx.current_vao;
		bool detachedCurrentElement = false;

		// GL_ARRAY_BUFFER and the other generic targets are context bindings. The
		// element-array binding is VAO state, so update it from the current VAO below.
		for (auto &binding : ctx.bound_buffers) {
			if (binding.first != GL_ELEMENT_ARRAY_BUFFER && binding.second == buf_id) {
				binding.second = 0;
			}
		}

		for (auto &vaoEntry : ctx.vao_objects) {
			const bool isCurrentVao = vaoEntry.first == currentVaoId;
			VertexArray &vao = vaoEntry.second;
			if (vao.element_array_buffer_id == buf_id && !vao.retains_deleted_element_buffer) {
				if (isCurrentVao) {
					// Deletion detaches the buffer from container objects bound to this
					// context. The current VAO loses the EBO association; other VAOs keep
					// their reference and therefore must retain the old Metal storage.
					vao.element_array_buffer_id = 0;
					vao.retains_deleted_element_buffer = false;
					vao.retained_deleted_element_buffer = nil;
					vao.retained_deleted_element_buffer_size = 0;
					detachedCurrentElement = true;
				} else if (!vao.retains_deleted_element_buffer) {
					vao.retains_deleted_element_buffer = true;
					vao.retained_deleted_element_buffer = deletedStorage;
					vao.retained_deleted_element_buffer_size = deletedLogicalSize;
				}
			}
			for (VertexBufferBinding &vertexBinding : vao.vertex_bindings) {
				if (vertexBinding.buffer != buf_id || vertexBinding.retains_deleted_buffer) continue;
				if (isCurrentVao) {
					// Keep the attribute formats and associations. An enabled attribute
					// whose binding now names buffer 0 is rejected by executeDraw.
					vertexBinding.buffer = 0;
					vertexBinding.retains_deleted_buffer = false;
					vertexBinding.retained_deleted_buffer = nil;
					vertexBinding.retained_deleted_buffer_size = 0;
				} else {
					vertexBinding.retains_deleted_buffer = true;
					vertexBinding.retained_deleted_buffer = deletedStorage;
					vertexBinding.retained_deleted_buffer_size = deletedLogicalSize;
				}
			}
		}
		if (detachedCurrentElement) {
			ctx.bound_buffers[GL_ELEMENT_ARRAY_BUFFER] = 0;
		} else {
			auto currentVaoIt = ctx.vao_objects.find(currentVaoId);
			ctx.bound_buffers[GL_ELEMENT_ARRAY_BUFFER] =
				(currentVaoIt != ctx.vao_objects.end()) ? currentVaoIt->second.element_array_buffer_id : 0;
		}

		for (UniformBufferBinding &binding : ctx.uniform_buffer_bindings) {
			if (binding.buffer == buf_id) binding = UniformBufferBinding();
		}
		for (ShaderStorageBufferBinding &binding : ctx.shader_storage_buffer_bindings) {
			if (binding.buffer == buf_id) binding = ShaderStorageBufferBinding();
		}
		// Detach texture-buffer views as in the existing backend implementation.
		for (auto &textureEntry : ctx.texture_objects) {
			TextureObject &textureObject = textureEntry.second;
			if (textureObject.buffer_object == buf_id) {
				textureObject.buffer_object = 0;
				textureObject.buffer_sampler_type = 0;
				gl4metalSetTextureStorage(textureObject, nil);
				textureObject.width = 0;
				textureObject.height = 0;
			}
		}

		// If no non-current VAO retained this backing and all texture views were
		// detached, the old allocation can enter the same completion-gated pool.
		retireBufferStorage(buf_id, deletedStorage);

		// Drop the GL name immediately. Non-current VAOs hold strong references to
		// the old MTLBuffer in their own attachment records, so reusing this numeric
		// GL name creates a new buffer without changing those VAOs' backing storage.
		invalidateConvertedVertexBuffers(buf_id);
		ctx.buffer_last_use.erase(buf_id);
		ctx.buffer_last_use_event_value.erase(buf_id);
		buffer_range_uses.erase(buf_id);
		ctx.buffer_may_be_gpu_written.erase(buf_id);
		ctx.buffer_storage_info.erase(buf_id);
		ctx.buffer_mapping_info.erase(buf_id);
		ctx.buffer_objects.erase(buf_id);
		gl4metalEraseBufferLogicalSize(buf_id);

	}
}

GLboolean glIsBuffer(GLuint buffer) {
	return buffer != 0 && ctx.buffer_objects.find(buffer) != ctx.buffer_objects.end();
}

void glBindBuffer(GLenum target, GLuint buffer) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glBindBuffer: invalid target 0x%X", target);
		return;
	}
	if (buffer != 0 && ctx.buffer_objects.find(buffer) == ctx.buffer_objects.end()) {
		ctx.buffer_objects[buffer] = nil; // GL allows binding a name that was never generated
		gl4metalSetBufferLogicalSize(buffer, 0);
	}
	ctx.bound_buffers[target] = buffer;
	if (target == GL_ELEMENT_ARRAY_BUFFER) {
		VertexArray &vao = ctx.vao_objects[ctx.current_vao];
		vao.element_array_buffer_id = buffer; // element buffer binding is VAO state
		vao.retains_deleted_element_buffer = false;
		vao.retained_deleted_element_buffer = nil;
		vao.retained_deleted_element_buffer_size = 0;
	}
}

void glBindBufferBase(GLenum target, GLuint index, GLuint buffer) {
	const bool uniformTarget = target == GL_UNIFORM_BUFFER;
	const bool storageTarget = target == GL_SHADER_STORAGE_BUFFER;
	if (!uniformTarget && !storageTarget) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glBindBufferBase: unsupported target 0x%X", target);
		return;
	}
	const GLuint bindingCount = uniformTarget ? GL4METAL_MAX_UNIFORM_BUFFER_BINDINGS : GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS;
	if (index >= bindingCount) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindBufferBase: binding point %u is out of range", index);
		return;
	}
	if (buffer != 0 && ctx.buffer_objects.find(buffer) == ctx.buffer_objects.end()) {
		ctx.buffer_objects[buffer] = nil; // names are materialized on first bind, storage is allocated separately
		gl4metalSetBufferLogicalSize(buffer, 0);
	}
	if (uniformTarget) {
		UniformBufferBinding newBinding;
		newBinding.buffer = buffer;
		newBinding.offset = 0;
		newBinding.size = 0; // size 0 means the whole current store
		ctx.uniform_buffer_bindings[index] = newBinding;
	} else {
		ShaderStorageBufferBinding newBinding;
		newBinding.buffer = buffer;
		newBinding.offset = 0;
		newBinding.size = 0;
		ctx.shader_storage_buffer_bindings[index] = newBinding;
	}
	ctx.bound_buffers[target] = buffer;
}

void glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size) {
	const bool uniformTarget = target == GL_UNIFORM_BUFFER;
	const bool storageTarget = target == GL_SHADER_STORAGE_BUFFER;
	if (!uniformTarget && !storageTarget) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glBindBufferRange: unsupported target 0x%X", target);
		return;
	}
	const GLuint bindingCount = uniformTarget ? GL4METAL_MAX_UNIFORM_BUFFER_BINDINGS : GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS;
	if (index >= bindingCount) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindBufferRange: binding point %u is out of range", index);
		return;
	}
	if (buffer == 0) {
		// Match the indexed-binding unbind semantics without leaving a stale range behind.
		if (uniformTarget) ctx.uniform_buffer_bindings[index] = UniformBufferBinding();
		else ctx.shader_storage_buffer_bindings[index] = ShaderStorageBufferBinding();
		ctx.bound_buffers[target] = 0;
		return;
	}
	if (offset < 0 || size <= 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindBufferRange: offset must be non-negative and size must be positive (offset=%lld size=%lld)", (long long)offset, (long long)size);
		return;
	}
	// Keep UBO offsets at the advertised alignment and SSBO offsets std430-aligned.
	const GLintptr alignment = uniformTarget ? 256 : 16;
	if ((offset % alignment) != 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindBufferRange: offset %lld is not aligned to %lld bytes", (long long)offset, (long long)alignment);
		return;
	}
	auto object = ctx.buffer_objects.find(buffer);
	if (object == ctx.buffer_objects.end()) {
		ctx.buffer_objects[buffer] = nil;
		gl4metalSetBufferLogicalSize(buffer, 0);
		object = ctx.buffer_objects.find(buffer);
	}
	if (object == ctx.buffer_objects.end() || !object->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBindBufferRange: buffer %u has no data store", buffer);
		return;
	}
	const NSUInteger length = glBufferLogicalSize(buffer);
	const NSUInteger off = (NSUInteger)offset;
	const NSUInteger bytes = (NSUInteger)size;
	if (off > length || bytes > length - off) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindBufferRange: range %llu+%llu exceeds buffer %u length %llu",
			(unsigned long long)off, (unsigned long long)bytes, buffer, (unsigned long long)length);
		return;
	}
	if (uniformTarget) {
		UniformBufferBinding newBinding;
		newBinding.buffer = buffer;
		newBinding.offset = offset;
		newBinding.size = size;
		ctx.uniform_buffer_bindings[index] = newBinding;
	} else {
		ShaderStorageBufferBinding newBinding;
		newBinding.buffer = buffer;
		newBinding.offset = offset;
		newBinding.size = size;
		ctx.shader_storage_buffer_bindings[index] = newBinding;
	}
	ctx.bound_buffers[target] = buffer; // also the generic binding point
}

// MARK: - Buffer data

void glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (usage != GL_STREAM_DRAW && usage != GL_STREAM_READ && usage != GL_STREAM_COPY &&
		usage != GL_STATIC_DRAW && usage != GL_STATIC_READ && usage != GL_STATIC_COPY &&
		usage != GL_DYNAMIC_DRAW && usage != GL_DYNAMIC_READ && usage != GL_DYNAMIC_COPY) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	GLuint buf_id = boundBuffer(target);
	if (buf_id == 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBufferData: no buffer bound to target 0x%X", target);
		return;
	}
	if (ctx.buffer_storage_info.find(buf_id) != ctx.buffer_storage_info.end() ||
		ctx.buffer_mapping_info.find(buf_id) != ctx.buffer_mapping_info.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBufferData: immutable or mapped buffer %u cannot be re-specified", buf_id);
		return;
	}
	if (!ctx.device || size < 0 || (NSUInteger)size > ctx.device.maxBufferLength) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBufferData: invalid size %ld", (long)size);
		return;
	}

	// Reuse completed storage, but never overwrite an allocation still used by Metal.
	++bufferUploadFrameStats.buffer_data_calls;
	const NSUInteger logicalLength = (NSUInteger)size;
	NSUInteger length = gl4metalBufferStorageAllocationLength(logicalLength); // Metal rejects zero-length buffers
	auto existingIt = ctx.buffer_objects.find(buf_id);
	const bool hasExistingStorage = existingIt != ctx.buffer_objects.end() && existingIt->second;
	const bool existingPending = hasExistingStorage ? bufferHasPendingGPUUse(buf_id) : false;
	if (hasExistingStorage && existingIt->second.length >= length && !existingPending) {
		id<MTLBuffer> reusableBuffer = existingIt->second;
		if (data && size > 0) memcpy(reusableBuffer.contents, data, (size_t)size);
		bufferUploadFrameStats.bytes_uploaded += (uint64_t)std::max<GLsizeiptr>(size, 0);
		invalidateConvertedVertexBuffers(buf_id);
		ctx.buffer_last_use.erase(buf_id);
		ctx.buffer_last_use_event_value.erase(buf_id);
		buffer_range_uses.erase(buf_id);
		ctx.buffer_may_be_gpu_written.erase(buf_id);
		gl4metalSetBufferLogicalSize(buf_id, logicalLength);
		refreshTextureBufferViews(buf_id);
		return;
	}

	// Retire old storage before detaching it from the GL name. The pool holds it
	// only while a recorded GPU use is pending, then makes it available to later
	// chunk uploads within a strict iOS memory budget.
	id<MTLBuffer> oldBuffer = hasExistingStorage ? existingIt->second : nil;
	id<MTLBuffer> buffer = acquireReusableBufferStorage(length);
	if (!buffer) buffer = [ctx.device newBufferWithLength:length options:MTLResourceStorageModeShared];
	if (!buffer) {
		// If the old allocation has enough capacity, a blocking reuse is safer
		// than failing BufferData during a transient memory-pressure spike. The
		// old GL store is not overwritten until every recorded GPU use completes.
		if (oldBuffer && oldBuffer.contents && oldBuffer.length >= length) {
			waitForBufferGPUUse(buf_id);
			auto currentIt = ctx.buffer_objects.find(buf_id);
			if (!bufferHasPendingGPUUse(buf_id) && currentIt != ctx.buffer_objects.end() &&
				currentIt->second == oldBuffer) {
				if (data && size > 0) memcpy(oldBuffer.contents, data, (size_t)size);
				bufferUploadFrameStats.bytes_uploaded += (uint64_t)std::max<GLsizeiptr>(size, 0);
				invalidateConvertedVertexBuffers(buf_id);
				ctx.buffer_last_use.erase(buf_id);
				ctx.buffer_last_use_event_value.erase(buf_id);
				buffer_range_uses.erase(buf_id);
				ctx.buffer_may_be_gpu_written.erase(buf_id);
				gl4metalSetBufferLogicalSize(buf_id, logicalLength);
				refreshTextureBufferViews(buf_id);
				return;
			}
		}
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glBufferData: Metal allocation failed for %llu bytes; previous buffer storage preserved", (unsigned long long)length);
		return;
	}
	if (data && size > 0) memcpy(buffer.contents, data, (size_t)size);
	bufferUploadFrameStats.bytes_uploaded += (uint64_t)std::max<GLsizeiptr>(size, 0);
	if (oldBuffer) {
		retireBufferStorage(buf_id, oldBuffer);
		++bufferUploadFrameStats.copy_on_write_renames;
	}
	invalidateConvertedVertexBuffers(buf_id);
	ctx.buffer_last_use.erase(buf_id);
	ctx.buffer_last_use_event_value.erase(buf_id);
	buffer_range_uses.erase(buf_id);
	ctx.buffer_may_be_gpu_written.erase(buf_id);
	ctx.buffer_objects[buf_id] = buffer;
	gl4metalSetBufferLogicalSize(buf_id, logicalLength);
	refreshTextureBufferViews(buf_id);
}

void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBufferSubData: no buffer storage bound to target 0x%X", target);
		return;
	}
	id<MTLBuffer> buffer = it->second;
	auto storageIt = ctx.buffer_storage_info.find(buf_id);
	if (storageIt != ctx.buffer_storage_info.end() && !(storageIt->second.flags & GL_DYNAMIC_STORAGE_BIT)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBufferSubData: immutable buffer %u was not created with GL_DYNAMIC_STORAGE_BIT", buf_id);
		return;
	}
	auto mappingIt = ctx.buffer_mapping_info.find(buf_id);
	if (mappingIt != ctx.buffer_mapping_info.end() && !mappingIt->second.persistent) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glBufferSubData: buffer %u is mapped without persistent access", buf_id);
		return;
	}
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (offset < 0 || size < 0 || (NSUInteger)offset > logicalLength || (NSUInteger)size > logicalLength - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBufferSubData: range %ld+%ld is outside the buffer", (long)offset, (long)size);
		return;
	}
	if (size > 0) {
		if (!data) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("glBufferSubData: data is null for a non-empty update");
			return;
		}
		++bufferUploadFrameStats.buffer_sub_data_calls;
		bufferUploadFrameStats.bytes_uploaded += (uint64_t)size;
		const bool replacesWholeStore = offset == 0 && (NSUInteger)size == logicalLength;
		// A persistent mapping exposes the backing address to the client. Renaming
		// the Metal buffer here would leave that pointer referencing stale storage.
		// Persistent-map clients own the required GPU/CPU synchronization.
		const bool persistentlyMapped = mappingIt != ctx.buffer_mapping_info.end() && mappingIt->second.persistent;
		if (!persistentlyMapped && !makeBufferWritableWithoutStall(buf_id, buffer, (NSUInteger)offset, (NSUInteger)size,
			!replacesWholeStore)) return;
		invalidateConvertedVertexBuffers(buf_id);
		memcpy((uint8_t *)buffer.contents + (NSUInteger)offset, data, (size_t)size);
	}
}

void glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void *data) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glGetBufferSubData: no buffer storage bound to target 0x%X", target);
		return;
	}
	id<MTLBuffer> buffer = it->second;
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (offset < 0 || size < 0 || (NSUInteger)offset > logicalLength || (NSUInteger)size > logicalLength - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetBufferSubData: range %ld+%ld is outside the buffer", (long)offset, (long)size);
		return;
	}
	if (size > 0 && !data) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetBufferSubData: data is null for a non-empty read");
		return;
	}
	auto mappingIt = ctx.buffer_mapping_info.find(buf_id);
	if (mappingIt != ctx.buffer_mapping_info.end() && !mappingIt->second.persistent) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (size > 0) {
		waitForBufferGPUUse(buf_id);
		auto currentIt = ctx.buffer_objects.find(buf_id);
		if (currentIt == ctx.buffer_objects.end() || !currentIt->second) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return;
		}
		buffer = currentIt->second;
		memcpy(data, (const uint8_t *)buffer.contents + (NSUInteger)offset, (size_t)size);
	}
}

void glCopyBufferSubData(GLenum readTarget, GLenum writeTarget, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size) {
	if (!isBufferTarget(readTarget) || !isBufferTarget(writeTarget)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	auto src = ctx.buffer_objects.find(boundBuffer(readTarget));
	auto dst = ctx.buffer_objects.find(boundBuffer(writeTarget));
	if (src == ctx.buffer_objects.end() || dst == ctx.buffer_objects.end() || !src->second || !dst->second) {
		GL4METAL_LOG("glCopyBufferSubData: both targets need a buffer with storage");
		return;
	}
	id<MTLBuffer> from = src->second;
	id<MTLBuffer> to = dst->second;
	const NSUInteger sourceLogicalLength = glBufferLogicalSize(boundBuffer(readTarget));
	const NSUInteger destinationLogicalLength = glBufferLogicalSize(boundBuffer(writeTarget));
	if (readOffset < 0 || writeOffset < 0 || size < 0 || (NSUInteger)readOffset > sourceLogicalLength || (NSUInteger)size > sourceLogicalLength - (NSUInteger)readOffset || (NSUInteger)writeOffset > destinationLogicalLength || (NSUInteger)size > destinationLogicalLength - (NSUInteger)writeOffset) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glCopyBufferSubData: range does not fit the buffers");
		return;
	}
	const GLuint sourceName = boundBuffer(readTarget);
	const GLuint destinationName = boundBuffer(writeTarget);
	auto sourceMapping = ctx.buffer_mapping_info.find(sourceName);
	if (sourceMapping != ctx.buffer_mapping_info.end() && !sourceMapping->second.persistent) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glCopyBufferSubData: source buffer is mapped without persistent access");
		return;
	}
	auto destinationMapping = ctx.buffer_mapping_info.find(destinationName);
	if (destinationMapping != ctx.buffer_mapping_info.end() && !destinationMapping->second.persistent) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glCopyBufferSubData: destination buffer is mapped without persistent access");
		return;
	}
	// GL rejects overlapping copies within the same buffer; memmove would silently change that API behaviour.
	if (from == to && size > 0) {
		const NSUInteger r0 = (NSUInteger)readOffset, w0 = (NSUInteger)writeOffset, n = (NSUInteger)size;
		if (r0 < w0 + n && w0 < r0 + n) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("glCopyBufferSubData: overlapping ranges in the same buffer");
			return;
		}
	}
	// Use the Metal 4 copy path when available; retain the shared-memory fallback.
	if (size > 0) {
		const GLuint sourceName = boundBuffer(readTarget);
		const GLuint destinationName = boundBuffer(writeTarget);
		if (ctx.metal4Enabled && gl4metalMetal4CopyBuffer(from, (NSUInteger)readOffset,
			to, (NSUInteger)writeOffset, (NSUInteger)size)) {
			markBufferMayBeGPUWritten(destinationName);
			invalidateConvertedVertexBuffers(destinationName);
			markBufferUsed(sourceName);
			markBufferUsed(destinationName);
			return;
		}
		waitForBufferGPUUse(sourceName);
		auto sourceIt = ctx.buffer_objects.find(sourceName);
		if (sourceIt == ctx.buffer_objects.end() || !sourceIt->second) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return;
		}
		from = sourceIt->second;
		const bool persistentlyMappedDestination = destinationMapping != ctx.buffer_mapping_info.end() &&
			destinationMapping->second.persistent;
		if (!persistentlyMappedDestination &&
			!makeBufferWritableWithoutStall(destinationName, to, (NSUInteger)writeOffset, (NSUInteger)size)) return;
		if (sourceName == destinationName) from = to;
		invalidateConvertedVertexBuffers(destinationName);
		memmove((uint8_t *)to.contents + (NSUInteger)writeOffset, (const uint8_t *)from.contents + (NSUInteger)readOffset, (size_t)size);
	}
}

// MARK: - Mapping

static constexpr GLbitfield kKnownMapAccessBits = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
	GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_FLUSH_EXPLICIT_BIT |
	GL_MAP_UNSYNCHRONIZED_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;

static bool validateMapAccess(GLbitfield access, const BufferStorageInfo *storageInfo) {
	if ((access & ~kKnownMapAccessBits) != 0 || (access & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT)) == 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if ((access & GL_MAP_READ_BIT) &&
		(access & (GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_UNSYNCHRONIZED_BIT))) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if ((access & GL_MAP_INVALIDATE_RANGE_BIT) && (access & GL_MAP_INVALIDATE_BUFFER_BIT)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if ((access & GL_MAP_FLUSH_EXPLICIT_BIT) && !(access & GL_MAP_WRITE_BIT)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if ((access & GL_MAP_COHERENT_BIT) && !(access & GL_MAP_PERSISTENT_BIT)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if (storageInfo) {
		const GLbitfield permitted = storageInfo->flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
			GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
		const GLbitfield requested = access & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
			GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
		if ((requested & ~permitted) != 0) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return false;
		}
	} else if (access & (GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	return true;
}

static void *mapBufferRangeInternal(GLuint buf_id, GLintptr offset, GLsizeiptr length,
	GLbitfield access, bool legacyMap) {
	auto objectIt = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || objectIt == ctx.buffer_objects.end() || !objectIt->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return nullptr;
	}
	if (ctx.buffer_mapping_info.find(buf_id) != ctx.buffer_mapping_info.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return nullptr;
	}
	id<MTLBuffer> buffer = objectIt->second;
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (offset < 0 || length <= 0 || (NSUInteger)offset > logicalLength ||
		(NSUInteger)length > logicalLength - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE);
		return nullptr;
	}
	const auto storageIt = ctx.buffer_storage_info.find(buf_id);
	const BufferStorageInfo *storageInfo = storageIt == ctx.buffer_storage_info.end() ? nullptr : &storageIt->second;
	if (!validateMapAccess(access, storageInfo)) return nullptr;

	const bool persistent = (access & GL_MAP_PERSISTENT_BIT) != 0;
	if (!persistent) {
		if (access & GL_MAP_READ_BIT) {
			waitForBufferGPUUse(buf_id);
			objectIt = ctx.buffer_objects.find(buf_id);
			if (objectIt == ctx.buffer_objects.end() || !objectIt->second) {
				gl4metalSetError(GL_INVALID_OPERATION);
				return nullptr;
			}
			buffer = objectIt->second;
		} else {
			// INVALIDATE_RANGE discards only the mapped bytes; preserve the rest of
			// the GL store if a COW rename is needed. INVALIDATE_BUFFER may skip it all.
			const bool invalidateWholeBuffer = (access & GL_MAP_INVALIDATE_BUFFER_BIT) != 0;
			if (!makeBufferWritableWithoutStall(buf_id, buffer, (NSUInteger)offset, (NSUInteger)length, !invalidateWholeBuffer))
				return nullptr;
		}
	}
	const NSUInteger mapOffset = (NSUInteger)offset;
	const NSUInteger mapLength = (NSUInteger)length;
	if (!buffer || !buffer.contents || logicalLength > buffer.length ||
		mapOffset > buffer.length || mapLength > buffer.length - mapOffset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glMapBufferRange: backing storage is smaller than the GL-visible range for buffer %u", buf_id);
		return nullptr;
	}
	BufferMappingInfo mapping;
	mapping.storage = buffer;
	void *mappedPointer = (uint8_t *)mapping.storage.contents + mapOffset;
	mapping.pointer = mappedPointer;
	mapping.offset = offset;
	mapping.length = length;
	mapping.access = access;
	mapping.persistent = persistent;
	mapping.coherent = (access & GL_MAP_COHERENT_BIT) != 0;
	try {
		ctx.buffer_mapping_info.emplace(buf_id, mapping);
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return nullptr;
	}
	if (access & GL_MAP_WRITE_BIT) invalidateConvertedVertexBuffers(buf_id);
	(void)legacyMap;
	return mappedPointer;
}

void *glMapBuffer(GLenum target, GLenum access) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return nullptr; }
	GLbitfield mapAccess = 0;
	switch (access) {
		case GL_READ_ONLY: mapAccess = GL_MAP_READ_BIT; break;
		case GL_WRITE_ONLY: mapAccess = GL_MAP_WRITE_BIT; break;
		case GL_READ_WRITE: mapAccess = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT; break;
		default: gl4metalSetError(GL_INVALID_ENUM); return nullptr;
	}
	GLuint buf_id = boundBuffer(target);
	return mapBufferRangeInternal(buf_id, 0, (GLsizeiptr)glBufferLogicalSize(buf_id), mapAccess, true);
}

void *glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return nullptr;
	}
	return mapBufferRangeInternal(boundBuffer(target), offset, length, access, false);
}

void glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return; }
	const GLuint buf_id = boundBuffer(target);
	auto mapIt = ctx.buffer_mapping_info.find(buf_id);
	if (buf_id == 0 || mapIt == ctx.buffer_mapping_info.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	const BufferMappingInfo &mapping = mapIt->second;
	if (!(mapping.access & GL_MAP_WRITE_BIT) || !(mapping.access & GL_MAP_FLUSH_EXPLICIT_BIT)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0 || length < 0 || (NSUInteger)offset > (NSUInteger)mapping.length ||
		(NSUInteger)length > (NSUInteger)mapping.length - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	// MTLStorageModeShared is coherent for CPU writes on iOS. The explicit GL
	// flush is therefore a validation point plus vertex-conversion cache invalidation.
	invalidateConvertedVertexBuffers(buf_id);
}

GLboolean glUnmapBuffer(GLenum target) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return GL_FALSE; }
	const GLuint buf_id = boundBuffer(target);
	auto mapIt = ctx.buffer_mapping_info.find(buf_id);
	if (buf_id == 0 || mapIt == ctx.buffer_mapping_info.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return GL_FALSE;
	}
	if (mapIt->second.access & GL_MAP_WRITE_BIT) invalidateConvertedVertexBuffers(buf_id);
	ctx.buffer_mapping_info.erase(mapIt);
	return GL_TRUE;
}

// MARK: - Buffer queries

static GLint bufferSizeAsGLint(NSUInteger size) {
	return (GLint)std::min<NSUInteger>(size, (NSUInteger)std::numeric_limits<GLint>::max());
}

void glGetBufferParameteriv(GLenum target, GLenum pname, GLint *params) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); if (params) *params = 0; return; }
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	const GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		*params = 0;
		return;
	}
	const auto storageIt = ctx.buffer_storage_info.find(buf_id);
	const auto mapIt = ctx.buffer_mapping_info.find(buf_id);
	const bool immutable = storageIt != ctx.buffer_storage_info.end();
	const bool mapped = mapIt != ctx.buffer_mapping_info.end();
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	switch (pname) {
		case GL_BUFFER_SIZE: *params = bufferSizeAsGLint(logicalLength); break;
		case GL_BUFFER_USAGE: *params = GL_STATIC_DRAW; break;
		case GL_BUFFER_MAPPED: *params = mapped ? GL_TRUE : GL_FALSE; break;
		case GL_BUFFER_ACCESS: *params = mapped ? (((mapIt->second.access & GL_MAP_READ_BIT) && (mapIt->second.access & GL_MAP_WRITE_BIT))
			? GL_READ_WRITE : ((mapIt->second.access & GL_MAP_READ_BIT) ? GL_READ_ONLY : GL_WRITE_ONLY)) : 0; break;
		case GL_BUFFER_MAP_OFFSET: *params = mapped ? (GLint)mapIt->second.offset : 0; break;
		case GL_BUFFER_MAP_LENGTH: *params = mapped ? bufferSizeAsGLint((NSUInteger)mapIt->second.length) : 0; break;
		case GL_BUFFER_IMMUTABLE_STORAGE: *params = immutable ? GL_TRUE : GL_FALSE; break;
		case GL_BUFFER_STORAGE_FLAGS: *params = immutable ? (GLint)storageIt->second.flags : 0; break;
		case GL_BUFFER_ACCESS_FLAGS: *params = mapped ? (GLint)mapIt->second.access : 0; break;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("glGetBufferParameteriv: unhandled pname 0x%X", pname);
			*params = 0;
			break;
	}
}

void glGetBufferParameteri64v(GLenum target, GLenum pname, GLint64 *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); *params = 0; return; }
	const GLuint buf_id = boundBuffer(target);
	auto objectIt = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || objectIt == ctx.buffer_objects.end() || !objectIt->second) {
		*params = 0;
		return;
	}
	const auto mapIt = ctx.buffer_mapping_info.find(buf_id);
	switch (pname) {
		case GL_BUFFER_SIZE: *params = (GLint64)glBufferLogicalSize(buf_id); return;
		case GL_BUFFER_MAP_OFFSET: *params = mapIt != ctx.buffer_mapping_info.end() ? (GLint64)mapIt->second.offset : 0; return;
		case GL_BUFFER_MAP_LENGTH: *params = mapIt != ctx.buffer_mapping_info.end() ? (GLint64)mapIt->second.length : 0; return;
		default: {
			GLint value = 0;
			glGetBufferParameteriv(target, pname, &value);
			*params = value;
			return;
		}
	}
}

void glGetBufferPointerv(GLenum target, GLenum pname, void **params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (!isBufferTarget(target) || pname != GL_BUFFER_MAP_POINTER) {
		gl4metalSetError(GL_INVALID_ENUM);
		*params = nullptr;
		return;
	}
	const GLuint buf_id = boundBuffer(target);
	auto mapIt = ctx.buffer_mapping_info.find(buf_id);
	*params = mapIt != ctx.buffer_mapping_info.end() ? mapIt->second.pointer : nullptr;
}

// ARB_buffer_storage. Metal shared storage gives the CPU and GPU a common backing
// allocation; persistent/coherent mapping flags are therefore representable without
// shadow allocations. This extension is exposed only with the complete storage API.
void glBufferStorage(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return; }
	const GLbitfield allowedFlags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT |
		GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT | GL_CLIENT_STORAGE_BIT;
	if (size <= 0 || (flags & ~allowedFlags) != 0 ||
		((flags & GL_MAP_PERSISTENT_BIT) && !(flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT))) ||
		((flags & GL_MAP_COHERENT_BIT) && !(flags & GL_MAP_PERSISTENT_BIT))) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (!ctx.device || (uint64_t)size > (uint64_t)ctx.device.maxBufferLength ||
		(uint64_t)size > (uint64_t)std::numeric_limits<NSUInteger>::max()) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	const GLuint buf_id = boundBuffer(target);
	if (buf_id == 0) { gl4metalSetError(GL_INVALID_OPERATION); return; }
	if (ctx.buffer_storage_info.find(buf_id) != ctx.buffer_storage_info.end() ||
		ctx.buffer_mapping_info.find(buf_id) != ctx.buffer_mapping_info.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	auto existingIt = ctx.buffer_objects.find(buf_id);
	if (existingIt == ctx.buffer_objects.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	id<MTLBuffer> oldBuffer = existingIt->second;
	const NSUInteger logicalLength = (NSUInteger)size;
	const NSUInteger length = gl4metalBufferStorageAllocationLength(logicalLength);
	BufferStorageInfo storageInfo;
	storageInfo.flags = flags;
	try {
		ctx.buffer_storage_info.emplace(buf_id, storageInfo);
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return;
	}
	id<MTLBuffer> newBuffer = nil;
	const bool oldStoragePending = oldBuffer && bufferHasPendingGPUUse(buf_id);
	if (oldBuffer && oldBuffer.length >= length && !oldStoragePending) {
		newBuffer = oldBuffer;
	} else {
		newBuffer = acquireReusableBufferStorage(length);
		if (!newBuffer) newBuffer = [ctx.device newBufferWithLength:length options:MTLResourceStorageModeShared];
		if (!newBuffer && oldBuffer && oldBuffer.length >= length) {
			waitForBufferGPUUse(buf_id);
			auto currentIt = ctx.buffer_objects.find(buf_id);
			if (!bufferHasPendingGPUUse(buf_id) && currentIt != ctx.buffer_objects.end() && currentIt->second == oldBuffer)
				newBuffer = oldBuffer;
		}
	}
	if (!newBuffer || !newBuffer.contents) {
		ctx.buffer_storage_info.erase(buf_id);
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glBufferStorage: allocation failed for immutable buffer %u (%llu bytes)", buf_id, (unsigned long long)length);
		return;
	}
	if (data && logicalLength != 0) memcpy(newBuffer.contents, data, logicalLength);
	if (oldBuffer && oldBuffer != newBuffer) retireBufferStorage(buf_id, oldBuffer);
	ctx.buffer_objects[buf_id] = newBuffer;
	ctx.buffer_last_use.erase(buf_id);
	ctx.buffer_last_use_event_value.erase(buf_id);
	buffer_range_uses.erase(buf_id);
	ctx.buffer_may_be_gpu_written.erase(buf_id);
	invalidateConvertedVertexBuffers(buf_id);
	gl4metalSetBufferLogicalSize(buf_id, logicalLength);
	refreshTextureBufferViews(buf_id);
}

static bool clearBufferSubDataR8(GLuint buf_id, GLintptr offset, GLsizeiptr size,
	GLenum internalformat, GLenum format, GLenum type, const void *data) {
	if (internalformat != GL_R8 || format != GL_RED || type != GL_BYTE) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glClearBufferSubData: only GL_R8 / GL_RED / GL_BYTE is implemented on this backend");
		return false;
	}
	if (offset < 0 || size < 0) { gl4metalSetError(GL_INVALID_VALUE); return false; }
	auto objectIt = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || objectIt == ctx.buffer_objects.end() || !objectIt->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	const NSUInteger writeOffset = (NSUInteger)offset;
	const NSUInteger writeLength = (NSUInteger)size;
	if (writeOffset > logicalLength || writeLength > logicalLength - writeOffset) {
		gl4metalSetError(GL_INVALID_VALUE);
		return false;
	}
	if (writeLength == 0) return true;
	auto mappingIt = ctx.buffer_mapping_info.find(buf_id);
	if (mappingIt != ctx.buffer_mapping_info.end() && !mappingIt->second.persistent) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	id<MTLBuffer> buffer = objectIt->second;
	const bool persistentlyMapped = mappingIt != ctx.buffer_mapping_info.end() && mappingIt->second.persistent;
	const bool replacesWholeStore = writeOffset == 0 && writeLength == logicalLength;
	if (!persistentlyMapped && !makeBufferWritableWithoutStall(buf_id, buffer, writeOffset, writeLength, !replacesWholeStore)) return false;
	const int8_t signedValue = data ? *(const int8_t *)data : 0;
	// Iris initializes SSBOs with zero. Keep that exact path deterministic; the
	// signed-byte to normalized conversion is clamped for non-zero callers too.
	const uint8_t value = signedValue <= 0 ? 0u : (uint8_t)std::min<int>(255, (signedValue * 255 + 63) / 127);
	memset((uint8_t *)buffer.contents + writeOffset, value, writeLength);
	invalidateConvertedVertexBuffers(buf_id);
	return true;
}

void glClearBufferSubData(GLenum target, GLenum internalformat, GLintptr offset, GLsizeiptr size,
	GLenum format, GLenum type, const void *data) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return; }
	clearBufferSubDataR8(boundBuffer(target), offset, size, internalformat, format, type, data);
}

void glClearBufferData(GLenum target, GLenum internalformat, GLenum format, GLenum type, const void *data) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return; }
	const GLuint buf_id = boundBuffer(target);
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	clearBufferSubDataR8(buf_id, 0, (GLsizeiptr)logicalLength, internalformat, format, type, data);
}
