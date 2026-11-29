//
// buffers.mm
// gl4metal
//
// Created by congcq on 17.10.26.
//

#import "buffers.h"

#import "sync.h"
#import "texture.h"
#import "framebuffer.h"

#include <limits>
#include <new>
#include <cstring>
#include <map>
#include <iterator>


// MARK: - Buffer objects

static bool isBufferTarget(GLenum target) {
	return target == GL_ARRAY_BUFFER || target == GL_ELEMENT_ARRAY_BUFFER ||
		target == GL_UNIFORM_BUFFER || target == GL_SHADER_STORAGE_BUFFER || target == GL_COPY_READ_BUFFER ||
		target == GL_COPY_WRITE_BUFFER || target == GL_PIXEL_PACK_BUFFER ||
		target == GL_PIXEL_UNPACK_BUFFER || target == GL_TEXTURE_BUFFER ||
		target == GL_DISPATCH_INDIRECT_BUFFER;
}

// GL4Metal's MTLContext is single-thread-affine just like the current OpenGL context.
// Keep last-use tracking on the GL submission thread; never mutate MTLContext from a
// Metal completion callback. This avoids callback/context teardown races and removes a
// mutex from the per-draw hot path.
static uint32_t bufferUsePruneCounter = 0;
static bool commandBufferPending(id<MTLCommandBuffer> commandBuffer);
static void markBufferUsedLegacy(GLuint buf_id);

// Recycle retired shared-storage allocations after their last GPU use completes.
// Minecraft's chunk renderer can replace many vertex/index stores in a short burst;
// allocating a brand-new MTLBuffer for every in-flight rename creates avoidable
// allocator churn and temporarily increases the app's physical footprint.
struct BufferUseFence {
	id<MTLCommandBuffer> command_buffer = nil;
	id<MTLSharedEvent> event = nil;
	uint64_t event_value = 0;
	// Ordered, coalesced half-open intervals. One fence can protect many disjoint
	// vertex slices without turning the entire GL store into a false hazard.
	std::map<NSUInteger, NSUInteger> intervals;
};

static bool bufferUseFencePending(const BufferUseFence &fence);

struct RetiredBufferStorage {
	id<MTLBuffer> buffer = nil;
	id<MTLCommandBuffer> command_buffer = nil;
	id<MTLSharedEvent> event = nil;
	uint64_t event_value = 0;
	uintptr_t device_identity = 0;
	// A GL buffer can be referenced by several in-flight command buffers, each
	// reading a different byte range. Keep all range fences with the retired store.
	std::vector<BufferUseFence> range_uses;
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
	uint64_t whole_buffer_consumers = 0;
	uint64_t fallback_unknown_vertex_range = 0;
	uint64_t fallback_invalid_vertex_fetch = 0;
	uint64_t fallback_index_scan_limit = 0;
	uint64_t fallback_index_scan_unavailable = 0;
	uint64_t fallback_unsupported_index_type = 0;
	uint64_t fallback_interval_limit = 0;
	uint64_t fallback_metadata_oom = 0;
	uint64_t fallback_missing_fence = 0;
	uint64_t fallback_sparse_index_coarsened = 0;
	uint64_t staged_updates = 0;
	uint64_t staged_bytes = 0;
	uint64_t staged_fallbacks = 0;
};

struct BufferSubDataStagingArena {
	id<MTLCommandBuffer> command_buffer = nil;
	id<MTLBuffer> buffer = nil;
	NSUInteger used = 0;
	uintptr_t device_identity = 0;
};

static thread_local std::vector<RetiredBufferStorage> retiredBufferStoragePool;
static thread_local std::unordered_map<GLuint, std::vector<BufferUseFence>> buffer_range_uses;
// Staged blits are GPU writes to shared storage. Keep their fences separately so
// CPU mapping/readback waits for the write to become visible, while subsequent
// GL_ARRAY_BUFFER updates can still be queued as later blits without stalling.
static thread_local std::unordered_map<GLuint, std::vector<BufferUseFence>> buffer_staged_write_uses;
static thread_local std::vector<ReusableBufferStorage> reusableBufferStoragePool;
static thread_local std::vector<BufferSubDataStagingArena> bufferSubDataStagingArenas;
static thread_local NSUInteger bufferStoragePoolBytes = 0;
static thread_local NSUInteger bufferSubDataStagingPoolBytes = 0;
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

static bool bufferUseFencePending(const BufferUseFence &fence) {
	if (commandBufferPending(fence.command_buffer)) return true;
	if (fence.event_value == 0) return false;
	return !fence.event || fence.event.signaledValue < fence.event_value;
}

static bool bufferStorageRecordReady(const RetiredBufferStorage &entry) {
	const bool commandBufferReady = !commandBufferPending(entry.command_buffer);
	if (entry.event_value != 0 && !entry.event) return false;
	const bool eventReady = entry.event_value == 0 || entry.event.signaledValue >= entry.event_value;
	if (!commandBufferReady || !eventReady) return false;
	for (const BufferUseFence &fence : entry.range_uses) {
		if (bufferUseFencePending(fence)) return false;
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
		for (const VertexAttrib &attrib : vao.attribs) {
			if (attrib.retains_deleted_buffer && attrib.bound_vbo == buf_id) return true;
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
		std::any_of(entry.range_uses.begin(), entry.range_uses.end(), [](const BufferUseFence &fence) {
			return bufferUseFencePending(fence);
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
		bufferUploadFrameStats.whole_buffer_fallbacks || bufferUploadFrameStats.whole_buffer_consumers ||
		bufferUploadFrameStats.fallback_unknown_vertex_range || bufferUploadFrameStats.fallback_invalid_vertex_fetch ||
		bufferUploadFrameStats.fallback_index_scan_limit || bufferUploadFrameStats.fallback_index_scan_unavailable ||
		bufferUploadFrameStats.fallback_unsupported_index_type || bufferUploadFrameStats.fallback_interval_limit ||
		bufferUploadFrameStats.fallback_metadata_oom || bufferUploadFrameStats.fallback_missing_fence ||
		bufferUploadFrameStats.fallback_sparse_index_coarsened) {
		GL4METAL_LOG("[BufferRange] disjointWrites=%llu conflicts=%llu wholeFallbacks=%llu wholeConsumers=%llu trackedBuffers=%zu",
			(unsigned long long)bufferUploadFrameStats.disjoint_range_writes,
			(unsigned long long)bufferUploadFrameStats.range_conflicts,
			(unsigned long long)bufferUploadFrameStats.whole_buffer_fallbacks,
			(unsigned long long)bufferUploadFrameStats.whole_buffer_consumers,
			buffer_range_uses.size());
		GL4METAL_LOG("[BufferRangeFallback] unknownVertex=%llu invalidFetch=%llu indexScanLimit=%llu indexScanUnavailable=%llu unsupportedIndex=%llu intervalLimit=%llu metadataOOM=%llu missingFence=%llu sparseIndexCoarsened=%llu",
			(unsigned long long)bufferUploadFrameStats.fallback_unknown_vertex_range,
			(unsigned long long)bufferUploadFrameStats.fallback_invalid_vertex_fetch,
			(unsigned long long)bufferUploadFrameStats.fallback_index_scan_limit,
			(unsigned long long)bufferUploadFrameStats.fallback_index_scan_unavailable,
			(unsigned long long)bufferUploadFrameStats.fallback_unsupported_index_type,
			(unsigned long long)bufferUploadFrameStats.fallback_interval_limit,
			(unsigned long long)bufferUploadFrameStats.fallback_metadata_oom,
			(unsigned long long)bufferUploadFrameStats.fallback_missing_fence,
			(unsigned long long)bufferUploadFrameStats.fallback_sparse_index_coarsened);
	}
	if (bufferUploadFrameStats.staged_updates || bufferUploadFrameStats.staged_fallbacks) {
		GL4METAL_LOG("[BufferStage] updates=%llu bytes=%lluKiB fallbacks=%llu stagingPool=%lluKiB stagedWriteBuffers=%zu",
			(unsigned long long)bufferUploadFrameStats.staged_updates,
			(unsigned long long)(bufferUploadFrameStats.staged_bytes / 1024u),
			(unsigned long long)bufferUploadFrameStats.staged_fallbacks,
			(unsigned long long)(bufferSubDataStagingPoolBytes / 1024u),
			buffer_staged_write_uses.size());
	}
	bufferUploadFrameStats = BufferUploadFrameStats();
}

void markBufferMayBeGPUWritten(GLuint buf_id) {
	if (buf_id != 0) ctx.buffer_may_be_gpu_written.insert(buf_id);
}

static bool commandBufferPending(id<MTLCommandBuffer> commandBuffer) {
	if (!commandBuffer) return false;
	const MTLCommandBufferStatus status = commandBuffer.status;
	return status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError;
}

static void pruneBufferUseFenceMap(std::unordered_map<GLuint, std::vector<BufferUseFence>> &fenceMap,
	GLuint buf_id) {
	auto it = fenceMap.find(buf_id);
	if (it == fenceMap.end()) return;
	auto &fences = it->second;
	fences.erase(std::remove_if(fences.begin(), fences.end(), [](const BufferUseFence &fence) {
		return !bufferUseFencePending(fence);
	}), fences.end());
	if (fences.empty()) fenceMap.erase(it);
}

static void pruneBufferUseRanges(GLuint buf_id) {
	pruneBufferUseFenceMap(buffer_range_uses, buf_id);
}

static void countBufferRangeFallback(BufferRangeFallbackReason reason) {
	switch (reason) {
		case BufferRangeFallbackReason::UnknownVertexRange:
			++bufferUploadFrameStats.fallback_unknown_vertex_range;
			break;
		case BufferRangeFallbackReason::InvalidVertexFetch:
			++bufferUploadFrameStats.fallback_invalid_vertex_fetch;
			break;
		case BufferRangeFallbackReason::IndexScanLimit:
			++bufferUploadFrameStats.fallback_index_scan_limit;
			break;
		case BufferRangeFallbackReason::IndexScanUnavailable:
			++bufferUploadFrameStats.fallback_index_scan_unavailable;
			break;
		case BufferRangeFallbackReason::UnsupportedIndexType:
			++bufferUploadFrameStats.fallback_unsupported_index_type;
			break;
		case BufferRangeFallbackReason::IntervalLimit:
			++bufferUploadFrameStats.fallback_interval_limit;
			break;
		case BufferRangeFallbackReason::MetadataAllocation:
			++bufferUploadFrameStats.fallback_metadata_oom;
			break;
		case BufferRangeFallbackReason::MissingFence:
			++bufferUploadFrameStats.fallback_missing_fence;
			break;
		case BufferRangeFallbackReason::SparseIndexRangeCoarsened:
			++bufferUploadFrameStats.fallback_sparse_index_coarsened;
			break;
	}
}

void noteBufferRangeCoarsening(BufferRangeFallbackReason reason) {
	countBufferRangeFallback(reason);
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

static bool intervalMapOverlaps(const std::map<NSUInteger, NSUInteger> &intervals,
	NSUInteger writeBegin, NSUInteger writeEnd) {
	if (writeBegin >= writeEnd || intervals.empty()) return false;
	auto intervalIt = intervals.lower_bound(writeBegin);
	if (intervalIt != intervals.begin()) {
		const auto previousIt = std::prev(intervalIt);
		if (previousIt->second > writeBegin) return true;
	}
	return intervalIt != intervals.end() && intervalIt->first < writeEnd;
}

static bool bufferHasPendingRangeOverlap(GLuint buf_id, NSUInteger writeBegin, NSUInteger writeEnd) {
	if (writeBegin >= writeEnd) return false;
	pruneBufferUseRanges(buf_id);
	auto fenceIt = buffer_range_uses.find(buf_id);
	if (fenceIt == buffer_range_uses.end()) return false;
	for (const BufferUseFence &fence : fenceIt->second) {
		if (intervalMapOverlaps(fence.intervals, writeBegin, writeEnd)) return true;
	}
	return false;
}

static bool bufferHasPendingGPUUse(GLuint buf_id) {
	if (bufferHasPendingWholeGPUUse(buf_id)) return true;
	pruneBufferUseRanges(buf_id);
	auto fenceIt = buffer_range_uses.find(buf_id);
	return fenceIt != buffer_range_uses.end() && !fenceIt->second.empty();
}

static bool addBufferUseInterval(std::vector<BufferUseFence> &fences, BufferUseFence incoming,
	NSUInteger rangeBegin, NSUInteger rangeEnd) {
	auto fenceIt = std::find_if(fences.begin(), fences.end(), [&](const BufferUseFence &candidate) {
		return candidate.command_buffer == incoming.command_buffer &&
			candidate.event == incoming.event && candidate.event_value == incoming.event_value;
	});
	if (fenceIt == fences.end()) {
		try {
			fences.push_back(std::move(incoming));
			fenceIt = std::prev(fences.end());
		} catch (const std::bad_alloc &) {
			return false;
		}
	}

	auto &intervals = fenceIt->intervals;
	auto firstIt = intervals.lower_bound(rangeBegin);
	if (firstIt != intervals.begin()) {
		auto previousIt = std::prev(firstIt);
		if (previousIt->second >= rangeBegin) firstIt = previousIt;
	}
	NSUInteger mergedBegin = rangeBegin;
	NSUInteger mergedEnd = rangeEnd;
	auto scanIt = firstIt;
	while (scanIt != intervals.end() && scanIt->first <= mergedEnd) {
		if (scanIt->second < mergedBegin) {
			++scanIt;
			continue;
		}
		mergedBegin = std::min(mergedBegin, scanIt->first);
		mergedEnd = std::max(mergedEnd, scanIt->second);
		++scanIt;
	}

	if (firstIt == scanIt) {
		try {
			intervals.emplace_hint(scanIt, mergedBegin, mergedEnd);
		} catch (const std::bad_alloc &) {
			return false;
		}
	} else if (firstIt->first <= mergedBegin) {
		// Reuse the first overlapping node so merging adjacent intervals does not
		// allocate. Its start is already <= mergedBegin by construction.
		auto keepIt = firstIt;
		keepIt->second = mergedEnd;
		for (auto eraseIt = std::next(keepIt); eraseIt != scanIt;) {
			eraseIt = intervals.erase(eraseIt);
		}
	} else {
		// The new range starts before the first overlapping interval. Insert it
		// before removing old nodes; allocation failure leaves the old hazards intact.
		try {
			intervals.emplace(mergedBegin, mergedEnd);
		} catch (const std::bad_alloc &) {
			return false;
		}
		for (auto eraseIt = firstIt; eraseIt != scanIt;) eraseIt = intervals.erase(eraseIt);
	}

	// Keep interval metadata bounded without prematurely widening to the whole
	// GL store. 2048 separated intervals per command-buffer fence are far above
	// the previous 48-entry limit; only pathological buffers collapse to whole.
	constexpr size_t kMaxIntervalsPerFence = 2048;
	if (intervals.size() > kMaxIntervalsPerFence) {
		auto wholeIt = intervals.find(0);
		if (wholeIt != intervals.end()) {
			wholeIt->second = std::numeric_limits<NSUInteger>::max();
			intervals.erase(std::next(wholeIt), intervals.end());
		} else {
			try {
				auto insertedIt = intervals.emplace(0, std::numeric_limits<NSUInteger>::max()).first;
				intervals.erase(std::next(insertedIt), intervals.end());
			} catch (const std::bad_alloc &) {
				return false;
			}
		}
		++bufferUploadFrameStats.whole_buffer_fallbacks;
		countBufferRangeFallback(BufferRangeFallbackReason::IntervalLimit);
	}
	return true;
}

static BufferUseFence currentBufferUseFence(void) {
	BufferUseFence incoming;
	if (ctx.metal4Enabled && ctx.currentMetal4CommandBuffer) {
		incoming.event = ctx.metal4InteropEvent;
		incoming.event_value = ctx.metal4CurrentEventValue;
	} else {
		incoming.command_buffer = ctx.currentCommandBuffer;
	}
	return incoming;
}

static void recordBufferUseFallback(GLuint buf_id, BufferRangeFallbackReason reason) {
	if (buf_id == 0) return;
	++bufferUploadFrameStats.whole_buffer_fallbacks;
	countBufferRangeFallback(reason);
	// The legacy record is a conservative last-resort fence. It tracks the newest
	// ordered queue submission, which subsumes earlier command buffers on that queue.
	markBufferUsedLegacy(buf_id);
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
	auto pruneMap = [](std::unordered_map<GLuint, std::vector<BufferUseFence>> &fenceMap) {
		for (auto it = fenceMap.begin(); it != fenceMap.end();) {
			auto &fences = it->second;
			fences.erase(std::remove_if(fences.begin(), fences.end(), [](const BufferUseFence &fence) {
				return !bufferUseFencePending(fence);
			}), fences.end());
			if (fences.empty()) it = fenceMap.erase(it);
			else ++it;
		}
	};
	pruneMap(buffer_range_uses);
	pruneMap(buffer_staged_write_uses);

	// A staging allocation is reusable only after the command buffer that reads it
	// has completed. Keep a small bounded pool for the iPhone/iPad upload path.
	const uintptr_t deviceIdentity = currentBufferDeviceIdentity();
	for (BufferSubDataStagingArena &arena : bufferSubDataStagingArenas) {
		if (arena.device_identity != deviceIdentity || !ctx.device) {
			bufferSubDataStagingPoolBytes -= std::min(bufferSubDataStagingPoolBytes,
				arena.buffer ? arena.buffer.length : 0);
			arena.buffer = nil;
			arena.command_buffer = nil;
			arena.used = 0;
			arena.device_identity = deviceIdentity;
		} else if (arena.command_buffer && !commandBufferPending(arena.command_buffer)) {
			arena.command_buffer = nil;
			arena.used = 0;
		}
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
	// Classic command buffers are submitted serially to one MTLCommandQueue.
	// Keeping the newest fence means a fallback wait covers all earlier submissions.
	ctx.buffer_last_use[buf_id] = activeBuffer;
}

static void markBufferUseFallback(GLuint buf_id) {
	recordBufferUseFallback(buf_id, BufferRangeFallbackReason::MetadataAllocation);
}

void markBuffersUsed(const GLuint *buf_ids, size_t objectCount) {
	if (!buf_ids || objectCount == 0) return;
	const NSUInteger wholeLength = std::numeric_limits<NSUInteger>::max();
	for (size_t index = 0; index < objectCount; ++index) {
		const GLuint buf_id = buf_ids[index];
		if (buf_id == 0) continue;
		++bufferUploadFrameStats.whole_buffer_consumers;
		markBufferUsedLegacy(buf_id);
		BufferUseFence incoming = currentBufferUseFence();
		if (!incoming.command_buffer && incoming.event_value == 0) continue;
		try {
			auto &fences = buffer_range_uses[buf_id];
			if (!addBufferUseInterval(fences, std::move(incoming), 0, wholeLength))
				markBufferUseFallback(buf_id);
		} catch (const std::bad_alloc &) {
			markBufferUseFallback(buf_id);
		}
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

void markBufferUsedConservatively(GLuint buf_id, BufferRangeFallbackReason reason) {
	if (buf_id == 0) return;
	++bufferUploadFrameStats.whole_buffer_fallbacks;
	countBufferRangeFallback(reason);
	BufferUseFence incoming = currentBufferUseFence();
	if (!incoming.command_buffer && incoming.event_value == 0) {
		markBufferUsedLegacy(buf_id);
		return;
	}
	try {
		auto &fences = buffer_range_uses[buf_id];
		if (!addBufferUseInterval(fences, std::move(incoming), 0, std::numeric_limits<NSUInteger>::max()))
			markBufferUseFallback(buf_id);
	} catch (const std::bad_alloc &) {
		markBufferUseFallback(buf_id);
	}
}

void markBufferRangeUsed(GLuint buf_id, NSUInteger offset, NSUInteger length) {
	if (buf_id == 0 || length == 0) return;
	if (offset > std::numeric_limits<NSUInteger>::max() - length) {
		// An unrepresentable range must never make an overlapping write look safe.
		recordBufferUseFallback(buf_id, BufferRangeFallbackReason::InvalidVertexFetch);
		return;
	}
	const NSUInteger unalignedEnd = offset + length;
	// Keep 64-byte hazard granularity. Interval maps retain non-contiguous ranges
	// separately; padding affects only false-positive detection, not GL byte ranges.
	constexpr NSUInteger kHazardGranularity = 64;
	const NSUInteger rangeBegin = offset & ~(kHazardGranularity - 1u);
	const NSUInteger rangeEnd = unalignedEnd > std::numeric_limits<NSUInteger>::max() - (kHazardGranularity - 1u)
		? std::numeric_limits<NSUInteger>::max()
		: (unalignedEnd + (kHazardGranularity - 1u)) & ~(kHazardGranularity - 1u);
	BufferUseFence incoming = currentBufferUseFence();
	if (incoming.event_value != 0 && !incoming.event) {
		recordBufferUseFallback(buf_id, BufferRangeFallbackReason::MissingFence);
		return;
	}
	if (!incoming.command_buffer && incoming.event_value == 0) {
		// The resource is not attached to a GPU workload yet. Do not fabricate a fence.
		return;
	}
	pruneBufferUseRanges(buf_id);
	try {
		auto &fences = buffer_range_uses[buf_id];
		if (!addBufferUseInterval(fences, std::move(incoming), rangeBegin, rangeEnd))
			recordBufferUseFallback(buf_id, BufferRangeFallbackReason::MetadataAllocation);
	} catch (const std::bad_alloc &) {
		recordBufferUseFallback(buf_id, BufferRangeFallbackReason::MetadataAllocation);
	}
	if (++bufferUsePruneCounter >= 128 || buffer_range_uses.size() > 2048) {
		bufferUsePruneCounter = 0;
		pruneCompletedBufferUses();
	}
}

static bool bufferWriteHasPendingHazard(GLuint buf_id, NSUInteger writeOffset, NSUInteger writeLength) {
	if (writeLength == 0 || writeOffset > std::numeric_limits<NSUInteger>::max() - writeLength) return true;
	return bufferHasPendingWholeGPUUse(buf_id) ||
		bufferHasPendingRangeOverlap(buf_id, writeOffset, writeOffset + writeLength);
}

static bool bufferHasElementArrayBindings(GLuint buf_id) {
	for (const auto &vaoEntry : ctx.vao_objects) {
		const VertexArray &vao = vaoEntry.second;
		if (vao.element_array_buffer_id == buf_id) return true;
	}
	return false;
}

static bool bufferSubDataSourceAliasesStorage(const void *source, NSUInteger length,
	id<MTLBuffer> destinationBuffer) {
	if (!source || !destinationBuffer || !destinationBuffer.contents || length == 0) return false;
	const uintptr_t sourceBegin = (uintptr_t)source;
	const uintptr_t storageBegin = (uintptr_t)destinationBuffer.contents;
	if (sourceBegin > std::numeric_limits<uintptr_t>::max() - length ||
		storageBegin > std::numeric_limits<uintptr_t>::max() - destinationBuffer.length) {
		// Pointer arithmetic overflow is not a reason to assume the ranges are disjoint.
		return true;
	}
	const uintptr_t sourceEnd = sourceBegin + length;
	const uintptr_t storageEnd = storageBegin + destinationBuffer.length;
	return sourceBegin < storageEnd && storageBegin < sourceEnd;
}

static NSUInteger bufferSubDataStagingBudget(void) {
	return std::min(gl4metalCacheByteBudget(8u * 1024u * 1024u, 1u * 1024u * 1024u),
		gl4metalCPUCacheByteBudget(8u * 1024u * 1024u, 1u * 1024u * 1024u));
}

static bool allocateBufferSubDataStaging(NSUInteger length, __strong id<MTLBuffer> &stagingBuffer,
	NSUInteger &stagingOffset, void **stagingContents) {
	stagingBuffer = nil;
	stagingOffset = 0;
	if (!ctx.currentCommandBuffer || !ctx.device || length == 0 || length > ctx.device.maxBufferLength) return false;
	pruneCompletedBufferUses();
	const uintptr_t deviceIdentity = currentBufferDeviceIdentity();
	const NSUInteger budget = bufferSubDataStagingBudget();
	constexpr NSUInteger kAlignment = 256;
	constexpr NSUInteger kMinimumArenaCapacity = 64u * 1024u;

	for (BufferSubDataStagingArena &arena : bufferSubDataStagingArenas) {
		if (arena.command_buffer != ctx.currentCommandBuffer || arena.device_identity != deviceIdentity || !arena.buffer) continue;
		if (arena.used > std::numeric_limits<NSUInteger>::max() - (kAlignment - 1u)) continue;
		const NSUInteger alignedOffset = (arena.used + kAlignment - 1u) & ~(kAlignment - 1u);
		if (alignedOffset <= arena.buffer.length && length <= arena.buffer.length - alignedOffset) {
			stagingBuffer = arena.buffer;
			stagingOffset = alignedOffset;
			if (stagingContents) *stagingContents = (uint8_t *)arena.buffer.contents + alignedOffset;
			arena.used = alignedOffset + length;
			return true;
		}
	}

	// Recycle only arenas whose command buffers have completed. A still-live arena
	// remains immutable to the CPU because its slices may be consumed by the GPU.
	for (BufferSubDataStagingArena &arena : bufferSubDataStagingArenas) {
		if (arena.command_buffer || arena.device_identity != deviceIdentity || !arena.buffer || arena.buffer.length < length) continue;
		arena.command_buffer = ctx.currentCommandBuffer;
		arena.used = length;
		stagingBuffer = arena.buffer;
		if (stagingContents) *stagingContents = arena.buffer.contents;
		return arena.buffer.contents != nullptr;
	}

	NSUInteger capacity = kMinimumArenaCapacity;
	while (capacity < length && capacity <= std::numeric_limits<NSUInteger>::max() / 2u) capacity *= 2u;
	if (capacity < length) capacity = length;
	if (capacity > ctx.device.maxBufferLength || capacity > budget ||
		bufferSubDataStagingPoolBytes > budget - capacity) return false;

	BufferSubDataStagingArena *emptyArena = nullptr;
	for (BufferSubDataStagingArena &arena : bufferSubDataStagingArenas) {
		if (!arena.command_buffer && !arena.buffer) { emptyArena = &arena; break; }
	}
	if (!emptyArena && bufferSubDataStagingArenas.size() >= gl4metalCacheEntryBudget(8, 2)) return false;

	id<MTLBuffer> newStagingBuffer = [ctx.device newBufferWithLength:capacity
		options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)];
	if (!newStagingBuffer || !newStagingBuffer.contents) return false;
	newStagingBuffer.label = @"GL4Metal glBufferSubData staging";
	if (emptyArena) {
		emptyArena->command_buffer = ctx.currentCommandBuffer;
		emptyArena->buffer = newStagingBuffer;
		emptyArena->used = length;
		emptyArena->device_identity = deviceIdentity;
	} else {
		try {
			BufferSubDataStagingArena arena;
			arena.command_buffer = ctx.currentCommandBuffer;
			arena.buffer = newStagingBuffer;
			arena.used = length;
			arena.device_identity = deviceIdentity;
			bufferSubDataStagingArenas.push_back(std::move(arena));
		} catch (const std::bad_alloc &) {
			return false;
		}
	}
	bufferSubDataStagingPoolBytes += capacity;
	stagingBuffer = newStagingBuffer;
	if (stagingContents) *stagingContents = newStagingBuffer.contents;
	return true;
}

static bool encodeStagedBufferSubData(GLuint buf_id, __strong id<MTLBuffer> destinationBuffer,
	NSUInteger writeOffset, NSUInteger writeLength, const void *data) {
	if (!destinationBuffer || destinationBuffer.storageMode != MTLStorageModeShared ||
		!data || writeLength == 0 || writeOffset > destinationBuffer.length ||
		writeLength > destinationBuffer.length - writeOffset) return false;

	// Metal encoders in one classic command buffer execute in order. Closing the
	// current render/compute encoder lets the blit sit after all earlier GL work;
	// later draws open a new encoder after this copy. EnsureClassic also commits any
	// pending Metal 4 compute and inserts its shared-event wait on the classic queue.
	endRenderEncoder();
	if (!gl4metalEnsureClassicCommandBuffer() || !ctx.currentCommandBuffer) return false;

	__strong id<MTLBuffer> stagingBuffer = nil;
	NSUInteger stagingOffset = 0;
	void *stagingContents = nullptr;
	if (!allocateBufferSubDataStaging(writeLength, stagingBuffer, stagingOffset, &stagingContents)) return false;
	memcpy(stagingContents, data, (size_t)writeLength);

	id<MTLBlitCommandEncoder> blitEncoder = [ctx.currentCommandBuffer blitCommandEncoder];
	if (!blitEncoder) return false;
	[blitEncoder copyFromBuffer:stagingBuffer sourceOffset:stagingOffset
		toBuffer:destinationBuffer destinationOffset:writeOffset size:writeLength];
	[blitEncoder endEncoding];

	BufferUseFence incoming = currentBufferUseFence();
	if (!incoming.command_buffer) {
		// The staged write has already been encoded. Preserve a full ordered fence
		// even if ordinary range metadata cannot be allocated.
		ctx.buffer_last_use[buf_id] = ctx.currentCommandBuffer;
		ctx.buffer_may_be_gpu_written.insert(buf_id);
		++bufferUploadFrameStats.whole_buffer_fallbacks;
		countBufferRangeFallback(BufferRangeFallbackReason::MetadataAllocation);
		return true;
	}

	bool rangeRecorded = false;
	bool stagedWriteRecorded = false;
	constexpr NSUInteger kHazardGranularity = 64;
	const NSUInteger hazardBegin = writeOffset & ~(kHazardGranularity - 1u);
	const NSUInteger writeEnd = writeOffset + writeLength;
	const NSUInteger hazardEnd = writeEnd > std::numeric_limits<NSUInteger>::max() - (kHazardGranularity - 1u)
		? std::numeric_limits<NSUInteger>::max()
		: (writeEnd + (kHazardGranularity - 1u)) & ~(kHazardGranularity - 1u);
	try {
		auto &readHazards = buffer_range_uses[buf_id];
		rangeRecorded = addBufferUseInterval(readHazards, incoming, hazardBegin, hazardEnd);
	} catch (const std::bad_alloc &) {
		rangeRecorded = false;
	}
	try {
		auto &writeFences = buffer_staged_write_uses[buf_id];
		stagedWriteRecorded = addBufferUseInterval(writeFences, incoming, hazardBegin, hazardEnd);
	} catch (const std::bad_alloc &) {
		stagedWriteRecorded = false;
	}
	if (!rangeRecorded || !stagedWriteRecorded) {
		// Once a staged GPU write is encoded, losing its fence must never permit a
		// CPU mapping to read stale bytes. Promote this rare OOM case to whole-buffer
		// synchronization until the GL buffer is reallocated/deleted.
		ctx.buffer_last_use[buf_id] = ctx.currentCommandBuffer;
		ctx.buffer_may_be_gpu_written.insert(buf_id);
		++bufferUploadFrameStats.whole_buffer_fallbacks;
		countBufferRangeFallback(BufferRangeFallbackReason::MetadataAllocation);
	}
	++bufferUploadFrameStats.staged_updates;
	bufferUploadFrameStats.staged_bytes += writeLength;
	return true;
}

static void waitForPendingStagedBufferWrites(GLuint buf_id,
	NSUInteger writeOffset = 0, NSUInteger writeLength = std::numeric_limits<NSUInteger>::max()) {
	pruneBufferUseFenceMap(buffer_staged_write_uses, buf_id);
	auto writeIt = buffer_staged_write_uses.find(buf_id);
	if (writeIt == buffer_staged_write_uses.end()) return;
	const bool waitAll = writeLength == std::numeric_limits<NSUInteger>::max() ||
		writeOffset > std::numeric_limits<NSUInteger>::max() - writeLength;
	const NSUInteger writeEnd = waitAll ? std::numeric_limits<NSUInteger>::max() : writeOffset + writeLength;
	auto &pendingFences = writeIt->second;
	for (auto fenceIt = pendingFences.begin(); fenceIt != pendingFences.end();) {
		const bool overlaps = waitAll || intervalMapOverlaps(fenceIt->intervals, writeOffset, writeEnd);
		if (!overlaps) {
			++fenceIt;
			continue;
		}
		BufferUseFence fence = std::move(*fenceIt);
		fenceIt = pendingFences.erase(fenceIt);
		if (fence.event_value != 0 && (!fence.event || fence.event.signaledValue < fence.event_value)) {
			++bufferUploadFrameStats.gpu_waits;
			if (ctx.currentMetal4CommandBuffer && ctx.metal4CurrentEventValue == fence.event_value)
				gl4metalCommitMetal4Compute();
			gl4metalWaitForMetal4Event(fence.event_value, UINT64_MAX);
		}
		if (commandBufferPending(fence.command_buffer)) {
			++bufferUploadFrameStats.gpu_waits;
			if (fence.command_buffer == ctx.currentCommandBuffer) flushCommandBuffer(false);
			[fence.command_buffer waitUntilCompleted];
		}
	}
	if (pendingFences.empty()) buffer_staged_write_uses.erase(writeIt);
	pruneBufferUseRanges(buf_id);
}

static bool makeBufferWritableWithoutStall(GLuint buf_id, __strong id<MTLBuffer> &buffer,
	NSUInteger writeOffset, NSUInteger writeLength, bool preserveContents = true) {
	if (writeLength == 0) return true;
	// CPU writes/mappings must see completed staged blits before copying or exposing
	// shared contents. glBufferSubData's eligible fast path queues later blits instead.
	waitForPendingStagedBufferWrites(buf_id, writeOffset, writeLength);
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
	// On Apple GPUs the CPU and GPU share this MTLBuffer's system-memory allocation.
	// If the in-flight workload only reads it (vertex/index/UBO input), clone the
	// current CPU-visible bytes into a new shared allocation and redirect future GL
	// commands to that allocation. Earlier command buffers keep the old MTLBuffer, so
	// the CPU can update the new store without waiting for those GPU reads to finish.
	// Shader-storage buffers and GPU blit destinations are conservatively classified
	// as potentially GPU-written and still take the synchronization path.
	// A COW rename snapshots the entire logical store, not just the write range.
	// Wait for every queued staged blit first; a disjoint staged write may still be
	// modifying another part of the source allocation while the CPU copies it.
	if (preserveContents) waitForPendingStagedBufferWrites(buf_id);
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
	const NSUInteger replacementLength = std::max<NSUInteger>(logicalLength, 1);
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
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("buffer update: failed to rename in-flight buffer %u (%llu bytes)",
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
	buffer_staged_write_uses.erase(buf_id);
	buffer = replacement;
	refreshTextureBufferViews(buf_id);
	// Rebuilding linear texture-buffer views may grow the replacement again to add
	// row padding. Keep the caller's reference on the final shared backing store;
	// otherwise the following CPU write would update an obsolete intermediate buffer.
	auto refreshed = ctx.buffer_objects.find(buf_id);
	if (refreshed == ctx.buffer_objects.end() || !refreshed->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return false;
	}
	buffer = refreshed->second;
	return true;
}

void waitForBufferGPUUse(GLuint buf_id) {
	// First publish staged classic-queue writes to the CPU mapping. This is separate
	// from GPU-read hazards because a later GL_ARRAY_BUFFER update may append another
	// ordered blit rather than forcing an immediate wait.
	waitForPendingStagedBufferWrites(buf_id);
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
		std::vector<BufferUseFence> rangeUses = std::move(rangeIt->second);
		buffer_range_uses.erase(rangeIt);
		for (BufferUseFence &range : rangeUses) {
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
	for (GLsizei i = 0; i < n; i++) {
		GLuint buf_id = ++ctx.next_buffer_id; // names start at 1, 0 is "no buffer"
		ctx.buffer_objects[buf_id] = nil;     // name exists, storage comes with glBufferData
		gl4metalSetBufferLogicalSize(buf_id, 0);
		buffers[i] = buf_id;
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
			for (VertexAttrib &attrib : vao.attribs) {
				if (attrib.bound_vbo != buf_id || attrib.retains_deleted_buffer) continue;
				if (isCurrentVao) {
					// Keep the enable bit and byte offset: enable state is independent
					// of the buffer association. An enabled array with no buffer will be
					// rejected by executeDraw until the client supplies a new pointer.
					attrib.bound_vbo = 0;
					attrib.retains_deleted_buffer = false;
					attrib.retained_deleted_buffer = nil;
					attrib.retained_deleted_buffer_size = 0;
				} else if (!attrib.retains_deleted_buffer) {
					attrib.retains_deleted_buffer = true;
					attrib.retained_deleted_buffer = deletedStorage;
					attrib.retained_deleted_buffer_size = deletedLogicalSize;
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
		buffer_staged_write_uses.erase(buf_id);
		ctx.buffer_may_be_gpu_written.erase(buf_id);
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
	// UBO offsets follow the reported 256-byte GL alignment. Metal's setBuffer
	// SSBO range starts must preserve std430 base alignment (up to 16 bytes).
	// Metal accepts 4-byte buffer offsets, but 16-byte alignment keeps vec4/matrix
	// block members naturally aligned after the GL range offset is applied.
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
	if (size < 0 || (NSUInteger)size > ctx.device.maxBufferLength) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBufferData: invalid size %ld", (long)size);
		return;
	}

	// Minecraft 1.21.5+ uploads chunk vertex/index data through both BufferData
	// (orphan/reallocate) and BufferSubData (update an existing store). Reuse a
	// completed shared allocation where possible; never overwrite a store that is
	// still referenced by an in-flight Metal command buffer.
	++bufferUploadFrameStats.buffer_data_calls;
	NSUInteger length = std::max<NSUInteger>((NSUInteger)size, 1); // Metal rejects zero-length buffers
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
		buffer_staged_write_uses.erase(buf_id);
		ctx.buffer_may_be_gpu_written.erase(buf_id);
		gl4metalSetBufferLogicalSize(buf_id, (NSUInteger)size);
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
	buffer_staged_write_uses.erase(buf_id);
	ctx.buffer_may_be_gpu_written.erase(buf_id);
	ctx.buffer_objects[buf_id] = buffer;
	gl4metalSetBufferLogicalSize(buf_id, (NSUInteger)size);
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
		const NSUInteger writeOffset = (NSUInteger)offset;
		const NSUInteger writeLength = (NSUInteger)size;
		const bool replacesWholeStore = writeOffset == 0 && writeLength == logicalLength;
		// Some callers may pass a pointer into the same MTLBuffer storage (for example
		// after a mapped/readback operation). Do not queue a blit from that storage or
		// rename it while the source pointer is live. Wait for all users and use memmove
		// in-place so overlapping source/destination ranges remain well-defined.
		if (bufferSubDataSourceAliasesStorage(data, writeLength, buffer)) {
			waitForBufferGPUUse(buf_id);
			auto refreshedBufferIt = ctx.buffer_objects.find(buf_id);
			if (refreshedBufferIt == ctx.buffer_objects.end() || !refreshedBufferIt->second) {
				gl4metalSetError(GL_INVALID_OPERATION);
				return;
			}
			buffer = refreshedBufferIt->second;
			memmove((uint8_t *)buffer.contents + writeOffset, data, (size_t)writeLength);
			invalidateConvertedVertexBuffers(buf_id);
			return;
		}
		const bool mayBeGPUWritten = ctx.buffer_may_be_gpu_written.find(buf_id) != ctx.buffer_may_be_gpu_written.end();
		const bool stagingEligible = target == GL_ARRAY_BUFFER && !replacesWholeStore &&
			!mayBeGPUWritten && !bufferHasTextureViews(buf_id) && !bufferHasElementArrayBindings(buf_id) &&
			buffer && buffer.storageMode == MTLStorageModeShared;
		if (stagingEligible && bufferWriteHasPendingHazard(buf_id, writeOffset, writeLength)) {
			if (encodeStagedBufferSubData(buf_id, buffer, writeOffset, writeLength, data)) {
				invalidateConvertedVertexBuffers(buf_id);
				return;
			}
			++bufferUploadFrameStats.staged_fallbacks;
			// Staging pressure is not permission to race the old GPU reads. Wait for
			// already queued staged writes, then let the established COW path preserve
			// the old contents if the read hazard is still pending.
			waitForPendingStagedBufferWrites(buf_id, writeOffset, writeLength);
			buffer = ctx.buffer_objects[buf_id];
		}
		if (!makeBufferWritableWithoutStall(buf_id, buffer, writeOffset, writeLength,
			!replacesWholeStore)) return;
		invalidateConvertedVertexBuffers(buf_id);
		memcpy((uint8_t *)buffer.contents + writeOffset, data, (size_t)writeLength);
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
	if (size > 0) {
		waitForBufferGPUUse(buf_id);
		buffer = ctx.buffer_objects[buf_id];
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
	// GL rejects overlapping copies within the same buffer; memmove would silently change that API behaviour.
	if (from == to && size > 0) {
		const NSUInteger r0 = (NSUInteger)readOffset, w0 = (NSUInteger)writeOffset, n = (NSUInteger)size;
		if (r0 < w0 + n && w0 < r0 + n) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("glCopyBufferSubData: overlapping ranges in the same buffer");
			return;
		}
	}
	// Prefer an asynchronous MTL4 blit-stage copy on Apple7+/Metal4. The command
	// encoder records resource dependencies and the per-buffer event tracker prevents
	// later CPU mappings/updates from racing this copy. Keep the shared-storage CPU
	// copy as the compatibility fallback.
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
		if (!makeBufferWritableWithoutStall(destinationName, to, (NSUInteger)writeOffset, (NSUInteger)size)) return;
		if (sourceName == destinationName) from = to;
		invalidateConvertedVertexBuffers(destinationName);
		memmove((uint8_t *)to.contents + (NSUInteger)writeOffset, (const uint8_t *)from.contents + (NSUInteger)readOffset, (size_t)size);
	}
}

// MARK: - Mapping

void *glMapBuffer(GLenum target, GLenum access) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return NULL; }
	if (access != GL_READ_ONLY && access != GL_WRITE_ONLY && access != GL_READ_WRITE) { gl4metalSetError(GL_INVALID_ENUM); return NULL; }
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glMapBuffer: no buffer storage bound to target 0x%X", target);
		return NULL;
	}
	id<MTLBuffer> buffer = it->second;
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (access == GL_READ_ONLY || access == GL_READ_WRITE) {
		waitForBufferGPUUse(buf_id);
	} else if (!makeBufferWritableWithoutStall(buf_id, buffer, 0, logicalLength)) {
		return NULL;
	}
	invalidateConvertedVertexBuffers(buf_id);
	return buffer.contents; // shared storage: the buffer is the CPU pointer itself
}

void *glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access) {
	if (!isBufferTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return NULL;
	}
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glMapBufferRange: no buffer bound to target 0x%X", target);
		return NULL;
	}
	id<MTLBuffer> buffer = it->second;
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (offset < 0 || length < 0 || (NSUInteger)offset > logicalLength || (NSUInteger)length > logicalLength - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glMapBufferRange: range %ld+%ld outside %lu-byte buffer", (long)offset, (long)length, (unsigned long)buffer.length);
		return NULL;
	}
	if (access & GL_MAP_READ_BIT) {
		waitForBufferGPUUse(buf_id);
		buffer = ctx.buffer_objects[buf_id];
	} else if (!makeBufferWritableWithoutStall(buf_id, buffer, (NSUInteger)offset, (NSUInteger)length,
		(access & GL_MAP_INVALIDATE_BUFFER_BIT) == 0)) {
		return NULL;
	}
	invalidateConvertedVertexBuffers(buf_id);
	return (uint8_t *)buffer.contents + offset;
}

void glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return; }
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) { gl4metalSetError(GL_INVALID_OPERATION); return; }
	const NSUInteger logicalLength = glBufferLogicalSize(buf_id);
	if (offset < 0 || length < 0 || (NSUInteger)offset > logicalLength || (NSUInteger)length > logicalLength - (NSUInteger)offset) {
		gl4metalSetError(GL_INVALID_VALUE); return;
	}
	// Shared storage is coherent on Apple GPUs; invalidate cached repacks after CPU writes.
	invalidateConvertedVertexBuffers(buf_id);
}

GLboolean glUnmapBuffer(GLenum target) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); return GL_FALSE; }
	GLuint buf_id = boundBuffer(target);
	if (buf_id == 0 || ctx.buffer_objects.find(buf_id) == ctx.buffer_objects.end() || !ctx.buffer_objects[buf_id]) { gl4metalSetError(GL_INVALID_OPERATION); return GL_FALSE; }
	invalidateConvertedVertexBuffers(buf_id);
	return GL_TRUE;
}

// MARK: - Buffer queries

void glGetBufferParameteriv(GLenum target, GLenum pname, GLint *params) {
	if (!isBufferTarget(target)) { gl4metalSetError(GL_INVALID_ENUM); if (params) *params = 0; return; }
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	GLuint buf_id = boundBuffer(target);
	auto it = ctx.buffer_objects.find(buf_id);
	if (buf_id == 0 || it == ctx.buffer_objects.end() || !it->second) {
		*params = 0;
		return;
	}
	id<MTLBuffer> buffer = it->second;
	switch (pname) {
		case GL_BUFFER_SIZE:       *params = (GLint)glBufferLogicalSize(buf_id); break;
		case GL_BUFFER_USAGE:      *params = GL_STATIC_DRAW;       break;
		case GL_BUFFER_MAPPED:     *params = GL_FALSE;             break;
		case GL_BUFFER_ACCESS:     *params = GL_READ_WRITE;        break;
		case GL_BUFFER_MAP_OFFSET: *params = 0;                    break;
		case GL_BUFFER_MAP_LENGTH: *params = (GLint)glBufferLogicalSize(buf_id); break;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("glGetBufferParameteriv: unhandled pname 0x%X", pname);
			*params = 0;
			break;
	}
}

void glGetBufferParameteri64v(GLenum target, GLenum pname, GLint64 *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	GLint v = 0;
	glGetBufferParameteriv(target, pname, &v);
	*params = v;
}

void glGetBufferPointerv(GLenum target, GLenum pname, void **params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (!isBufferTarget(target) || pname != GL_BUFFER_MAP_POINTER) { gl4metalSetError(GL_INVALID_ENUM); *params = NULL; return; }
	*params = NULL; // mappings are not tracked: glMapBuffer hands out the CPU pointer of the shared buffer
}
