#import "query.h"

#include <new>

#include <limits>
#include <cmath>

static bool validOcclusionQueryTarget(GLenum target) {
	return target == GL_SAMPLES_PASSED || target == GL_ANY_SAMPLES_PASSED ||
		target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE;
}

static bool validQueryTarget(GLenum target) {
	return validOcclusionQueryTarget(target) || target == GL_TIME_ELAPSED;
}

static void failAsyncQuery(const std::shared_ptr<GLQueryAsyncResult> &asyncResult) {
	if (!asyncResult) return;
	{
		std::lock_guard<std::mutex> lock(asyncResult->mutex);
		asyncResult->failed = true;
		asyncResult->available = true;
	}
	asyncResult->condition.notify_all();
}

// A tiny command buffer placed at a GL query boundary gives us a monotonic GPU
// timestamp without blocking the render thread. Metal publishes GPUStartTime and
// GPUEndTime only after completion, so the result is completed by this callback.
static bool enqueueGPUQueryMarker(const std::shared_ptr<GLQueryAsyncResult> &asyncResult,
	bool isStartMarker, bool isTimestamp) {
	if (!asyncResult) return false;
	flushCommandBuffer(false);
	if (!gl4metalEnsureClassicCommandBuffer()) {
		failAsyncQuery(asyncResult);
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	id<MTLCommandBuffer> markerBuffer = ctx.currentCommandBuffer;
	if (!markerBuffer) {
		failAsyncQuery(asyncResult);
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return false;
	}
	[markerBuffer addCompletedHandler:^(id<MTLCommandBuffer> completedBuffer) {
		const CFTimeInterval gpuEndTime = completedBuffer.GPUEndTime;
		const bool completionFailed = completedBuffer.status == MTLCommandBufferStatusError ||
			!std::isfinite(gpuEndTime) || gpuEndTime <= 0.0;
		uint64_t timestampNanoseconds = 0;
		if (!completionFailed) {
			const long double scaledTime = (long double)gpuEndTime * 1000000000.0L;
			if (scaledTime > (long double)std::numeric_limits<uint64_t>::max()) {
				// Keep the integer result monotonic instead of overflowing on an
				// unexpectedly large host-time epoch.
				timestampNanoseconds = std::numeric_limits<uint64_t>::max();
			} else {
				timestampNanoseconds = (uint64_t)scaledTime;
			}
		}
		{
			std::lock_guard<std::mutex> lock(asyncResult->mutex);
			if (completionFailed) {
				asyncResult->failed = true;
				asyncResult->available = true;
			} else if (isTimestamp) {
				asyncResult->result = timestampNanoseconds;
				asyncResult->timestamp_available = true;
				asyncResult->available = true;
			} else if (isStartMarker) {
				asyncResult->start_timestamp = timestampNanoseconds;
				asyncResult->start_available = true;
			} else {
				asyncResult->end_timestamp = timestampNanoseconds;
				asyncResult->end_available = true;
			}
			if (!isTimestamp && asyncResult->start_available && asyncResult->end_available) {
				asyncResult->result = asyncResult->end_timestamp >= asyncResult->start_timestamp ?
					asyncResult->end_timestamp - asyncResult->start_timestamp : 0;
				asyncResult->available = true;
			}
		}
		asyncResult->condition.notify_all();
	}];
	gl4metalCommitClassicCommandBuffer();
	return true;
}

static bool validQueryObjectPname(GLenum pname) {
	return pname == GL_QUERY_RESULT || pname == GL_QUERY_RESULT_AVAILABLE ||
		pname == GL_QUERY_RESULT_NO_WAIT;
}

static GLQueryObject *findQueryObject(GLuint queryName) {
	auto it = ctx.query_objects.find(queryName);
	return it == ctx.query_objects.end() ? nullptr : &it->second;
}

static bool validateQueryOutput(const void *params) {
	if (params) return true;
	gl4metalSetError(GL_INVALID_VALUE);
	return false;
}

static void deleteQueryObjectIfInactive(GLuint queryName) {
	auto it = ctx.query_objects.find(queryName);
	if (it != ctx.query_objects.end() && it->second.delete_pending && !it->second.active) {
		ctx.query_objects.erase(it);
	}
}

void glGenQueries(GLsizei n, GLuint *queries) {
	if (n < 0 || (n > 0 && !queries)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	GLsizei generated = 0;
	try {
		for (; generated < n; ++generated) {
			GLuint queryName = 0;
			do {
				++ctx.next_query_name;
				if (ctx.next_query_name == 0) ++ctx.next_query_name;
				queryName = ctx.next_query_name;
			} while (ctx.query_names.find(queryName) != ctx.query_names.end() ||
				ctx.query_objects.find(queryName) != ctx.query_objects.end());
			ctx.query_names.insert(queryName);
			queries[generated] = queryName;
		}
	} catch (const std::bad_alloc &) {
		for (GLsizei i = generated; i < n; ++i) queries[i] = 0;
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glGenQueries: CPU name allocation failed after %d of %d names", generated, n);
	}
}

void glDeleteQueries(GLsizei n, const GLuint *queries) {
	if (n < 0 || (n > 0 && !queries)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	for (GLsizei queryIndex = 0; queryIndex < n; ++queryIndex) {
		const GLuint queryName = queries[queryIndex];
		ctx.query_names.erase(queryName);
		auto objectIt = ctx.query_objects.find(queryName);
		if (objectIt == ctx.query_objects.end()) continue;
		if (objectIt->second.active) {
			objectIt->second.delete_pending = true;
		} else {
			ctx.query_objects.erase(objectIt);
		}
	}
}

GLboolean glIsQuery(GLuint queryName) {
	auto it = ctx.query_objects.find(queryName);
	return it != ctx.query_objects.end() && !it->second.delete_pending ? GL_TRUE : GL_FALSE;
}

void glBeginQuery(GLenum target, GLuint queryName) {
	if (!validQueryTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (queryName == 0 || (ctx.query_names.find(queryName) == ctx.query_names.end() &&
		ctx.query_objects.find(queryName) == ctx.query_objects.end())) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (ctx.active_queries.find(target) != ctx.active_queries.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	GLQueryObject *queryObject = findQueryObject(queryName);
	if (queryObject && (queryObject->active || queryObject->delete_pending ||
		(queryObject->target != 0 && queryObject->target != target))) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	GLQueryObject &newQueryObject = ctx.query_objects[queryName];
	newQueryObject.target = target;
	newQueryObject.result = 0;
	newQueryObject.active = true;
	newQueryObject.available = false;
	newQueryObject.async_result.reset();
	ctx.active_queries[target] = queryName;
	if (target == GL_TIME_ELAPSED) {
		try {
			newQueryObject.async_result = std::make_shared<GLQueryAsyncResult>();
		} catch (const std::bad_alloc &) {
			newQueryObject.active = false;
			ctx.active_queries.erase(target);
			gl4metalSetError(GL_OUT_OF_MEMORY);
			return;
		}
		enqueueGPUQueryMarker(newQueryObject.async_result, true, false);
	}
}

void glEndQuery(GLenum target) {
	if (!validQueryTarget(target)) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	auto activeIt = ctx.active_queries.find(target);
	if (activeIt == ctx.active_queries.end()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	const GLuint queryName = activeIt->second;
	ctx.active_queries.erase(activeIt);
	auto objectIt = ctx.query_objects.find(queryName);
	if (objectIt == ctx.query_objects.end()) return;
	GLQueryObject &queryObject = objectIt->second;
	queryObject.active = false;
	if (target == GL_TIME_ELAPSED) {
		// The start and end markers bracket the GL command stream. The completion
		// handlers publish the nanosecond result without stalling the CPU here.
		enqueueGPUQueryMarker(queryObject.async_result, false, false);
	} else {
		// Metal visibility-result integration is separate from timer support. Keep
		// the conservative visible result to avoid incorrect CPU-side world culling.
		queryObject.result = 1;
		queryObject.available = true;
	}
	deleteQueryObjectIfInactive(queryName);
}

void glQueryCounter(GLuint queryName, GLenum target) {
	if (target != GL_TIMESTAMP) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (queryName == 0 || (ctx.query_names.find(queryName) == ctx.query_names.end() &&
		ctx.query_objects.find(queryName) == ctx.query_objects.end())) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	GLQueryObject *queryObject = findQueryObject(queryName);
	if (queryObject && (queryObject->active || queryObject->delete_pending ||
		(queryObject->target != 0 && queryObject->target != GL_TIMESTAMP))) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	try {
		GLQueryObject &timestampQuery = ctx.query_objects[queryName];
		timestampQuery.target = GL_TIMESTAMP;
		timestampQuery.active = false;
		timestampQuery.available = false;
		timestampQuery.result = 0;
		timestampQuery.async_result = std::make_shared<GLQueryAsyncResult>();
		enqueueGPUQueryMarker(timestampQuery.async_result, false, true);
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
	}
}

void glGetQueryiv(GLenum target, GLenum pname, GLint *params) {
	if (!validateQueryOutput(params)) return;
	if (!validQueryTarget(target) && target != GL_TIMESTAMP) {
		gl4metalSetError(GL_INVALID_ENUM);
		*params = 0;
		return;
	}
	if (pname == GL_QUERY_COUNTER_BITS) {
		// Metal command-buffer GPU times are exposed as monotonic nanoseconds.
		// Visibility queries remain conservative and do not expose a hardware count.
		*params = (target == GL_TIMESTAMP || target == GL_TIME_ELAPSED) ? 53 : 0;
		return;
	}
	if (pname == GL_CURRENT_QUERY) {
		auto activeIt = ctx.active_queries.find(target);
		*params = activeIt == ctx.active_queries.end() ? 0 : (GLint)activeIt->second;
		return;
	}
	gl4metalSetError(GL_INVALID_ENUM);
	*params = 0;
}

template <typename ValueType>
static void getQueryObjectValue(GLuint queryName, GLenum pname, ValueType *params) {
	if (!validateQueryOutput(params)) return;
	GLQueryObject *queryObject = findQueryObject(queryName);
	if (!queryObject || queryObject->delete_pending) {
		gl4metalSetError(GL_INVALID_OPERATION);
		*params = (ValueType)0;
		return;
	}
	if (!validQueryObjectPname(pname)) {
		gl4metalSetError(GL_INVALID_ENUM);
		*params = (ValueType)0;
		return;
	}
	if (queryObject->active) {
		gl4metalSetError(GL_INVALID_OPERATION);
		*params = (ValueType)0;
		return;
	}
	if (queryObject->async_result) {
		auto asyncResult = queryObject->async_result;
		std::unique_lock<std::mutex> lock(asyncResult->mutex);
		if (pname == GL_QUERY_RESULT_AVAILABLE) {
			*params = asyncResult->available ? (ValueType)GL_TRUE : (ValueType)GL_FALSE;
			return;
		}
		if (pname == GL_QUERY_RESULT_NO_WAIT && !asyncResult->available) {
			*params = (ValueType)0;
			return;
		}
		// GL_QUERY_RESULT waits for completion; GL_QUERY_RESULT_NO_WAIT never does.
		if (!asyncResult->available) asyncResult->condition.wait(lock, [&asyncResult] { return asyncResult->available; });
		*params = asyncResult->failed ? (ValueType)0 : (ValueType)asyncResult->result;
		return;
	}
	if (pname == GL_QUERY_RESULT_AVAILABLE) {
		*params = queryObject->available ? (ValueType)GL_TRUE : (ValueType)GL_FALSE;
		return;
	}
	if (pname == GL_QUERY_RESULT_NO_WAIT && !queryObject->available) {
		*params = (ValueType)0;
		return;
	}
	if (!queryObject->available) {
		gl4metalSetError(GL_INVALID_OPERATION);
		*params = (ValueType)0;
		return;
	}
	*params = (ValueType)queryObject->result;
}

void glGetQueryObjectiv(GLuint queryName, GLenum pname, GLint *params) {
	getQueryObjectValue(queryName, pname, params);
}

void glGetQueryObjectuiv(GLuint queryName, GLenum pname, GLuint *params) {
	getQueryObjectValue(queryName, pname, params);
}

void glGetQueryObjecti64v(GLuint queryName, GLenum pname, GLint64 *params) {
	getQueryObjectValue(queryName, pname, params);
}

void glGetQueryObjectui64v(GLuint queryName, GLenum pname, GLuint64 *params) {
	getQueryObjectValue(queryName, pname, params);
}

// MARK: - Conditional rendering

void glBeginConditionalRender(GLuint queryName, GLenum mode) {
	const bool validMode = mode == GL_QUERY_WAIT || mode == GL_QUERY_NO_WAIT ||
		mode == GL_QUERY_BY_REGION_WAIT || mode == GL_QUERY_BY_REGION_NO_WAIT ||
		mode == GL_QUERY_WAIT_INVERTED || mode == GL_QUERY_NO_WAIT_INVERTED ||
		mode == GL_QUERY_BY_REGION_WAIT_INVERTED || mode == GL_QUERY_BY_REGION_NO_WAIT_INVERTED;
	if (!validMode) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	GLQueryObject *queryObject = findQueryObject(queryName);
	if (!queryObject || !validOcclusionQueryTarget(queryObject->target) || queryObject->active ||
		!queryObject->available || queryObject->delete_pending) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	if (ctx.conditional_render_active) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	ctx.conditional_render_active = true;
	ctx.conditional_render_query = queryName;
	const bool inverted = mode == GL_QUERY_WAIT_INVERTED || mode == GL_QUERY_NO_WAIT_INVERTED ||
		mode == GL_QUERY_BY_REGION_WAIT_INVERTED || mode == GL_QUERY_BY_REGION_NO_WAIT_INVERTED;
	ctx.conditional_render_should_draw = inverted ? queryObject->result == 0 : queryObject->result != 0;
	// Conservative occlusion results report visible (result=1); inverted modes
	// therefore suppress GL draw commands instead of accidentally rendering them.
}

void glEndConditionalRender(void) {
	if (!ctx.conditional_render_active) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	ctx.conditional_render_active = false;
	ctx.conditional_render_should_draw = true;
	ctx.conditional_render_query = 0;
}
