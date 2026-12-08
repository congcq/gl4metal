#include "buffers.h"
#include "draw.h"

namespace {
struct MeshIndirectCommand {
	uint32_t groups_x;
	uint32_t groups_y;
	uint32_t groups_z;
};
static_assert(sizeof(MeshIndirectCommand) == 12, "GL mesh indirect command must be three uint32 values");

static bool readMeshIndirectCommand(GLuint indirectBufferName, GLintptr commandOffset,
	MeshIndirectCommand &command, const char *caller) {
	if (commandOffset < 0 || (commandOffset & 3) != 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: indirect command offset must be non-negative and 4-byte aligned", caller);
		return false;
	}
	if (!indirectBufferName) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no GL_DRAW_INDIRECT_BUFFER is bound", caller);
		return false;
	}
	const NSUInteger logicalLength = glBufferLogicalSize(indirectBufferName);
	const NSUInteger offset = (NSUInteger)commandOffset;
	if (offset > logicalLength || sizeof(command) > logicalLength - offset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: mesh indirect command at offset %llu exceeds buffer %u (%llu bytes)",
			caller, (unsigned long long)offset, indirectBufferName, (unsigned long long)logicalLength);
		return false;
	}
	// Indirect buffers may be GPU-written by a previous dispatch. Wait before the
	// CPU fallback reads the 12-byte command, then reacquire storage in case a
	// pending rename/retirement changed the GL object's backing allocation.
	waitForBufferGPUUse(indirectBufferName);
	auto found = ctx.buffer_objects.find(indirectBufferName);
	if (found == ctx.buffer_objects.end() || !found->second || !found->second.contents ||
		offset > found->second.length || sizeof(command) > found->second.length - offset) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: indirect command buffer %u is not CPU-readable after synchronization", caller, indirectBufferName);
		return false;
	}
	memcpy(&command, (const uint8_t *)found->second.contents + offset, sizeof(command));
	return true;
}

static bool dispatchMeshIndirectAt(GLuint indirectBufferName, GLintptr commandOffset, const char *caller) {
	if (commandOffset < 0 || (commandOffset & 3) != 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: indirect command offset must be non-negative and 4-byte aligned", caller);
		return false;
	}
	if (!indirectBufferName) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no GL_DRAW_INDIRECT_BUFFER is bound", caller);
		return false;
	}
	if (gl4metalSupportsIndirectMeshDraw()) {
		const NSUInteger logicalLength = glBufferLogicalSize(indirectBufferName);
		const NSUInteger offset = (NSUInteger)commandOffset;
		if (offset > logicalLength || sizeof(MeshIndirectCommand) > logicalLength - offset) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: native mesh indirect command is outside buffer %u", caller, indirectBufferName);
			return false;
		}
		DrawCall dc{};
		dc.count = 1;
		dc.instances = 1;
		dc.mesh_dispatch = true;
		dc.mesh_indirect = true;
		dc.mesh_indirect_buffer = indirectBufferName;
		dc.mesh_indirect_offset = offset;
		executeDraw(dc, caller);
		return true;
	}

	// Apple7/8 support mesh shading but not native indirect mesh arguments.
	// Preserve correctness by synchronizing GPU-written command data before CPU decoding.
	MeshIndirectCommand command{};
	if (!readMeshIndirectCommand(indirectBufferName, commandOffset, command, caller)) return false;
	if (!command.groups_x || !command.groups_y || !command.groups_z) return true;
	DrawCall dc{};
	dc.count = 1;
	dc.instances = 1;
	dc.mesh_dispatch = true;
	dc.mesh_groups_x = command.groups_x;
	dc.mesh_groups_y = command.groups_y;
	dc.mesh_groups_z = command.groups_z;
	executeDraw(dc, caller);
	return true;
}

static bool meshIndirectStride(GLsizei stride, NSUInteger &effectiveStride, const char *caller) {
	if (stride < 0 || (stride != 0 && ((stride & 3) != 0 || (NSUInteger)stride < sizeof(MeshIndirectCommand)))) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: stride must be zero or a 4-byte-aligned value >= 12", caller);
		return false;
	}
	effectiveStride = stride == 0 ? sizeof(MeshIndirectCommand) : (NSUInteger)stride;
	return true;
}
}

void glDrawMeshTasksEXT(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z) {
	DrawCall dc{};
	dc.count = 1;
	dc.instances = 1;
	dc.mesh_dispatch = true;
	dc.mesh_groups_x = num_groups_x;
	dc.mesh_groups_y = num_groups_y;
	dc.mesh_groups_z = num_groups_z;
	executeDraw(dc, "glDrawMeshTasksEXT");
}

void glDrawMeshTasksIndirectEXT(GLintptr indirect) {
	const GLuint indirectBufferName = boundBuffer(GL_DRAW_INDIRECT_BUFFER);
	dispatchMeshIndirectAt(indirectBufferName, indirect, "glDrawMeshTasksIndirectEXT");
}

void glMultiDrawMeshTasksIndirectEXT(GLintptr indirect, GLsizei drawcount, GLsizei stride) {
	if (drawcount < 0 || indirect < 0 || (indirect & 3) != 0) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glMultiDrawMeshTasksIndirectEXT: drawcount must be non-negative and indirect offset must be non-negative/4-byte aligned");
		return;
	}
	if (drawcount == 0) return;
	NSUInteger effectiveStride = 0;
	if (!meshIndirectStride(stride, effectiveStride, "glMultiDrawMeshTasksIndirectEXT")) return;
	const GLuint indirectBufferName = boundBuffer(GL_DRAW_INDIRECT_BUFFER);
	if (!indirectBufferName) { gl4metalSetError(GL_INVALID_OPERATION); return; }

	// Validate the complete command array before encoding any draw. This avoids
	// partially submitting a multidraw when a later command would read past the GL store.
	const uint64_t firstOffset = (uint64_t)indirect;
	const uint64_t commandCountMinusOne = (uint64_t)(drawcount - 1);
	const uint64_t commandBytes = (uint64_t)sizeof(MeshIndirectCommand);
	if (firstOffset > UINT64_MAX - commandBytes ||
		commandCountMinusOne > (UINT64_MAX - firstOffset - commandBytes) / (uint64_t)effectiveStride) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glMultiDrawMeshTasksIndirectEXT: command array offset arithmetic overflow");
		return;
	}
	const uint64_t endOffset = firstOffset + commandCountMinusOne * (uint64_t)effectiveStride + commandBytes;
	if (endOffset > (uint64_t)glBufferLogicalSize(indirectBufferName)) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glMultiDrawMeshTasksIndirectEXT: command array exceeds GL_DRAW_INDIRECT_BUFFER");
		return;
	}
	for (GLsizei drawIndex = 0; drawIndex < drawcount; ++drawIndex) {
		const uint64_t commandOffset = firstOffset + (uint64_t)drawIndex * (uint64_t)effectiveStride;
		if (commandOffset > (uint64_t)std::numeric_limits<GLintptr>::max()) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("glMultiDrawMeshTasksIndirectEXT: command offset exceeds GLintptr range");
			return;
		}
		if (!dispatchMeshIndirectAt(indirectBufferName, (GLintptr)commandOffset, "glMultiDrawMeshTasksIndirectEXT")) return;
	}
}