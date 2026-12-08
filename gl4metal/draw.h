#ifndef DRAW_H
#define DRAW_H

#import "gl4metal.h"
#import "framebuffer.h"

struct DrawCall {
	GLenum mode;
	int64_t first;        // glDrawArrays; int64 also represents unsigned indirect first values
	GLsizei count;
	bool indexed;
	GLenum indexType;
	GLintptr indexOffset; // glDrawElements: byte offset into the element array buffer
	GLsizei instances;
	GLint baseVertex;
	GLuint baseInstance = 0;
	bool hasRangeHint = false;
	GLuint rangeHintStart = 0;
	GLuint rangeHintEnd = 0;
	bool mesh_dispatch = false;
	GLuint mesh_groups_x = 0;
	GLuint mesh_groups_y = 0;
	GLuint mesh_groups_z = 0;
	bool mesh_indirect = false;
	GLuint mesh_indirect_buffer = 0;
	NSUInteger mesh_indirect_offset = 0;
};

struct VertexIndexRange {
	uint64_t minIndex = 0;
	uint64_t maxIndex = 0;
	bool known = false;
	bool empty = false;
};

// Mark the command-buffer upload arena submitted; recycle it only after Metal completes that buffer.
void resetDrawTransientUploadArena(id<MTLCommandBuffer> commandBuffer);
id<MTLTexture> gl4metalFallbackTextureForUniform(const TranslatedUniform &uniform);
id<MTLSamplerState> gl4metalFallbackSampler(void);
id<MTLSamplerState> gl4metalSamplerForTexture(const TextureObject &texture, GLuint textureUnit);
// Returns a strong GPU-buffer reference for the current large default-uniform revision: a command-buffer arena slice while changing, or an immutable snapshot when stable.
bool programUniformBufferForStage(ProgramObject &program, NSUInteger stage,
	__strong id<MTLBuffer> &destinationBuffer, NSUInteger &destinationOffset);
void executeDraw(const DrawCall &dc, const char *caller);
// source is borrowed from the VAO/context buffer map; converted is returned as a strong reference.
static bool makeSignednessConvertedVertexBuffer(GLuint bufferId, const VertexAttrib &va, const VertexBufferBinding &binding,
	__unsafe_unretained id<MTLBuffer> source, NSUInteger &convertedStride, __strong id<MTLBuffer> &converted);

static GLenum targetForDim(TranslatedUniform::Dim dim);

#endif // DRAW_H
