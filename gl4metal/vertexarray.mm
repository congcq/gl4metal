#import "vertexarray.h"
#import "gl4metal.h"

#include <GL/gl.h>
#include <GL/glcorearb.h>
#include <GL/glext.h>

// MARK: - Generic vertex attributes (the "current value" used when an attribute has no array enabled)

static GenericAttrib &genericAt(GLuint index) {
	return ctx.generic_attrib_values[index & 15u];
}

void genericAttribValue(GLuint index, bool integer, void *out16) {
	if (!out16) { gl4metalSetError(GL_INVALID_VALUE); return; }
	GenericAttrib &a = genericAt(index);
	memcpy(out16, integer ? (const void *)a.i : (const void *)a.f, 16);
}

static void setGenericFloat(GLuint index, int n, const float *values) {
	if (!values) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttrib*: index %u >= GL_MAX_VERTEX_ATTRIBS", index);
		return;
	}
	GenericAttrib &a = genericAt(index);
	for (int c = 0; c < 4; c++) {
		a.f[c] = c < n ? values[c] : (c == 3 ? 1.0f : 0.0f); // missing components: 0, 0, 0, 1
	}
}

static int32_t signedIntBitsFromUnsigned(uint32_t value) {
	int32_t result = 0;
	static_assert(sizeof(result) == sizeof(value), "GL unsigned/signed attribute scalar sizes must match");
	memcpy(&result, &value, sizeof(result));
	return result;
}

static void setGenericInt(GLuint index, int n, const int32_t *values) {
	if (!values) { gl4metalSetError(GL_INVALID_VALUE); return; }
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribI*: index %u >= GL_MAX_VERTEX_ATTRIBS", index);
		return;
	}
	GenericAttrib &a = genericAt(index);
	for (int c = 0; c < 4; c++) {
		a.i[c] = c < n ? values[c] : (c == 3 ? 1 : 0);
	}
}

static float normalizeSigned(double v, double max) { return (float)std::max(v / max, -1.0); }

// MARK: - Vertex array objects

void glGenVertexArrays(GLsizei n, GLuint *arrays) {
	if (n < 0 || (n > 0 && !arrays)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	GLsizei generated = 0;
	try {
		for (; generated < n; ++generated) {
			GLuint va_id = ++ctx.next_vao_id;
			ctx.vao_objects[va_id] = VertexArray(); // zero initialized: all attributes disabled
			arrays[generated] = va_id;
		}
	} catch (const std::bad_alloc &) {
		for (GLsizei i = generated; i < n; ++i) arrays[i] = 0;
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glGenVertexArrays: CPU name allocation failed after %d of %d names", generated, n);
	}
}

void glDeleteVertexArrays(GLsizei n, const GLuint *arrays) {
	if (n < 0 || (n > 0 && !arrays)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	for (GLsizei i = 0; i < n; i++) {
		const GLuint vao_id = arrays[i];
		if (vao_id == 0) continue;
		const bool deletingCurrent = ctx.current_vao == vao_id;
		ctx.vao_objects.erase(vao_id); // releases any retained deleted-buffer storage
		if (deletingCurrent) {
			ctx.current_vao = 0;
			ctx.bound_buffers[GL_ELEMENT_ARRAY_BUFFER] = ctx.vao_objects[0].element_array_buffer_id;
		}
	}
}

GLboolean glIsVertexArray(GLuint array) {
	return array != 0 && ctx.vao_objects.find(array) != ctx.vao_objects.end();
}

void glBindVertexArray(GLuint array) {
	if (array != 0 && ctx.vao_objects.find(array) == ctx.vao_objects.end()) {
		ctx.vao_objects[array] = VertexArray();
	}
	ctx.current_vao = array;
	ctx.bound_buffers[GL_ELEMENT_ARRAY_BUFFER] = ctx.vao_objects[array].element_array_buffer_id;
}

// MARK: - Vertex attribute arrays

void glEnableVertexAttribArray(GLuint index) {
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glEnableVertexAttribArray: index %u >= GL_MAX_VERTEX_ATTRIBS", index);
		return;
	}
	ctx.vao_objects[ctx.current_vao].attribs[index].enabled = true;
}

void glDisableVertexAttribArray(GLuint index) {
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glDisableVertexAttribArray: index %u >= GL_MAX_VERTEX_ATTRIBS", index);
		return;
	}
	ctx.vao_objects[ctx.current_vao].attribs[index].enabled = false;
}

static bool validFloatAttribType(GLenum type) {
	switch (type) {
		case GL_BYTE:
		case GL_UNSIGNED_BYTE:
		case GL_SHORT:
		case GL_UNSIGNED_SHORT:
		case GL_INT:
		case GL_UNSIGNED_INT:
		case GL_HALF_FLOAT:
		case GL_FLOAT:
		case GL_INT_2_10_10_10_REV:
		case GL_UNSIGNED_INT_2_10_10_10_REV:
			return true;
		default:
			return false;
	}
}

static bool validIntegerAttribType(GLenum type) {
	return type == GL_BYTE || type == GL_UNSIGNED_BYTE || type == GL_SHORT ||
		type == GL_UNSIGNED_SHORT || type == GL_INT || type == GL_UNSIGNED_INT;
}

static NSUInteger vertexAttribElementSize(GLint size, GLenum type) {
	switch (type) {
		case GL_INT_2_10_10_10_REV:
		case GL_UNSIGNED_INT_2_10_10_10_REV:
			return 4;
		case GL_BYTE:
		case GL_UNSIGNED_BYTE:
			return (NSUInteger)size;
		case GL_SHORT:
		case GL_UNSIGNED_SHORT:
		case GL_HALF_FLOAT:
			return (NSUInteger)size * 2u;
		case GL_INT:
		case GL_UNSIGNED_INT:
		case GL_FLOAT:
			return (NSUInteger)size * 4u;
		default:
			return 0;
	}
}

static bool validVertexBindingIndex(GLuint binding_index) {
	if (binding_index < 16) return true;
	gl4metalSetError(GL_INVALID_VALUE);
	GL4METAL_LOG("vertex binding index %u >= GL_MAX_VERTEX_ATTRIB_BINDINGS", binding_index);
	return false;
}

static void materializeBufferName(GLuint buffer) {
	if (buffer != 0 && ctx.buffer_objects.find(buffer) == ctx.buffer_objects.end()) {
		ctx.buffer_objects[buffer] = nil;
		gl4metalSetBufferLogicalSize(buffer, 0);
	}
}
`
static void setVertexAttribFormatState(VertexAttrib &attrib, GLint size, GLenum type, GLboolean normalized, GLuint relative_offset, bool integer) {
	attrib.size = size;
	attrib.type = type;
	attrib.normalized = normalized;
	attrib.integer = integer;
	attrib.relative_offset = relative_offset;
}

// GL 4.3 / ARB_vertex_attrib_binding. Buffer state lives in a binding point;
// multiple attributes may reference the same point and therefore share its
// buffer, base offset, stride and instance divisor.
void glBindVertexBuffer(GLuint bindingindex, GLuint buffer, GLintptr offset, GLsizei stride) {
	if (!validVertexBindingIndex(bindingindex)) {
		return;
	}

	if (offset < 0 || stride < 0 || stride > 2048) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindVertexBuffer: invalid offset=%lld or stride=%d", (long long)offset, stride);
		return;
	}
	materializeBufferName(buffer);
	VertexBufferBinding &binding = ctx.vao_objects[ctx.current_vao].vertex_bindings[bindingindex];
	binding.buffer = buffer;
	binding.offset = offset;
	binding.stride = stride;
	binding.retains_deleted_buffer = false;
	binding.retained_deleted_buffer = nil;
	binding.retained_deleted_buffer_size = 0;
}

void glBindVertexBuffers(GLuint first, GLsizei count, const GLuint *buffers, const GLintptr *offsets, const GLsizei *strides) {
	if (count < 0 || (count > 0 && (!buffers || !offsets || !strides)) || (uint64_t)first + (uint64_t)std::max<GLsizei>(count, 0) > 16u) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glBindVertexBuffers: invalid first=%u count=%d or null arrays", first, count);
		return;
	}
	for (GLsizei index = 0; index < count; ++index) {
		if (offsets[index] < 0 || strides[index] < 0 || strides[index] > 2048) {
			gl4metalSetError(GL_INVALID_VALUE);
			GL4METAL_LOG("glBindVertexBuffers: invalid offset/stride at slot %u", first + (GLuint)index);
			return;
		}
	}
	for (GLsizei index = 0; index < count; ++index) {
		materializeBufferName(buffers[index]);
		VertexBufferBinding &binding = ctx.vao_objects[ctx.current_vao].vertex_bindings[first + (GLuint)index];
		binding.buffer = buffers[index];
		binding.offset = offsets[index];
		binding.stride = strides[index];
		binding.retains_deleted_buffer = false;
		binding.retained_deleted_buffer = nil;
		binding.retained_deleted_buffer_size = 0;
	}
}

void glVertexAttribFormat(GLuint attribindex, GLint size, GLenum type, GLboolean normalized, GLuint relativeoffset) {
	if (attribindex >= 16 || size < 1 || size > 4) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribFormat: invalid attrib=%u size=%d", attribindex, size);
		return;
	}
	if (!validFloatAttribType(type)) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glVertexAttribFormat: unsupported type 0x%X", type);
		return;
	}
	if (relativeoffset > 2047u) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribFormat: relative offset %u exceeds GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET", relativeoffset);
		return;
	}
	if ((type == GL_INT_2_10_10_10_REV || type == GL_UNSIGNED_INT_2_10_10_10_REV) && size != 4) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	setVertexAttribFormatState(ctx.vao_objects[ctx.current_vao].attribs[attribindex], size, type, normalized, relativeoffset, false);
}

void glVertexAttribIFormat(GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset) {
	if (attribindex >= 16 || size < 1 || size > 4) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribIFormat: invalid attrib=%u size=%d", attribindex, size);
		return;
	}
	if (!validIntegerAttribType(type)) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glVertexAttribIFormat: unsupported integer type 0x%X", type);
		return;
	}
	if (relativeoffset > 2047u) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribIFormat: relative offset %u exceeds GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET", relativeoffset);
		return;
	}
	setVertexAttribFormatState(ctx.vao_objects[ctx.current_vao].attribs[attribindex], size, type, GL_FALSE, relativeoffset, true);
}

// ARB_vertex_attrib_binding also defines the 64-bit/double format entry point.
// Metal vertex formats and the current MSL translator do not expose GL double
// vertex inputs, so export the entry point (rather than leaving a missing symbol)
// and report the unsupported format explicitly. Sodium terrain streams use the
// float/integer format entry points above.
void glVertexAttribLFormat(GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset) {
	if (attribindex >= 16 || size < 1 || size > 4) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (type != GL_DOUBLE) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (relativeoffset > 2047u) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	gl4metalSetError(GL_INVALID_OPERATION);
	GL4METAL_LOG("glVertexAttribLFormat: 64-bit double vertex attributes are not supported by the Metal backend");
}

void glVertexAttribBinding(GLuint attribindex, GLuint bindingindex) {
	if (attribindex >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribBinding: invalid attrib=%u", attribindex);
		return;
	}
	if (!validVertexBindingIndex(bindingindex)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribBinding: invalid binding=%u", bindingindex);
		return;
	}
	ctx.vao_objects[ctx.current_vao].attribs[attribindex].binding_index = bindingindex;
}

void glVertexBindingDivisor(GLuint bindingindex, GLuint divisor) {
	if (!validVertexBindingIndex(bindingindex)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexBindingDivisor: invalid binding=%u", bindingindex);
		return;
	}
	ctx.vao_objects[ctx.current_vao].vertex_bindings[bindingindex].divisor = divisor;
}

void glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *pointer) {
	if (index >= 16 || size < 1 || size > 4 || stride < 0 || stride > 2048) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribPointer: invalid index=%u size=%d stride=%d", index, size, stride);
		return;
	}
	if (!validFloatAttribType(type)) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glVertexAttribPointer: unsupported type 0x%X", type);
		return;
	}
	const GLuint buffer = boundBuffer(GL_ARRAY_BUFFER);
	if (buffer == 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glVertexAttribPointer: no GL_ARRAY_BUFFER bound; client arrays are not supported");
		return;
	}
	const uintptr_t pointer_offset = (uintptr_t)pointer;
	if (pointer_offset > (uintptr_t)std::numeric_limits<GLintptr>::max()) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if ((type == GL_INT_2_10_10_10_REV || type == GL_UNSIGNED_INT_2_10_10_10_REV) && size != 4) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	const NSUInteger element_bytes = vertexAttribElementSize(size, type);
	if (element_bytes == 0) { gl4metalSetError(GL_INVALID_ENUM); return; }
	VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	VertexAttrib &attrib = vao.attribs[index];
	VertexBufferBinding &binding = vao.vertex_bindings[index];
	setVertexAttribFormatState(attrib, size, type, normalized, 0, false);
	attrib.binding_index = index;
	binding.buffer = buffer;
	binding.offset = (GLintptr)pointer_offset;
	binding.stride = stride == 0 ? (GLsizei)element_bytes : stride;
	binding.retains_deleted_buffer = false;
	binding.retained_deleted_buffer = nil;
	binding.retained_deleted_buffer_size = 0;
}

void glVertexAttribIPointer(GLuint index, GLint size, GLenum type, GLsizei stride, const void *pointer) {
	if (index >= 16 || size < 1 || size > 4 || stride < 0 || stride > 2048) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribIPointer: invalid index=%u size=%d stride=%d", index, size, stride);
		return;
	}
	if (!validIntegerAttribType(type)) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glVertexAttribIPointer: unsupported integer type 0x%X", type);
		return;
	}
	const GLuint buffer = boundBuffer(GL_ARRAY_BUFFER);
	if (buffer == 0) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glVertexAttribIPointer: no GL_ARRAY_BUFFER bound; client arrays are not supported");
		return;
	}
	const uintptr_t pointer_offset = (uintptr_t)pointer;
	if (pointer_offset > (uintptr_t)std::numeric_limits<GLintptr>::max()) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	const NSUInteger element_bytes = vertexAttribElementSize(size, type);
	if (element_bytes == 0) { gl4metalSetError(GL_INVALID_ENUM); return; }
	VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	VertexAttrib &attrib = vao.attribs[index];
	VertexBufferBinding &binding = vao.vertex_bindings[index];
	setVertexAttribFormatState(attrib, size, type, GL_FALSE, 0, true);
	attrib.binding_index = index;
	binding.buffer = buffer;
	binding.offset = (GLintptr)pointer_offset;
	binding.stride = stride == 0 ? (GLsizei)element_bytes : stride;
	binding.retains_deleted_buffer = false;
	binding.retained_deleted_buffer = nil;
	binding.retained_deleted_buffer_size = 0;
}

void glVertexAttribDivisor(GLuint index, GLuint divisor) {
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glVertexAttribDivisor: index %u >= GL_MAX_VERTEX_ATTRIBS", index);
		return;
	}
	VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	vao.attribs[index].binding_index = index;
	vao.vertex_bindings[index].divisor = divisor;
}

void glGetVertexAttribdv(GLuint index, GLenum pname, GLdouble *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	GLfloat values[4] = { 0, 0, 0, 0 };
	glGetVertexAttribfv(index, pname, values);
	int count = pname == GL_CURRENT_VERTEX_ATTRIB ? 4 : 1;
	for (int c = 0; c < count; c++) {
		params[c] = values[c];
	}
}

void glGetVertexAttribfv(GLuint index, GLenum pname, GLfloat *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (pname == GL_CURRENT_VERTEX_ATTRIB && index < 16) {
		memcpy(params, genericAt(index).f, 16);
		return;
	}
	GLint value = 0;
	glGetVertexAttribiv(index, pname, &value);
	*params = (GLfloat)value;
}

static GLint genericFloatToGLint(float value) {
	if (!std::isfinite(value)) return 0;
	const double wideValue = (double)value;
	if (wideValue >= (double)std::numeric_limits<GLint>::max()) return std::numeric_limits<GLint>::max();
	if (wideValue <= (double)std::numeric_limits<GLint>::min()) return std::numeric_limits<GLint>::min();
	return (GLint)value;
}

void glGetVertexAttribiv(GLuint index, GLenum pname, GLint *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetVertexAttribiv: index %u >= GL_MAX_VERTEX_ATTRIBS (GL_INVALID_VALUE)", index);
		return;
	}
	const VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	const VertexAttrib &attrib = vao.attribs[index];
	if (attrib.binding_index >= 16) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glGetVertexAttribiv: attrib %u has invalid binding index %u (GL_INVALID_OPERATION)", index, attrib.binding_index);
		return;
	}
	const VertexBufferBinding &binding = vao.vertex_bindings[attrib.binding_index];
	switch (pname) {
		case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
			*params = attrib.enabled;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_SIZE:
			*params = attrib.size;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_TYPE:
			*params = (GLint)attrib.type;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
			*params = attrib.normalized;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
			*params = binding.stride;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
			*params = (GLint)binding.buffer;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_DIVISOR:
			*params = (GLint)binding.divisor;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_INTEGER:
			*params = attrib.integer;
			break;
		case GL_VERTEX_ATTRIB_ARRAY_LONG:
			*params = GL_FALSE;
			break;
		case GL_VERTEX_ATTRIB_BINDING:
			*params = (GLint)attrib.binding_index;
			break;
		case GL_VERTEX_ATTRIB_RELATIVE_OFFSET:
			*params = (GLint)attrib.relative_offset;
			break;
		case GL_CURRENT_VERTEX_ATTRIB: {
			const GenericAttrib &g = genericAt(index);
			for (int c = 0; c < 4; c++) {
				params[c] = genericFloatToGLint(g.f[c]);
			}
			break;
		}
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("glGetVertexAttribiv: unhandled pname 0x%X", pname);
			break;
	}
}

void glGetVertexAttribIiv(GLuint index, GLenum pname, GLint *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (pname == GL_CURRENT_VERTEX_ATTRIB && index < 16) {
		memcpy(params, genericAt(index).i, 16);
		return;
	}
	glGetVertexAttribiv(index, pname, params);
}

void glGetVertexAttribIuiv(GLuint index, GLenum pname, GLuint *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	GLint values[4] = {0, 0, 0, 0};
	glGetVertexAttribIiv(index, pname, values);
	memcpy(params, values, pname == GL_CURRENT_VERTEX_ATTRIB ? sizeof(values) : sizeof(values[0]));
}

void glGetVertexAttribPointerv(GLuint index, GLenum pname, void **pointer) {
	if (!pointer) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		*pointer = NULL;
		return;
	}
	if (pname != GL_VERTEX_ATTRIB_ARRAY_POINTER) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	const VertexArray &vao = ctx.vao_objects[ctx.current_vao];
	const VertexAttrib &attrib = vao.attribs[index];
	if (attrib.binding_index >= 16) {
		gl4metalSetError(GL_INVALID_OPERATION);
		*pointer = NULL;
		return;
	}
	const VertexBufferBinding &binding = vao.vertex_bindings[attrib.binding_index];
	if (binding.offset < 0 || (uint64_t)binding.offset + attrib.relative_offset > (uint64_t)UINTPTR_MAX) {
		gl4metalSetError(GL_INVALID_OPERATION); *pointer = NULL; return;
	}
	*pointer = (void *)(uintptr_t)((uint64_t)binding.offset + attrib.relative_offset);
}

// MARK: - Generic (constant) vertex attributes

void glVertexAttrib1d(GLuint index, GLdouble x) {
	const float values[1] = {
		(float)x
	};
	setGenericFloat(index, 1, values);
}

void glVertexAttrib1dv(GLuint index, const GLdouble *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[1];
	for (int i = 0; i < 1; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 1, values);
}

void glVertexAttrib1f(GLuint index, GLfloat x) {
	const float values[1] = {
		(float)x
	};
	setGenericFloat(index, 1, values);
}

void glVertexAttrib1fv(GLuint index, const GLfloat *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[1];
	for (int i = 0; i < 1; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 1, values);
}

void glVertexAttrib1s(GLuint index, GLshort x) {
	const float values[1] = { (float)x };
	setGenericFloat(index, 1, values);
}

void glVertexAttrib1sv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[1];
	for (int i = 0; i < 1; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 1, values);
}

void glVertexAttrib2d(GLuint index, GLdouble x, GLdouble y) {
	const float values[2] = { (float)x, (float)y };
	setGenericFloat(index, 2, values);
}

void glVertexAttrib2dv(GLuint index, const GLdouble *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[2];
	for (int i = 0; i < 2; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 2, values);
}

void glVertexAttrib2f(GLuint index, GLfloat x, GLfloat y) {
	const float values[2] = { (float)x, (float)y };
	setGenericFloat(index, 2, values);
}

void glVertexAttrib2fv(GLuint index, const GLfloat *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[2];
	for (int i = 0; i < 2; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 2, values);
}

void glVertexAttrib2s(GLuint index, GLshort x, GLshort y) {
	const float values[2] = { (float)x, (float)y };
	setGenericFloat(index, 2, values);
}

void glVertexAttrib2sv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[2];
	for (int i = 0; i < 2; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 2, values);
}

void glVertexAttrib3d(GLuint index, GLdouble x, GLdouble y, GLdouble z) {
	const float values[3] = { (float)x, (float)y, (float)z };
	setGenericFloat(index, 3, values);
}

void glVertexAttrib3dv(GLuint index, const GLdouble *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[3];
	for (int i = 0; i < 3; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 3, values);
}

void glVertexAttrib3f(GLuint index, GLfloat x, GLfloat y, GLfloat z) {
	const float values[3] = { (float)x, (float)y, (float)z };
	setGenericFloat(index, 3, values);
}

void glVertexAttrib3fv(GLuint index, const GLfloat *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[3];
	for (int i = 0; i < 3; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 3, values);
}

void glVertexAttrib3s(GLuint index, GLshort x, GLshort y, GLshort z) {
	const float values[3] = { (float)x, (float)y, (float)z };
	setGenericFloat(index, 3, values);
}

void glVertexAttrib3sv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[3];
	for (int i = 0; i < 3; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 3, values);
}

void glVertexAttrib4d(GLuint index, GLdouble x, GLdouble y, GLdouble z, GLdouble w) {
	const float values[4] = { (float)x, (float)y, (float)z, (float)w };
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4dv(GLuint index, const GLdouble *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4f(GLuint index, GLfloat x, GLfloat y, GLfloat z, GLfloat w) {
	const float values[4] = { (float)x, (float)y, (float)z, (float)w };
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4fv(GLuint index, const GLfloat *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4s(GLuint index, GLshort x, GLshort y, GLshort z, GLshort w) {
	const float values[4] = { (float)x, (float)y, (float)z, (float)w };
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4sv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nbv(GLuint index, const GLbyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = normalizeSigned(v[i], 127.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Niv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = normalizeSigned(v[i], 2147483647.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nsv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = normalizeSigned(v[i], 32767.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nub(GLuint index, GLubyte x, GLubyte y, GLubyte z, GLubyte w) {
	const float values[4] = { x / 255.0f, y / 255.0f, z / 255.0f, w / 255.0f };
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nubv(GLuint index, const GLubyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)(v[i] / 255.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nuiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)(v[i] / 4294967295.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4Nusv(GLuint index, const GLushort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)(v[i] / 65535.0);
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4bv(GLuint index, const GLbyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4iv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4ubv(GLuint index, const GLubyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4uiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

void glVertexAttrib4usv(GLuint index, const GLushort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	float values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (float)v[i];
	}
	setGenericFloat(index, 4, values);
}

// MARK: - Integer vertex attributes

void glVertexAttribI1i(GLuint index, GLint x) {
	const int32_t values[1] = { (int32_t)x };
	setGenericInt(index, 1, values);
}

void glVertexAttribI1iv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[1];
	for (int i = 0; i < 1; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 1, values);
}

void glVertexAttribI2i(GLuint index, GLint x, GLint y) {
	const int32_t values[2] = { (int32_t)x, (int32_t)y };
	setGenericInt(index, 2, values);
}

void glVertexAttribI2iv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[2];
	for (int i = 0; i < 2; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 2, values);
}

void glVertexAttribI3i(GLuint index, GLint x, GLint y, GLint z) {
	const int32_t values[3] = { (int32_t)x, (int32_t)y, (int32_t)z };
	setGenericInt(index, 3, values);
}

void glVertexAttribI3iv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[3];
	for (int i = 0; i < 3; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 3, values);
}

void glVertexAttribI4i(GLuint index, GLint x, GLint y, GLint z, GLint w) {
	const int32_t values[4] = { (int32_t)x, (int32_t)y, (int32_t)z, (int32_t)w };
	setGenericInt(index, 4, values);
}

void glVertexAttribI4iv(GLuint index, const GLint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 4, values);
}

void glVertexAttribI1ui(GLuint index, GLuint x) {
	const int32_t values[1] = { signedIntBitsFromUnsigned((uint32_t)x) };
	setGenericInt(index, 1, values);
}

void glVertexAttribI1uiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[1];
	for (int i = 0; i < 1; i++) {
		values[i] = signedIntBitsFromUnsigned((uint32_t)v[i]);
	}
	setGenericInt(index, 1, values);
}

void glVertexAttribI2ui(GLuint index, GLuint x, GLuint y) {
	const int32_t values[2] = { signedIntBitsFromUnsigned((uint32_t)x), signedIntBitsFromUnsigned((uint32_t)y) };
	setGenericInt(index, 2, values);
}

void glVertexAttribI2uiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[2];
	for (int i = 0; i < 2; i++) {
		values[i] = signedIntBitsFromUnsigned((uint32_t)v[i]);
	}
	setGenericInt(index, 2, values);
}

void glVertexAttribI3ui(GLuint index, GLuint x, GLuint y, GLuint z) {
	const int32_t values[3] = { signedIntBitsFromUnsigned((uint32_t)x), signedIntBitsFromUnsigned((uint32_t)y), signedIntBitsFromUnsigned((uint32_t)z) };
	setGenericInt(index, 3, values);
}

void glVertexAttribI3uiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[3];
	for (int i = 0; i < 3; i++) {
		values[i] = signedIntBitsFromUnsigned((uint32_t)v[i]);
	}
	setGenericInt(index, 3, values);
}

void glVertexAttribI4ui(GLuint index, GLuint x, GLuint y, GLuint z, GLuint w) {
	const int32_t values[4] = { signedIntBitsFromUnsigned((uint32_t)x), signedIntBitsFromUnsigned((uint32_t)y), signedIntBitsFromUnsigned((uint32_t)z), signedIntBitsFromUnsigned((uint32_t)w) };
	setGenericInt(index, 4, values);
}

void glVertexAttribI4uiv(GLuint index, const GLuint *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = signedIntBitsFromUnsigned((uint32_t)v[i]);
	}
	setGenericInt(index, 4, values);
}

void glVertexAttribI4bv(GLuint index, const GLbyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 4, values);
}

void glVertexAttribI4sv(GLuint index, const GLshort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 4, values);
}

void glVertexAttribI4ubv(GLuint index, const GLubyte *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 4, values);
}

void glVertexAttribI4usv(GLuint index, const GLushort *v) {
	if (!v) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	int32_t values[4];
	for (int i = 0; i < 4; i++) {
		values[i] = (int32_t)v[i];
	}
	setGenericInt(index, 4, values);
}

// MARK: - Packed (2_10_10_10) current generic vertex attributes

static int32_t signExtendPacked(uint32_t field, unsigned bits) {
	const uint32_t signBit = 1u << (bits - 1);
	return (int32_t)((field ^ signBit) - signBit);
}

static void setPackedGenericAttrib(GLuint index, int componentCount, GLenum type, GLboolean normalized, GLuint packed) {
	if (index >= 16) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (type != GL_INT_2_10_10_10_REV && type != GL_UNSIGNED_INT_2_10_10_10_REV) {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}
	if (componentCount < 1 || componentCount > 4) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	const bool isSigned = type == GL_INT_2_10_10_10_REV;
	const unsigned shifts[4] = { 0, 10, 20, 30 };
	const unsigned widths[4] = { 10, 10, 10, 2 };
	float values[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	for (int component = 0; component < componentCount; ++component) {
		const uint32_t mask = (1u << widths[component]) - 1u;
		const uint32_t field = (packed >> shifts[component]) & mask;
		if (isSigned) {
			const int32_t signedValue = signExtendPacked(field, widths[component]);
			const int32_t maxPositive = (1 << (widths[component] - 1)) - 1;
			values[component] = normalized ? (maxPositive > 0 ? std::max((float)signedValue / (float)maxPositive, -1.0f) : 0.0f) : (float)signedValue;
		} else {
			const uint32_t maxValue = mask;
			values[component] = normalized ? (float)field / (float)maxValue : (float)field;
		}
	}
	setGenericFloat(index, componentCount, values);
}

void glVertexAttribP1ui(GLuint index, GLenum type, GLboolean normalized, GLuint value) {
	setPackedGenericAttrib(index, 1, type, normalized, value);
}
void glVertexAttribP1uiv(GLuint index, GLenum type, GLboolean normalized, const GLuint *value) {
	if (!value) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	setPackedGenericAttrib(index, 1, type, normalized, value[0]);
}
void glVertexAttribP2ui(GLuint index, GLenum type, GLboolean normalized, GLuint value) {
	setPackedGenericAttrib(index, 2, type, normalized, value);
}
void glVertexAttribP2uiv(GLuint index, GLenum type, GLboolean normalized, const GLuint *value) {
	if (!value) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	setPackedGenericAttrib(index, 2, type, normalized, value[0]);
}
void glVertexAttribP3ui(GLuint index, GLenum type, GLboolean normalized, GLuint value) {
	setPackedGenericAttrib(index, 3, type, normalized, value);
}
void glVertexAttribP3uiv(GLuint index, GLenum type, GLboolean normalized, const GLuint *value) {
	if (!value) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	setPackedGenericAttrib(index, 3, type, normalized, value[0]);
}
void glVertexAttribP4ui(GLuint index, GLenum type, GLboolean normalized, GLuint value) {
	setPackedGenericAttrib(index, 4, type, normalized, value);
}
void glVertexAttribP4uiv(GLuint index, GLenum type, GLboolean normalized, const GLuint *value) {
	if (!value) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	setPackedGenericAttrib(index, 4, type, normalized, value[0]);
}
