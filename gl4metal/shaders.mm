#import "shaders.h"
#include <GL/glcorearb.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <utility>

GLuint glCreateShader(GLenum type) {
	const bool meshStage = type == GL_TASK_SHADER_EXT || type == GL_MESH_SHADER_EXT;
	if (type != GL_VERTEX_SHADER && type != GL_FRAGMENT_SHADER && type != GL_COMPUTE_SHADER && !meshStage) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glCreateShader: unsupported shader type 0x%X", type);
		return 0;
	}
	if (meshStage && !gl4metalSupportsMeshShaders()) {
		gl4metalSetError(GL_INVALID_ENUM);
		GL4METAL_LOG("glCreateShader: mesh/task stages require Metal mesh shading support (Apple7 or newer)");
		return 0;
	}
	try {
		GLuint shaderName = ctx.next_shader_id + 1u;
		if (shaderName == 0) shaderName = 1;
		const GLuint firstCandidate = shaderName;
		while (ctx.shader_objects.find(shaderName) != ctx.shader_objects.end() ||
			ctx.program_objects.find(shaderName) != ctx.program_objects.end()) {
			++shaderName;
			if (shaderName == 0) shaderName = 1;
			if (shaderName == firstCandidate) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				return 0;
			}
		}
		ShaderObject shaderObject;
		shaderObject.type = type;
		const auto inserted = ctx.shader_objects.emplace(shaderName, std::move(shaderObject));
		if (!inserted.second) {
			gl4metalSetError(GL_OUT_OF_MEMORY);
			return 0;
		}
		ctx.next_shader_id = shaderName;
		return shaderName;
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return 0;
	} catch (const std::length_error &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return 0;
	}
}

static bool shaderIsAttached(GLuint shader) {
	for (const auto &program : ctx.program_objects) {
		for (GLuint attached : program.second.shaders) {
			if (attached == shader) {
				return true;
			}
		}
	}
	return false;
}

void releaseShaderIfUnused(GLuint shader) {
	auto it = ctx.shader_objects.find(shader);
	if (it != ctx.shader_objects.end() && it->second.deleted && !shaderIsAttached(shader)) {
		ctx.shader_objects.erase(it);
	}
}

void glDeleteShader(GLuint shader) {
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		return;
	}
	it->second.deleted = GL_TRUE; // the object lives on while a program still has it attached
	releaseShaderIfUnused(shader);
}

GLboolean glIsShader(GLuint shader) {
	return ctx.shader_objects.find(shader) != ctx.shader_objects.end();
}

void glShaderSource(GLuint shader, GLsizei count, const GLchar *const*string, const GLint *length) {
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glShaderSource: invalid shader %u", shader);
		return;
	}
	if (count < 0 || (count > 0 && !string)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	std::string source;
	try {
		// Preflight all pieces and reserve once. Repeated geometric growth can leave
		// several large transient allocations alive while shaderpack source is joined.
		size_t totalLength = 0;
		for (GLsizei stringIndex = 0; stringIndex < count; ++stringIndex) {
			if (!string[stringIndex]) {
				gl4metalSetError(GL_INVALID_VALUE);
				return;
			}
			const size_t partLength = length && length[stringIndex] >= 0
				? (size_t)length[stringIndex] : std::strlen(string[stringIndex]);
			if (partLength > std::numeric_limits<size_t>::max() - totalLength) {
				gl4metalSetError(GL_OUT_OF_MEMORY);
				return;
			}
			totalLength += partLength;
		}
		source.reserve(totalLength);
		for (GLsizei stringIndex = 0; stringIndex < count; ++stringIndex) {
			const size_t partLength = length && length[stringIndex] >= 0
				? (size_t)length[stringIndex] : std::strlen(string[stringIndex]);
			source.append(string[stringIndex], partLength);
		}
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return;
	} catch (const std::length_error &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return;
	}
	std::shared_ptr<const std::string> sourceStorage;
	try {
		sourceStorage = std::make_shared<const std::string>(std::move(source));
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return;
	} catch (const std::length_error &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		return;
	}
	ShaderObject &shaderObject = it->second;
	shaderObject.source = std::move(sourceStorage);
	// Replacing source invalidates only the shader object's compile result. A
	// previously linked program executable remains valid until it is relinked.
	shaderObject.compiled = GL_FALSE;
	shaderObject.compiled_stage.reset();
	shaderObject.info_log.clear();
}

void glCompileShader(GLuint shader) {
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glCompileShader: invalid shader %u", shader);
		return;
	}
	ShaderObject &shaderObject = it->second;
	shaderObject.compiled = GL_FALSE;
	shaderObject.compiled_stage.reset();
	shaderObject.info_log.clear();
	if (!shaderObject.source || shaderObject.source->empty()) {
		shaderObject.info_log = "shader source is empty\n";
		return;
	}

	// glCompileShader performs the real GLSL stage parse and validation. The
	// parsed glslang intermediate is retained for the first program link, where
	// cross-stage validation, SPIR-V generation and MSL translation take place.
	shaderObject.compiled_stage = compileShaderStage((uint32_t)shaderObject.type,
		*shaderObject.source, shaderObject.info_log);
	shaderObject.compiled = shaderObject.compiled_stage ? GL_TRUE : GL_FALSE;
	if (!shaderObject.compiled) {
		GL4METAL_LOG("glCompileShader(%u) failed:\n%s", shader, shaderObject.info_log.c_str());
		return;
	}

	const char *dump = getenv("GL4METAL_DUMP_SHADERS");
	if (dump && dump[0] == '1') {
		const char *stageName = shaderObject.type == GL_VERTEX_SHADER ? "vertex" :
			(shaderObject.type == GL_FRAGMENT_SHADER ? "fragment" : (shaderObject.type == GL_COMPUTE_SHADER ? "compute" :
			(shaderObject.type == GL_TASK_SHADER_EXT ? "task" : "mesh")));
		GL4METAL_LOG("---- %s shader %u ----\n%s\n---- end shader %u ----", stageName,
			shader, shaderObject.source ? shaderObject.source->c_str() : "", shader);
	}
}

void glGetShaderiv(GLuint shader, GLenum pname, GLint *params) {
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		*params = 0;
		return;
	}
	const ShaderObject &shaderObject = it->second;
	switch (pname) {
		case GL_SHADER_TYPE:
			*params = (GLint)shaderObject.type;
			break;
		case GL_DELETE_STATUS:
			*params = shaderObject.deleted;
			break;
		case GL_COMPILE_STATUS:
			*params = shaderObject.compiled;
			break;
		case GL_INFO_LOG_LENGTH: {
			const size_t logLength = shaderObject.info_log.size();
			*params = logLength == 0 ? 0 : (logLength >= (size_t)INT_MAX ? INT_MAX : (GLint)logLength + 1);
			break;
		}
		case GL_SHADER_SOURCE_LENGTH: {
			const size_t sourceLength = shaderObject.source ? shaderObject.source->size() : 0;
			*params = sourceLength == 0 ? 0 : (sourceLength >= (size_t)INT_MAX ? INT_MAX : (GLint)sourceLength + 1);
			break;
		}
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			*params = 0;
			break;
	}
}

void copyGLString(const std::string &src, GLsizei bufSize, GLsizei *length, GLchar *dst) {
	GLsizei n = 0;
	if (bufSize > 0 && dst) {
		const size_t maxCopy = std::min<size_t>((size_t)(bufSize - 1), src.size());
		n = (GLsizei)maxCopy; // bufSize is GLsizei, so maxCopy is at most INT_MAX - 1.
		if (maxCopy != 0) memcpy(dst, src.data(), maxCopy);
		dst[n] = '\0';
	}
	if (length) {
		*length = n; // characters written, without the NUL terminator
	}
}

void glGetShaderInfoLog(GLuint shader, GLsizei bufSize, GLsizei *length, GLchar *infoLog) {
	if (bufSize < 0 || (bufSize > 0 && !infoLog)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		if (length) *length = 0;
		return;
	}
	copyGLString(it->second.info_log, bufSize, length, infoLog);
}

void glGetShaderSource(GLuint shader, GLsizei bufSize, GLsizei *length, GLchar *source) {
	if (bufSize < 0 || (bufSize > 0 && !source)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.shader_objects.find(shader);
	if (it == ctx.shader_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		if (length) *length = 0;
		return;
	}
	static const std::string emptySource;
	const std::string &storedSource = it->second.source ? *it->second.source : emptySource;
	copyGLString(storedSource, bufSize, length, source);
}
