#import "uniform.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <new>

// MARK: - Helpers
// glUniform* writes into the CPU copy of the current program's default uniform block (std140 layout taken from
// SPIR-V reflection). Per-stage revisions let the draw/compute paths skip unchanged encoder uploads and create
// immutable or command-buffer-scoped Metal buffer snapshots for blocks larger than Metal's 4 KiB setBytes limit.

enum SrcKind { SrcFloat, SrcInt, SrcUInt };

static ProgramObject *currentProgram() {
	if (ctx.current_program == 0) {
		return nullptr;
	}
	auto it = ctx.program_objects.find(ctx.current_program);
	return it == ctx.program_objects.end() ? nullptr : &it->second;
}

static ProgramUniform *uniformAt(ProgramObject &p, GLint location, GLint &element) {
	if (location < 0 || (size_t)location >= p.locations.size()) return nullptr;
	const auto &locationEntry = p.locations[(size_t)location];
	if (locationEntry.first >= p.uniforms.size()) return nullptr;
	element = locationEntry.second;
	return &p.uniforms[locationEntry.first];
}

static double srcValue(SrcKind kind, const void *data, size_t index) {
	switch (kind) {
		case SrcFloat:
			return ((const GLfloat *)data)[index];
		case SrcInt:
			return ((const GLint *)data)[index];
		default:
			return ((const GLuint *)data)[index];
	}
}

static GLint uniformDoubleToGLint(double value) {
	const double maximum = (double)std::numeric_limits<GLint>::max();
	const double minimum = (double)std::numeric_limits<GLint>::min();
	if (!std::isfinite(value)) return 0;
	if (value >= maximum) return std::numeric_limits<GLint>::max();
	if (value <= minimum) return std::numeric_limits<GLint>::min();
	return (GLint)value;
}

static GLuint uniformDoubleToGLuint(double value) {
	const double maximum = (double)std::numeric_limits<GLuint>::max();
	if (!std::isfinite(value) || value <= 0.0) return 0u;
	if (value >= maximum) return std::numeric_limits<GLuint>::max();
	return (GLuint)value;
}

static bool checkedUniformAdd(size_t a, size_t b, size_t &out) {
	if (b > std::numeric_limits<size_t>::max() - a) return false;
	out = a + b;
	return true;
}

static bool checkedUniformMul(size_t a, size_t b, size_t &out) {
	if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
	out = a * b;
	return true;
}

static bool uniformElementBase(const TranslatedUniform::Stage &stage, GLint element, size_t &base) {
	if (element < 0) return false;
	size_t elementOffset = 0;
	if (!checkedUniformMul((size_t)element, stage.array_stride, elementOffset)) return false;
	return checkedUniformAdd(stage.offset, elementOffset, base);
}

static void storeComponent(uint8_t *dst, TranslatedUniform::Kind kind, double value) {
	switch (kind) {
		case TranslatedUniform::Float: {
			// NaN/Inf are valid floating-point uniform payloads; keep their bit-level
			// semantics rather than silently rewriting shader inputs.
			float f = (float)value;
			memcpy(dst, &f, 4);
			break;
		}
		case TranslatedUniform::Int: {
			// Avoid undefined floating/integer conversion for mismatched API entry
			// points or malformed values. Valid GLint inputs are unchanged.
			const int32_t maximum = std::numeric_limits<int32_t>::max();
			const int32_t minimum = std::numeric_limits<int32_t>::min();
			int32_t n = !std::isfinite(value) ? 0 :
				(value >= (double)maximum ? maximum :
				 (value <= (double)minimum ? minimum : (int32_t)value));
			memcpy(dst, &n, 4);
			break;
		}
		case TranslatedUniform::Bool: {
			uint32_t b = value != 0.0 ? 1u : 0u;
			memcpy(dst, &b, 4);
			break;
		}
		default: {
			const uint32_t maximum = std::numeric_limits<uint32_t>::max();
			uint32_t u = !std::isfinite(value) || value <= 0.0 ? 0u :
				(value >= (double)maximum ? maximum : (uint32_t)value);
			memcpy(dst, &u, 4);
			break;
		}
	}
}

static inline void bumpUniformDataRevision(ProgramObject &program, int stage) {
	uint64_t &revision = program.uniform_data_revision[stage];
	++revision;
	if (revision == 0) ++revision; // reserve zero for an uninitialized GPU snapshot
}

// glUniform{1,2,3,4}{f,i,ui}[v]: `count` consecutive array elements starting at `location`.
static void writeVector(GLint location, GLsizei count, int comps, SrcKind kind, const void *data, const char *caller) {
	if (count < 0 || (count > 0 && !data)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: negative count or null uniform data", caller);
		return;
	}
	if (location == -1) {
		return; // GL silently ignores location -1 and zero-length updates.
	}
	ProgramObject *p = currentProgram();
	GLint element = 0;
	ProgramUniform *u = p ? uniformAt(*p, location, element) : nullptr;
	if (!u) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no current program or invalid location %d (GL_INVALID_OPERATION)", caller, location);
		return;
	}
	if (element < 0 || element >= u->info.array_size) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: uniform location resolves outside the reflected array", caller);
		return;
	}
	const size_t availableElements = (size_t)(u->info.array_size - element);
	const size_t writeCount = std::min((size_t)count, availableElements);

	if (u->info.kind == TranslatedUniform::Sampler) { // glUniform1i(sampler, textureUnit)
		if (comps != 1 || (size_t)element > u->units.size() ||
			writeCount > u->units.size() - (size_t)element) {
			gl4metalSetError(GL_INVALID_OPERATION);
			return;
		}
		for (size_t i = 0; i < writeCount; ++i) {
			u->units[(size_t)element + i] = uniformDoubleToGLint(srcValue(kind, data, i));
		}
		return;
	}
	if (u->is_image) {
		if (comps != 1 || kind != SrcInt) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: image uniforms require glUniform1i/glUniform1iv", caller);
			return;
		}
		if (u->image_index < 0) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: image uniform '%s' has no reflected image index", caller, u->info.name.c_str());
			return;
		}
		const size_t imageBase = (size_t)u->image_index;
		if (imageBase > p->image_units.size() || (size_t)element > p->image_units.size() - imageBase ||
			writeCount > p->image_units.size() - imageBase - (size_t)element) {
			gl4metalSetError(GL_INVALID_OPERATION);
			GL4METAL_LOG("%s: image uniform '%s' exceeds the reflected image unit array", caller, u->info.name.c_str());
			return;
		}
		for (size_t i = 0; i < writeCount; ++i) {
			const size_t imageUnitIndex = (size_t)u->image_index + (size_t)element + i;
			const GLint imageUnit = (GLint)srcValue(kind, data, i);
			if (imageUnit < 0 || imageUnit >= GL4METAL_MAX_IMAGE_UNITS || imageUnitIndex >= p->image_units.size()) {
				gl4metalSetError(GL_INVALID_VALUE);
				GL4METAL_LOG("%s: image uniform '%s' references invalid image unit %d (limit=%d)", caller, u->info.name.c_str(), imageUnit, GL4METAL_MAX_IMAGE_UNITS);
				return;
			}
			p->image_units[imageUnitIndex] = imageUnit;
		}
		return;
	}
	if (comps != u->info.vecsize || u->info.columns != 1) {
		GL4METAL_LOG("%s: uniform '%s' is %dx%d, call writes %d components (GL_INVALID_OPERATION)", caller, u->info.name.c_str(), u->info.vecsize, u->info.columns, comps);
		return;
	}

	bool stageDirty[5] = {false, false, false, false, false};
	for (size_t i = 0; i < writeCount; ++i) {
		for (int stageIndex = 0; stageIndex < 5; ++stageIndex) {
			const TranslatedUniform::Stage &stage = u->info.stage[stageIndex];
			if (!stage.present) continue;
			size_t base = 0;
			size_t byteCount = 0;
			if (!uniformElementBase(stage, element + (GLint)i, base) ||
				!checkedUniformMul((size_t)comps, 4u, byteCount) ||
				base > p->uniform_data[stageIndex].size() ||
				byteCount > p->uniform_data[stageIndex].size() - base) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: reflected uniform '%s' exceeds its stage data buffer", caller, u->info.name.c_str());
				for (int dirtyStage = 0; dirtyStage < 5; ++dirtyStage)
					if (stageDirty[dirtyStage]) bumpUniformDataRevision(*p, dirtyStage);
				return;
			}
			for (int component = 0; component < comps; ++component) {
				uint8_t encoded[4];
				storeComponent(encoded, u->info.kind, srcValue(kind, data, i * (size_t)comps + (size_t)component));
				uint8_t *destination = p->uniform_data[stageIndex].data() + base + (size_t)component * 4u;
				if (memcmp(destination, encoded, sizeof(encoded)) != 0) {
					memcpy(destination, encoded, sizeof(encoded));
					stageDirty[stageIndex] = true;
				}
			}
		}
	}
	for (int stageIndex = 0; stageIndex < 5; ++stageIndex) {
		if (stageDirty[stageIndex]) bumpUniformDataRevision(*p, stageIndex);
	}
}

// glUniformMatrix{C}x{R}fv: GL data is column-major unless `transpose`.
static void writeMatrix(GLint location, GLsizei count, int cols, int rows, GLboolean transpose, const GLfloat *value, const char *caller) {
	if (count < 0 || (count > 0 && !value)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("%s: negative count or null matrix data", caller);
		return;
	}
	if (location == -1) return;
	ProgramObject *p = currentProgram();
	GLint element = 0;
	ProgramUniform *u = p ? uniformAt(*p, location, element) : nullptr;
	if (!u) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: no current program or invalid location %d (GL_INVALID_OPERATION)", caller, location);
		return;
	}
	if (element < 0 || element >= u->info.array_size) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: uniform location resolves outside the reflected array", caller);
		return;
	}
	if (u->info.columns != cols || u->info.vecsize != rows) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("%s: uniform '%s' is %dx%d, call writes %dx%d (GL_INVALID_OPERATION)", caller, u->info.name.c_str(), u->info.columns, u->info.vecsize, cols, rows);
		return;
	}
	const size_t writeCount = std::min((size_t)count, (size_t)(u->info.array_size - element));
	const size_t matrixElements = (size_t)cols * (size_t)rows;
	bool stageDirty[5] = {false, false, false, false, false};
	for (size_t i = 0; i < writeCount; ++i) {
		const GLfloat *matrix = value + i * matrixElements;
		for (int stageIndex = 0; stageIndex < 5; ++stageIndex) {
			const TranslatedUniform::Stage &stage = u->info.stage[stageIndex];
			if (!stage.present) continue;
			size_t base = 0, lastColumnOffset = 0, matrixBytes = 0, matrixEnd = 0;
			if (!uniformElementBase(stage, element + (GLint)i, base) ||
				!checkedUniformMul((size_t)(cols - 1), stage.matrix_stride, lastColumnOffset) ||
				!checkedUniformMul((size_t)rows, 4u, matrixBytes) ||
				!checkedUniformAdd(lastColumnOffset, matrixBytes, matrixEnd) ||
				base > p->uniform_data[stageIndex].size() ||
				matrixEnd > p->uniform_data[stageIndex].size() - base) {
				gl4metalSetError(GL_INVALID_OPERATION);
				GL4METAL_LOG("%s: reflected matrix uniform '%s' exceeds its stage data buffer", caller, u->info.name.c_str());
				for (int dirtyStage = 0; dirtyStage < 5; ++dirtyStage)
					if (stageDirty[dirtyStage]) bumpUniformDataRevision(*p, dirtyStage);
				return;
			}
			for (int column = 0; column < cols; ++column) {
				for (int row = 0; row < rows; ++row) {
					const float component = transpose ? matrix[row * cols + column] : matrix[column * rows + row];
					const size_t destinationOffset = base + (size_t)column * stage.matrix_stride + (size_t)row * 4u;
					uint8_t *destination = p->uniform_data[stageIndex].data() + destinationOffset;
					if (memcmp(destination, &component, sizeof(component)) != 0) {
						memcpy(destination, &component, sizeof(component));
						stageDirty[stageIndex] = true;
					}
				}
			}
		}
	}
	for (int stageIndex = 0; stageIndex < 5; ++stageIndex) {
		if (stageDirty[stageIndex]) bumpUniformDataRevision(*p, stageIndex);
	}
}

// MARK: - Uniform reflection helpers

static GLenum glTypeOf(const TranslatedUniform &u) {
	if (u.kind == TranslatedUniform::Sampler) {
		if (u.sampler_gl_type != 0) return (GLenum)u.sampler_gl_type;
		switch (u.dim) {
			case TranslatedUniform::DimCube:    return GL_SAMPLER_CUBE;
			case TranslatedUniform::Dim3D:      return GL_SAMPLER_3D;
			case TranslatedUniform::Dim2DArray: return GL_SAMPLER_2D_ARRAY;
			default:                            return GL_SAMPLER_2D;
		}
	}
	int c = std::min(std::max(u.vecsize, 1), 4) - 1;
	if (u.columns > 1) {
		static const GLenum square[3] = { GL_FLOAT_MAT2, GL_FLOAT_MAT3, GL_FLOAT_MAT4 };
		if (u.columns == u.vecsize) {
			return square[u.columns - 2];
		}
		// glUniformMatrix{columns}x{rows}
		static const GLenum rect[3][3] = { { GL_FLOAT_MAT2x3, GL_FLOAT_MAT2x4, 0 }, { GL_FLOAT_MAT3x2, GL_FLOAT_MAT3x4, 0 }, { GL_FLOAT_MAT4x2, GL_FLOAT_MAT4x3, 0 } };
		int col = u.columns - 2;
		int row = u.vecsize == 2 ? 0 : (u.vecsize == 3 ? (u.columns == 2 ? 0 : 1) : 1);
		if (u.columns == 2) row = u.vecsize == 3 ? 0 : 1;
		if (u.columns == 3) row = u.vecsize == 2 ? 0 : 1;
		if (u.columns == 4) row = u.vecsize == 2 ? 0 : 1;
		return rect[col][row];
	}
	static const GLenum floats[4] = { GL_FLOAT, GL_FLOAT_VEC2, GL_FLOAT_VEC3, GL_FLOAT_VEC4 };
	static const GLenum ints[4]   = { GL_INT, GL_INT_VEC2, GL_INT_VEC3, GL_INT_VEC4 };
	static const GLenum uints[4]  = { GL_UNSIGNED_INT, GL_UNSIGNED_INT_VEC2, GL_UNSIGNED_INT_VEC3, GL_UNSIGNED_INT_VEC4 };
	static const GLenum bools[4]  = { GL_BOOL, GL_BOOL_VEC2, GL_BOOL_VEC3, GL_BOOL_VEC4 };
	switch (u.kind) {
		case TranslatedUniform::Int:  return ints[c];
		case TranslatedUniform::UInt: return uints[c];
		case TranslatedUniform::Bool: return bools[c];
		default:                      return floats[c];
	}
}

static std::string activeName(const TranslatedUniform &u) {
	return u.array_size > 1 ? u.name + "[0]" : u.name; // arrays are reported as "name[0]"
}

// Reads `count` components of a uniform back from the CPU copy of its block.
static void readUniform(GLuint program, GLint location, int count, double *out) {
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || location < 0 || (size_t)location >= it->second.locations.size()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glGetUniform*: invalid program %u or location %d (GL_INVALID_OPERATION)", program, location);
		return;
	}
	ProgramObject &p = it->second;
	const auto &locationEntry = p.locations[(size_t)location];
	if (locationEntry.first >= p.uniforms.size()) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glGetUniform*: location %d is out of bounds (GL_INVALID_OPERATION)", location);
		return;
	}
	const ProgramUniform &u = p.uniforms[locationEntry.first];
	GLint element = locationEntry.second;
	if (u.is_image) {
		if (u.image_index >= 0 && (size_t)u.image_index <= p.image_units.size() &&
			(size_t)element < p.image_units.size() - (size_t)u.image_index) {
			out[0] = p.image_units[(size_t)u.image_index + (size_t)element];
		}
		return;
	}
	if (u.info.kind == TranslatedUniform::Sampler) {
		if (element >= 0 && (size_t)element < u.units.size()) out[0] = u.units[(size_t)element];
		return;
	}
	for (int stageIndex = 0; stageIndex < 5; ++stageIndex) {
		const TranslatedUniform::Stage &stage = u.info.stage[stageIndex];
		if (!stage.present) continue;
		size_t base = 0;
		if (!uniformElementBase(stage, element, base)) return;
		const int rows = u.info.vecsize, cols = u.info.columns;
		if (rows <= 0 || cols <= 0) return;
		for (int component = 0; component < count; ++component) {
			if (component >= rows * cols) break;
			size_t componentOffset = 0;
			if (cols > 1) {
				size_t columnOffset = 0, rowOffset = 0;
				if (!checkedUniformMul((size_t)(component / rows), stage.matrix_stride, columnOffset) ||
					!checkedUniformMul((size_t)(component % rows), 4u, rowOffset) ||
					!checkedUniformAdd(columnOffset, rowOffset, componentOffset)) return;
			} else if (!checkedUniformMul((size_t)component, 4u, componentOffset)) {
				return;
			}
			size_t at = 0;
			if (!checkedUniformAdd(base, componentOffset, at) ||
				at > p.uniform_data[stageIndex].size() || 4u > p.uniform_data[stageIndex].size() - at) break;
			if (u.info.kind == TranslatedUniform::Float) {
				float value = 0.0f; memcpy(&value, p.uniform_data[stageIndex].data() + at, 4); out[component] = value;
			} else if (u.info.kind == TranslatedUniform::Int) {
				int32_t value = 0; memcpy(&value, p.uniform_data[stageIndex].data() + at, 4); out[component] = value;
			} else {
				uint32_t value = 0; memcpy(&value, p.uniform_data[stageIndex].data() + at, 4); out[component] = value;
			}
		}
		return;
	}
}

static int componentsAt(GLuint program, GLint location) {
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || location < 0 || (size_t)location >= it->second.locations.size()) {
		return 0;
	}
	const auto &locationEntry = it->second.locations[(size_t)location];
	if (locationEntry.first >= it->second.uniforms.size()) return 0;
	const ProgramUniform &programUniform = it->second.uniforms[locationEntry.first];
	const TranslatedUniform &u = programUniform.info;
	if (programUniform.is_image || u.kind == TranslatedUniform::Sampler) return 1;
	if (u.vecsize < 1 || u.vecsize > 4 || u.columns < 1 || u.columns > 4) return 0;
	return u.vecsize * u.columns;
}

// MARK: - Uniform locations and queries

GLint glGetUniformLocation(GLuint program, const GLchar *name) {
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || !it->second.linked || !name) return -1;
	try {
		// "name" and "name[0]" address the first element, "name[n]" element n.
		std::string base(name);
		GLint element = 0;
		const size_t bracket = base.find('[');
		if (bracket != std::string::npos) {
			errno = 0;
			char *parsedEnd = nullptr;
			const char *elementText = base.c_str() + bracket + 1;
			const char *closingBracket = std::strchr(elementText, ']');
			if (!closingBracket || closingBracket[1] != '\0') return -1;
			const long parsedElement = std::strtol(elementText, &parsedEnd, 10);
			if (errno == ERANGE || parsedEnd != closingBracket || parsedEnd == elementText ||
				parsedElement < 0 || parsedElement > (long)std::numeric_limits<GLint>::max()) return -1;
			element = (GLint)parsedElement;
			base.resize(bracket);
		}
		for (const ProgramUniform &uniform : it->second.uniforms) {
			if (uniform.info.name == base) {
				if (element < 0 || element >= uniform.info.array_size || uniform.base_location < 0 ||
					element > std::numeric_limits<GLint>::max() - uniform.base_location) return -1;
				return uniform.base_location + element;
			}
		}
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glGetUniformLocation: CPU memory allocation failed");
	}
	return -1; // inactive (not referenced by the shaders), or lookup allocation failed.
}

void glGetUniformfv(GLuint program, GLint location, GLfloat *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	double values[16] = { 0 };
	int n = componentsAt(program, location);
	readUniform(program, location, n, values);
	for (int i = 0; i < n; i++) {
		params[i] = (GLfloat)values[i];
	}
}

void glGetUniformiv(GLuint program, GLint location, GLint *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	double values[16] = { 0 };
	int n = componentsAt(program, location);
	readUniform(program, location, n, values);
	for (int i = 0; i < n; i++) {
		params[i] = uniformDoubleToGLint(values[i]);
	}
}

void glGetUniformuiv(GLuint program, GLint location, GLuint *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	double values[16] = { 0 };
	int n = componentsAt(program, location);
	readUniform(program, location, n, values);
	for (int i = 0; i < n; i++) {
		params[i] = uniformDoubleToGLuint(values[i]);
	}
}

void glGetActiveUniform(GLuint program, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name) {
	if (bufSize < 0 || (bufSize > 0 && !name)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || index >= it->second.active_uniforms.size()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetActiveUniform: invalid program %u or uniform index %u (GL_INVALID_VALUE)", program, index);
		if (length) *length = 0;
		return;
	}
	const ActiveUniformInfo &uniform = it->second.active_uniforms[index];
	if (size) *size = uniform.size;
	if (type) *type = uniform.type;
	copyGLString(uniform.name, bufSize, length, name);
}

void glGetUniformIndices(GLuint program, GLsizei uniformCount, const GLchar *const*uniformNames, GLuint *uniformIndices) {
	if (uniformCount < 0 || (uniformCount > 0 && (!uniformNames || !uniformIndices))) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || !it->second.linked) {
		gl4metalSetError(GL_INVALID_VALUE);
		for (GLsizei i = 0; i < uniformCount; ++i) uniformIndices[i] = GL_INVALID_INDEX;
		GL4METAL_LOG("glGetUniformIndices: invalid program %u (GL_INVALID_VALUE)", program);
		return;
	}
	for (GLsizei i = 0; i < uniformCount; ++i) uniformIndices[i] = GL_INVALID_INDEX;
	try {
		for (GLsizei i = 0; i < uniformCount; i++) {
			if (!uniformNames[i]) continue;
			std::string wanted(uniformNames[i]);
			const size_t bracket = wanted.find('[');
			if (bracket != std::string::npos && !wanted.empty() && wanted.back() == ']') wanted.resize(bracket);
			for (size_t k = 0; k < it->second.active_uniforms.size(); k++) {
				const ActiveUniformInfo &active = it->second.active_uniforms[k];
				const size_t activeBracket = active.name.find('[');
				const size_t activeLength = activeBracket == std::string::npos ? active.name.size() : activeBracket;
				if (activeLength == wanted.size() && active.name.compare(0, activeLength, wanted) == 0) {
					uniformIndices[i] = (GLuint)k;
					break;
				}
			}
		}
	} catch (const std::bad_alloc &) {
		gl4metalSetError(GL_OUT_OF_MEMORY);
		GL4METAL_LOG("glGetUniformIndices: CPU memory allocation failed");
	}
}

void glGetActiveUniformsiv(GLuint program, GLsizei uniformCount, const GLuint *uniformIndices, GLenum pname, GLint *params) {
	if (uniformCount < 0 || (uniformCount > 0 && (!uniformIndices || !params))) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || !it->second.linked) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetActiveUniformsiv: invalid program %u (GL_INVALID_VALUE)", program);
		if (params) for (GLsizei i = 0; i < uniformCount; ++i) params[i] = 0;
		return;
	}
	for (GLsizei i = 0; i < uniformCount; i++) {
		if (uniformIndices[i] >= it->second.active_uniforms.size()) {
			gl4metalSetError(GL_INVALID_VALUE);
			params[i] = 0;
			continue;
		}
		const ActiveUniformInfo &uniform = it->second.active_uniforms[uniformIndices[i]];
		switch (pname) {
			case GL_UNIFORM_TYPE: params[i] = (GLint)uniform.type; break;
			case GL_UNIFORM_SIZE: params[i] = uniform.size; break;
			case GL_UNIFORM_NAME_LENGTH: params[i] = (GLint)uniform.name.size() + 1; break;
			case GL_UNIFORM_BLOCK_INDEX: params[i] = uniform.block_index; break;
			case GL_UNIFORM_OFFSET: params[i] = uniform.offset; break;
			case GL_UNIFORM_ARRAY_STRIDE: params[i] = uniform.array_stride; break;
			case GL_UNIFORM_MATRIX_STRIDE: params[i] = uniform.matrix_stride; break;
			case GL_UNIFORM_IS_ROW_MAJOR: params[i] = uniform.row_major ? GL_TRUE : GL_FALSE; break;
			default:
				gl4metalSetError(GL_INVALID_ENUM);
				GL4METAL_LOG("glGetActiveUniformsiv: unhandled pname 0x%X", pname);
				params[i] = 0;
				break;
		}
	}
}

void glGetActiveUniformName(GLuint program, GLuint uniformIndex, GLsizei bufSize, GLsizei *length, GLchar *uniformName) {
	if (bufSize < 0 || (bufSize > 0 && !uniformName)) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetActiveUniformName: invalid bufSize %d or name pointer (GL_INVALID_VALUE)", bufSize);
		return;
	}
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || uniformIndex >= it->second.active_uniforms.size()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetActiveUniformName: invalid program %u or uniform %u", program, uniformIndex);
		if (length) *length = 0;
		return;
	}
	copyGLString(it->second.active_uniforms[uniformIndex].name, bufSize, length, uniformName);
}

// MARK: - Uniform blocks

GLuint glGetUniformBlockIndex(GLuint program, const GLchar *uniformBlockName) {
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || !it->second.linked || !uniformBlockName) return GL_INVALID_INDEX;
	for (size_t i = 0; i < it->second.blocks.size(); i++) {
		if (it->second.blocks[i].info.name == uniformBlockName) return (GLuint)i;
	}
	return GL_INVALID_INDEX;
}

void glGetActiveUniformBlockiv(GLuint program, GLuint uniformBlockIndex, GLenum pname, GLint *params) {
	auto it = ctx.program_objects.find(program);
	if (!params) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (it == ctx.program_objects.end() || uniformBlockIndex >= it->second.blocks.size()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glGetActiveUniformBlockiv: invalid program %u or block %u", program, uniformBlockIndex);
		*params = 0;
		return;
	}
	const ProgramBlock &block = it->second.blocks[uniformBlockIndex];
	switch (pname) {
		case GL_UNIFORM_BLOCK_BINDING:
			*params = (GLint)block.binding_point;
			break;
		case GL_UNIFORM_BLOCK_DATA_SIZE:
			*params = (GLint)block.info.size;
			break;
		case GL_UNIFORM_BLOCK_NAME_LENGTH:
			*params = (GLint)block.info.name.size() + 1;
			break;
		case GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS:
			*params = (GLint)block.active_uniform_indices.size();
			break;
		case GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES:
			for (size_t i = 0; i < block.active_uniform_indices.size(); ++i) {
				params[i] = (GLint)block.active_uniform_indices[i];
			}
			break;
		case GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER:
			*params = block.info.stage[0].present;
			break;
		case GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER: 
			*params = block.info.stage[1].present; 
			break;
		case GL_UNIFORM_BLOCK_REFERENCED_BY_COMPUTE_SHADER: 
			*params = block.info.stage[2].present; 
			break;
		case GL_UNIFORM_BLOCK_REFERENCED_BY_TASK_SHADER_EXT: 
			*params = block.info.stage[3].present; 
			break;
		case GL_UNIFORM_BLOCK_REFERENCED_BY_MESH_SHADER_EXT: 
			*params = block.info.stage[4].present; 
			break;
		default:
			gl4metalSetError(GL_INVALID_ENUM);
			GL4METAL_LOG("glGetActiveUniformBlockiv: unhandled pname 0x%X", pname);
			*params = 0;
			break;
	}
}

void glGetActiveUniformBlockName(GLuint program, GLuint uniformBlockIndex, GLsizei bufSize, GLsizei *length, GLchar *uniformBlockName) {
	if (bufSize < 0 || (bufSize > 0 && !uniformBlockName)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || uniformBlockIndex >= it->second.blocks.size()) {
		gl4metalSetError(GL_INVALID_VALUE);
		if (length) *length = 0;
		return;
	}
	copyGLString(it->second.blocks[uniformBlockIndex].info.name, bufSize, length, uniformBlockName);
}

void glUniformBlockBinding(GLuint program, GLuint uniformBlockIndex, GLuint uniformBlockBinding) {
	auto it = ctx.program_objects.find(program);
	if (it == ctx.program_objects.end() || uniformBlockIndex >= it->second.blocks.size() ||
		uniformBlockBinding >= GL4METAL_MAX_UNIFORM_BUFFER_BINDINGS) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glUniformBlockBinding: invalid program %u, block %u or binding %u", program, uniformBlockIndex, uniformBlockBinding);
		return;
	}
	it->second.blocks[uniformBlockIndex].binding_point = uniformBlockBinding;
}


// MARK: - Shader-storage block / program-resource introspection

static GLenum storageVariableGLType(const TranslatedUniform &uniform) {
	const int rows = std::max(1, std::min(uniform.vecsize, 4));
	if (uniform.columns > 1) {
		if (uniform.columns == rows) {
			static const GLenum squareTypes[] = { GL_FLOAT_MAT2, GL_FLOAT_MAT3, GL_FLOAT_MAT4 };
			return (uniform.columns >= 2 && uniform.columns <= 4) ? squareTypes[uniform.columns - 2] : GL_FLOAT_MAT4;
		}
		// Index by [column count][row count]. GLSL supports dimensions 2..4;
		// the explicit zero row/column keeps indices 2, 3 and 4 in-bounds.
		static const GLenum matrixTypes[5][5] = {
			{ 0, 0, 0, 0, 0 },
			{ 0, 0, 0, 0, 0 },
			{ 0, 0, 0, GL_FLOAT_MAT2x3, GL_FLOAT_MAT2x4 },
			{ 0, 0, GL_FLOAT_MAT3x2, 0, GL_FLOAT_MAT3x4 },
			{ 0, 0, GL_FLOAT_MAT4x2, GL_FLOAT_MAT4x3, 0 }
		};
		if (uniform.columns >= 2 && uniform.columns <= 4 && rows >= 2 && rows <= 4)
			return matrixTypes[uniform.columns][rows];
	}
	static const GLenum floatTypes[] = { GL_FLOAT, GL_FLOAT_VEC2, GL_FLOAT_VEC3, GL_FLOAT_VEC4 };
	static const GLenum intTypes[] = { GL_INT, GL_INT_VEC2, GL_INT_VEC3, GL_INT_VEC4 };
	static const GLenum uintTypes[] = { GL_UNSIGNED_INT, GL_UNSIGNED_INT_VEC2, GL_UNSIGNED_INT_VEC3, GL_UNSIGNED_INT_VEC4 };
	static const GLenum boolTypes[] = { GL_BOOL, GL_BOOL_VEC2, GL_BOOL_VEC3, GL_BOOL_VEC4 };
	switch (uniform.kind) {
		case TranslatedUniform::Int: return intTypes[rows - 1];
		case TranslatedUniform::UInt: return uintTypes[rows - 1];
		case TranslatedUniform::Bool: return boolTypes[rows - 1];
		default: return floatTypes[rows - 1];
	}
}

static std::string storageVariableResourceName(const TranslatedUniform &member) {
	return member.array_size != 1 ? member.name + "[0]" : member.name;
}

static bool getStorageVariableByIndex(const ProgramObject &program, GLuint resourceIndex,
	GLuint &blockIndex, const TranslatedStorageBuffer *&block, const TranslatedUniform *&member) {
	GLuint currentIndex = 0;
	for (size_t candidateBlock = 0; candidateBlock < program.storage_buffers.size(); ++candidateBlock) {
		const TranslatedStorageBuffer &candidate = program.storage_buffers[candidateBlock];
		for (const TranslatedUniform &candidateMember : candidate.members) {
			if (currentIndex == resourceIndex) {
				blockIndex = (GLuint)candidateBlock;
				block = &candidate;
				member = &candidateMember;
				return true;
			}
			++currentIndex;
		}
	}
	return false;
}

static GLint programInterfaceStat(const ProgramObject &object, GLenum programInterface, GLenum pname) {
	size_t resourceCount = 0;
	size_t maxNameLength = 0;
	size_t maxActiveVariables = 0;
	auto updateName = [&](const std::string &name) { maxNameLength = std::max(maxNameLength, name.size() + 1); };
	switch (programInterface) {
		case GL_UNIFORM:
			resourceCount = object.uniforms.size();
			for (const ProgramUniform &uniform : object.uniforms) updateName(uniform.info.name);
			break;
		case GL_UNIFORM_BLOCK:
			resourceCount = object.blocks.size();
			for (const ProgramBlock &block : object.blocks) {
				updateName(block.info.name);
				maxActiveVariables = std::max(maxActiveVariables, block.active_uniform_indices.size());
			}
			break;
		case GL_PROGRAM_INPUT:
			resourceCount = object.attribs.size();
			for (const ProgramAttrib &attrib : object.attribs) updateName(attrib.name);
			break;
		case GL_PROGRAM_OUTPUT:
			resourceCount = object.frag_outputs.size();
			for (const auto &output : object.frag_outputs) updateName(output.first);
			break;
		case GL_SHADER_STORAGE_BLOCK:
			resourceCount = object.storage_buffers.size();
			for (const TranslatedStorageBuffer &block : object.storage_buffers) {
				updateName(block.name);
				maxActiveVariables = std::max(maxActiveVariables, block.members.size());
			}
			break;
		case GL_BUFFER_VARIABLE:
			for (const TranslatedStorageBuffer &block : object.storage_buffers) {
				resourceCount += block.members.size();
				for (const TranslatedUniform &member : block.members)
					updateName(storageVariableResourceName(member));
			}
			break;
		// These interfaces are valid in the API but are not produced by this
		// backend. An empty interface has zero active resources.
		case GL_TRANSFORM_FEEDBACK_VARYING:
		case GL_TRANSFORM_FEEDBACK_BUFFER:
		case GL_ATOMIC_COUNTER_BUFFER:
			break;
		default:
			return -1;
	}
	switch (pname) {
		case GL_ACTIVE_RESOURCES:
			return (GLint)std::min<size_t>(resourceCount, (size_t)std::numeric_limits<GLint>::max());
		case GL_MAX_NAME_LENGTH:
			return (GLint)std::min<size_t>(maxNameLength, (size_t)std::numeric_limits<GLint>::max());
		case GL_MAX_NUM_ACTIVE_VARIABLES:
			if (programInterface != GL_UNIFORM_BLOCK && programInterface != GL_SHADER_STORAGE_BLOCK) return -2;
			return (GLint)std::min<size_t>(maxActiveVariables, (size_t)std::numeric_limits<GLint>::max());
		case GL_MAX_NUM_COMPATIBLE_SUBROUTINES:
			return 0;
		default:
			return -2;
	}
}

void glGetProgramInterfaceiv(GLuint program, GLenum programInterface, GLenum pname, GLint *params) {
	if (!params) { gl4metalSetError(GL_INVALID_VALUE); return; }
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) { gl4metalSetError(GL_INVALID_VALUE); *params = 0; return; }
	if (!programIt->second.linked) { gl4metalSetError(GL_INVALID_OPERATION); *params = 0; return; }
	const GLint result = programInterfaceStat(programIt->second, programInterface, pname);
	if (result == -1) { gl4metalSetError(GL_INVALID_ENUM); *params = 0; return; }
	if (result == -2) { gl4metalSetError(GL_INVALID_OPERATION); *params = 0; return; }
	*params = result;
}

GLint glGetProgramResourceLocation(GLuint program, GLenum programInterface, const GLchar *name) {
	if (!name) { gl4metalSetError(GL_INVALID_VALUE); return -1; }
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) { gl4metalSetError(GL_INVALID_VALUE); return -1; }
	if (!programIt->second.linked) { gl4metalSetError(GL_INVALID_OPERATION); return -1; }
	const ProgramObject &object = programIt->second;
	if (programInterface == GL_UNIFORM) {
		for (const ProgramUniform &uniform : object.uniforms)
			if (uniform.info.name == name) return uniform.base_location;
		return -1;
	}
	if (programInterface == GL_PROGRAM_INPUT) {
		for (const ProgramAttrib &attrib : object.attribs)
			if (attrib.name == name) return attrib.gl_index;
		return -1;
	}
	if (programInterface == GL_PROGRAM_OUTPUT) {
		auto output = object.frag_outputs.find(name);
		return output == object.frag_outputs.end() ? -1 : output->second;
	}
	if (programInterface == GL_BUFFER_VARIABLE || programInterface == GL_SHADER_STORAGE_BLOCK ||
		programInterface == GL_UNIFORM_BLOCK) return -1;
	gl4metalSetError(GL_INVALID_ENUM);
	return -1;
}

GLint glGetProgramResourceLocationIndex(GLuint program, GLenum programInterface, const GLchar *name) {
	if (!name) { gl4metalSetError(GL_INVALID_VALUE); return -1; }
	if (programInterface != GL_PROGRAM_OUTPUT) {
		gl4metalSetError(GL_INVALID_ENUM);
		return -1;
	}
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) { gl4metalSetError(GL_INVALID_VALUE); return -1; }
	if (!programIt->second.linked) { gl4metalSetError(GL_INVALID_OPERATION); return -1; }
	const ProgramObject &object = programIt->second;
	if (object.frag_outputs.find(name) == object.frag_outputs.end()) return -1;
	auto outputIndex = object.frag_output_indices.find(name);
	return outputIndex == object.frag_output_indices.end() ? 0 : outputIndex->second;
}

GLuint glGetProgramResourceIndex(GLuint program, GLenum programInterface, const GLchar *name) {
	if (!name) { gl4metalSetError(GL_INVALID_VALUE); return GL_INVALID_INDEX; }
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		return GL_INVALID_INDEX;
	}
	if (!programIt->second.linked) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return GL_INVALID_INDEX;
	}
	const ProgramObject &object = programIt->second;
	if (programInterface == GL_SHADER_STORAGE_BLOCK) {
		for (size_t blockIndex = 0; blockIndex < object.storage_buffers.size(); ++blockIndex)
			if (object.storage_buffers[blockIndex].name == name) return (GLuint)blockIndex;
	} else if (programInterface == GL_BUFFER_VARIABLE) {
		GLuint resourceIndex = 0;
		for (const TranslatedStorageBuffer &block : object.storage_buffers) {
			for (const TranslatedUniform &member : block.members) {
				const std::string resourceName = storageVariableResourceName(member);
				if (resourceName == name || (member.array_size != 1 && member.name == name)) return resourceIndex;
				++resourceIndex;
			}
		}
	} else {
		gl4metalSetError(GL_INVALID_ENUM);
	}
	return GL_INVALID_INDEX;
}

void glGetProgramResourceName(GLuint program, GLenum programInterface, GLuint index,
	GLsizei bufSize, GLsizei *length, GLchar *name) {
	if (bufSize < 0 || (bufSize > 0 && !name)) {
		gl4metalSetError(GL_INVALID_VALUE);
		if (length) *length = 0;
		return;
	}
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		if (length) *length = 0;
		return;
	}
	if (!programIt->second.linked) {
		gl4metalSetError(GL_INVALID_OPERATION);
		if (length) *length = 0;
		return;
	}
	const ProgramObject &object = programIt->second;
	if (programInterface == GL_SHADER_STORAGE_BLOCK) {
		if (index >= object.storage_buffers.size()) { gl4metalSetError(GL_INVALID_VALUE); if (length) *length = 0; return; }
		copyGLString(object.storage_buffers[index].name, bufSize, length, name);
		return;
	}
	if (programInterface == GL_BUFFER_VARIABLE) {
		GLuint blockIndex = 0;
		const TranslatedStorageBuffer *block = nullptr;
		const TranslatedUniform *member = nullptr;
		if (!getStorageVariableByIndex(object, index, blockIndex, block, member)) {
			gl4metalSetError(GL_INVALID_VALUE); if (length) *length = 0; return;
		}
		copyGLString(storageVariableResourceName(*member), bufSize, length, name);
		return;
	}
	gl4metalSetError(GL_INVALID_ENUM);
	if (length) *length = 0;
}

void glGetProgramResourceiv(GLuint program, GLenum programInterface, GLuint index,
	GLsizei propCount, const GLenum *props, GLsizei bufSize, GLsizei *length, GLint *params) {
	if (length) *length = 0;
	if (propCount <= 0 || bufSize < 0 || !props || (bufSize != 0 && !params)) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		return;
	}
	if (!programIt->second.linked) {
		gl4metalSetError(GL_INVALID_OPERATION);
		return;
	}
	const ProgramObject &object = programIt->second;
	const TranslatedStorageBuffer *storageBlock = nullptr;
	const TranslatedUniform *storageMember = nullptr;
	GLuint parentBlockIndex = 0;
	if (programInterface == GL_SHADER_STORAGE_BLOCK) {
		if (index >= object.storage_buffers.size()) { gl4metalSetError(GL_INVALID_VALUE); return; }
		storageBlock = &object.storage_buffers[index];
	} else if (programInterface == GL_BUFFER_VARIABLE) {
		if (!getStorageVariableByIndex(object, index, parentBlockIndex, storageBlock, storageMember)) {
			gl4metalSetError(GL_INVALID_VALUE); return;
		}
	} else {
		gl4metalSetError(GL_INVALID_ENUM);
		return;
	}

	auto stageReferenced = [](bool vertexPresent, bool fragmentPresent, bool computePresent,
		bool taskPresent, bool meshPresent, GLenum property) -> GLint {
		switch (property) {
			case GL_REFERENCED_BY_VERTEX_SHADER:
				return vertexPresent ? GL_TRUE : GL_FALSE;
			case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
			case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
			case GL_REFERENCED_BY_GEOMETRY_SHADER:
				return GL_FALSE;
			case GL_REFERENCED_BY_FRAGMENT_SHADER: 
				return fragmentPresent ? GL_TRUE : GL_FALSE;
			case GL_REFERENCED_BY_COMPUTE_SHADER:
				return computePresent ? GL_TRUE : GL_FALSE;
			case GL_REFERENCED_BY_TASK_SHADER_EXT:
				return taskPresent ? GL_TRUE : GL_FALSE;
			case GL_REFERENCED_BY_MESH_SHADER_EXT:
				return meshPresent ? GL_TRUE : GL_FALSE;
			default:
				return -1;
		}
	};
	auto memberStage = [](const TranslatedUniform &member) -> const TranslatedUniform::Stage & {
		return member.stage[member.stage[4].present ? 4 :
			(member.stage[3].present ? 3 : (member.stage[0].present ? 0 :
			(member.stage[1].present ? 1 : 2)))];
	};
	auto isReferencedStageProperty = [](GLenum property) {
		return property == GL_REFERENCED_BY_VERTEX_SHADER ||
			property == GL_REFERENCED_BY_TESS_CONTROL_SHADER ||
			property == GL_REFERENCED_BY_TESS_EVALUATION_SHADER ||
			property == GL_REFERENCED_BY_GEOMETRY_SHADER ||
			property == GL_REFERENCED_BY_FRAGMENT_SHADER ||
			property == GL_REFERENCED_BY_COMPUTE_SHADER ||
			property == GL_REFERENCED_BY_TASK_SHADER_EXT ||
			property == GL_REFERENCED_BY_MESH_SHADER_EXT;
	};
	auto isKnownResourceProperty = [](GLenum property) {
		switch (property) {
			case GL_NAME_LENGTH:
			case GL_TYPE:
			case GL_ARRAY_SIZE:
			case GL_OFFSET:
			case GL_BLOCK_INDEX:
			case GL_ARRAY_STRIDE:
			case GL_MATRIX_STRIDE:
			case GL_IS_ROW_MAJOR:
			case GL_BUFFER_BINDING:
			case GL_BUFFER_DATA_SIZE:
			case GL_NUM_ACTIVE_VARIABLES:
			case GL_ACTIVE_VARIABLES:
			case GL_REFERENCED_BY_VERTEX_SHADER:
			case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
			case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
			case GL_REFERENCED_BY_GEOMETRY_SHADER:
			case GL_REFERENCED_BY_FRAGMENT_SHADER:
			case GL_REFERENCED_BY_COMPUTE_SHADER:
			case GL_REFERENCED_BY_TASK_SHADER_EXT:
			case GL_REFERENCED_BY_MESH_SHADER_EXT:
			case GL_TOP_LEVEL_ARRAY_SIZE:
			case GL_TOP_LEVEL_ARRAY_STRIDE:
				return true;
			default:
				return false;
		}
	};
	GLsizei written = 0;
	auto appendValue = [&](GLint value) {
		if (written < bufSize) params[written++] = value;
	};
	for (GLsizei propIndex = 0; propIndex < propCount; ++propIndex) {
		const GLenum property = props[propIndex];
		if (!isKnownResourceProperty(property)) {
			gl4metalSetError(GL_INVALID_ENUM);
			continue;
		}
		const bool allowedForInterface = programInterface == GL_SHADER_STORAGE_BLOCK
			? (property == GL_NAME_LENGTH || property == GL_BUFFER_BINDING || property == GL_BUFFER_DATA_SIZE ||
				property == GL_NUM_ACTIVE_VARIABLES || property == GL_ACTIVE_VARIABLES || isReferencedStageProperty(property))
			: (property == GL_NAME_LENGTH || property == GL_TYPE || property == GL_ARRAY_SIZE ||
				property == GL_OFFSET || property == GL_BLOCK_INDEX || property == GL_ARRAY_STRIDE ||
				property == GL_MATRIX_STRIDE || property == GL_IS_ROW_MAJOR ||
				property == GL_TOP_LEVEL_ARRAY_SIZE || property == GL_TOP_LEVEL_ARRAY_STRIDE ||
				isReferencedStageProperty(property));
		if (!allowedForInterface) {
			gl4metalSetError(GL_INVALID_OPERATION);
			continue;
		}
		if (programInterface == GL_SHADER_STORAGE_BLOCK) {
			const GLint referenced = stageReferenced(storageBlock->stage[0].present,
				storageBlock->stage[1].present, storageBlock->stage[2].present,
				storageBlock->stage[3].present, storageBlock->stage[4].present, property);
			if (referenced >= 0) {
				appendValue(referenced);
				continue;
			}
			switch (property) {
				case GL_BUFFER_BINDING:
					appendValue((GLint)storageBlock->binding);
					break;
				case GL_BUFFER_DATA_SIZE:
					appendValue((GLint)std::min<size_t>(storageBlock->required_size, (size_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_NUM_ACTIVE_VARIABLES:
					appendValue((GLint)std::min<size_t>(storageBlock->members.size(), (size_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_ACTIVE_VARIABLES: {
					GLuint baseIndex = 0;
					for (size_t blockIndex = 0; blockIndex < index; ++blockIndex)
						baseIndex += (GLuint)object.storage_buffers[blockIndex].members.size();
					for (size_t memberIndex = 0; memberIndex < storageBlock->members.size() && written < bufSize; ++memberIndex)
						appendValue((GLint)(baseIndex + (GLuint)memberIndex));
					break;
				}
				case GL_NAME_LENGTH:
					appendValue((GLint)storageBlock->name.size() + 1);
					break;
				default:
					gl4metalSetError(GL_INVALID_ENUM);
					GL4METAL_LOG("glGetProgramResourceiv: unhandled property 0x%X for GL_SHADER_STORAGE_BLOCK", property);
					break;
			}
		} else {
			const TranslatedUniform::Stage &stage = memberStage(*storageMember);
			const GLint referenced = stageReferenced(storageMember->stage[0].present,
				storageMember->stage[1].present, storageMember->stage[2].present,
				storageMember->stage[3].present, storageMember->stage[4].present, property);
			if (referenced >= 0) {
				appendValue(referenced);
				continue;
			}
			switch (property) {
				case GL_TYPE:
					appendValue((GLint)storageVariableGLType(*storageMember));
					break;
				case GL_ARRAY_SIZE:
					appendValue(storageMember->array_size);
					break;
				case GL_OFFSET:
					appendValue((GLint)std::min<uint64_t>(stage.offset, (uint64_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_ARRAY_STRIDE:
					appendValue((GLint)std::min<uint64_t>(stage.array_stride, (uint64_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_MATRIX_STRIDE:
					appendValue((GLint)std::min<uint64_t>(stage.matrix_stride, (uint64_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_IS_ROW_MAJOR:
					appendValue(stage.row_major ? GL_TRUE : GL_FALSE);
					break;
				case GL_BLOCK_INDEX:
					appendValue((GLint)parentBlockIndex);
					break;
				case GL_TOP_LEVEL_ARRAY_SIZE:
					appendValue(storageMember->array_size);
					break;
				case GL_TOP_LEVEL_ARRAY_STRIDE:
					appendValue((GLint)std::min<uint64_t>(stage.array_stride, (uint64_t)std::numeric_limits<GLint>::max()));
					break;
				case GL_NAME_LENGTH:
					appendValue((GLint)storageVariableResourceName(*storageMember).size() + 1);
					break;
				default:
					gl4metalSetError(GL_INVALID_ENUM);
					GL4METAL_LOG("glGetProgramResourceiv: unhandled property 0x%X for GL_SHADER_STORAGE_BLOCK", property);
					break;
			}
		}
	}
	if (length) *length = written;
}

void glShaderStorageBlockBinding(GLuint program, GLuint storageBlockIndex, GLuint storageBlockBinding) {
	auto programIt = ctx.program_objects.find(program);
	if (programIt == ctx.program_objects.end()) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glShaderStorageBlockBinding: invalid program %u", program);
		return;
	}
	if (!programIt->second.linked) {
		gl4metalSetError(GL_INVALID_OPERATION);
		GL4METAL_LOG("glShaderStorageBlockBinding: program %u is not linked", program);
		return;
	}
	if (storageBlockIndex >= programIt->second.storage_buffers.size() ||
		storageBlockBinding >= GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS) {
		gl4metalSetError(GL_INVALID_VALUE);
		GL4METAL_LOG("glShaderStorageBlockBinding: invalid block %u or binding point %u",
			storageBlockIndex, storageBlockBinding);
		return;
	}
	programIt->second.storage_buffers[storageBlockIndex].binding = storageBlockBinding;
}

// MARK: - Setting uniforms

void glUniform1f(GLint location, GLfloat v0) {
	GLfloat v[1] = { v0 };
	writeVector(location, 1, 1, SrcFloat, v, "glUniform1f");
}

void glUniform2f(GLint location, GLfloat v0, GLfloat v1) {
	GLfloat v[2] = { v0, v1 };
	writeVector(location, 1, 2, SrcFloat, v, "glUniform2f");
}

void glUniform3f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2) {
	GLfloat v[3] = { v0, v1, v2 };
	writeVector(location, 1, 3, SrcFloat, v, "glUniform3f");
}

void glUniform4f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3) {
	GLfloat v[4] = { v0, v1, v2, v3 };
	writeVector(location, 1, 4, SrcFloat, v, "glUniform4f");
}

void glUniform1i(GLint location, GLint v0) {
	GLint v[1] = { v0 };
	writeVector(location, 1, 1, SrcInt, v, "glUniform1i");
}

void glUniform2i(GLint location, GLint v0, GLint v1) {
	GLint v[2] = { v0, v1 };
	writeVector(location, 1, 2, SrcInt, v, "glUniform2i");
}

void glUniform3i(GLint location, GLint v0, GLint v1, GLint v2) {
	GLint v[3] = { v0, v1, v2 };
	writeVector(location, 1, 3, SrcInt, v, "glUniform3i");
}

void glUniform4i(GLint location, GLint v0, GLint v1, GLint v2, GLint v3) {
	GLint v[4] = { v0, v1, v2, v3 };
	writeVector(location, 1, 4, SrcInt, v, "glUniform4i");
}

void glUniform1ui(GLint location, GLuint v0) {
	GLuint v[1] = { v0 };
	writeVector(location, 1, 1, SrcUInt, v, "glUniform1ui");
}

void glUniform2ui(GLint location, GLuint v0, GLuint v1) {
	GLuint v[2] = { v0, v1 };
	writeVector(location, 1, 2, SrcUInt, v, "glUniform2ui");
}

void glUniform3ui(GLint location, GLuint v0, GLuint v1, GLuint v2) {
	GLuint v[3] = { v0, v1, v2 };
	writeVector(location, 1, 3, SrcUInt, v, "glUniform3ui");
}

void glUniform4ui(GLint location, GLuint v0, GLuint v1, GLuint v2, GLuint v3) {
	GLuint v[4] = { v0, v1, v2, v3 };
	writeVector(location, 1, 4, SrcUInt, v, "glUniform4ui");
}

void glUniform1fv(GLint location, GLsizei count, const GLfloat *value) {
	writeVector(location, count, 1, SrcFloat, value, "glUniform1fv");
}

void glUniform2fv(GLint location, GLsizei count, const GLfloat *value) {
	writeVector(location, count, 2, SrcFloat, value, "glUniform2fv");
}

void glUniform3fv(GLint location, GLsizei count, const GLfloat *value) {
	writeVector(location, count, 3, SrcFloat, value, "glUniform3fv");
}

void glUniform4fv(GLint location, GLsizei count, const GLfloat *value) {
	writeVector(location, count, 4, SrcFloat, value, "glUniform4fv");
}

void glUniform1iv(GLint location, GLsizei count, const GLint *value) {
	writeVector(location, count, 1, SrcInt, value, "glUniform1iv");
}

void glUniform2iv(GLint location, GLsizei count, const GLint *value) {
	writeVector(location, count, 2, SrcInt, value, "glUniform2iv");
}

void glUniform3iv(GLint location, GLsizei count, const GLint *value) {
	writeVector(location, count, 3, SrcInt, value, "glUniform3iv");
}

void glUniform4iv(GLint location, GLsizei count, const GLint *value) {
	writeVector(location, count, 4, SrcInt, value, "glUniform4iv");
}

void glUniform1uiv(GLint location, GLsizei count, const GLuint *value) {
	writeVector(location, count, 1, SrcUInt, value, "glUniform1uiv");
}

void glUniform2uiv(GLint location, GLsizei count, const GLuint *value) {
	writeVector(location, count, 2, SrcUInt, value, "glUniform2uiv");
}

void glUniform3uiv(GLint location, GLsizei count, const GLuint *value) {
	writeVector(location, count, 3, SrcUInt, value, "glUniform3uiv");
}

void glUniform4uiv(GLint location, GLsizei count, const GLuint *value) {
	writeVector(location, count, 4, SrcUInt, value, "glUniform4uiv");
}

void glUniformMatrix2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 2, 2, transpose, value, "glUniformMatrix2fv");
}

void glUniformMatrix3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 3, 3, transpose, value, "glUniformMatrix3fv");
}

void glUniformMatrix4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 4, 4, transpose, value, "glUniformMatrix4fv");
}

void glUniformMatrix2x3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 2, 3, transpose, value, "glUniformMatrix2x3fv");
}

void glUniformMatrix3x2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 3, 2, transpose, value, "glUniformMatrix3x2fv");
}

void glUniformMatrix2x4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 2, 4, transpose, value, "glUniformMatrix2x4fv");
}

void glUniformMatrix4x2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 4, 2, transpose, value, "glUniformMatrix4x2fv");
}

void glUniformMatrix3x4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 3, 4, transpose, value, "glUniformMatrix3x4fv");
}

void glUniformMatrix4x3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	writeMatrix(location, count, 4, 3, transpose, value, "glUniformMatrix4x3fv");
}
