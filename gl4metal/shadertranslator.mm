#import "gl4metal.h"

#include "shadertranslator.h"

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h> // GetDefaultResources() (library: glslang-default-resource-limits)
#include <glslang/Include/intermediate.h>
#include <glslang/MachineIndependent/localintermediate.h>
#include <SPIRV/GlslangToSpv.h>
#include <spirv_msl.hpp>

#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include <GL/gl.h>
#include <GL/glcorearb.h>
#include <GL/glext.h>

namespace {

enum Stage { VS = 0, FS = 1, CS = 2, TS = 3, MS = 4 };

static const char *stageLabel(int stage) {
	switch (stage) {
		case VS: return "vertex";
		case FS: return "fragment";
		case CS: return "compute";
		case TS: return "task/object";
		case MS: return "mesh";
		default: return "unknown";
	}
}

static void metalLanguageVersion(int &major, int &minor) {
	const MTLLanguageVersion version = gl4metalMetalLanguageVersion();
	switch (version) {
		case MTLLanguageVersion4_0: major = 4; minor = 0; break;
		case MTLLanguageVersion3_2: major = 3; minor = 2; break;
		case MTLLanguageVersion3_1: major = 3; minor = 1; break;
		case MTLLanguageVersion3_0: major = 3; minor = 0; break;
		default: major = 2; minor = 4; break;
	}
}

std::mutex &glslangMutex() {
	static std::mutex mutex;
	return mutex;
}

bool initGlslang() {
	static std::once_flag initializeFlag;
	static bool initialized = false;
	std::call_once(initializeFlag, [] {
		initialized = glslang::InitializeProcess();
	});
	return initialized;
}

// glslang's generic defaults are intentionally conservative (notably only eight
// combined shader output resources). Keep parser/link-time validation in sync with
// the limits exported by GL4Metal, otherwise valid SSBO/image shaders can fail
// before SPIR-V translation even begins.
TBuiltInResource makeGL4MetalShaderResources() {
	TBuiltInResource limits = *GetDefaultResources();
	limits.maxVertexAttribs = 16;
	limits.maxTextureUnits = GL4METAL_MAX_FRAGMENT_TEXTURE_UNIT_BINDINGS;
	limits.maxVertexTextureImageUnits = GL4METAL_MAX_VERTEX_TEXTURE_UNITS;
	limits.maxCombinedTextureImageUnits = GL4METAL_MAX_TEXTURE_UNITS;
	limits.maxTextureImageUnits = GL4METAL_MAX_FRAGMENT_TEXTURE_UNIT_BINDINGS;
	limits.maxDrawBuffers = GL4METAL_MAX_FRAGMENT_OUTPUTS;
	limits.maxVaryingVectors = 15;
	limits.maxVaryingComponents = 60;
	limits.maxImageUnits = GL4METAL_MAX_IMAGE_UNITS;
	limits.maxVertexImageUniforms = 0;
	limits.maxFragmentImageUniforms = 0;
	limits.maxComputeImageUniforms = GL4METAL_MAX_IMAGE_UNITS;
	limits.maxCombinedImageUniforms = GL4METAL_MAX_IMAGE_UNITS;
	limits.maxCombinedImageUnitsAndFragmentOutputs =
		GL4METAL_MAX_IMAGE_UNITS + GL4METAL_MAX_FRAGMENT_OUTPUTS;
	// max(graphics SSBO blocks + fragment outputs, compute SSBO blocks + images).
	limits.maxCombinedShaderOutputResources = 49;
	// Conservative EXT_mesh_shader limits. Runtime pipeline creation performs the
	// final Metal validation against the selected Apple GPU family.
	limits.maxMeshOutputVerticesEXT = 256;
	limits.maxMeshOutputPrimitivesEXT = 256;
	limits.maxMeshWorkGroupSizeX_EXT = 128;
	limits.maxMeshWorkGroupSizeY_EXT = 128;
	limits.maxMeshWorkGroupSizeZ_EXT = 128;
	limits.maxTaskWorkGroupSizeX_EXT = 128;
	limits.maxTaskWorkGroupSizeY_EXT = 128;
	limits.maxTaskWorkGroupSizeZ_EXT = 128;
	return limits;
}

// glslang's Vulkan dialect reserves `sampler` (separate samplers), GLSL 330 doesn't: Minecraft's shaders use it as the
// name of a parameter (sampleNearest(sampler2D sampler, ...)). Whole-word occurrences only, sampler2D & co. stay.
std::string renameSamplerIdentifier(const std::string &source) {
	auto isIdentifier = [](char ch) { return ch == '_' || (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); };
	const std::string word = "sampler";
	std::string out;
	out.reserve(source.size() + 16);
	size_t i = 0;
	while (i < source.size()) {
		bool match = source.compare(i, word.size(), word) == 0 &&
					 (i == 0 || !isIdentifier(source[i - 1])) &&
					 (i + word.size() >= source.size() || !isIdentifier(source[i + word.size()]));
		if (match) {
			out += "sampler_";
			i += word.size();
		} else {
			out += source[i++];
		}
	}
	return out;
}

// Forward declaration: patchVersion uses the comment-masked source for syntax detection.
std::string maskShaderComments(const std::string &source);

// Convert pre-4.10 desktop GLSL to desktop GLSL 4.10 before glslang parses it.
// Linked stage interfaces receive locations through glslang TProgram::mapIO(); a post-SPIR-V
// compatibility pass aligns simple varying names for generated shader interfaces where needed.
// Keep the original profile suffix (for example, "core") and do not rewrite GLSL ES versions.
// GLSL 4.20 introduced brace-style aggregate/array initializers. For older desktop source that uses
// `T value = { ... }`, enable only the parser extension that defines that syntax instead of raising
// every shader's language version to 420 (which would also change __VERSION__ and feature branches).
// This directive is internal to translation; it does not add GL_ARB_shading_language_420pack to the
// GL extension string or make the application believe that the driver exposes the API extension.
std::string patchVersion(const std::string &source, int minimumVersion = 410) {
	std::string out = source;
	int effectiveVersion = 110; // GLSL's default when the source has no #version directive.
	size_t extensionInsertOffset = 0;
	size_t lineStart = 0;
	while (lineStart < out.size()) {
		size_t lineEnd = out.find('\n', lineStart);
		if (lineEnd == std::string::npos) lineEnd = out.size();

		size_t directive = lineStart;
		while (directive < lineEnd && (out[directive] == ' ' || out[directive] == '\t' || out[directive] == '\r')) {
			++directive;
		}
		if (out.compare(directive, 8, "#version") == 0 &&
			(directive + 8 == lineEnd || out[directive + 8] == ' ' || out[directive + 8] == '\t')) {
			size_t numberStart = directive + 8;
			while (numberStart < lineEnd && (out[numberStart] == ' ' || out[numberStart] == '\t')) ++numberStart;
			size_t numberEnd = numberStart;
			while (numberEnd < lineEnd && out[numberEnd] >= '0' && out[numberEnd] <= '9') ++numberEnd;
			if (numberEnd > numberStart) {
				effectiveVersion = std::stoi(out.substr(numberStart, numberEnd - numberStart));
				size_t profile = numberEnd;
				while (profile < lineEnd && (out[profile] == ' ' || out[profile] == '\t')) ++profile;
				if (effectiveVersion < minimumVersion) {
					out.replace(numberStart, numberEnd - numberStart, std::to_string(minimumVersion));
					effectiveVersion = minimumVersion;
				}
			}
			extensionInsertOffset = lineEnd < out.size() ? lineEnd + 1 : lineEnd;
			break; // only the real leading #version directive controls the shader language version
		}
		lineStart = lineEnd + 1;
	}

	if (effectiveVersion < 420) {
		const std::string masked = maskShaderComments(out);
		bool hasBraceInitializer = false;
		for (size_t i = 0; i < masked.size(); ++i) {
			if (masked[i] != '=') continue;
			size_t next = i + 1;
			while (next < masked.size() && (masked[next] == ' ' || masked[next] == '\t' ||
				masked[next] == '\r' || masked[next] == '\n')) ++next;
			if (next < masked.size() && masked[next] == '{') {
				hasBraceInitializer = true;
				break;
			}
		}
		if (hasBraceInitializer && out.find("#extension GL_ARB_shading_language_420pack") == std::string::npos) {
			out.insert(extensionInsertOffset, "#extension GL_ARB_shading_language_420pack : enable\n");
		}
	}

	// GL4Metal consumes OpenGL GLSL. Vulkan is only the glslang/SPIR-V transport
	// environment; leaving glslang's built-in VULKAN macro defined makes shaders
	// such as Sodium's select layout(push_constant) instead of their GL uniform
	// declarations. Insert after #version (which must remain the first directive).
	if (extensionInsertOffset > out.size()) extensionInsertOffset = out.size();
	if (extensionInsertOffset == out.size() && !out.empty() && out.back() != '\n') out.push_back('\n');
	out.insert(extensionInsertOffset, "#undef VULKAN\n");
	return renameSamplerIdentifier(out);
}


// Preserve source offsets while masking comments, so declaration matching never sees fake `in`/`out` tokens in comments.
std::string maskShaderComments(const std::string &source) {
	std::string masked = source;
	bool lineComment = false, blockComment = false;
	for (size_t i = 0; i < masked.size(); i++) {
		if (lineComment) {
			if (masked[i] == '\n') lineComment = false;
			else masked[i] = ' ';
			continue;
		}
		if (blockComment) {
			if (masked[i] == '*' && i + 1 < masked.size() && masked[i + 1] == '/') {
				masked[i] = masked[i + 1] = ' ';
				i++;
				blockComment = false;
			} else if (masked[i] != '\n') {
				masked[i] = ' ';
			}
			continue;
		}
		if (masked[i] == '/' && i + 1 < masked.size() && masked[i + 1] == '/') {
			masked[i] = masked[i + 1] = ' ';
			i++;
			lineComment = true;
		} else if (masked[i] == '/' && i + 1 < masked.size() && masked[i + 1] == '*') {
			masked[i] = masked[i + 1] = ' ';
			i++;
			blockComment = true;
		}
	}
	return masked;
}

struct SourceUniformType {
	bool is_bool = false;
	int bool_vecsize = 1;
	uint32_t sampler_gl_type = 0;
};

static void collectSourceUniformTypes(const std::string &source, std::unordered_map<std::string, SourceUniformType> &types) {
	const std::string masked = maskShaderComments(source);
	static const std::regex declaration(
		R"(\buniform[ \t]+(?:(?:lowp|mediump|highp)[ \t]+)?(bool|bvec2|bvec3|bvec4|samplerBuffer|isamplerBuffer|usamplerBuffer)[ \t]+([A-Za-z_][A-Za-z0-9_]*))");
	for (std::sregex_iterator it(masked.begin(), masked.end(), declaration), end; it != end; ++it) {
		const std::string typeName = (*it)[1].str();
		const std::string uniformName = (*it)[2].str();
		SourceUniformType info;
		if (typeName == "bool" || typeName == "bvec2" || typeName == "bvec3" || typeName == "bvec4") {
			info.is_bool = true;
			info.bool_vecsize = typeName == "bvec2" ? 2 : (typeName == "bvec3" ? 3 : (typeName == "bvec4" ? 4 : 1));
		} else if (typeName == "samplerBuffer") {
			info.sampler_gl_type = GL_SAMPLER_BUFFER;
		} else if (typeName == "isamplerBuffer") {
			info.sampler_gl_type = GL_INT_SAMPLER_BUFFER;
		} else if (typeName == "usamplerBuffer") {
			info.sampler_gl_type = GL_UNSIGNED_INT_SAMPLER_BUFFER;
		}
		types[uniformName] = info;
	}
}

static void applySourceUniformTypes(TranslatedProgram &out, const std::string &vertexSource, const std::string &fragmentSource) {
	std::unordered_map<std::string, SourceUniformType> sourceTypes;
	collectSourceUniformTypes(vertexSource, sourceTypes);
	collectSourceUniformTypes(fragmentSource, sourceTypes);
	for (TranslatedUniform &uniform : out.uniforms) {
		auto sourceType = sourceTypes.find(uniform.name);
		if (sourceType == sourceTypes.end()) continue;
		if (sourceType->second.is_bool) {
			uniform.kind = TranslatedUniform::Bool;
			uniform.vecsize = sourceType->second.bool_vecsize;
			uniform.columns = 1;
		} else if (sourceType->second.sampler_gl_type != 0 && uniform.kind == TranslatedUniform::Sampler) {
			uniform.sampler_gl_type = sourceType->second.sampler_gl_type;
			uniform.dim = TranslatedUniform::DimBuffer;
		}
	}
}

struct SimpleInterfaceVariable {
	std::string name;
	std::string type;
	size_t insertionOffset = 0;
	uint32_t locationCount = 1;
};

static uint32_t interfaceLocationCount(const std::string &type, const std::string &arrayLength) {
	uint32_t count = 1;
	if (type.size() >= 4 && type.compare(0, 3, "mat") == 0 && type[3] >= '2' && type[3] <= '4') {
		count = (uint32_t)(type[3] - '0'); // matrix columns each consume one location
	}
	if (!arrayLength.empty()) {
		try { count *= (uint32_t)std::stoul(arrayLength); } catch (...) { return 1; }
	}
	return std::max<uint32_t>(count, 1);
}

static std::vector<SimpleInterfaceVariable> simpleInterfaceVariables(const std::string &masked, const char *storage) {
	static const std::regex outputRe(R"((^|\n)([ \t]*)(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bout[ \t]+(float|int|uint|bool|[biu]?vec[234]|mat[234](?:x[234])?)[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?:\[[ \t]*([0-9]+)[ \t]*\])?[ \t]*;)");
	static const std::regex inputRe(R"((^|\n)([ \t]*)(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bin[ \t]+(float|int|uint|bool|[biu]?vec[234]|mat[234](?:x[234])?)[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?:\[[ \t]*([0-9]+)[ \t]*\])?[ \t]*;)");
	const std::regex &re = storage[0] == 'o' ? outputRe : inputRe;
	std::vector<SimpleInterfaceVariable> vars;
	for (std::sregex_iterator it(masked.begin(), masked.end(), re), end; it != end; ++it) {
		const std::smatch &m = *it;
		SimpleInterfaceVariable v;
		v.type = m[3].str();
		v.name = m[4].str();
		v.locationCount = interfaceLocationCount(v.type, m[5].str());
		v.insertionOffset = (size_t)m.position() + m.length(1) + m.length(2);
		vars.push_back(std::move(v));
	}
	return vars;
}

static size_t countSimpleStorageDeclarations(const std::string &masked, const char *storage) {
	static const std::regex outputRe(R"((^|[;\n])[ \t]*(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bout\b[^;\n]*;)");
	static const std::regex inputRe(R"((^|[;\n])[ \t]*(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bin\b[^;\n]*;)");
	const std::regex &re = storage[0] == 'o' ? outputRe : inputRe;
	return (size_t)std::distance(std::sregex_iterator(masked.begin(), masked.end(), re), std::sregex_iterator());
}

static bool hasLayoutQualifiedStorage(const std::string &masked, const char *storage) {
	static const std::regex outputRe(R"(layout[ \t]*\([^)]*\)[ \t]*(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bout\b)");
	static const std::regex inputRe(R"(layout[ \t]*\([^)]*\)[ \t]*(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)[ \t]+)*\bin\b)");
	return std::regex_search(masked, storage[0] == 'o' ? outputRe : inputRe);
}

// SPIR-V locations must match across the stages. Metal matches [[user(locnN)]] by location, so explicitly number simple
// unqualified interfaces by vertex-output order and assign that same location to the matching fragment input.
// patchVersion() upgrades desktop GLSL to 410 so these explicit varying locations are core syntax.
void alignUnqualifiedVaryingLocations(std::string &vertexSource, std::string &fragmentSource) {
	const std::string vsMasked = maskShaderComments(vertexSource);
	const std::string fsMasked = maskShaderComments(fragmentSource);
	if (hasLayoutQualifiedStorage(vsMasked, "out") || hasLayoutQualifiedStorage(fsMasked, "in")) return;

	auto outputs = simpleInterfaceVariables(vsMasked, "out");
	auto inputs = simpleInterfaceVariables(fsMasked, "in");
	if (outputs.empty() || inputs.empty() ||
		outputs.size() != countSimpleStorageDeclarations(vsMasked, "out") ||
		inputs.size() != countSimpleStorageDeclarations(fsMasked, "in")) {
		return; // complex blocks, comma declarations, or unsupported types: don't guess
	}

	std::unordered_map<std::string, uint32_t> locationByName;
	std::unordered_map<std::string, std::pair<std::string, uint32_t>> interfaceByName;
	std::vector<uint32_t> outputLocations, inputLocations;
	uint32_t nextLocation = 0;
	for (const SimpleInterfaceVariable &v : outputs) {
		if (locationByName.find(v.name) != locationByName.end() || v.locationCount > UINT32_MAX - nextLocation) {
			return; // duplicate or unrepresentable interface: do not guess
		}
		const uint32_t location = nextLocation;
		nextLocation += v.locationCount;
		locationByName.emplace(v.name, location);
		interfaceByName.emplace(v.name, std::make_pair(v.type, v.locationCount));
		outputLocations.push_back(location);
	}
	for (const SimpleInterfaceVariable &v : inputs) {
		auto found = locationByName.find(v.name);
		auto interface = interfaceByName.find(v.name);
		if (found != locationByName.end() && interface != interfaceByName.end()) {
			if (interface->second.first != v.type || interface->second.second != v.locationCount) {
				return; // same-name type mismatch: do not silently connect incompatible varyings
			}
			inputLocations.push_back(found->second);
		} else {
			// A fragment input may be declared but not written by the vertex stage. Inactive
			// inputs are removed by SPIRV-Cross; assigning a private location here prevents
			// such a declaration from shifting every later, correctly matched varying.
			if (v.locationCount > UINT32_MAX - nextLocation) return;
			inputLocations.push_back(nextLocation);
			nextLocation += v.locationCount;
		}
	}

	std::vector<std::pair<size_t, std::string>> vsInsertions, fsInsertions;
	for (size_t i = 0; i < outputs.size(); i++) {
		vsInsertions.emplace_back(outputs[i].insertionOffset, "layout(location = " + std::to_string(outputLocations[i]) + ") ");
	}
	for (size_t i = 0; i < inputs.size(); i++) {
		fsInsertions.emplace_back(inputs[i].insertionOffset, "layout(location = " + std::to_string(inputLocations[i]) + ") ");
	}
	auto apply = [](std::string &source, std::vector<std::pair<size_t, std::string>> &insertions) {
		std::sort(insertions.begin(), insertions.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
		for (const auto &entry : insertions) source.insert(entry.first, entry.second);
	};
	apply(vertexSource, vsInsertions);
	apply(fragmentSource, fsInsertions);
}

void setupShader(glslang::TShader &shader, EShLanguage stage, const char *const *source) {
	shader.setStrings(source, 1);
	// Vulkan is only the internal SPIR-V transport target. GL4Metal implements the
	// desktop OpenGL API, so source shaders must see OpenGL semantics, not the
	// glslang-provided VULKAN macro. Some shader uses that macro to replace ordinary
	// OpenGL uniforms with Vulkan push
	// constants. The latter are not part of the OpenGL uniform API and were emitted
	// as an unbound MSL buffer(0), which can place complete terrain regions wrongly.
	// setPreamble is inserted after #version and before the shader body.
	shader.setPreamble("#undef VULKAN\n");
	// Vulkan semantics + "relaxed" rules remain useful for SPIR-V generation:
	// loose GL uniforms are collected into gl_DefaultUniformBlock (a real MSL buffer),
	// and in/out without layout(location) are accepted and numbered by mapIO().
	shader.setEnvInput(glslang::EShSourceGlsl, stage, glslang::EShClientVulkan, 100);
	shader.setEnvInputVulkanRulesRelaxed();
	shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
	shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
	shader.setAutoMapLocations(true);
	shader.setAutoMapBindings(true);
}

static const std::unordered_set<std::string> &mslReservedIdentifiers() {
	static const std::unordered_set<std::string> reserved = {
		// C++ keywords used by Metal Shading Language.
		"alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case",
		"catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval",
		"constexpr", "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default",
		"delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float",
		"for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not",
		"not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
		"reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast",
		"struct", "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
		"union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
		"module", "import", "final", "override",
		// Metal language qualifiers, stage keywords and Objective-C's id token.
		"kernel", "vertex", "fragment", "compute", "device", "constant", "threadgroup", "thread",
		"threadgroup_imageblock", "ray_data", "object_data", "visible_function_table", "intersection_function_table", "id",
		// Metal scalar/vector/matrix, resource and atomic type names.
		"half", "half2", "half3", "half4", "float2", "float3", "float4", "double2", "double3", "double4",
		"bool2", "bool3", "bool4", "char2", "char3", "char4", "uchar", "uchar2", "uchar3", "uchar4",
		"short2", "short3", "short4", "ushort", "ushort2", "ushort3", "ushort4", "int2", "int3", "int4",
		"uint", "uint2", "uint3", "uint4", "long2", "long3", "long4", "ulong", "ulong2", "ulong3", "ulong4",
		"float2x2", "float2x3", "float2x4", "float3x2", "float3x3", "float3x4", "float4x2", "float4x3", "float4x4",
		"half2x2", "half2x3", "half2x4", "half3x2", "half3x3", "half3x4", "half4x2", "half4x3", "half4x4",
		"packed_float2", "packed_float3", "packed_float4", "packed_half2", "packed_half3", "packed_half4",
		"atomic_int", "atomic_uint", "sampler", "texture1d", "texture2d", "texture3d", "texturecube",
		// MSL standard-library math, geometric, relational and packing functions.
		"abs", "acos", "acosh", "all", "any", "as_type", "asin", "asinh", "atan", "atan2", "atanh", "ceil",
		"clamp", "copysign", "cos", "cosh", "cospi", "cross", "degrees", "determinant", "distance", "distance_squared",
		"dot", "exp", "exp2", "exp10", "fabs", "faceforward", "fdim", "floor", "fma", "fmax", "fmin", "fmod",
		"fract", "frexp", "fwidth", "hypot", "ilogb", "inverse", "isfinite", "isinf", "isnan", "ldexp", "length",
		"length_squared", "log", "log2", "log10", "log1p", "logb", "mad", "max", "max3", "min", "min3", "mix", "modf", "normalize",
		"outer_product", "pow", "pown", "powr", "radians", "reflect", "refract", "remainder", "remquo", "rint",
		"round", "rsqrt", "select", "sign", "sin", "sincos", "sinh", "sinpi", "smoothstep", "sqrt", "step", "tan",
		"tanh", "tgamma", "transpose", "trunc", "bias"
	};
	return reserved;
}

static bool isReservedMslIdentifier(const std::string &name,
	const std::unordered_set<std::string> &reserved) {
	if (reserved.find(name) != reserved.end()) return true;
	// glslang may preserve a function's mangled signature in SPIR-V OpName,
	// e.g. "tanh(f1;". MSL needs the base identifier, not the mangled spelling.
	const size_t signatureStart = name.find('(');
	return signatureStart != std::string::npos &&
		reserved.find(name.substr(0, signatureStart)) != reserved.end();
}

static std::string mslIdentifierBase(const std::string &name) {
	const size_t signatureStart = name.find('(');
	return name.substr(0, signatureStart);
}

static std::string makeUniqueMslIdentifier(const std::string &oldName, uint32_t spirvSymbolId,
	std::unordered_set<std::string> &usedNames) {
	std::string baseName = "gl4metal_msl_" + oldName + "_" + std::to_string(spirvSymbolId);
	std::string candidate = baseName;
	uint32_t suffix = 1;
	while (usedNames.find(candidate) != usedNames.end()) {
		candidate = baseName + "_" + std::to_string(suffix++);
	}
	usedNames.insert(candidate);
	return candidate;
}

static void sanitizeMslStructTypeMembers(spirv_cross::CompilerMSL &compiler, spirv_cross::TypeID structTypeId,
	const std::unordered_set<std::string> &reserved, std::unordered_set<spirv_cross::TypeID> &visitedTypes,
	std::unordered_set<std::string> &usedNames, size_t &renamedCount) {
	if (!visitedTypes.insert(structTypeId).second) return;
	const spirv_cross::SPIRType &structType = compiler.get_type(structTypeId);
	if (structType.basetype != spirv_cross::SPIRType::Struct) return;
	for (uint32_t memberIndex = 0; memberIndex < structType.member_types.size(); ++memberIndex) {
		const std::string oldMemberName = compiler.get_member_name(structTypeId, memberIndex);
		if (!oldMemberName.empty() && reserved.find(oldMemberName) != reserved.end()) {
			const std::string newMemberName = makeUniqueMslIdentifier(oldMemberName,
				structTypeId ^ (memberIndex + 0x40000000u), usedNames);
			compiler.set_member_name(structTypeId, memberIndex, newMemberName);
			++renamedCount;
		}
		const spirv_cross::TypeID memberTypeId = structType.member_types[memberIndex];
		if (compiler.get_type(memberTypeId).basetype == spirv_cross::SPIRType::Struct) {
			sanitizeMslStructTypeMembers(compiler, memberTypeId, reserved, visitedTypes, usedNames, renamedCount);
		}
	}
}

template <typename ResourceList>
static void sanitizeMslStructResourceMembers(spirv_cross::CompilerMSL &compiler,
	const ResourceList &resourceList, const std::unordered_set<std::string> &reserved,
	std::unordered_set<spirv_cross::TypeID> &visitedTypes, std::unordered_set<std::string> &usedNames,
	size_t &renamedCount) {
	for (const spirv_cross::Resource &resource : resourceList) {
		const spirv_cross::SPIRType &resourceType = compiler.get_type(resource.base_type_id);
		if (resourceType.basetype == spirv_cross::SPIRType::Struct) {
			sanitizeMslStructTypeMembers(compiler, resource.base_type_id, reserved, visitedTypes, usedNames, renamedCount);
		}
	}
}

static size_t sanitizeMslIdentifiers(spirv_cross::CompilerMSL &compiler,
	const spirv_cross::ShaderResources &resources, const char *stageName, std::string &log) {
	const std::unordered_set<std::string> &reserved = mslReservedIdentifiers();
	std::unordered_set<std::string> usedNames;
	const uint32_t spirvIdBound = compiler.get_current_id_bound();
	for (uint32_t spirvSymbolId = 1; spirvSymbolId < spirvIdBound; ++spirvSymbolId) {
		const std::string symbolName = compiler.get_name(spirvSymbolId);
		if (!symbolName.empty()) usedNames.insert(symbolName);
	}

	size_t renamedCount = 0;
	for (uint32_t spirvSymbolId = 1; spirvSymbolId < spirvIdBound; ++spirvSymbolId) {
		const std::string symbolName = compiler.get_name(spirvSymbolId);
		if (symbolName.empty() || !isReservedMslIdentifier(symbolName, reserved)) continue;
		const std::string safeName = makeUniqueMslIdentifier(mslIdentifierBase(symbolName), spirvSymbolId, usedNames);
		compiler.set_name(spirvSymbolId, safeName);
		++renamedCount;
	}

	std::unordered_set<spirv_cross::TypeID> visitedTypes;
	// Resource reflection and GL-facing names have already been copied into TranslatedProgram.
	// Only SPIR-V OpMemberName values are changed here, immediately before MSL emission.
	sanitizeMslStructResourceMembers(compiler, resources.uniform_buffers, reserved, visitedTypes, usedNames, renamedCount);
	sanitizeMslStructResourceMembers(compiler, resources.storage_buffers, reserved, visitedTypes, usedNames, renamedCount);
	sanitizeMslStructResourceMembers(compiler, resources.stage_inputs, reserved, visitedTypes, usedNames, renamedCount);
	sanitizeMslStructResourceMembers(compiler, resources.stage_outputs, reserved, visitedTypes, usedNames, renamedCount);
	sanitizeMslStructResourceMembers(compiler, resources.push_constant_buffers, reserved, visitedTypes, usedNames, renamedCount);

	if (renamedCount != 0) {
		log += std::to_string(renamedCount) + " " + stageName +
			" MSL identifier(s) renamed to avoid Metal built-in/keyword collisions\n";
	}
	return renamedCount;
}

struct TranslationLookup {
	std::unordered_map<std::string, size_t> uniform_indices;
	std::unordered_map<std::string, size_t> block_indices;
	std::unordered_map<std::string, std::pair<size_t, size_t>> block_member_indices;
	std::unordered_map<std::string, size_t> storage_buffer_indices;
};

// SPIR-V locations emitted by glslang are not always stage-linked by name when a
// desktop shader contains compatibility-generated declarations plus conditional
// VSH/FSH blocks (OptiFine shaderpacks commonly do this). Metal requires the same
// [[user(locnN)]] index on a vertex output and its matching fragment input. Reflect
// the vertex interface once, then repair only the fragment-side decorations before
// SPIRV-Cross emits MSL. This avoids trying to parse preprocessor-inactive GLSL text.
struct StageVaryingInfo {
	uint32_t location = 0;
	uint32_t base_type = 0;
	uint32_t width = 0;
	uint32_t vecsize = 0;
	uint32_t columns = 0;
	spirv_cross::SmallVector<uint32_t> array;
	spirv_cross::SmallVector<bool> array_size_literal;
};

static std::string interfaceResourceName(const spirv_cross::CompilerMSL &compiler,
	const spirv_cross::Resource &resource) {
	if (!resource.name.empty()) return resource.name;
	return compiler.get_name(resource.id);
}

static bool isMslIdentifierChar(char c);

static bool containsIdentifierToken(const std::string &source, const std::string &identifier) {
	if (identifier.empty()) return false;
	size_t position = 0;
	while ((position = source.find(identifier, position)) != std::string::npos) {
		const size_t end = position + identifier.size();
		const bool leftBoundary = position == 0 || !isMslIdentifierChar(source[position - 1]);
		const bool rightBoundary = end >= source.size() || !isMslIdentifierChar(source[end]);
		if (leftBoundary && rightBoundary) return true;
		position = end;
	}
	return false;
}

// SPIR-V generated from desktop GLSL without explicit fragment-output locations can
// contain the same default Location decoration on multiple outputs. Metal requires
// each active color result to target a distinct attachment. Preserve explicit GLSL
// locations, apply glBindFragDataLocation for the remaining names, then allocate
// deterministic free locations for outputs whose generated decorations collide.
static std::vector<std::pair<std::string, uint32_t>> collectExplicitFragmentOutputLayouts(
	const std::string &fragmentSource) {
	std::vector<std::pair<std::string, uint32_t>> declarations;
	const std::string maskedSource = maskShaderComments(fragmentSource);
	static const std::regex declarationPattern(
		R"(layout\s*\(([^)]*)\)\s*((?:(?:centroid|sample|patch|invariant|precise|flat|smooth|noperspective|highp|mediump|lowp)\s+)*out\s+[^;{}]*;))",
		std::regex::ECMAScript);
	static const std::regex locationPattern(R"(\blocation\s*=\s*([0-9]+)\b)",
		std::regex::ECMAScript);
	for (std::sregex_iterator it(maskedSource.begin(), maskedSource.end(), declarationPattern), end;
		it != end; ++it) {
		std::smatch locationMatch;
		const std::string layoutQualifiers = (*it)[1].str();
		if (!std::regex_search(layoutQualifiers, locationMatch, locationPattern)) continue;
		try {
			const unsigned long parsed = std::stoul(locationMatch[1].str());
			if (parsed > UINT32_MAX) continue;
			declarations.emplace_back((*it)[2].str(), (uint32_t)parsed);
		} catch (...) {
			// Ignore malformed/overflowing source text; glslang will report its own diagnostic.
		}
	}
	return declarations;
}

static bool assignFragmentOutputLocations(spirv_cross::CompilerMSL &compiler,
	const spirv_cross::ShaderResources &resources,
	const std::vector<std::pair<std::string, uint32_t>> &explicitLayouts,
	const std::unordered_map<std::string, uint32_t> &fragDataBindings,
	const std::unordered_map<std::string, uint32_t> &fragDataBindingIndices,
	std::string &log) {
	struct OutputLocation {
		const spirv_cross::Resource *resource = nullptr;
		std::string name;
		uint32_t currentLocation = 0;
		uint32_t currentIndex = 0;
		bool hasCurrentLocation = false;
		bool hasCurrentIndex = false;
		bool hasExplicitLocation = false;
		uint32_t explicitLocation = 0;
	};

	std::vector<OutputLocation> outputs;
	outputs.reserve(resources.stage_outputs.size());
	for (const spirv_cross::Resource &resource : resources.stage_outputs) {
		if (compiler.has_decoration(resource.id, spv::DecorationBuiltIn)) continue;
		OutputLocation output;
		output.resource = &resource;
		output.name = interfaceResourceName(compiler, resource);
		if (output.name.empty()) continue;
		output.hasCurrentLocation = compiler.has_decoration(resource.id, spv::DecorationLocation);
		if (output.hasCurrentLocation) {
			output.currentLocation = compiler.get_decoration(resource.id, spv::DecorationLocation);
		}
		output.hasCurrentIndex = compiler.has_decoration(resource.id, spv::DecorationIndex);
		if (output.hasCurrentIndex) {
			output.currentIndex = compiler.get_decoration(resource.id, spv::DecorationIndex);
		}
		for (const auto &declaration : explicitLayouts) {
			if (!containsIdentifierToken(declaration.first, output.name)) continue;
			if (output.hasExplicitLocation && output.explicitLocation != declaration.second) {
				log += "fragment output '" + output.name + "' has conflicting explicit layout locations\n";
				return false;
			}
			output.hasExplicitLocation = true;
			output.explicitLocation = declaration.second;
		}
		outputs.push_back(std::move(output));
	}

	if (outputs.empty()) return true;

	// Location and index form one namespace: (color 0,index 0) and
	// (color 0,index 1) are the two legal dual-source outputs for one attachment.
	std::unordered_map<uint64_t, std::string> occupied;
	occupied.reserve(outputs.size());
	auto reserveLocation = [&](uint32_t location, uint32_t index,
		const std::string &name, const char *source) -> bool {
		if (location >= GL4METAL_MAX_FRAGMENT_OUTPUTS) {
			log += "fragment output '" + name + "' requests color location " +
				std::to_string(location) + ", beyond the Metal attachment limit\n";
			return false;
		}
		if (index > 1) {
			log += "fragment output '" + name + "' requests unsupported color index " +
				std::to_string(index) + " (valid indices are 0 and 1)\n";
			return false;
		}
		if (index == 1 && (!gl4metalSupportsDualSourceBlend() || location != 0)) {
			log += "fragment output '" + name + "' requests dual-source color output, unavailable for this device/location\n";
			return false;
		}
		const uint64_t locationIndexKey = ((uint64_t)location << 1) | (uint64_t)index;
		auto existing = occupied.find(locationIndexKey);
		if (existing != occupied.end() && existing->second != name) {
			log += "fragment outputs '" + existing->second + "' and '" + name +
				"' both target color location " + std::to_string(location) +
				" index " + std::to_string(index) + " (" + source + ")\n";
			return false;
		}
		occupied.emplace(locationIndexKey, name);
		return true;
	};

	// Explicit shader locations have priority over API bindings, as required by GL.
	for (const OutputLocation &output : outputs) {
		if (!output.hasExplicitLocation) continue;
		const uint32_t outputIndex = output.hasCurrentIndex ? output.currentIndex : 0;
		if (!reserveLocation(output.explicitLocation, outputIndex, output.name, "explicit GLSL layout")) return false;
		compiler.set_decoration(output.resource->id, spv::DecorationLocation, output.explicitLocation);
		compiler.set_decoration(output.resource->id, spv::DecorationIndex, outputIndex);
	}

	// glBindFragDataLocationIndexed applies only when the shader has no explicit location.
	for (const OutputLocation &output : outputs) {
		if (output.hasExplicitLocation) continue;
		auto binding = fragDataBindings.find(output.name);
		if (binding == fragDataBindings.end()) continue;
		auto indexBinding = fragDataBindingIndices.find(output.name);
		const uint32_t outputIndex = indexBinding == fragDataBindingIndices.end() ? 0 : indexBinding->second;
		if (!reserveLocation(binding->second, outputIndex, output.name, "glBindFragDataLocationIndexed")) return false;
		compiler.set_decoration(output.resource->id, spv::DecorationLocation, binding->second);
		compiler.set_decoration(output.resource->id, spv::DecorationIndex, outputIndex);
		log += "fragment output '" + output.name + "' bound to color location " +
			std::to_string(binding->second) + " index " + std::to_string(outputIndex) +
			" by glBindFragDataLocationIndexed\n";
	}

	// Keep an already unique generated (location,index) pair when possible. If
	// default locations collide, allocate the next free pair without collapsing
	// the two source colors of a dual-source output onto the same output index.
	for (const OutputLocation &output : outputs) {
		if (output.hasExplicitLocation || fragDataBindings.find(output.name) != fragDataBindings.end()) continue;
		const uint32_t outputIndex = output.hasCurrentIndex ? output.currentIndex : 0;
		uint32_t assignedLocation = output.currentLocation;
		const uint64_t currentKey = ((uint64_t)assignedLocation << 1) | (uint64_t)outputIndex;
		bool moved = !output.hasCurrentLocation || assignedLocation >= GL4METAL_MAX_FRAGMENT_OUTPUTS ||
			occupied.find(currentKey) != occupied.end();
		if (moved) {
			assignedLocation = 0;
			while (assignedLocation < GL4METAL_MAX_FRAGMENT_OUTPUTS) {
				const uint64_t candidateKey = ((uint64_t)assignedLocation << 1) | (uint64_t)outputIndex;
				if (occupied.find(candidateKey) == occupied.end()) break;
				++assignedLocation;
			}
			if (assignedLocation >= GL4METAL_MAX_FRAGMENT_OUTPUTS) {
				log += "fragment shader has more active color outputs than Metal supports\n";
				return false;
			}
		}
		if (!reserveLocation(assignedLocation, outputIndex, output.name,
			moved ? "automatic collision resolution" : "generated location")) return false;
		compiler.set_decoration(output.resource->id, spv::DecorationLocation, assignedLocation);
		compiler.set_decoration(output.resource->id, spv::DecorationIndex, outputIndex);
		if (moved) {
			log += "fragment output '" + output.name + "' remapped from generated color location " +
				(output.hasCurrentLocation ? std::to_string(output.currentLocation) : std::string("(unset)")) +
				" to " + std::to_string(assignedLocation) + " to avoid an output collision\n";
		}
	}

	// Metal's dual-source mode is restricted to a single logical color target.
	// Reject layouts that OpenGL could express but that this device's Metal
	// fragment-output ABI cannot represent without silently dropping MRT outputs.
	bool hasSecondaryOutput = false;
	for (const auto &occupiedOutput : occupied) {
		if ((occupiedOutput.first & 1u) != 0) hasSecondaryOutput = true;
	}
	if (hasSecondaryOutput) {
		for (const auto &occupiedOutput : occupied) {
			if ((occupiedOutput.first >> 1) != 0) {
				log += "dual-source fragment output cannot be combined with additional color attachments on this Metal backend\n";
				return false;
			}
		}
	}
	return true;
}

static bool collectVertexOutputLocations(const std::vector<unsigned int> &spirv,
	std::unordered_map<std::string, StageVaryingInfo> &locations, std::string &error) {
	try {
		spirv_cross::CompilerMSL reflection(spirv);
		const spirv_cross::ShaderResources resources = reflection.get_shader_resources();
		locations.reserve(resources.stage_outputs.size());
		for (const spirv_cross::Resource &resource : resources.stage_outputs) {
			if (reflection.has_decoration(resource.id, spv::DecorationBuiltIn) ||
				!reflection.has_decoration(resource.id, spv::DecorationLocation)) continue;
			const std::string name = interfaceResourceName(reflection, resource);
			if (name.empty()) continue;
			const spirv_cross::SPIRType &type = reflection.get_type(resource.type_id);
			if (type.basetype == spirv_cross::SPIRType::Struct) continue; // interface blocks require member-level matching
			StageVaryingInfo info;
			info.location = reflection.get_decoration(resource.id, spv::DecorationLocation);
			info.base_type = (uint32_t)type.basetype;
			info.width = type.width;
			info.vecsize = type.vecsize;
			info.columns = type.columns;
			info.array = type.array;
			info.array_size_literal = type.array_size_literal;
			const uint32_t outputLocation = info.location;
			auto inserted = locations.emplace(name, std::move(info));
			if (!inserted.second && inserted.first->second.location != outputLocation) {
				error = "duplicate vertex outputs named '" + name + "' have conflicting locations";
				return false;
			}
		}
	} catch (const std::exception &e) {
		error = std::string("vertex interface reflection failed: ") + e.what();
		return false;
	}
	return true;
}

static bool alignFragmentInputsToVertexOutputs(spirv_cross::CompilerMSL &compiler,
	const spirv_cross::ShaderResources &resources,
	const std::unordered_map<std::string, StageVaryingInfo> &vertexLocations,
	std::string &error, size_t &alignedCount) {
	alignedCount = 0;
	for (const spirv_cross::Resource &resource : resources.stage_inputs) {
		if (compiler.has_decoration(resource.id, spv::DecorationBuiltIn)) continue;
		const std::string name = interfaceResourceName(compiler, resource);
		auto vertex = vertexLocations.find(name);
		if (vertex == vertexLocations.end()) continue; // leave unused or unsupported inputs to normal link validation
		const spirv_cross::SPIRType &fragmentType = compiler.get_type(resource.type_id);
		if (fragmentType.basetype == spirv_cross::SPIRType::Struct) continue;
		const StageVaryingInfo &vertexInfo = vertex->second;
		
		auto isSameArray = [](const auto &a, const auto &b) {
			if (a.size() != b.size()) return false;
			for (size_t i = 0; i < a.size(); ++i) {
				if (static_cast<uint32_t>(a[i]) != static_cast<uint32_t>(b[i])) return false;
			}
			return true;
		};
		if ((uint32_t)fragmentType.basetype != vertexInfo.base_type ||
			fragmentType.width != vertexInfo.width || fragmentType.vecsize != vertexInfo.vecsize ||
			fragmentType.columns != vertexInfo.columns || !isSameArray(fragmentType.array, vertexInfo.array) ||
			!isSameArray(fragmentType.array_size_literal, vertexInfo.array_size_literal)) {
			error = "varying '" + name + "' has incompatible vertex/fragment types";
			return false;
		}
		const uint32_t currentLocation = compiler.has_decoration(resource.id, spv::DecorationLocation)
			? compiler.get_decoration(resource.id, spv::DecorationLocation) : UINT32_MAX;
		if (currentLocation != vertexInfo.location) {
			compiler.set_decoration(resource.id, spv::DecorationLocation, vertexInfo.location);
			++alignedCount;
		}
	}
	return true;
}

// SPIRV-Cross may emit interface-block members as fields of main0_out/main0_in.
// Their Location decorations are lowered into MSL user(locnN) attributes, but
// struct members are not stage_inputs/stage_outputs resources and therefore
// bypass the SPIR-V resource-level alignment above. Align the emitted fields by
// their exact GLSL member names after both stages have been compiled.
struct MslStageVaryingField {
	std::string type;
	std::string name;
	std::string arraySuffix;
	uint32_t location = 0;
	size_t locationDigitsOffset = 0;
	size_t locationDigitsLength = 0;
};

struct MslLocationEdit {
	size_t offset = 0;
	size_t length = 0;
	std::string replacement;
};

static std::string trimMslDeclaration(const std::string &value) {
	const size_t first = value.find_first_not_of(" 	\r\n");
	if (first == std::string::npos) return std::string();
	const size_t last = value.find_last_not_of(" 	\r\n");
	return value.substr(first, last - first + 1);
}

static bool parseMslStageVaryingFields(const std::string &source, const char *structName,
	std::vector<MslStageVaryingField> &fields, std::string &error) {
	const std::string structToken = std::string("struct ") + structName;
	const size_t structPosition = source.find(structToken);
	if (structPosition == std::string::npos) return true; // No user varyings in this stage.
	const size_t openBrace = source.find('{', structPosition + structToken.size());
	if (openBrace == std::string::npos) {
		error = std::string("MSL stage interface struct '") + structName + "' has no body";
		return false;
	}
	const size_t closeBrace = source.find('}', openBrace + 1);
	if (closeBrace == std::string::npos) {
		error = std::string("MSL stage interface struct '") + structName + "' is unterminated";
		return false;
	}

	const std::string body = source.substr(openBrace + 1, closeBrace - openBrace - 1);
	std::unordered_set<std::string> names;
	size_t lineStart = 0;
	while (lineStart < body.size()) {
		const size_t lineEnd = body.find('\n', lineStart);
		const size_t lineLength = (lineEnd == std::string::npos ? body.size() : lineEnd) - lineStart;
		const std::string line = body.substr(lineStart, lineLength);
		const size_t attributePosition = line.find("[[user(locn");
		if (attributePosition != std::string::npos) {
			const size_t digitsInLine = attributePosition + sizeof("[[user(locn") - 1;
			size_t digitsEnd = digitsInLine;
			while (digitsEnd < line.size() && line[digitsEnd] >= '0' && line[digitsEnd] <= '9') ++digitsEnd;
			if (digitsEnd == digitsInLine || digitsEnd >= line.size() ||
				(line[digitsEnd] != ')' && line[digitsEnd] != ',')) {
				error = std::string("malformed MSL user location on ") + structName + " field";
				return false;
			}

			const std::string declaration = trimMslDeclaration(line.substr(0, attributePosition));
			std::istringstream declarationStream(declaration);
			std::string typeToken;
			std::string nameToken;
			std::string extraToken;
			if (!(declarationStream >> typeToken >> nameToken) || (declarationStream >> extraToken)) {
				error = std::string("could not parse MSL interface field declaration '") + declaration + "'";
				return false;
			}
			const size_t arrayPosition = nameToken.find('[');
			const std::string fieldName = nameToken.substr(0, arrayPosition);
			const std::string arraySuffix = arrayPosition == std::string::npos
				? std::string() : nameToken.substr(arrayPosition);
			if (fieldName.empty()) {
				error = std::string("MSL interface field in '") + structName + "' has no name";
				return false;
			}
			if (!names.insert(fieldName).second) {
				error = std::string("duplicate MSL interface field name '") + fieldName + "' in " + structName;
				return false;
			}

			uint32_t location = 0;
			for (size_t digit = digitsInLine; digit < digitsEnd; ++digit) {
				const uint32_t nextDigit = (uint32_t)(line[digit] - '0');
				if (location > (UINT32_MAX - nextDigit) / 10u) {
					error = std::string("MSL user location overflows on field '") + fieldName + "'";
					return false;
				}
				location = location * 10u + nextDigit;
			}

			MslStageVaryingField field;
			field.type = std::move(typeToken);
			field.name = fieldName;
			field.arraySuffix = arraySuffix;
			field.location = location;
			field.locationDigitsOffset = openBrace + 1 + lineStart + digitsInLine;
			field.locationDigitsLength = digitsEnd - digitsInLine;
			fields.push_back(std::move(field));
		}
		if (lineEnd == std::string::npos) break;
		lineStart = lineEnd + 1;
	}
	return true;
}

static void applyMslLocationEdits(std::string &source, std::vector<MslLocationEdit> &edits) {
	std::sort(edits.begin(), edits.end(), [](const MslLocationEdit &left, const MslLocationEdit &right) {
		return left.offset > right.offset;
	});
	for (const MslLocationEdit &edit : edits)
		source.replace(edit.offset, edit.length, edit.replacement);
}

static bool alignMslStageVaryingsByFieldName(std::string &vertexMsl, std::string &fragmentMsl,
	std::string &log) {
	std::vector<MslStageVaryingField> vertexFields;
	std::vector<MslStageVaryingField> fragmentFields;
	std::string error;
	if (!parseMslStageVaryingFields(vertexMsl, "main0_out", vertexFields, error) ||
		!parseMslStageVaryingFields(fragmentMsl, "main0_in", fragmentFields, error)) {
		log += "stage interface: " + error + "\n";
		return false;
	}
	if (vertexFields.empty() || fragmentFields.empty()) return true;

	std::unordered_map<std::string, size_t> vertexFieldByName;
	vertexFieldByName.reserve(vertexFields.size());
	uint32_t maxVertexLocation = 0;
	for (size_t index = 0; index < vertexFields.size(); ++index) {
		const MslStageVaryingField &field = vertexFields[index];
		if (!vertexFieldByName.emplace(field.name, index).second) {
			log += "stage interface: duplicate vertex MSL varying name '" + field.name + "'\n";
			return false;
		}
		maxVertexLocation = std::max(maxVertexLocation, field.location);
	}

	std::vector<MslLocationEdit> vertexEdits;
	vertexEdits.reserve(vertexFields.size());
	std::unordered_set<uint32_t> assignedVertexLocations;
	assignedVertexLocations.reserve(vertexFields.size());
	size_t separatedVertexOutputs = 0;
	for (MslStageVaryingField &field : vertexFields) {
		if (assignedVertexLocations.insert(field.location).second) continue;

		// The first emitted field retains its location; move only colliding scalar/
		// vector members to a free user location. Keep the search bounded by Metal's
		// user varying slot range rather than emitting an invalid locn attribute.
		uint32_t freeLocation = UINT32_MAX;
		for (uint32_t candidate = maxVertexLocation + 1u; candidate <= 31u; ++candidate) {
			if (assignedVertexLocations.find(candidate) == assignedVertexLocations.end()) {
				freeLocation = candidate;
				break;
			}
		}
		if (freeLocation == UINT32_MAX) {
			for (uint32_t candidate = 0; candidate <= 31u; ++candidate) {
				if (assignedVertexLocations.find(candidate) == assignedVertexLocations.end()) {
					freeLocation = candidate;
					break;
				}
			}
		}
		if (freeLocation == UINT32_MAX) {
			log += "stage interface: vertex MSL varying location collisions exceed the available user(locn0..31) slots\n";
			return false;
		}
		vertexEdits.push_back({field.locationDigitsOffset, field.locationDigitsLength, std::to_string(freeLocation)});
		field.location = freeLocation;
		assignedVertexLocations.insert(freeLocation);
		++separatedVertexOutputs;
	}

	std::vector<MslLocationEdit> fragmentEdits;
	fragmentEdits.reserve(fragmentFields.size());
	std::unordered_set<uint32_t> assignedFragmentLocations;
	assignedFragmentLocations.reserve(fragmentFields.size());
	size_t alignedFragmentInputs = 0;
	for (const MslStageVaryingField &fragmentField : fragmentFields) {
		auto vertexFound = vertexFieldByName.find(fragmentField.name);
		if (vertexFound == vertexFieldByName.end()) continue;
		const MslStageVaryingField &vertexField = vertexFields[vertexFound->second];
		if (fragmentField.type != vertexField.type || fragmentField.arraySuffix != vertexField.arraySuffix) {
			log += "stage interface: varying '" + fragmentField.name + "' has incompatible emitted MSL types (vertex " +
				vertexField.type + vertexField.arraySuffix + ", fragment " +
				fragmentField.type + fragmentField.arraySuffix + ")\n";
			return false;
		}
		if (fragmentField.location != vertexField.location) {
			fragmentEdits.push_back({fragmentField.locationDigitsOffset, fragmentField.locationDigitsLength,
				std::to_string(vertexField.location)});
			++alignedFragmentInputs;
		}
		if (!assignedFragmentLocations.insert(vertexField.location).second) {
			log += "stage interface: multiple fragment MSL inputs map to vertex location " +
				std::to_string(vertexField.location) + " (including '" + fragmentField.name + "')\n";
			return false;
		}
	}

	applyMslLocationEdits(vertexMsl, vertexEdits);
	applyMslLocationEdits(fragmentMsl, fragmentEdits);
	if (separatedVertexOutputs != 0 || alignedFragmentInputs != 0) {
		log += "MSL varying interface: separated " + std::to_string(separatedVertexOutputs) +
			" packed vertex output(s) and aligned " + std::to_string(alignedFragmentInputs) +
			" fragment input(s) by emitted field name\n";
	}
	return true;
}

TranslatedUniform &findOrAdd(TranslatedProgram &out, const std::string &name, TranslationLookup &lookup) {
	auto found = lookup.uniform_indices.find(name);
	if (found != lookup.uniform_indices.end()) return out.uniforms[found->second];
	const size_t index = out.uniforms.size();
	out.uniforms.emplace_back();
	out.uniforms.back().name = name;
	lookup.uniform_indices.emplace(name, index);
	return out.uniforms.back();
}

TranslatedUniform::Kind kindOf(spirv_cross::SPIRType::BaseType base) {
	switch (base) {
		case spirv_cross::SPIRType::Int:     return TranslatedUniform::Int;
		case spirv_cross::SPIRType::UInt:    return TranslatedUniform::UInt;
		case spirv_cross::SPIRType::Boolean: return TranslatedUniform::Bool;
		default:                             return TranslatedUniform::Float;
	}
}

int arraySizeOf(const spirv_cross::SPIRType &type) {
	if (!type.array.empty() && type.array_size_literal[0]) {
		return (int)type.array[0];
	}
	return 1;
}

// SPIRV-Cross identifies explicit MSL resource remaps by
// (execution stage, descriptor set, SPIR-V binding). Desktop GL sampler uniforms
// do not have to own unique descriptor bindings: their actual texture units are
// assigned later through glUniform1i. glslang can therefore emit multiple active
// resources with the same (set, binding), which makes SPIRV-Cross reuse one MSL
// texture/sampler location for otherwise distinct uniforms. Give only colliding
// resources a unique internal SPIR-V binding key before registering MSL remaps.
// This does not change GL texture units or the Metal slots stored in reflection.
static bool makeMslResourceBindingKeysUnique(
	spirv_cross::CompilerMSL &msl,
	const std::vector<const spirv_cross::Resource *> &mappedResources,
	const char *stageName,
	std::string &log) {
	auto makeKey = [](uint32_t descriptorSet, uint32_t binding) -> uint64_t {
		return (static_cast<uint64_t>(descriptorSet) << 32) | static_cast<uint64_t>(binding);
	};
	auto descriptorSetOf = [&msl](const spirv_cross::Resource &resource) -> uint32_t {
		return msl.has_decoration(resource.id, spv::DecorationDescriptorSet)
			? msl.get_decoration(resource.id, spv::DecorationDescriptorSet) : 0;
	};
	auto bindingOf = [&msl](const spirv_cross::Resource &resource) -> uint32_t {
		return msl.has_decoration(resource.id, spv::DecorationBinding)
			? msl.get_decoration(resource.id, spv::DecorationBinding) : 0;
	};

	std::unordered_set<uint32_t> seenResourceIds;
	std::unordered_set<uint64_t> seenKeys;
	uint32_t maximumBinding = 0;
	for (const spirv_cross::Resource *resource : mappedResources) {
		if (!resource || !seenResourceIds.insert(resource->id).second) continue;
		maximumBinding = std::max(maximumBinding, bindingOf(*resource));
	}

	uint64_t nextBinding = static_cast<uint64_t>(maximumBinding) + 1;
	seenResourceIds.clear();
	for (const spirv_cross::Resource *resource : mappedResources) {
		if (!resource || !seenResourceIds.insert(resource->id).second) continue;

		const uint32_t descriptorSet = descriptorSetOf(*resource);
		const uint32_t originalBinding = bindingOf(*resource);
		const uint64_t key = makeKey(descriptorSet, originalBinding);
		if (seenKeys.insert(key).second) continue;

		if (nextBinding > std::numeric_limits<uint32_t>::max()) {
			log += std::string(stageName) +
				": cannot create a unique internal SPIR-V resource binding (binding space exhausted)\n";
			return false;
		}

		const uint32_t remappedBinding = static_cast<uint32_t>(nextBinding++);
		msl.set_decoration(resource->id, spv::DecorationBinding, remappedBinding);
		seenKeys.insert(makeKey(descriptorSet, remappedBinding));

		const std::string resourceName = resource->name.empty() ? "<unnamed>" : resource->name;
		log += std::string(stageName) + ": duplicate SPIR-V resource key (set=" +
			std::to_string(descriptorSet) + ", binding=" + std::to_string(originalBinding) +
			") for '" + resourceName + "'; internal binding remapped to " +
			std::to_string(remappedBinding) + "\n";
	}
	return true;
}


static bool isMslIdentifierChar(char c) {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		(c >= '0' && c <= '9') || c == '_';
}

static size_t matchingMslParen(const std::string &source, size_t open) {
	if (open >= source.size() || source[open] != '(') return std::string::npos;
	int depth = 0;
	for (size_t i = open; i < source.size(); ++i) {
		if (source[i] == '(') ++depth;
		else if (source[i] == ')' && --depth == 0) return i;
	}
	return std::string::npos;
}

// MSL texture2d.read() uses integer texel coordinates. GL texelFetch() outside the texture's
// extent is undefined; clamping those coordinates preserves every in-range fetch and prevents
// an invalid integer coordinate (including a fetch through the 1x1 incomplete-texture fallback)
// from turning into a GPU address fault on Apple GPUs.
static size_t clampMslTexture2DReadCoordinates(std::string &source) {
	std::unordered_set<std::string> texture2DNames;
	const std::string declaration = "texture2d<";
	size_t scan = 0;
	while ((scan = source.find(declaration, scan)) != std::string::npos) {
		size_t typeEnd = source.find('>', scan + declaration.size());
		if (typeEnd == std::string::npos) break;
		size_t nameStart = typeEnd + 1;
		while (nameStart < source.size() && (source[nameStart] == ' ' || source[nameStart] == '\t' || source[nameStart] == '\n')) ++nameStart;
		size_t nameEnd = nameStart;
		while (nameEnd < source.size() && isMslIdentifierChar(source[nameEnd])) ++nameEnd;
		if (nameEnd > nameStart) texture2DNames.insert(source.substr(nameStart, nameEnd - nameStart));
		scan = typeEnd + 1;
	}

	size_t rewritten = 0;
	size_t pos = 0;
	const std::string call = ".read(uint2(";
	while ((pos = source.find(call, pos)) != std::string::npos) {
		// Resolve the receiver identifier immediately before `.read`.
		size_t nameEnd = pos;
		size_t nameStart = nameEnd;
		while (nameStart > 0 && isMslIdentifierChar(source[nameStart - 1])) --nameStart;
		if (nameStart == nameEnd) { pos += call.size(); continue; }
		const std::string textureName = source.substr(nameStart, nameEnd - nameStart);
		if (texture2DNames.find(textureName) == texture2DNames.end()) { pos += call.size(); continue; }

		const size_t readOpen = pos + 5; // opening '(' in `.read(`
		const size_t coordOpen = source.find('(', readOpen + 1); // opening '(' in `uint2(`
		if (coordOpen == std::string::npos) break;
		const size_t coordClose = matchingMslParen(source, coordOpen);
		const size_t readClose = matchingMslParen(source, readOpen);
		if (coordClose == std::string::npos || readClose == std::string::npos || coordClose >= readClose) {
			pos += call.size();
			continue;
		}
		size_t comma = coordClose + 1;
		while (comma < readClose && (source[comma] == ' ' || source[comma] == '\t' || source[comma] == '\n')) ++comma;
		if (comma >= readClose || source[comma] != ',') { pos += call.size(); continue; }
		size_t levelStart = comma + 1;
		while (levelStart < readClose && (source[levelStart] == ' ' || source[levelStart] == '\t' || source[levelStart] == '\n')) ++levelStart;
		const std::string level = source.substr(levelStart, readClose - levelStart);
		if (level.empty()) { pos += call.size(); continue; }

		const std::string coordinates = source.substr(coordOpen + 1, coordClose - coordOpen - 1);
		const std::string clamped = "uint2(clamp(int2(" + coordinates + "), int2(0), int2(int(" + textureName +
			".get_width(" + level + ")) - 1, int(" + textureName + ".get_height(" + level + ")) - 1)))";
		source.replace(pos + std::string(".read(").size(), coordClose - (pos + std::string(".read(").size()) + 1, clamped);
		++rewritten;
		pos += std::string(".read(").size() + clamped.size();
	}
	return rewritten;
}

struct RelaxedVaryingInfo {
	std::string name;
	uint32_t location = 0;
	uint32_t vecsize = 0;
};

static bool isHalfSafeVaryingName(const std::string &name) {
	std::string lower;
	lower.reserve(name.size());
	for (unsigned char ch : name) {
		lower.push_back((char)((ch >= 'A' && ch <= 'Z') ? ch - 'A' + 'a' : ch));
	}
	// Only compact normalized/interpolated data. Never narrow positions, depth,
	// distances, matrices, or arbitrary values that may contain HDR/world ranges.
	return lower.find("texcoord") != std::string::npos ||
		lower.find("lightcoord") != std::string::npos ||
		lower.find("lmcoord") != std::string::npos ||
		lower == "uv" || lower == "uv0" || lower == "uv1" || lower == "uv2" ||
		lower.find("normal") != std::string::npos ||
		lower.find("tangent") != std::string::npos;
}

static std::vector<RelaxedVaryingInfo> collectRelaxedVaryings(
	const std::vector<unsigned int> &spirv, bool collectInputs) {
	std::vector<RelaxedVaryingInfo> result;
	spirv_cross::CompilerMSL reflection(spirv);
	auto activeVariables = reflection.get_active_interface_variables();
	spirv_cross::ShaderResources resources = reflection.get_shader_resources(activeVariables);
	const auto &variables = collectInputs ? resources.stage_inputs : resources.stage_outputs;
	for (const spirv_cross::Resource &resource : variables) {
		const spirv_cross::SPIRType &type = reflection.get_type(resource.type_id);
		if (type.basetype != spirv_cross::SPIRType::Float || type.columns != 1 ||
			type.vecsize < 2 || type.vecsize > 4 || !isHalfSafeVaryingName(resource.name)) {
			continue;
		}
		if (!reflection.has_decoration(resource.id, spv::DecorationLocation)) continue;
		const bool relaxed =
			reflection.has_decoration(resource.id, spv::DecorationRelaxedPrecision) ||
			reflection.has_decoration(resource.type_id, spv::DecorationRelaxedPrecision) ||
			reflection.has_decoration(resource.base_type_id, spv::DecorationRelaxedPrecision);
		if (!relaxed) continue;
		RelaxedVaryingInfo info;
		info.name = resource.name;
		info.location = reflection.get_decoration(resource.id, spv::DecorationLocation);
		info.vecsize = type.vecsize;
		result.push_back(std::move(info));
	}
	return result;
}

static void buildHalfVaryingNameSets(
	const std::vector<unsigned int> &vertexSpirv,
	const std::vector<unsigned int> &fragmentSpirv,
	std::unordered_set<std::string> &vertexNames,
	std::unordered_set<std::string> &fragmentNames) {
	const auto vertexOutputs = collectRelaxedVaryings(vertexSpirv, false);
	const auto fragmentInputs = collectRelaxedVaryings(fragmentSpirv, true);
	std::unordered_map<std::string, const RelaxedVaryingInfo *> fragmentByName;
	fragmentByName.reserve(fragmentInputs.size());
	for (const RelaxedVaryingInfo &fragmentInput : fragmentInputs) {
		fragmentByName.emplace(fragmentInput.name, &fragmentInput);
	}
	for (const RelaxedVaryingInfo &vertexOutput : vertexOutputs) {
		auto matchingInput = fragmentByName.find(vertexOutput.name);
		if (matchingInput == fragmentByName.end()) continue;
		const RelaxedVaryingInfo &fragmentInput = *matchingInput->second;
		if (fragmentInput.location != vertexOutput.location || fragmentInput.vecsize != vertexOutput.vecsize) continue;
		vertexNames.insert(vertexOutput.name);
		fragmentNames.insert(fragmentInput.name);
	}
}

// A built-in redeclaration by itself is not a read. Ignore that declarator so only
// shaders that reference gl_FragCoord in an expression get the extra MSL parameter.
static bool usesFragmentFragCoord(const std::string &source) {
	std::string masked = maskShaderComments(source);
	static const std::regex redeclaration(
		R"((?:layout\s*\([^)]*\)\s*)?(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)\s+)*\bin\s+(?:(?:lowp|mediump|highp)\s+)?[A-Za-z_][A-Za-z0-9_]*\s+gl_FragCoord\s*;)");
	for (std::sregex_iterator it(masked.begin(), masked.end(), redeclaration), end; it != end; ++it) {
		const size_t start = (size_t)it->position();
		std::fill(masked.begin() + start, masked.begin() + start + it->length(), ' ');
	}
	const size_t identifierLength = sizeof("gl_FragCoord") - 1;
	for (size_t position = 0; (position = masked.find("gl_FragCoord", position)) != std::string::npos; ++position) {
		const bool leftBoundary = position == 0 || !isMslIdentifierChar(masked[position - 1]);
		const size_t end = position + identifierLength;
		const bool rightBoundary = end >= masked.size() || !isMslIdentifierChar(masked[end]);
		if (leftBoundary && rightBoundary) return true;
	}
	return false;
}

static bool declaresFragCoordOriginUpperLeft(const std::string &source) {
	const std::string masked = maskShaderComments(source);
	static const std::regex declaration(
		R"(\blayout\s*\([^)]*\borigin_upper_left\b[^)]*\)\s*(?:(?:flat|smooth|noperspective|centroid|sample|invariant|precise|highp|mediump|lowp)\s+)*\bin\b[^;]*\bgl_FragCoord\b)");
	return std::regex_search(masked, declaration);
}

// SPIRV-Cross maps the Vulkan fragment builtin to Metal's top-left [[position]] input.
// Rewrite only shaders that actually consume gl_FragCoord and use desktop GL's default
// lower-left convention. The render-target height and whether a conversion is needed
// for the current pass are supplied by the draw encoder, not baked into the shader.
static bool addFragmentFragCoordYFixup(std::string &source, std::string &error) {
	const std::string namespaceLine = "using namespace metal;";
	const std::string masked = maskShaderComments(source);
	const size_t namespacePosition = masked.find(namespaceLine);
	if (namespacePosition == std::string::npos) {
		error = "could not locate the MSL namespace declaration for fragment coordinate fixup";
		return false;
	}

	auto skipWhitespace = [&](size_t position) {
		while (position < masked.size() && (masked[position] == ' ' || masked[position] == '\t' ||
			masked[position] == '\r' || masked[position] == '\n')) ++position;
		return position;
	};

	size_t entryParen = std::string::npos;
	size_t fragmentPosition = 0;
	while ((fragmentPosition = masked.find("fragment", fragmentPosition)) != std::string::npos) {
		const size_t fragmentEnd = fragmentPosition + 8;
		const bool leftBoundary = fragmentPosition == 0 || !isMslIdentifierChar(masked[fragmentPosition - 1]);
		const bool rightBoundary = fragmentEnd >= masked.size() || !isMslIdentifierChar(masked[fragmentEnd]);
		if (!leftBoundary || !rightBoundary) {
			fragmentPosition = fragmentEnd;
			continue;
		}
		size_t tokenPosition = skipWhitespace(fragmentEnd);
		const size_t returnTypeStart = tokenPosition;
		while (tokenPosition < masked.size() && isMslIdentifierChar(masked[tokenPosition])) ++tokenPosition;
		if (tokenPosition == returnTypeStart) {
			fragmentPosition = fragmentEnd;
			continue;
		}
		tokenPosition = skipWhitespace(tokenPosition);
		const size_t functionNameStart = tokenPosition;
		while (tokenPosition < masked.size() && isMslIdentifierChar(masked[tokenPosition])) ++tokenPosition;
		const std::string functionName = masked.substr(functionNameStart, tokenPosition - functionNameStart);
		tokenPosition = skipWhitespace(tokenPosition);
		if (functionName == "main0" && tokenPosition < masked.size() && masked[tokenPosition] == '(') {
			entryParen = tokenPosition;
			break;
		}
		fragmentPosition = fragmentEnd;
	}
	if (entryParen == std::string::npos) {
		error = "could not locate the MSL fragment main0 entry point";
		return false;
	}

	const size_t signatureClose = matchingMslParen(masked, entryParen);
	if (signatureClose == std::string::npos) {
		error = "MSL fragment entry-point parameter list is unbalanced";
		return false;
	}
	const size_t positionAttribute = masked.find("[[position]]", entryParen);
	if (positionAttribute == std::string::npos || positionAttribute >= signatureClose) {
		error = "the active fragment entry point has no [[position]] input to rewrite";
		return false;
	}
	size_t nameEnd = positionAttribute;
	while (nameEnd > entryParen && (masked[nameEnd - 1] == ' ' || masked[nameEnd - 1] == '\t' ||
		masked[nameEnd - 1] == '\r' || masked[nameEnd - 1] == '\n')) --nameEnd;
	size_t nameStart = nameEnd;
	while (nameStart > entryParen && isMslIdentifierChar(masked[nameStart - 1])) --nameStart;
	if (nameStart == nameEnd) {
		error = "could not identify the MSL [[position]] fragment input";
		return false;
	}
	const std::string fragCoordName = masked.substr(nameStart, nameEnd - nameStart);

	size_t bodyOpen = signatureClose + 1;
	while (bodyOpen < masked.size() && masked[bodyOpen] != '{') ++bodyOpen;
	if (bodyOpen >= masked.size()) {
		error = "could not locate the MSL fragment entry-point body";
		return false;
	}

	std::string paramsType = "GL4MetalFragCoordParams";
	std::string paramsName = "gl4metal_FragCoordParams";
	for (uint32_t suffix = 1; source.find(paramsType) != std::string::npos || source.find(paramsName) != std::string::npos; ++suffix) {
		paramsType = "GL4MetalFragCoordParams" + std::to_string(suffix);
		paramsName = "gl4metal_FragCoordParams" + std::to_string(suffix);
	}

	size_t parameterStart = skipWhitespace(entryParen + 1);
	const bool hasParameters = parameterStart < signatureClose;
	const std::string parameter = std::string(hasParameters ? ", " : "") +
		"constant " + paramsType + "& " + paramsName + " [[buffer(" +
		std::to_string(GL4METAL_FRAGCOORD_BUFFER_INDEX) + ")]]";
	const std::string fixup = "\n    if (" + paramsName + ".flip_y != 0u) {\n" +
		"        " + fragCoordName + ".y = float(" + paramsName + ".target_height) - " + fragCoordName + ".y;\n" +
		"    }\n";
	const std::string paramsStruct = "\n\nstruct " + paramsType + " { uint target_height; uint flip_y; };\n";

	// Insert from right to left so the offsets obtained from the masked source stay valid.
	source.insert(bodyOpen + 1, fixup);
	source.insert(signatureClose, parameter);
	source.insert(namespacePosition + namespaceLine.size(), paramsStruct);
	return true;
}

static bool addVertexFlipFunctionConstant(std::string &source, std::string &error) {
	const std::string namespaceLine = "using namespace metal;";
	const size_t namespacePosition = source.find(namespaceLine);
	if (namespacePosition == std::string::npos) {
		error = "could not locate the MSL namespace declaration for vertex specialization";
		return false;
	}
	if (source.find("gl4metal_FlipY") != std::string::npos) {
		error = "MSL source already contains the reserved Y-flip specialization name";
		return false;
	}
	const size_t declarationPosition = namespacePosition + namespaceLine.size();
	source.insert(declarationPosition,
		"\n\nconstant bool gl4metal_FlipY [[function_constant(0)]];\n");

	// SPIRV-Cross emits a return-structure type between the MSL stage keyword and
	// the entry-point name, for example `vertex main0_out main0(...)`. Do not
	// assume the invalid `vertex main0(` spelling: simple Minecraft shaders use
	// a generated `main0_out` type and failed during v15 startup because of it.
	auto skipWhitespace = [&](size_t position) {
		while (position < source.size() && (source[position] == ' ' || source[position] == '\t' ||
			source[position] == '\r' || source[position] == '\n')) ++position;
		return position;
	};
	const std::string masked = maskShaderComments(source);
	size_t vertexPosition = 0;
	size_t entryParen = std::string::npos;
	while ((vertexPosition = masked.find("vertex", vertexPosition)) != std::string::npos) {
		const size_t vertexEnd = vertexPosition + 6;
		const bool leftBoundary = vertexPosition == 0 || !isMslIdentifierChar(masked[vertexPosition - 1]);
		const bool rightBoundary = vertexEnd >= masked.size() || !isMslIdentifierChar(masked[vertexEnd]);
		if (!leftBoundary || !rightBoundary) {
			vertexPosition = vertexEnd;
			continue;
		}
		size_t tokenPosition = skipWhitespace(vertexEnd);
		// Parse the generated MSL return type (main0_out, void, etc.).
		const size_t returnTypeStart = tokenPosition;
		while (tokenPosition < masked.size() && isMslIdentifierChar(masked[tokenPosition])) ++tokenPosition;
		if (tokenPosition == returnTypeStart) {
			vertexPosition = vertexEnd;
			continue;
		}
		tokenPosition = skipWhitespace(tokenPosition);
		const size_t functionNameStart = tokenPosition;
		while (tokenPosition < masked.size() && isMslIdentifierChar(masked[tokenPosition])) ++tokenPosition;
		const std::string functionName = masked.substr(functionNameStart, tokenPosition - functionNameStart);
		tokenPosition = skipWhitespace(tokenPosition);
		if (functionName == "main0" && tokenPosition < masked.size() && masked[tokenPosition] == '(') {
			entryParen = tokenPosition;
			break;
		}
		vertexPosition = vertexEnd;
	}
	if (entryParen == std::string::npos) {
		error = "could not locate the MSL vertex entry point (expected a vertex main0 function)";
		return false;
	}
	const size_t signatureClose = matchingMslParen(masked, entryParen);
	if (signatureClose == std::string::npos) {
		error = "MSL vertex entry-point parameter list is unbalanced";
		return false;
	}
	size_t bodyOpen = signatureClose + 1;
	while (bodyOpen < masked.size() && masked[bodyOpen] != '{') ++bodyOpen;
	if (bodyOpen >= masked.size()) {
		error = "could not locate the MSL vertex entry-point body";
		return false;
	}
	int depth = 0;
	size_t bodyClose = std::string::npos;
	for (size_t i = bodyOpen; i < masked.size(); ++i) {
		if (masked[i] == '{') ++depth;
		else if (masked[i] == '}' && --depth == 0) { bodyClose = i; break; }
	}
	if (bodyClose == std::string::npos) {
		error = "MSL vertex entry-point braces are unbalanced";
		return false;
	}

	// A vertex-stage output struct is normally returned through a local (usually
	// `out`). Parse the returned identifier instead of hard-coding its spelling.
	struct ReturnPatch { size_t position; size_t length; std::string expression; };
	std::vector<ReturnPatch> returnPatches;
	for (size_t searchPosition = bodyOpen + 1; searchPosition < bodyClose; ) {
		const size_t returnPosition = masked.find("return", searchPosition);
		if (returnPosition == std::string::npos || returnPosition >= bodyClose) break;
		const size_t returnEnd = returnPosition + 6;
		const bool leftBoundary = returnPosition == 0 || !isMslIdentifierChar(masked[returnPosition - 1]);
		const bool rightBoundary = returnEnd >= masked.size() || !isMslIdentifierChar(masked[returnEnd]);
		if (!leftBoundary || !rightBoundary) {
			searchPosition = returnEnd;
			continue;
		}
		size_t expressionStart = skipWhitespace(returnEnd);
		size_t expressionEnd = expressionStart;
		while (expressionEnd < bodyClose && isMslIdentifierChar(masked[expressionEnd])) ++expressionEnd;
		size_t semicolon = skipWhitespace(expressionEnd);
		if (expressionEnd == expressionStart || semicolon >= bodyClose || masked[semicolon] != ';') {
			searchPosition = returnEnd;
			continue;
		}
		returnPatches.push_back({returnPosition, semicolon + 1 - returnPosition,
			masked.substr(expressionStart, expressionEnd - expressionStart)});
		searchPosition = semicolon + 1;
	}
	if (returnPatches.empty()) {
		error = "could not locate a return of the MSL vertex output structure";
		return false;
	}
	// Process backwards so replacements do not invalidate remaining offsets.
	for (auto it = returnPatches.rbegin(); it != returnPatches.rend(); ++it) {
		const std::string &outputName = it->expression;
		const std::string specializedReturn = "if (gl4metal_FlipY) { " + outputName +
			".gl_Position.y = -" + outputName + ".gl_Position.y; }\n    return " + outputName + ";";
		source.replace(it->position, it->length, specializedReturn);
	}
	return true;
}

// Metal requires a fragment color output to provide enough components for the
// render-target pixel format. Desktop GL permits scalar/vec2/vec3 user outputs;
// widen those MSL fields to vec4 and explicitly supply the missing components.
// The missing-channel defaults are (0, 0, 0, 1), keeping alpha opaque for RGB
// outputs and preserving normal GUI/text blending.
static bool mslFragmentOutputScalarType(const spirv_cross::SPIRType &type, std::string &baseType) {
	switch (type.basetype) {
		case spirv_cross::SPIRType::Float: baseType = "float"; return type.width == 32;
		case spirv_cross::SPIRType::Half:  baseType = "half";  return type.width == 16;
		case spirv_cross::SPIRType::Int:   baseType = "int";   return type.width == 32;
		case spirv_cross::SPIRType::UInt:  baseType = "uint";  return type.width == 32;
		default: return false;
	}
}

static std::string mslOutputComponentConstant(const std::string &baseType, bool one) {
	if (baseType == "float") return one ? "1.0" : "0.0";
	if (baseType == "half") return one ? "half(1.0)" : "half(0.0)";
	if (baseType == "uint") return one ? "1u" : "0u";
	return one ? "1" : "0";
}

static size_t widenMslFragmentColorOutputs(std::string &source,
	const spirv_cross::CompilerMSL &compiler, const spirv_cross::ShaderResources &resources,
	std::string &notes) {
	struct OutputPatch {
		std::string fieldName;
		std::string baseType;
		uint32_t width = 0;
		uint32_t location = 0;
	};
	std::vector<OutputPatch> patches;
	patches.reserve(resources.stage_outputs.size());

	for (const spirv_cross::Resource &resource : resources.stage_outputs) {
		if (compiler.has_decoration(resource.id, spv::DecorationBuiltIn) ||
			!compiler.has_decoration(resource.id, spv::DecorationLocation)) continue;
		const spirv_cross::SPIRType &type = compiler.get_type(resource.type_id);
		if (type.columns != 1 || !type.array.empty() || type.vecsize == 0 || type.vecsize >= 4) continue;
		std::string baseType;
		if (!mslFragmentOutputScalarType(type, baseType)) continue;
		std::string fieldName = compiler.get_name(resource.id);
		if (fieldName.empty()) fieldName = resource.name;
		if (fieldName.empty()) continue;
		patches.push_back({fieldName, baseType, type.vecsize,
			compiler.get_decoration(resource.id, spv::DecorationLocation)});
	}

	if (patches.empty()) return 0;

	// SPIRV-Cross's MSL entry point returns a main0_out structure initialized as
	// `main0_out out = {};`. Seed each widened field with GL's missing-component
	// defaults before any whole-vector or component-wise stores. This also makes
	// partial stores deterministic without changing shader control flow.
	const size_t outputStructPosition = source.find("main0_out main0(");
	if (outputStructPosition == std::string::npos) return 0;
	const size_t functionBodyStart = source.find('{', outputStructPosition);
	if (functionBodyStart == std::string::npos) return 0;
	const std::string outputInit = "main0_out out = {};";
	const size_t outputInitPosition = source.find(outputInit, functionBodyStart);
	if (outputInitPosition == std::string::npos) return 0;

	std::vector<std::string> initializers;
	initializers.reserve(patches.size());
	size_t widened = 0;
	for (const OutputPatch &patch : patches) {
		const std::string colorTag = "[[color(" + std::to_string(patch.location) + ")";
		const size_t tagPosition = source.find(colorTag);
		if (tagPosition == std::string::npos) continue;
		const size_t lineStartFound = source.rfind('\n', tagPosition);
		const size_t declarationStart = lineStartFound == std::string::npos ? 0 : lineStartFound + 1;
		std::string declaration = source.substr(declarationStart, tagPosition - declarationStart);
		while (!declaration.empty() && (declaration.back() == ' ' || declaration.back() == '\t' || declaration.back() == '\r')) declaration.pop_back();

		const size_t nameEnd = declaration.size();
		size_t nameStart = nameEnd;
		while (nameStart > 0 && (std::isalnum((unsigned char)declaration[nameStart - 1]) || declaration[nameStart - 1] == '_')) --nameStart;
		if (nameStart == nameEnd) continue;
		const std::string emittedFieldName = declaration.substr(nameStart, nameEnd - nameStart);
		if (emittedFieldName != patch.fieldName) continue;
		size_t typeEnd = nameStart;
		while (typeEnd > 0 && std::isspace((unsigned char)declaration[typeEnd - 1])) --typeEnd;
		size_t typeStart = typeEnd;
		while (typeStart > 0 && (std::isalnum((unsigned char)declaration[typeStart - 1]) || declaration[typeStart - 1] == '_')) --typeStart;
		if (typeStart == typeEnd) continue;
		const std::string oldType = declaration.substr(typeStart, typeEnd - typeStart);
		const std::string expectedType = patch.width == 1
			? patch.baseType : patch.baseType + std::to_string(patch.width);
		if (oldType != expectedType) continue;

		// Replace only the MSL output field's type token.
		const size_t absoluteTypeStart = declarationStart + typeStart;
		source.replace(absoluteTypeStart, oldType.size(), patch.baseType + "4");

		// The output variable is readable in GLSL. Once its MSL storage is widened,
		// every whole-vector READ must still have the original width (for example,
		// `out.sky_map * float3` must become `out.sky_map.xyz * float3`). Writes are
		// handled separately: whole writes are widened below, while compound writes
		// target only the original-width swizzle and leave the default alpha intact.
		const size_t currentOutputInitPosition = source.find(outputInit);
		if (currentOutputInitPosition == std::string::npos) continue;
		const std::string assignmentPrefix = "out." + patch.fieldName;
		const std::string maskedForReads = maskShaderComments(source);
		const size_t refreshedOutputStructPosition = source.find("main0_out main0(");
		const size_t functionBodyOpen = refreshedOutputStructPosition == std::string::npos ?
			std::string::npos : maskedForReads.find('{', refreshedOutputStructPosition);
		if (functionBodyOpen == std::string::npos) continue;
		int bodyDepth = 0;
		size_t functionBodyClose = std::string::npos;
		for (size_t bodyPos = functionBodyOpen; bodyPos < maskedForReads.size(); ++bodyPos) {
			if (maskedForReads[bodyPos] == '{') ++bodyDepth;
			else if (maskedForReads[bodyPos] == '}' && --bodyDepth == 0) {
				functionBodyClose = bodyPos;
				break;
			}
		}
		std::vector<size_t> readWidthInsertions;
		const std::string originalWidthSwizzle = patch.width == 1 ? ".x" :
			(patch.width == 2 ? ".xy" : ".xyz");
		for (size_t readPos = currentOutputInitPosition + outputInit.size();
			functionBodyClose != std::string::npos &&
			(readPos = maskedForReads.find(assignmentPrefix, readPos)) != std::string::npos &&
			readPos < functionBodyClose; ) {
			const bool leftBoundary = readPos == 0 ||
				(!isMslIdentifierChar(maskedForReads[readPos - 1]) && maskedForReads[readPos - 1] != '.');
			const size_t afterName = readPos + assignmentPrefix.size();
			if (!leftBoundary || (afterName < functionBodyClose && isMslIdentifierChar(maskedForReads[afterName]))) {
				readPos = afterName;
				continue;
			}
			size_t nextToken = afterName;
			while (nextToken < functionBodyClose && std::isspace((unsigned char)maskedForReads[nextToken])) ++nextToken;
			if (nextToken < functionBodyClose && (maskedForReads[nextToken] == '.' || maskedForReads[nextToken] == '[')) {
				readPos = afterName; // already component/index access
				continue;
			}
			if (nextToken < functionBodyClose && maskedForReads[nextToken] == '=' &&
				(nextToken + 1 >= functionBodyClose || maskedForReads[nextToken + 1] != '=')) {
				readPos = afterName; // plain whole-field assignment; widen its RHS below
				continue;
			}
			// Compound assignment reads and writes the old-width value. Putting the
			// swizzle on its LHS keeps the fourth output component untouched. Ordinary
			// expression uses get the same swizzle as a read.
			readWidthInsertions.push_back(afterName);
			readPos = afterName;
		}
		for (auto insertion = readWidthInsertions.rbegin(); insertion != readWidthInsertions.rend(); ++insertion) {
			source.insert(*insertion, originalWidthSwizzle);
		}

		// Widen all whole-field stores. Component stores need no conversion; the
		// initializer inserted below supplies their untouched channels. Reads in RHS
		// expressions now carry the original-width swizzle, preventing float4/float3
		// mixtures such as `float4((out.sky_map * fog[1]) + fog[0], 1.0)`.
		const size_t refreshedOutputInitPosition = source.find(outputInit);
		size_t searchPosition = refreshedOutputInitPosition == std::string::npos ? 0 :
			refreshedOutputInitPosition + outputInit.size();
		bool wholeStoreFound = false;
		while ((searchPosition = source.find(assignmentPrefix, searchPosition)) != std::string::npos) {
			const size_t afterName = searchPosition + assignmentPrefix.size();
			if (afterName < source.size() && (std::isalnum((unsigned char)source[afterName]) ||
				source[afterName] == '_' || source[afterName] == '[' || source[afterName] == '.')) {
				searchPosition = afterName;
				continue;
			}
			size_t equalPosition = afterName;
			while (equalPosition < source.size() && std::isspace((unsigned char)source[equalPosition])) ++equalPosition;
			if (equalPosition >= source.size() || source[equalPosition] != '=' ||
				(equalPosition + 1 < source.size() && source[equalPosition + 1] == '=')) {
				searchPosition = afterName;
				continue;
			}
			const size_t expressionStart = equalPosition + 1;
			const size_t semicolon = source.find(';', expressionStart);
			if (semicolon == std::string::npos) break;
			std::string expression = source.substr(expressionStart, semicolon - expressionStart);
			while (!expression.empty() && std::isspace((unsigned char)expression.front())) expression.erase(expression.begin());
			while (!expression.empty() && std::isspace((unsigned char)expression.back())) expression.pop_back();
			if (expression.empty()) {
				searchPosition = semicolon + 1;
				continue;
			}
			std::string widenedExpression = patch.baseType + "4((" + expression + ")";
			for (uint32_t component = patch.width; component < 4; ++component) {
				widenedExpression += ", " + mslOutputComponentConstant(patch.baseType, component == 3);
			}
			widenedExpression += ")";
			source.replace(expressionStart, semicolon - expressionStart, " " + widenedExpression);
			searchPosition = expressionStart + widenedExpression.size() + 1;
			wholeStoreFound = true;
		}

		std::string defaultValue = patch.baseType + "4(";
		for (uint32_t component = 0; component < 4; ++component) {
			if (component != 0) defaultValue += ", ";
			defaultValue += mslOutputComponentConstant(patch.baseType, component == 3);
		}
		defaultValue += ")";
		initializers.push_back("\n    out." + patch.fieldName + " = " + defaultValue + ";");
		++widened;
		notes += "fragment output '" + patch.fieldName + "' at location " +
			std::to_string(patch.location) + " widened from " + expectedType + " to " +
			patch.baseType + "4; whole-vector stores=" + (wholeStoreFound ? "rewritten" : "none") +
			", partial stores retain GL defaults\n";
	}

	if (widened != 0) {
		std::string initializerBlock;
		for (const std::string &initializer : initializers) initializerBlock += initializer;
		const size_t finalOutputInitPosition = source.find(outputInit);
		if (finalOutputInitPosition != std::string::npos) {
			source.insert(finalOutputInitPosition + outputInit.size(), initializerBlock);
		}
	}
	return widened;
}

static std::unordered_map<std::string, uint32_t> collectStorageBlockBindings(const std::string &source);

// GL_BUFFER_DATA_SIZE for an SSBO is the minimum storage needed by the block.
// For a final runtime-sized array, include one element's std430 stride; applications
// can use TOP_LEVEL_ARRAY_STRIDE to size larger ranges. SPIRV-Cross provides the
// effective member offsets, sizes and strides through this API.
static bool storageBlockRequiredSize(spirv_cross::CompilerMSL &compiler,
	const spirv_cross::SPIRType &storageType, uint32_t &requiredSize) {
	size_t requiredBytes = 0;
	try {
		for (uint32_t memberIndex = 0; memberIndex < storageType.member_types.size(); ++memberIndex) {
			const spirv_cross::SPIRType &memberType = compiler.get_type(storageType.member_types[memberIndex]);
			const size_t memberOffset = compiler.type_struct_member_offset(storageType, memberIndex);
			size_t memberSize = 0;
			if (!memberType.array.empty() && memberType.array.back() == 0) {
				// GL_BUFFER_DATA_SIZE for an unsized tail array is the minimum block
				// size needed for one element. This also handles runtime arrays of structs,
				// whose element extent is represented by the std430 array stride.
				memberSize = compiler.type_struct_member_array_stride(storageType, memberIndex);
				if (memberSize == 0) return false;
			} else {
				memberSize = compiler.get_declared_struct_member_size(storageType, memberIndex);
			}
			if (memberOffset > std::numeric_limits<size_t>::max() - memberSize) return false;
			requiredBytes = std::max(requiredBytes, memberOffset + memberSize);
		}
	} catch (const std::exception &) {
		// Never accept an SSBO range using a partial layout: doing so could expose
		// an undersized MTLBuffer to generated device-pointer accesses.
		return false;
	}
	if (requiredBytes > (size_t)UINT32_MAX) return false;
	requiredSize = (uint32_t)requiredBytes;
	return true;
}

// SPV_EXT_mesh_shader uses Storage Class TaskPayloadWorkgroupEXT (value 5402).
// SPIRV-Cross emits the [[payload]] parameter but does not expose it through the
// generic ShaderResources list, so reflect its pointer type from the SPIR-V module.
static uint32_t findTaskPayloadStructTypeId(const std::vector<unsigned int> &spirv, std::string &error) {
	static constexpr uint32_t kOpTypePointer = 32u;
	static constexpr uint32_t kOpVariable = 59u;
	static constexpr uint32_t kTaskPayloadWorkgroupStorageClass = 5402u;
	if (spirv.size() < 5) {
		error = "SPIR-V module is shorter than its five-word header";
		return 0;
	}
	std::unordered_map<uint32_t, uint32_t> taskPayloadPointerTypes;
	uint32_t payloadTypeId = 0;
	for (size_t wordOffset = 5; wordOffset < spirv.size();) {
		const uint32_t instruction = spirv[wordOffset];
		const uint32_t wordCount = instruction >> 16;
		const uint32_t opcode = instruction & 0xffffu;
		if (wordCount == 0 || wordCount > spirv.size() - wordOffset) {
			error = "SPIR-V instruction stream has an invalid word count";
			return 0;
		}
		if (opcode == kOpTypePointer && wordCount >= 4 &&
			spirv[wordOffset + 2] == kTaskPayloadWorkgroupStorageClass) {
			taskPayloadPointerTypes.emplace(spirv[wordOffset + 1], spirv[wordOffset + 3]);
		} else if (opcode == kOpVariable && wordCount >= 4 &&
			spirv[wordOffset + 3] == kTaskPayloadWorkgroupStorageClass) {
			auto pointerType = taskPayloadPointerTypes.find(spirv[wordOffset + 1]);
			if (pointerType == taskPayloadPointerTypes.end()) {
				error = "task payload variable references an unknown pointer type";
				return 0;
			}
			if (payloadTypeId != 0) {
				error = "more than one task payload variable is associated with this entry point";
				return 0;
			}
			payloadTypeId = pointerType->second;
		}
		wordOffset += wordCount;
	}
	return payloadTypeId;
}

// The vertex stage is compiled once. A function constant supplies the render-to-texture
// Y-flip variant at function-specialization time, so no runtime branch is left in the shader.
bool compileStage(std::vector<unsigned int> spirv, spv::ExecutionModel model, int stage,
	const std::unordered_set<std::string> &halfVaryingNames, bool fixFragmentFragCoordY,
	const std::unordered_map<std::string, StageVaryingInfo> &vertexOutputLocations,
	bool alignFragmentInputs,
	const std::vector<std::pair<std::string, uint32_t>> &explicitFragmentOutputLayouts,
	const std::unordered_map<std::string, uint32_t> &fragDataBindings,
	const std::unordered_map<std::string, uint32_t> &fragDataBindingIndices,
	const std::unordered_map<std::string, uint32_t> &storageBlockBindings,
	TranslatedProgram &out, TranslationLookup &lookup) {
	try {
		std::string taskPayloadReflectionError;
		const uint32_t taskPayloadTypeId = (stage == TS || stage == MS)
			? findTaskPayloadStructTypeId(spirv, taskPayloadReflectionError) : 0u;
		if (!taskPayloadReflectionError.empty()) {
			out.log += std::string(stageLabel(stage)) + " payload reflection failed: " + taskPayloadReflectionError + "\n";
			return false;
		}
		spirv_cross::CompilerMSL msl(std::move(spirv));
		if (taskPayloadTypeId != 0) {
			const spirv_cross::SPIRType &payloadType = msl.get_type(taskPayloadTypeId);
			if (payloadType.basetype != spirv_cross::SPIRType::Struct) {
				out.log += "taskPayloadSharedEXT must use a structure type in the Metal backend\n";
				return false;
			}
			const size_t payloadBytes = msl.get_declared_struct_size(payloadType);
			if (payloadBytes == 0 || payloadBytes > 16384u - 15u) {
				out.log += "task payload is empty or exceeds Metal's 16-KiB object-to-mesh payload limit\n";
				return false;
			}
			const uint32_t alignedPayloadBytes = (uint32_t)((payloadBytes + 15u) & ~(size_t)15u);
			if (stage == TS) {
				out.task_payload_size = alignedPayloadBytes;
			} else if (out.task_payload_size == 0 || alignedPayloadBytes != out.task_payload_size) {
				out.log += "task and mesh stages must declare matching taskPayloadSharedEXT structures\n";
				return false;
			}
		} else if (stage == MS && out.task_payload_size != 0) {
			out.log += "task stage declares taskPayloadSharedEXT but the mesh stage does not\n";
			return false;
		}

		spirv_cross::CompilerMSL::Options options;
		options.platform = spirv_cross::CompilerMSL::Options::iOS;
		int major = 0, minor = 0;
		metalLanguageVersion(major, minor);
		options.set_msl_version(major, minor);
		options.buffer_size_buffer_index = GL4METAL_BUFFER_SIZE_BUFFER_INDEX;
		msl.set_msl_options(options);

		spirv_cross::CompilerGLSL::Options common = msl.get_common_options();
		common.vertex.fixup_clipspace = true; // GL clip space z is [-w, w], Metal's is [0, w]
		common.vertex.flip_vert_y = false;
		msl.set_common_options(common);

		// Only varyings explicitly marked RelaxedPrecision in BOTH stages are
		// lowered to half. Uniform blocks, positions, depth, and unqualified desktop
		// GLSL values retain their original 32-bit representation and std140 layout.
		if (!halfVaryingNames.empty()) {
			msl.set_variable_type_remap_callback([&halfVaryingNames](
				const spirv_cross::SPIRType &type, const std::string &name, std::string &replacementType) {
				bool isRelaxedVarying = halfVaryingNames.find(name) != halfVaryingNames.end();
				if (!isRelaxedVarying && name.compare(0, 13, "gl4metal_msl_") == 0) {
					const std::string renamedSuffix = name.substr(13);
					for (const std::string &originalName : halfVaryingNames) {
						if (renamedSuffix.compare(0, originalName.size(), originalName) == 0 &&
							renamedSuffix.size() > originalName.size() && renamedSuffix[originalName.size()] == '_') {
							isRelaxedVarying = true;
							break;
						}
					}
				}
				if (!isRelaxedVarying || type.basetype != spirv_cross::SPIRType::Float || type.columns != 1 ||
					type.vecsize < 2 || type.vecsize > 4) return;
				replacementType = type.vecsize == 2 ? "half2" : (type.vecsize == 3 ? "half3" : "half4");
			});
		}

		// Reflect only resources statically accessed by this entry point. Iris injects
		// shared sampler declarations into both stages, even when a stage does not use
		// them. Reflecting every declaration marks those inactive samplers as present,
		// which causes needless Metal bindings and can trigger false feedback-loop skips.
		auto activeVariables = msl.get_active_interface_variables();
		spirv_cross::ShaderResources resources = msl.get_shader_resources(activeVariables);

		// Push constants have no equivalent in the OpenGL API and are not reflected
		// by GL4Metal's glUniform* / UBO state. Do not silently emit an unbound MSL
		// buffer if a source still selects a Vulkan-only push-constant branch.
		if ((stage == VS || stage == FS) && !resources.push_constant_buffers.empty()) {
			out.log += std::string(stage == VS ? "vertex" : "fragment") +
				" shader contains a Vulkan push-constant block; OpenGL shaders must expose these values as uniforms/UBOs\n";
			return false;
		}
		// Task/mesh image-unit, atomic-counter, subpass-input and explicit push-constant
		// resources are not currently represented by the GL4Metal stage binder.
		// Fail at link time instead of emitting MSL with unbound resource arguments.
		if ((stage == TS || stage == MS) &&
			(!resources.storage_images.empty() || !resources.atomic_counters.empty() ||
			 !resources.subpass_inputs.empty() || !resources.push_constant_buffers.empty())) {
			out.log += std::string(stageLabel(stage)) +
				" stage uses a storage image, atomic counter, subpass input, or push constant not supported by the Metal mesh binder\n";
			return false;
		}

		if (stage == FS && !assignFragmentOutputLocations(msl, resources,
			explicitFragmentOutputLayouts, fragDataBindings, fragDataBindingIndices, out.log)) return false;

		// Uniform buffers and sampled images share SPIR-V's (set, binding) key
		// space even though Metal places them in different resource namespaces.
		// OpenGL sampler uniforms may carry the same default binding, so uniquify
		// all resources participating in the explicit SPIRV-Cross remap table.
		std::unordered_map<uint32_t, uint32_t> originalStorageBindings;
		originalStorageBindings.reserve(resources.storage_buffers.size());
		for (const spirv_cross::Resource &resource : resources.storage_buffers) {
			const std::string blockName = msl.get_name(resource.base_type_id);
			auto sourceBinding = storageBlockBindings.find(blockName);
			const uint32_t bindingPoint = sourceBinding != storageBlockBindings.end()
				? sourceBinding->second
				: (msl.has_decoration(resource.id, spv::DecorationBinding)
					? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u);
			originalStorageBindings.emplace(resource.id, bindingPoint);
		}
		std::unordered_map<uint32_t, uint32_t> originalUniformBindings;
		originalUniformBindings.reserve(resources.uniform_buffers.size());
		for (const spirv_cross::Resource &resource : resources.uniform_buffers) {
			const uint32_t bindingPoint = msl.has_decoration(resource.id, spv::DecorationBinding)
				? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u;
			originalUniformBindings.emplace(resource.id, bindingPoint);
		}

		std::vector<const spirv_cross::Resource *> mappedResources;
		mappedResources.reserve(resources.storage_buffers.size() + resources.uniform_buffers.size() + resources.sampled_images.size());
		for (const spirv_cross::Resource &resource : resources.storage_buffers) mappedResources.push_back(&resource);
		for (const spirv_cross::Resource &resource : resources.uniform_buffers) mappedResources.push_back(&resource);
		for (const spirv_cross::Resource &resource : resources.sampled_images) mappedResources.push_back(&resource);
		if (!makeMslResourceBindingKeysUnique(msl, mappedResources, stageLabel(stage), out.log)) return false;

		if (stage == FS && alignFragmentInputs && !vertexOutputLocations.empty()) {
			size_t alignedCount = 0;
			std::string interfaceError;
			if (!alignFragmentInputsToVertexOutputs(msl, resources, vertexOutputLocations, interfaceError, alignedCount)) {
				out.log += "stage interface: " + interfaceError + "\n";
				return false;
			}
			if (alignedCount != 0) {
				out.log += "stage interface: aligned " + std::to_string(alignedCount) +
					" fragment varying location(s) to vertex outputs by name\n";
			}
		}
		msl.set_enabled_interface_variables(std::move(activeVariables));

		// Vertex attribute streams occupy vertex buffer slots 0...15. Fragment slot 15
		// is reserved for the gl_FragCoord coordinate fixup. SSBOs and named UBOs share
		// the remaining per-stage Metal buffer namespace, while GL binding points remain
		// an independent namespace. Allocate SSBOs first, then UBOs, densely per stage.
		uint32_t nextStageBufferSlot = stage == VS ? 16u : 0u;
		auto allocateStageBufferSlot = [&]() -> uint32_t {
			if (stage == FS && nextStageBufferSlot == GL4METAL_FRAGCOORD_BUFFER_INDEX) ++nextStageBufferSlot;
			if (nextStageBufferSlot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX) return UINT32_MAX;
			return nextStageBufferSlot++;
		};
		for (const spirv_cross::Resource &resource : resources.storage_buffers) {
			const uint32_t metalSlot = allocateStageBufferSlot();
			if (metalSlot == UINT32_MAX) {
				out.log += std::string(stageLabel(stage)) +
					" stage exhausts Metal buffer slots while mapping shader storage blocks\n";
				return false;
			}
			const std::string blockName = msl.get_name(resource.base_type_id).empty()
				? resource.name : msl.get_name(resource.base_type_id);
			auto originalBinding = originalStorageBindings.find(resource.id);
			const uint32_t glBindingPoint = originalBinding == originalStorageBindings.end() ? 0u : originalBinding->second;
			if (glBindingPoint >= GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS) {
				out.log += "shader storage block '" + blockName + "' uses binding point " +
					std::to_string(glBindingPoint) + ", exceeding GL4Metal's SSBO binding-point limit\n";
				return false;
			}

			spirv_cross::MSLResourceBinding binding;
			binding.stage = model;
			binding.desc_set = msl.has_decoration(resource.id, spv::DecorationDescriptorSet)
				? msl.get_decoration(resource.id, spv::DecorationDescriptorSet) : 0u;
			binding.binding = msl.has_decoration(resource.id, spv::DecorationBinding)
				? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u;
			binding.msl_buffer = metalSlot;
			msl.add_msl_resource_binding(binding);

			TranslatedStorageBuffer *reflected = nullptr;
			auto found = lookup.storage_buffer_indices.find(blockName);
			if (found == lookup.storage_buffer_indices.end()) {
				const size_t storageIndex = out.storage_buffers.size();
				out.storage_buffers.emplace_back();
				out.storage_buffers.back().name = blockName;
				lookup.storage_buffer_indices.emplace(blockName, storageIndex);
				reflected = &out.storage_buffers.back();
			} else {
				reflected = &out.storage_buffers[found->second];
				if (reflected->binding != glBindingPoint) {
					out.log += "shader storage block '" + blockName + "' has inconsistent binding points between stages\n";
					return false;
				}
			}
			reflected->binding = glBindingPoint;
			reflected->stage[stage].present = true;
			reflected->stage[stage].slot = metalSlot;

			const spirv_cross::SPIRType &storageType = msl.get_type(resource.base_type_id);
			uint32_t requiredSize = 0;
			if (!storageBlockRequiredSize(msl, storageType, requiredSize)) {
				out.log += "could not compute a safe fixed-size prefix for shader storage block '" + blockName + "'\n";
				return false;
			}
			reflected->required_size = std::max(reflected->required_size, requiredSize);
			for (uint32_t memberIndex = 0; memberIndex < storageType.member_types.size(); ++memberIndex) {
				const spirv_cross::SPIRType &memberType = msl.get_type(storageType.member_types[memberIndex]);
				if (!memberType.array.empty() && memberType.array.back() == 0) reflected->runtime_sized = true;
				if (memberType.basetype == spirv_cross::SPIRType::Struct) {
					out.log += "SSBO member '" + msl.get_member_name(resource.base_type_id, memberIndex) +
						"' is a nested struct; nested GL_BUFFER_VARIABLE reflection is not supported\n";
					continue;
				}
				const std::string memberPrefix = resource.name.empty() ? blockName : resource.name;
				const std::string memberName = memberPrefix + "." + msl.get_member_name(resource.base_type_id, memberIndex);
				auto memberFound = std::find_if(reflected->members.begin(), reflected->members.end(),
					[&memberName](const TranslatedUniform &candidate) { return candidate.name == memberName; });
				TranslatedUniform *member = nullptr;
				if (memberFound == reflected->members.end()) {
					reflected->members.emplace_back();
					reflected->members.back().name = memberName;
					member = &reflected->members.back();
				} else {
					member = &*memberFound;
				}
				member->kind = kindOf(memberType.basetype);
				member->vecsize = (int)memberType.vecsize;
				member->columns = (int)memberType.columns;
				member->array_size = (!memberType.array.empty() && !memberType.array_size_literal.empty() &&
					!memberType.array_size_literal[0] && memberType.array.back() == 0) ? 0 : arraySizeOf(memberType);
				TranslatedUniform::Stage &memberStage = member->stage[stage];
				memberStage.present = true;
				memberStage.offset = msl.type_struct_member_offset(storageType, memberIndex);
				memberStage.array_stride = memberType.array.empty() ? 0 : msl.type_struct_member_array_stride(storageType, memberIndex);
				memberStage.matrix_stride = memberType.columns > 1 ? msl.type_struct_member_matrix_stride(storageType, memberIndex) : 0;
				memberStage.row_major = msl.has_member_decoration(resource.base_type_id, memberIndex, spv::DecorationRowMajor);
			}
			reflected->active_variable_count = (uint32_t)reflected->members.size();
		}

		uint32_t nextUniformBlockBufferSlot = nextStageBufferSlot;
		auto allocateUniformBlockBufferSlot = [&]() -> uint32_t {
			if (stage == FS && nextUniformBlockBufferSlot == GL4METAL_FRAGCOORD_BUFFER_INDEX)
				++nextUniformBlockBufferSlot;
			if (nextUniformBlockBufferSlot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX) return UINT32_MAX;
			return nextUniformBlockBufferSlot++;
		};
		for (const spirv_cross::Resource &r : resources.uniform_buffers) {
			const spirv_cross::SPIRType &type = msl.get_type(r.base_type_id);
			bool isDefault = msl.get_name(r.base_type_id) == "gl_DefaultUniformBlock" || r.name == "gl_DefaultUniformBlock";
			const uint32_t remappedBinding = msl.get_decoration(r.id, spv::DecorationBinding);
			auto originalBinding = originalUniformBindings.find(r.id);
			const uint32_t glBindingPoint = originalBinding == originalUniformBindings.end() ? 0u : originalBinding->second;

			spirv_cross::MSLResourceBinding b;
			b.stage = model;
			b.desc_set = msl.get_decoration(r.id, spv::DecorationDescriptorSet);
			b.binding = remappedBinding;
			if (isDefault) {
				b.msl_buffer = GL4METAL_UNIFORM_BUFFER_INDEX;
			} else {
				b.msl_buffer = allocateUniformBlockBufferSlot();
				if (b.msl_buffer == UINT32_MAX) {
					out.log += "shader stage exhausts Metal buffer slots while mapping uniform blocks and SSBOs\n";
					return false;
				}
			}
			msl.add_msl_resource_binding(b);

			if (!isDefault) {
				std::string blockName = msl.get_name(r.base_type_id);
				if (blockName.empty()) {
					blockName = r.name;
				}
				TranslatedBlock *block = nullptr;
				auto blockFound = lookup.block_indices.find(blockName);
				if (blockFound == lookup.block_indices.end()) {
					const size_t blockIndex = out.blocks.size();
					out.blocks.emplace_back();
					out.blocks.back().name = blockName;
					lookup.block_indices.emplace(blockName, blockIndex);
					block = &out.blocks.back();
				} else {
					block = &out.blocks[blockFound->second];
				}
				size_t blockSize = msl.get_declared_struct_size(type);
				// GL_UNIFORM_BLOCK_DATA_SIZE includes the std140 structure's tail padding.
				// Keep that spec-visible size for glGetActiveUniformBlockiv, but also
				// retain the last-member extent. Some Minecraft 1.21.11 UBO writers bind
				// ranges ending exactly at the final field (140/40/12 bytes) rather than
				// including the trailing std140 padding (144/48/16). Metal binds the
				// backing MTLBuffer at an offset, so allowing that padding-only shortfall
				// is safe as long as the complete member extent remains in the allocation.
				const uint32_t memberExtent = (uint32_t)blockSize;
				const uint32_t std140Size = (uint32_t)((blockSize + 15) & ~(size_t)15);
				block->binding = glBindingPoint;
				block->size = std::max(block->size, std140Size);
				block->required_size = std::max(block->required_size, memberExtent);
				block->stage[stage].present = true;
				block->stage[stage].slot = b.msl_buffer;

				// Reflect active members of named blocks for the GL 3.3 introspection API.
				const std::string memberPrefix = r.name.empty() ? blockName : r.name;
				for (uint32_t memberIndex = 0; memberIndex < type.member_types.size(); ++memberIndex) {
					const spirv_cross::SPIRType &memberType = msl.get_type(type.member_types[memberIndex]);
					const std::string memberLeaf = msl.get_member_name(r.base_type_id, memberIndex);
					if (memberType.basetype == spirv_cross::SPIRType::Struct) {
						out.log += "uniform-block member '" + memberLeaf + "' is a nested struct; nested member reflection is not supported\n";
						continue;
					}
					const std::string memberName = memberPrefix + "." + memberLeaf;
					auto memberFound = lookup.block_member_indices.find(memberName);
					TranslatedUniform *member = nullptr;
					if (memberFound == lookup.block_member_indices.end()) {
						const size_t blockIndex = (size_t)(block - out.blocks.data());
						const size_t memberIndex = block->members.size();
						block->members.emplace_back();
						block->members.back().name = memberName;
						lookup.block_member_indices.emplace(memberName, std::make_pair(blockIndex, memberIndex));
						member = &block->members.back();
					} else {
						member = &out.blocks[memberFound->second.first].members[memberFound->second.second];
					}
					member->kind = kindOf(memberType.basetype);
					member->vecsize = (int)memberType.vecsize;
					member->columns = (int)memberType.columns;
					member->array_size = arraySizeOf(memberType);
					TranslatedUniform::Stage &memberStage = member->stage[stage];
					memberStage.present = true;
					memberStage.offset = msl.type_struct_member_offset(type, memberIndex);
					memberStage.array_stride = memberType.array.empty() ? 0 : msl.type_struct_member_array_stride(type, memberIndex);
					memberStage.matrix_stride = memberType.columns > 1 ? msl.type_struct_member_matrix_stride(type, memberIndex) : 0;
					memberStage.row_major = msl.has_member_decoration(r.base_type_id, memberIndex, spv::DecorationRowMajor);
				}
				continue;
			}

			size_t size = msl.get_declared_struct_size(type);
			out.block_size[stage] = (uint32_t)((size + 15) & ~(size_t)15);

			// Reflection has to happen before compile(): compile() may rename members that clash with MSL keywords.
			for (uint32_t i = 0; i < type.member_types.size(); i++) {
				const spirv_cross::SPIRType &member = msl.get_type(type.member_types[i]);
				std::string name = msl.get_member_name(r.base_type_id, i);
				if (member.basetype == spirv_cross::SPIRType::Struct) {
					out.log += "uniform '" + name + "' is a struct, not supported\n";
					continue;
				}
				TranslatedUniform &u = findOrAdd(out, name, lookup);
				u.kind = kindOf(member.basetype);
				u.vecsize = (int)member.vecsize;
				u.columns = (int)member.columns;
				u.array_size = arraySizeOf(member);

				TranslatedUniform::Stage &st = u.stage[stage];
				st.present = true;
				st.offset = msl.type_struct_member_offset(type, i);
				st.array_stride = member.array.empty() ? 0 : msl.type_struct_member_array_stride(type, i);
				st.matrix_stride = member.columns > 1 ? msl.type_struct_member_matrix_stride(type, i) : 0;
				st.row_major = msl.has_member_decoration(r.base_type_id, i, spv::DecorationRowMajor);
			}
		}

		// Combined image samplers use one dense, stage-local texture/sampler slot.
		// The GL texture unit is only a lookup key into bound_textures; it is not a
		// Metal binding index. Keep the per-stage Metal slot budget at 16.
		std::vector<std::pair<uint32_t, const spirv_cross::Resource *>> samplers;
		for (const spirv_cross::Resource &r : resources.sampled_images) {
			samplers.emplace_back(msl.get_decoration(r.id, spv::DecorationBinding), &r);
		}
		std::sort(samplers.begin(), samplers.end(),
				  [](const std::pair<uint32_t, const spirv_cross::Resource *> &a,
					 const std::pair<uint32_t, const spirv_cross::Resource *> &b) { return a.first < b.first; });

		uint32_t slot = 0;
		for (const auto &entry : samplers) {
			const spirv_cross::Resource &r = *entry.second;
			int count = arraySizeOf(msl.get_type(r.type_id));
			if (count <= 0) {
				out.log += "sampler '" + r.name + "' has an invalid array size\n";
				return false;
			}

			spirv_cross::MSLResourceBinding b;
			b.stage = model;
			b.desc_set = msl.get_decoration(r.id, spv::DecorationDescriptorSet);
			b.binding = entry.first;
			b.msl_texture = slot;
			b.msl_sampler = slot;
			b.count = (uint32_t)count;
			msl.add_msl_resource_binding(b);

			TranslatedUniform &u = findOrAdd(out, r.name, lookup);
			u.kind = TranslatedUniform::Sampler;
			const spirv_cross::SPIRType &samplerType = msl.get_type(r.type_id);
			if (samplerType.image.ms) {
				out.log += "multisample sampler '" + r.name + "' is not supported by the current iOS Metal sampler binding path\n";
				return false;
			}
			if (samplerType.image.dim == spv::Dim1D) {
				u.dim = TranslatedUniform::Dim1D;
			} else if (samplerType.image.dim == spv::DimCube) {
				u.dim = TranslatedUniform::DimCube;
			} else if (samplerType.image.dim == spv::Dim3D) {
				u.dim = TranslatedUniform::Dim3D;
			} else if (samplerType.image.arrayed) {
				u.dim = TranslatedUniform::Dim2DArray;
			} else {
				u.dim = TranslatedUniform::Dim2D;
			}
			u.vecsize = 1;
			u.columns = 1;
			u.array_size = count;
			u.stage[stage].present = true;
			u.stage[stage].slot = slot;
			slot += (uint32_t)count;
		}
		const uint32_t stageTextureLimit = stage == VS
			? GL4METAL_MAX_VERTEX_TEXTURE_UNITS : GL4METAL_MAX_FRAGMENT_TEXTURE_UNITS;
		if (slot > stageTextureLimit) {
			out.log += "shader stage exceeds its Metal texture/sampler slot limit (" +
			std::to_string(stageTextureLimit) + ")\n";
			return false;
		}

		if (stage == VS) {
			for (const spirv_cross::Resource &r : resources.stage_inputs) {
				if (r.name.compare(0, 3, "gl_") == 0) continue;
				TranslatedAttrib a;
				a.name = r.name;
				a.vecsize = (int)msl.get_type(r.type_id).vecsize;
				const spirv_cross::SPIRType::BaseType base = msl.get_type(r.type_id).basetype;
				a.is_integer = base == spirv_cross::SPIRType::Int || base == spirv_cross::SPIRType::UInt;
				a.is_unsigned = base == spirv_cross::SPIRType::UInt;
				a.location = msl.get_decoration(r.id, spv::DecorationLocation);
				out.attribs.push_back(a);
			}
		} else if (stage == FS) {
			for (const spirv_cross::Resource &r : resources.stage_outputs) {
				if (msl.has_decoration(r.id, spv::DecorationBuiltIn) ||
					!msl.has_decoration(r.id, spv::DecorationLocation)) continue;
				const std::string outputName = interfaceResourceName(msl, r);
				if (outputName.empty()) continue;
				out.frag_outputs.emplace_back(outputName, msl.get_decoration(r.id, spv::DecorationLocation));
				const uint32_t outputIndex = msl.has_decoration(r.id, spv::DecorationIndex)
					? msl.get_decoration(r.id, spv::DecorationIndex) : 0u;
				out.frag_output_indices.emplace_back(outputName, outputIndex);
			}
		}

		sanitizeMslIdentifiers(msl, resources, stageLabel(stage), out.log);
		std::string compiledMsl = msl.compile();
		out.needs_buffer_size_buffer[stage] = msl.needs_buffer_size_buffer();
		if (stage == FS) {
			std::string outputNotes;
			const size_t widenedOutputs = widenMslFragmentColorOutputs(compiledMsl, msl, resources, outputNotes);
			if (widenedOutputs != 0) {
				out.log += "fragment output compatibility: widened " + std::to_string(widenedOutputs) +
					" sub-vec4 output(s) for Metal RGBA attachments\n" + outputNotes;
			}
		}
		const size_t clampedReads = clampMslTexture2DReadCoordinates(compiledMsl);
		if (clampedReads != 0) {
			out.log += std::to_string(clampedReads) + " out-of-range-safe texture2d.read coordinate guard(s) added to " +
				stageLabel(stage) + " MSL stage\n";
		}
		if (stage == FS && fixFragmentFragCoordY) {
			std::string fixupError;
			if (addFragmentFragCoordYFixup(compiledMsl, fixupError)) {
				out.uses_gl_frag_coord = true;
				out.log += "desktop GL gl_FragCoord Y conversion enabled for the fragment stage\n";
			} else {
				out.log += "gl_FragCoord Y conversion not injected: " + fixupError + "\n";
			}
		}
		if (stage == VS) {
			std::string specializationError;
			if (!addVertexFlipFunctionConstant(compiledMsl, specializationError)) {
				out.log += "vertex Y-flip specialization: " + specializationError + "\n";
				return false;
			}
		}
		if (stage == TS) {
			const bool mslHasPayload = compiledMsl.find("[[payload]]") != std::string::npos;
			if (mslHasPayload != (taskPayloadTypeId != 0)) {
				out.log += "task payload reflection does not match the generated MSL payload parameter\n";
				return false;
			}
		}
		if (stage == TS || stage == MS) {
			out.workgroup_size[stage][0] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 0);
			out.workgroup_size[stage][1] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 1);
			out.workgroup_size[stage][2] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 2);
			if (!out.workgroup_size[stage][0] || !out.workgroup_size[stage][1] || !out.workgroup_size[stage][2]) {
				out.log += std::string(stageLabel(stage)) + " shader has an invalid local workgroup size\n";
				return false;
			}
		}
		out.msl[stage] = std::move(compiledMsl);
		return true;
	} catch (const std::exception &e) {
		out.log += std::string(stageLabel(stage)) + " stage, SPIRV-Cross: " + e.what() + "\n";
		return false;
	}
}

struct ComputeSourceBindings {
	std::unordered_map<std::string, uint32_t> uniformBlocks;
	std::unordered_map<std::string, uint32_t> storageBlocks;
	std::unordered_map<std::string, uint32_t> storageImages;
};

static bool parseLayoutBinding(const std::string &layout, uint32_t &bindingValue) {
	static const std::regex bindingPattern(R"(\bbinding\s*=\s*([0-9]+))");
	std::smatch match;
	if (!std::regex_search(layout, match, bindingPattern)) return false;
	try {
		bindingValue = (uint32_t)std::stoul(match[1].str());
		return true;
	} catch (...) {
		return false;
	}
}

static std::unordered_map<std::string, uint32_t> collectStorageBlockBindings(const std::string &source) {
	std::unordered_map<std::string, uint32_t> result;
	const std::string masked = maskShaderComments(source);
	static const std::regex storageBlockPattern(
		R"(layout\s*\(([^)]*)\)\s*(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*buffer\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{)");
	for (std::sregex_iterator it(masked.begin(), masked.end(), storageBlockPattern), end; it != end; ++it) {
		uint32_t bindingValue = 0;
		if (parseLayoutBinding((*it)[1].str(), bindingValue)) result[(*it)[2].str()] = bindingValue;
	}
	return result;
}

static ComputeSourceBindings collectComputeSourceBindings(const std::string &source) {
	ComputeSourceBindings result;
	const std::string masked = maskShaderComments(source);
	static const std::regex uniformBlockPattern(
		R"(layout\s*\(([^)]*)\)\s*uniform\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{)");
	static const std::regex storageBlockPattern(
		R"(layout\s*\(([^)]*)\)\s*(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*buffer\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{)");
	static const std::regex storageImagePattern(
		R"(layout\s*\(([^)]*)\)\s*(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*uniform\s+(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*[iu]?image[A-Za-z0-9_]*\s+([A-Za-z_][A-Za-z0-9_]*))");
	for (std::sregex_iterator it(masked.begin(), masked.end(), uniformBlockPattern), end; it != end; ++it) {
		uint32_t bindingValue = 0;
		if (parseLayoutBinding((*it)[1].str(), bindingValue)) result.uniformBlocks[(*it)[2].str()] = bindingValue;
	}
	for (std::sregex_iterator it(masked.begin(), masked.end(), storageBlockPattern), end; it != end; ++it) {
		uint32_t bindingValue = 0;
		if (parseLayoutBinding((*it)[1].str(), bindingValue)) result.storageBlocks[(*it)[2].str()] = bindingValue;
	}
	for (std::sregex_iterator it(masked.begin(), masked.end(), storageImagePattern), end; it != end; ++it) {
		uint32_t bindingValue = 0;
		if (parseLayoutBinding((*it)[1].str(), bindingValue)) result.storageImages[(*it)[2].str()] = bindingValue;
	}
	return result;
}

static uint32_t glImageFormatForSpirv(spv::ImageFormat format) {
	switch (format) {
		case spv::ImageFormatRgba32f: return GL_RGBA32F;
		case spv::ImageFormatRgba16f: return GL_RGBA16F;
		case spv::ImageFormatR32f: return GL_R32F;
		case spv::ImageFormatRgba8: return GL_RGBA8;
		case spv::ImageFormatRgba8Snorm: return GL_RGBA8_SNORM;
		case spv::ImageFormatRgba16: return GL_RGBA16;
		case spv::ImageFormatRg16: return GL_RG16;
		case spv::ImageFormatRg8: return GL_RG8;
		case spv::ImageFormatR16: return GL_R16;
		case spv::ImageFormatR8: return GL_R8;
		case spv::ImageFormatRgba16Snorm: return GL_RGBA16_SNORM;
		case spv::ImageFormatRg16Snorm: return GL_RG16_SNORM;
		case spv::ImageFormatRg8Snorm: return GL_RG8_SNORM;
		case spv::ImageFormatR16Snorm: return GL_R16_SNORM;
		case spv::ImageFormatR8Snorm: return GL_R8_SNORM;
		case spv::ImageFormatRgba32i: return GL_RGBA32I;
		case spv::ImageFormatRgba16i: return GL_RGBA16I;
		case spv::ImageFormatRgba8i: return GL_RGBA8I;
		case spv::ImageFormatR32i: return GL_R32I;
		case spv::ImageFormatRgba32ui: return GL_RGBA32UI;
		case spv::ImageFormatRgba16ui: return GL_RGBA16UI;
		case spv::ImageFormatRgba8ui: return GL_RGBA8UI;
		case spv::ImageFormatR32ui: return GL_R32UI;
		case spv::ImageFormatR11fG11fB10f: return GL_R11F_G11F_B10F;
		case spv::ImageFormatRgb10A2: return GL_RGB10_A2;
		case spv::ImageFormatRg32f: return GL_RG32F;
		case spv::ImageFormatRg16f: return GL_RG16F;
		case spv::ImageFormatR16f: return GL_R16F;
		case spv::ImageFormatRg32i: return GL_RG32I;
		case spv::ImageFormatRg16i: return GL_RG16I;
		case spv::ImageFormatRg8i: return GL_RG8I;
		case spv::ImageFormatR16i: return GL_R16I;
		case spv::ImageFormatR8i: return GL_R8I;
		case spv::ImageFormatRg32ui: return GL_RG32UI;
		case spv::ImageFormatRg16ui: return GL_RG16UI;
		case spv::ImageFormatRg8ui: return GL_RG8UI;
		case spv::ImageFormatR16ui: return GL_R16UI;
		case spv::ImageFormatR8ui: return GL_R8UI;
		default: return 0;
	}
}

static bool compileComputeStage(std::vector<unsigned int> spirv, TranslatedProgram &out, TranslationLookup &lookup,
	const ComputeSourceBindings &sourceBindings) {
	try {
		spirv_cross::CompilerMSL msl(std::move(spirv));
		spirv_cross::CompilerMSL::Options options;
		options.platform = spirv_cross::CompilerMSL::Options::iOS;
		int major = 0, minor = 0;
		metalLanguageVersion(major, minor);
		options.set_msl_version(major, minor);
		options.buffer_size_buffer_index = GL4METAL_BUFFER_SIZE_BUFFER_INDEX;
		msl.set_msl_options(options);

		auto activeVariables = msl.get_active_interface_variables();
		spirv_cross::ShaderResources resources = msl.get_shader_resources(activeVariables);
		if (!resources.push_constant_buffers.empty()) {
			out.log += "compute shader contains a Vulkan push-constant block; OpenGL shaders must expose these values as uniforms/UBOs\n";
			return false;
		}

		// Preserve the original GL SSBO binding before uniquifying SPIR-V resource
		// keys for SPIRV-Cross. The source-text parser is only an optimization for
		// literal layout(binding=N); macro-expanded bindings must come from SPIR-V.
		std::unordered_map<uint32_t, uint32_t> originalStorageBindings;
		originalStorageBindings.reserve(resources.storage_buffers.size());
		for (const spirv_cross::Resource &resource : resources.storage_buffers) {
			const uint32_t bindingPoint = msl.has_decoration(resource.id, spv::DecorationBinding)
				? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u;
			originalStorageBindings.emplace(resource.id, bindingPoint);
		}
		std::unordered_map<uint32_t, uint32_t> originalUniformBindings;
		originalUniformBindings.reserve(resources.uniform_buffers.size());
		for (const spirv_cross::Resource &resource : resources.uniform_buffers) {
			const uint32_t bindingPoint = msl.has_decoration(resource.id, spv::DecorationBinding)
				? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u;
			originalUniformBindings.emplace(resource.id, bindingPoint);
		}

		// All resource classes below are entered into SPIRV-Cross's explicit MSL
		// remap table. Avoid duplicate (set, binding) keys across buffer and
		// texture resources before assigning their independent Metal namespace slots.
		std::vector<const spirv_cross::Resource *> mappedResources;
		mappedResources.reserve(resources.storage_buffers.size() + resources.uniform_buffers.size() +
			resources.sampled_images.size() + resources.storage_images.size());
		for (const spirv_cross::Resource &resource : resources.storage_buffers) mappedResources.push_back(&resource);
		for (const spirv_cross::Resource &resource : resources.uniform_buffers) mappedResources.push_back(&resource);
		for (const spirv_cross::Resource &resource : resources.sampled_images) mappedResources.push_back(&resource);
		for (const spirv_cross::Resource &resource : resources.storage_images) mappedResources.push_back(&resource);
		if (!makeMslResourceBindingKeysUnique(msl, mappedResources, "compute", out.log)) return false;

		msl.set_enabled_interface_variables(std::move(activeVariables));

		// In Metal, buffer, texture and sampler namespaces are separate. Keep SSBOs
		// in slots 0...15, named UBOs in 16...28, the SPIRV-Cross OpArrayLength
		// size table in slot 29, and GL's loose uniforms in slot 30.
		std::vector<std::pair<uint32_t, const spirv_cross::Resource *>> storageBuffers;
		storageBuffers.reserve(resources.storage_buffers.size());
		for (const spirv_cross::Resource &resource : resources.storage_buffers) {
			auto originalBinding = originalStorageBindings.find(resource.id);
			storageBuffers.emplace_back(originalBinding == originalStorageBindings.end() ? 0u : originalBinding->second,
				&resource);
		}
		std::sort(storageBuffers.begin(), storageBuffers.end(), [](const auto &a, const auto &b) {
			return a.first < b.first;
		});
		if (storageBuffers.size() > 16) {
			out.log += "compute shader uses more than 16 active storage buffers; Metal buffer slots 0...15 are exhausted\n";
			return false;
		}
		for (uint32_t slot = 0; slot < storageBuffers.size(); ++slot) {
			const auto &resource = *storageBuffers[slot].second;
			const std::string blockTypeName = msl.get_name(resource.base_type_id);
			auto originalBinding = originalStorageBindings.find(resource.id);
			const uint32_t glBindingPoint = originalBinding == originalStorageBindings.end() ? 0u : originalBinding->second;
			if (glBindingPoint >= GL4METAL_MAX_SHADER_STORAGE_BUFFER_BINDINGS) {
				out.log += "compute storage-buffer binding exceeds GL4Metal's 16 SSBO binding points\n";
				return false;
			}
			spirv_cross::MSLResourceBinding binding;
			binding.stage = spv::ExecutionModelGLCompute;
			binding.desc_set = msl.has_decoration(resource.id, spv::DecorationDescriptorSet)
				? msl.get_decoration(resource.id, spv::DecorationDescriptorSet) : 0u;
			// Use the post-uniquification internal key for SPIRV-Cross's MSL remap,
			// while keeping the original GL binding point in reflected state above.
			binding.binding = msl.has_decoration(resource.id, spv::DecorationBinding)
				? msl.get_decoration(resource.id, spv::DecorationBinding) : 0u;
			binding.msl_buffer = slot;
			msl.add_msl_resource_binding(binding);

			TranslatedStorageBuffer reflected;
			reflected.name = blockTypeName.empty() ? resource.name : blockTypeName;
			reflected.binding = glBindingPoint;
			reflected.slot = slot;
			reflected.stage[2].present = true;
			reflected.stage[2].slot = slot;
			const spirv_cross::SPIRType &storageType = msl.get_type(resource.base_type_id);
			if (!storageBlockRequiredSize(msl, storageType, reflected.required_size)) {
				out.log += "could not compute a safe fixed-size prefix for compute shader storage block '" + reflected.name + "'\n";
				return false;
			}
			for (uint32_t memberIndex = 0; memberIndex < storageType.member_types.size(); ++memberIndex) {
				const spirv_cross::SPIRType &memberType = msl.get_type(storageType.member_types[memberIndex]);
				if (!memberType.array.empty() && memberType.array.back() == 0) reflected.runtime_sized = true;
				if (memberType.basetype == spirv_cross::SPIRType::Struct) {
					out.log += "compute SSBO member '" + msl.get_member_name(resource.base_type_id, memberIndex) +
						"' is a nested struct; nested GL_BUFFER_VARIABLE reflection is not supported\n";
					continue;
				}
				TranslatedUniform member;
				const std::string memberPrefix = resource.name.empty() ? reflected.name : resource.name;
				member.name = memberPrefix + "." + msl.get_member_name(resource.base_type_id, memberIndex);
				member.kind = kindOf(memberType.basetype);
				member.vecsize = (int)memberType.vecsize;
				member.columns = (int)memberType.columns;
				member.array_size = (!memberType.array.empty() && !memberType.array_size_literal.empty() &&
					!memberType.array_size_literal[0] && memberType.array.back() == 0) ? 0 : arraySizeOf(memberType);
				member.stage[2].present = true;
				member.stage[2].offset = msl.type_struct_member_offset(storageType, memberIndex);
				member.stage[2].array_stride = memberType.array.empty() ? 0 : msl.type_struct_member_array_stride(storageType, memberIndex);
				member.stage[2].matrix_stride = memberType.columns > 1 ? msl.type_struct_member_matrix_stride(storageType, memberIndex) : 0;
				member.stage[2].row_major = msl.has_member_decoration(resource.base_type_id, memberIndex, spv::DecorationRowMajor);
				reflected.members.push_back(std::move(member));
			}
			reflected.active_variable_count = (uint32_t)reflected.members.size();
			out.storage_buffers.push_back(std::move(reflected));
		}

		uint32_t nextUniformBufferSlot = 16;
		for (const spirv_cross::Resource &resource : resources.uniform_buffers) {
			const spirv_cross::SPIRType &type = msl.get_type(resource.base_type_id);
			const bool isDefault = msl.get_name(resource.base_type_id) == "gl_DefaultUniformBlock" ||
				resource.name == "gl_DefaultUniformBlock";
			const uint32_t remappedBinding = msl.get_decoration(resource.id, spv::DecorationBinding);
			auto originalBinding = originalUniformBindings.find(resource.id);
			const uint32_t glBindingPoint = originalBinding == originalUniformBindings.end() ? 0u : originalBinding->second;
			spirv_cross::MSLResourceBinding binding;
			binding.stage = spv::ExecutionModelGLCompute;
			binding.desc_set = msl.get_decoration(resource.id, spv::DecorationDescriptorSet);
			binding.binding = remappedBinding;
			if (isDefault) {
				binding.msl_buffer = GL4METAL_UNIFORM_BUFFER_INDEX;
			} else {
				if (nextUniformBufferSlot >= GL4METAL_BUFFER_SIZE_BUFFER_INDEX) {
					out.log += "compute shader uses more than 13 active uniform blocks; Metal buffer slots are exhausted\n";
					return false;
				}
				binding.msl_buffer = nextUniformBufferSlot++;
			}
			msl.add_msl_resource_binding(binding);

			if (!isDefault) {
				std::string blockName = msl.get_name(resource.base_type_id);
				if (blockName.empty()) blockName = resource.name;
				auto blockFound = lookup.block_indices.find(blockName);
				size_t blockIndex = 0;
				if (blockFound == lookup.block_indices.end()) {
					blockIndex = out.blocks.size();
					out.blocks.emplace_back();
					out.blocks.back().name = blockName;
					lookup.block_indices.emplace(blockName, blockIndex);
				} else {
					blockIndex = blockFound->second;
				}
				TranslatedBlock &block = out.blocks[blockIndex];
				const size_t blockSize = msl.get_declared_struct_size(type);
				block.binding = glBindingPoint;
				block.size = std::max(block.size, (uint32_t)((blockSize + 15) & ~(size_t)15));
				block.required_size = std::max(block.required_size, (uint32_t)blockSize);
				block.stage[2].present = true;
				block.stage[2].slot = binding.msl_buffer;

				const std::string memberPrefix = resource.name.empty() ? blockName : resource.name;
				for (uint32_t memberIndex = 0; memberIndex < type.member_types.size(); ++memberIndex) {
					const spirv_cross::SPIRType &memberType = msl.get_type(type.member_types[memberIndex]);
					if (memberType.basetype == spirv_cross::SPIRType::Struct) {
						out.log += "compute uniform-block member is a nested struct; nested reflection is not supported\n";
						continue;
					}
					const std::string memberName = memberPrefix + "." + msl.get_member_name(resource.base_type_id, memberIndex);
					TranslatedUniform *member = nullptr;
					auto memberFound = lookup.block_member_indices.find(memberName);
					if (memberFound == lookup.block_member_indices.end()) {
						const size_t memberPosition = block.members.size();
						block.members.emplace_back();
						block.members.back().name = memberName;
						lookup.block_member_indices.emplace(memberName, std::make_pair(blockIndex, memberPosition));
						member = &block.members.back();
					} else {
						member = &out.blocks[memberFound->second.first].members[memberFound->second.second];
					}
					member->kind = kindOf(memberType.basetype);
					member->vecsize = (int)memberType.vecsize;
					member->columns = (int)memberType.columns;
					member->array_size = arraySizeOf(memberType);
					TranslatedUniform::Stage &memberStage = member->stage[2];
					memberStage.present = true;
					memberStage.offset = msl.type_struct_member_offset(type, memberIndex);
					memberStage.array_stride = memberType.array.empty() ? 0 : msl.type_struct_member_array_stride(type, memberIndex);
					memberStage.matrix_stride = memberType.columns > 1 ? msl.type_struct_member_matrix_stride(type, memberIndex) : 0;
					memberStage.row_major = msl.has_member_decoration(resource.base_type_id, memberIndex, spv::DecorationRowMajor);
				}
				continue;
			}

			const size_t blockSize = msl.get_declared_struct_size(type);
			out.block_size[2] = (uint32_t)((blockSize + 15) & ~(size_t)15);
			for (uint32_t memberIndex = 0; memberIndex < type.member_types.size(); ++memberIndex) {
				const spirv_cross::SPIRType &memberType = msl.get_type(type.member_types[memberIndex]);
				if (memberType.basetype == spirv_cross::SPIRType::Struct) {
					out.log += "compute default uniform contains an unsupported nested struct\n";
					continue;
				}
				const std::string uniformName = msl.get_member_name(resource.base_type_id, memberIndex);
				TranslatedUniform &uniform = findOrAdd(out, uniformName, lookup);
				uniform.kind = kindOf(memberType.basetype);
				uniform.vecsize = (int)memberType.vecsize;
				uniform.columns = (int)memberType.columns;
				uniform.array_size = arraySizeOf(memberType);
				TranslatedUniform::Stage &stage = uniform.stage[2];
				stage.present = true;
				stage.offset = msl.type_struct_member_offset(type, memberIndex);
				stage.array_stride = memberType.array.empty() ? 0 : msl.type_struct_member_array_stride(type, memberIndex);
				stage.matrix_stride = memberType.columns > 1 ? msl.type_struct_member_matrix_stride(type, memberIndex) : 0;
				stage.row_major = msl.has_member_decoration(resource.base_type_id, memberIndex, spv::DecorationRowMajor);
			}
		}

		std::vector<std::pair<uint32_t, const spirv_cross::Resource *>> sampledImages;
		sampledImages.reserve(resources.sampled_images.size());
		for (const spirv_cross::Resource &resource : resources.sampled_images) {
			sampledImages.emplace_back(msl.get_decoration(resource.id, spv::DecorationBinding), &resource);
		}
		std::sort(sampledImages.begin(), sampledImages.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
		uint32_t nextTextureSlot = 0;
		for (const auto &entry : sampledImages) {
			const spirv_cross::Resource &resource = *entry.second;
			const int count = arraySizeOf(msl.get_type(resource.type_id));
			spirv_cross::MSLResourceBinding binding;
			binding.stage = spv::ExecutionModelGLCompute;
			binding.desc_set = msl.get_decoration(resource.id, spv::DecorationDescriptorSet);
			binding.binding = entry.first;
			binding.msl_texture = nextTextureSlot;
			binding.msl_sampler = nextTextureSlot;
			binding.count = (uint32_t)count; // SPIRV-Cross reserves all array elements in Metal
			msl.add_msl_resource_binding(binding);

			TranslatedUniform &uniform = findOrAdd(out, resource.name, lookup);
			uniform.kind = TranslatedUniform::Sampler;
			const spirv_cross::SPIRType &samplerType = msl.get_type(resource.type_id);
			if (samplerType.image.ms) {
				out.log += "compute multisample sampler '" + resource.name + "' is not supported by the current iOS Metal sampler binding path\n";
				return false;
			}
			if (samplerType.image.dim == spv::DimBuffer) uniform.dim = TranslatedUniform::DimBuffer;
			else if (samplerType.image.dim == spv::Dim1D) uniform.dim = TranslatedUniform::Dim1D;
			else if (samplerType.image.dim == spv::DimCube) uniform.dim = TranslatedUniform::DimCube;
			else if (samplerType.image.dim == spv::Dim3D) uniform.dim = TranslatedUniform::Dim3D;
			else if (samplerType.image.arrayed) uniform.dim = TranslatedUniform::Dim2DArray;
			else uniform.dim = TranslatedUniform::Dim2D;
			uniform.vecsize = 1;
			uniform.columns = 1;
			uniform.array_size = count;
			uniform.stage[2].present = true;
			uniform.stage[2].slot = nextTextureSlot;
			nextTextureSlot += (uint32_t)count;
			if (nextTextureSlot > GL4METAL_MAX_COMPUTE_TEXTURE_UNITS) {
				out.log += "compute shader exceeds the 16 Metal sampler-state slots\n";
				return false;
			}
		}

		for (const spirv_cross::Resource &resource : resources.storage_images) {
			const spirv_cross::SPIRType &imageType = msl.get_type(resource.type_id);
			// Metal texture2d_array supports read/write storage access. GL storage
			// starts with ShaderRead; glBindImageTexture promotes the backing texture
			// to ShaderWrite only when the bound image access can modify its contents.
			const bool is2D = imageType.image.dim == spv::Dim2D && !imageType.image.arrayed;
			const bool isArray = imageType.image.dim == spv::Dim2D && imageType.image.arrayed;
			const bool is3D = imageType.image.dim == spv::Dim3D && !imageType.image.arrayed;
			if ((!is2D && !isArray && !is3D) || imageType.image.ms) {
				out.log += "compute storage image '" + resource.name +
				"' has unsupported dimension (supported: image2D, image2DArray and image3D; no cube or multisample images)\n";
				return false;
			}
			const uint32_t resourceCount = (uint32_t)arraySizeOf(imageType);
			const uint32_t spirvBinding = msl.get_decoration(resource.id, spv::DecorationBinding);
			auto sourceBinding = sourceBindings.storageImages.find(resource.name);
			const uint32_t bindingPoint = sourceBinding == sourceBindings.storageImages.end() ? 0 : sourceBinding->second;
			if (resourceCount == 0 || resourceCount > GL4METAL_MAX_IMAGE_UNITS) {
				out.log += "compute storage image array has an invalid element count\n";
				return false;
			}
			if (bindingPoint >= GL4METAL_MAX_IMAGE_UNITS || resourceCount > GL4METAL_MAX_IMAGE_UNITS - bindingPoint) {
				out.log += "compute storage-image binding range exceeds GL4Metal's 32 image units\n";
				return false;
			}
			if (resourceCount > 32u - nextTextureSlot) {
				out.log += "compute shader exceeds the 32 Metal texture binding slots\n";
				return false;
			}
			spirv_cross::MSLResourceBinding binding;
			binding.stage = spv::ExecutionModelGLCompute;
			binding.desc_set = msl.get_decoration(resource.id, spv::DecorationDescriptorSet);
			binding.binding = spirvBinding;
			binding.msl_texture = nextTextureSlot;
			binding.count = resourceCount;
			msl.add_msl_resource_binding(binding);

			for (uint32_t element = 0; element < resourceCount; ++element) {
				TranslatedImage image;
				image.name = resourceCount > 1 ? resource.name + "[" + std::to_string(element) + "]" : resource.name;
				image.binding = bindingPoint + element;
				image.slot = nextTextureSlot + element;
				image.format = glImageFormatForSpirv(imageType.image.format);
				image.is_3d = is3D;
				image.is_array = isArray;
				image.read_only = msl.has_decoration(resource.id, spv::DecorationNonWritable);
				image.write_only = msl.has_decoration(resource.id, spv::DecorationNonReadable);
				out.storage_images.push_back(std::move(image));
			}
			nextTextureSlot += resourceCount;
		}

		out.workgroup_size[CS][0] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 0);
		out.workgroup_size[CS][1] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 1);
		out.workgroup_size[CS][2] = msl.get_execution_mode_argument(spv::ExecutionModeLocalSize, 2);
		if (!out.workgroup_size[CS][0] || !out.workgroup_size[CS][1] || !out.workgroup_size[CS][2]) {
			out.log += "compute shader has an invalid local workgroup size\n";
			return false;
		}

		sanitizeMslIdentifiers(msl, resources, "compute", out.log);
		out.msl[2] = msl.compile();
		out.needs_buffer_size_buffer[2] = msl.needs_buffer_size_buffer();
		return true;
	} catch (const std::exception &e) {
		out.log += std::string("compute stage, SPIRV-Cross: ") + e.what() + "\n";
		return false;
	}
}

} // namespace

// This type intentionally stays opaque in shadertranslator.h. TShader retains its
// parsed intermediate so glCompileShader performs the real GLSL stage compile and
// the first glLinkProgram performs cross-stage linking and SPIR-V/MSL generation.
// Source strings outlive TShader because glslang stores the pointers passed to setStrings().
struct CompiledShaderStage {
	uint32_t gl_type = 0;
	std::string original_source;
	std::string translated_source;
	std::unique_ptr<glslang::TShader> shader;
	bool consumed_by_link = false;
};

static bool shaderLanguageForGLType(uint32_t shaderType, EShLanguage &language, int &defaultVersion) {
	switch (shaderType) {
		case GL_VERTEX_SHADER: language = EShLangVertex; defaultVersion = 410; return true;
		case GL_FRAGMENT_SHADER: language = EShLangFragment; defaultVersion = 410; return true;
		case GL_COMPUTE_SHADER: language = EShLangCompute; defaultVersion = 430; return true;
		case GL_TASK_SHADER_EXT: language = EShLangTask; defaultVersion = 460; return true;
		case GL_MESH_SHADER_EXT: language = EShLangMesh; defaultVersion = 460; return true;
		default: return false;
	}
}

static std::string shaderDiagnosticText(glslang::TShader &shader) {
	std::string result;
	const char *info = shader.getInfoLog();
	const char *debug = shader.getInfoDebugLog();
	if (info && info[0]) result += info;
	if (debug && debug[0]) {
		if (!result.empty() && result.back() != '\n') result += '\n';
		result += debug;
	}
	return result;
}

static bool parseGlslangStage(EShLanguage language, int defaultVersion, const std::string &translatedSource,
	std::unique_ptr<glslang::TShader> &shaderOut, std::string &diagnostics) {
	shaderOut = std::make_unique<glslang::TShader>(language);
	const char *sourcePointer = translatedSource.c_str();
	setupShader(*shaderOut, language, &sourcePointer);
	const EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
	const TBuiltInResource resources = makeGL4MetalShaderResources();
	const bool parsed = shaderOut->parse(&resources, defaultVersion, false, messages);
	diagnostics = shaderDiagnosticText(*shaderOut);
	if (!parsed && diagnostics.empty()) diagnostics = "glslang rejected the shader source without a diagnostic\n";
	return parsed;
}

struct LinkShaderStage {
	std::string sourceStorage;
	std::unique_ptr<glslang::TShader> temporaryShader;
	glslang::TShader *shader = nullptr;
};

// glslang documents that one TShader instance cannot be linked into multiple
// TProgram objects. Reuse the parsed stage for its first link; on a later link
// (including relinking the same GL program) build a fresh stage from validated source.
static bool acquireShaderForLink(CompiledShaderStage &compiledStage, LinkShaderStage &linkStage,
	std::string &diagnostics) {
	if (!compiledStage.shader) {
		diagnostics = "compiled GLSL stage has no glslang intermediate\n";
		return false;
	}
	if (!compiledStage.consumed_by_link) {
		compiledStage.consumed_by_link = true;
		linkStage.shader = compiledStage.shader.get();
		return true;
	}
	EShLanguage language = EShLangVertex;
	int defaultVersion = 410;
	if (!shaderLanguageForGLType(compiledStage.gl_type, language, defaultVersion)) {
		diagnostics = "compiled GLSL stage has an invalid GL shader type\n";
		return false;
	}
	linkStage.sourceStorage = compiledStage.translated_source;
	if (!parseGlslangStage(language, defaultVersion, linkStage.sourceStorage,
		linkStage.temporaryShader, diagnostics)) return false;
	linkStage.shader = linkStage.temporaryShader.get();
	return linkStage.shader != nullptr;
}

void collectCompiledStageExplicitVertexAttributeLocations(
	const std::shared_ptr<CompiledShaderStage> &stage,
	const std::vector<TranslatedAttrib> &attributes, std::vector<bool> &explicitLocations) {
	explicitLocations.assign(attributes.size(), false);
	if (!stage || stage->gl_type != GL_VERTEX_SHADER || attributes.empty()) return;
	const std::string maskedSource = maskShaderComments(stage->translated_source);
	// The numeric value can be a macro or constant expression. SPIRV-Cross already
	// reports its resolved Location, so only detect whether the declaration supplied
	// a location qualifier and match that declaration to its reflected input name.
	static const std::regex declarationPattern(
		R"(layout\s*\(([^;]*)\)\s*((?:(?:centroid|sample|patch|invariant|precise|flat|smooth|noperspective|highp|mediump|lowp)\s+)*in\s+[^;{}]*;))",
		std::regex::ECMAScript);
	static const std::regex locationPattern(R"(\blocation\s*=)", std::regex::ECMAScript);
	for (std::sregex_iterator declarationIt(maskedSource.begin(), maskedSource.end(), declarationPattern), end;
		 declarationIt != end; ++declarationIt) {
		const std::string layoutQualifiers = (*declarationIt)[1].str();
		if (!std::regex_search(layoutQualifiers, locationPattern)) continue;
		const std::string declaration = (*declarationIt)[2].str();
		for (size_t attribIndex = 0; attribIndex < attributes.size(); ++attribIndex) {
			if (!explicitLocations[attribIndex] &&
				containsIdentifierToken(declaration, attributes[attribIndex].name)) {
				explicitLocations[attribIndex] = true;
			}
		}
	}
}

std::shared_ptr<CompiledShaderStage> compileShaderStage(uint32_t shaderType,
	const std::string &source, std::string &infoLog) {
	std::lock_guard<std::mutex> lock(glslangMutex());
	infoLog.clear();
	try {
		EShLanguage language = EShLangVertex;
		int defaultVersion = 410;
		if (!shaderLanguageForGLType(shaderType, language, defaultVersion)) {
			infoLog = "unsupported shader stage type\n";
			return nullptr;
		}
		if (!initGlslang()) {
			infoLog = "glslang initialization failed\n";
			return nullptr;
		}
		if (source.empty()) {
			infoLog = "shader source is empty\n";
			return nullptr;
		}

		auto compiledStage = std::make_shared<CompiledShaderStage>();
		compiledStage->gl_type = shaderType;
		compiledStage->original_source = source;
		compiledStage->translated_source = patchVersion(source, defaultVersion);
		if (!parseGlslangStage(language, defaultVersion, compiledStage->translated_source,
			compiledStage->shader, infoLog)) {
			compiledStage->shader.reset();
			return nullptr;
		}
		return compiledStage;
	} catch (const std::exception &exception) {
		infoLog = std::string("shader compilation raised an exception: ") + exception.what() + "\n";
		return nullptr;
	} catch (...) {
		infoLog = "shader compilation raised an unknown exception\n";
		return nullptr;
	}
}

bool compactMetalThreadgroupFloat3Arrays(std::string &mslSource, std::size_t maxThreadgroupBytes, std::string &notes, bool force) {
	if (maxThreadgroupBytes == 0 || mslSource.empty()) return false;

	// SPIRV-Cross represents GLSL shared vec3 arrays as nested spvUnsafeArray
	// wrappers. MSL float3 has a 16-byte array stride; packed_float3 is 12 bytes.
	// Workgroup storage is private to one threadgroup, so changing only this
	// storage representation does not alter an externally visible buffer ABI.
	static const std::regex declarationPattern(
		R"(threadgroup\s+spvUnsafeArray\s*<\s*spvUnsafeArray\s*<\s*float3\s*,\s*([0-9]+)\s*>\s*,\s*([0-9]+)\s*>\s*([A-Za-z_][A-Za-z0-9_]*)\s*;)" );

	struct Candidate {
		std::string declaration;
		std::string arrayName;
		std::size_t innerCount = 0;
		std::size_t outerCount = 0;
	};
	std::vector<Candidate> candidates;
	for (std::sregex_iterator it(mslSource.begin(), mslSource.end(), declarationPattern), end; it != end; ++it) {
		const std::smatch &match = *it;
		Candidate candidate;
		candidate.declaration = match.str();
		candidate.innerCount = (std::size_t)std::strtoull(match[1].str().c_str(), nullptr, 10);
		candidate.outerCount = (std::size_t)std::strtoull(match[2].str().c_str(), nullptr, 10);
		candidate.arrayName = match[3].str();
		if (candidate.innerCount == 0 || candidate.outerCount == 0 ||
			candidate.innerCount > std::numeric_limits<std::size_t>::max() / candidate.outerCount) continue;
		candidates.push_back(std::move(candidate));
	}
	if (candidates.empty()) return false;

	// Avoid changing storage layout for kernels that already fit. If Metal later
	// reports an aggregate overflow caused by additional declarations, the caller
	// retries with force=true and compacts every eligible float3 array.
	std::size_t estimatedCandidateBytes = 0;
	for (const Candidate &candidate : candidates) {
		const std::size_t elementCount = candidate.innerCount * candidate.outerCount;
		if (elementCount > std::numeric_limits<std::size_t>::max() / 16u ||
			elementCount * 16u > std::numeric_limits<std::size_t>::max() - estimatedCandidateBytes) return false;
		estimatedCandidateBytes += elementCount * 16u;
	}
	if (!force && estimatedCandidateBytes <= maxThreadgroupBytes) return false;

	std::string optimized = mslSource;
	std::size_t originalCandidateBytes = 0;
	std::size_t packedCandidateBytes = 0;
	std::size_t copyCounter = 0;
	std::vector<std::string> optimizedNames;

	for (const Candidate &candidate : candidates) {
		const std::size_t elementCount = candidate.innerCount * candidate.outerCount;
		if (elementCount > std::numeric_limits<std::size_t>::max() / 16u) continue;
		const std::size_t originalBytes = elementCount * 16u;
		const std::size_t packedBytes = elementCount * 12u;
		if (originalBytes > std::numeric_limits<std::size_t>::max() - originalCandidateBytes ||
			packedBytes > std::numeric_limits<std::size_t>::max() - packedCandidateBytes) continue;

		// Only compact arrays whose row values are copied into a normal MSL
		// spvUnsafeArray. Rewrite that aggregate copy to explicit element-wise
		// conversion, avoiding an invalid packed/unpacked aggregate assignment.
		const std::string copyPatternText =
			"spvUnsafeArray\\s*<\\s*float3\\s*,\\s*" + std::to_string(candidate.innerCount) +
			">\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*" + candidate.arrayName +
			R"(\s*\[\s*([^\]]+)\s*\]\s*;)";
		const std::regex copyPattern(copyPatternText);

		// Packed vectors support the same arithmetic as aligned vectors, but make
		// conversions explicit when SPIRV-Cross initializes a normal float3 local
		// directly from one shared-array element.
		const std::regex scalarCopyPattern(
			"(\\bfloat3\\s+[A-Za-z_][A-Za-z0-9_]*\\s*=\\s*)" + candidate.arrayName +
			R"(((?:\s*\[[^\]]+\]){2})\s*;)" );
		optimized = std::regex_replace(optimized, scalarCopyPattern,
			"$1float3(" + candidate.arrayName + "$2);");

		std::vector<std::smatch> copyMatches;
		for (std::sregex_iterator copyIt(optimized.begin(), optimized.end(), copyPattern), copyEnd; copyIt != copyEnd; ++copyIt) {
			copyMatches.push_back(*copyIt);
		}

		// If an aggregate row copy exists, all matching copies are rewritten into
		// element-wise float3 constructors. This keeps the helper-function argument
		// ABI identical to the original unpacked spvUnsafeArray<float3, N> type.
		std::string rewritten;
		if (!copyMatches.empty()) {
			std::size_t cursor = 0;
			for (const std::smatch &copyMatch : copyMatches) {
				const std::size_t matchPosition = (std::size_t)copyMatch.position();
				rewritten.append(optimized, cursor, matchPosition - cursor);
				const std::string localName = copyMatch[1].str();
				const std::string rowExpression = copyMatch[2].str();
				const std::size_t lineStart = optimized.rfind('\n', matchPosition);
				const std::size_t indentStart = lineStart == std::string::npos ? 0 : lineStart + 1;
				const std::string indentation = optimized.substr(indentStart, matchPosition - indentStart);
				std::string loopName;
				do {
					loopName = "gl4metal_threadgroup_copy_index_" + std::to_string(copyCounter++);
				} while (optimized.find(loopName) != std::string::npos || rewritten.find(loopName) != std::string::npos);
				rewritten += "spvUnsafeArray<float3, " + std::to_string(candidate.innerCount) + "> " + localName + ";\n";
				rewritten += indentation + "for (uint " + loopName + " = 0u; " + loopName + " < " +
					std::to_string(candidate.innerCount) + "u; ++" + loopName + ") {\n";
				rewritten += indentation + "    " + localName + "[" + loopName + "] = float3(" + candidate.arrayName +
					"[" + rowExpression + "][" + loopName + "]);\n";
				rewritten += indentation + "}\n";
				cursor = matchPosition + (std::size_t)copyMatch.length();
			}
			rewritten.append(optimized, cursor, std::string::npos);
			optimized.swap(rewritten);
		}

		std::string packedDeclaration = candidate.declaration;
		const std::size_t typePosition = packedDeclaration.find("float3");
		if (typePosition == std::string::npos) continue;
		packedDeclaration.replace(typePosition, 6, "packed_float3");
		const std::size_t declarationPosition = optimized.find(candidate.declaration);
		if (declarationPosition == std::string::npos) continue;
		optimized.replace(declarationPosition, candidate.declaration.size(), packedDeclaration);
		originalCandidateBytes += originalBytes;
		packedCandidateBytes += packedBytes;
		optimizedNames.push_back(candidate.arrayName);
	}

	if (optimizedNames.empty() || packedCandidateBytes >= originalCandidateBytes) return false;
	mslSource.swap(optimized);
	std::size_t savedBytes = originalCandidateBytes - packedCandidateBytes;
	std::ostringstream note;
	note << "packed " << optimizedNames.size() << " threadgroup float3 array(s) (" << originalCandidateBytes
		 << " -> " << packedCandidateBytes << " bytes for these arrays, saved " << savedBytes
		 << "); workgroup size and all barrier locations are unchanged; device limit=" << maxThreadgroupBytes << " bytes";
	if (packedCandidateBytes <= maxThreadgroupBytes) {
		note << "; compacted target arrays now fit within the reported limit (other declarations remain compiler-validated)";
	} else {
		note << "; other threadgroup declarations may still exceed the device limit";
	}
	notes = note.str();
	return true;
}

bool translateProgram(const std::shared_ptr<CompiledShaderStage> &vertexStage,
	const std::shared_ptr<CompiledShaderStage> &fragmentStage, TranslatedProgram &out,
	const std::unordered_map<std::string, uint32_t> &fragDataBindings,
	const std::unordered_map<std::string, uint32_t> &fragDataBindingIndices) {
	std::lock_guard<std::mutex> compilerLock(glslangMutex());
	out = TranslatedProgram();
	if (!initGlslang()) {
		out.log = "glslang initialization failed\n";
		return false;
	}
	if (!vertexStage || !fragmentStage || vertexStage->gl_type != GL_VERTEX_SHADER ||
		fragmentStage->gl_type != GL_FRAGMENT_SHADER) {
		out.log = "graphics program requires one compiled vertex stage and one compiled fragment stage\n";
		return false;
	}
	if (!vertexStage->shader || !fragmentStage->shader) {
		out.log = "an attached shader has no successful glCompileShader result\n";
		return false;
	}

	const std::string &vertexGLSL = vertexStage->original_source;
	const std::string &fragmentGLSL = fragmentStage->original_source;
	const std::string &vsText = vertexStage->translated_source;
	const std::string &fsText = fragmentStage->translated_source;
	const std::vector<std::pair<std::string, uint32_t>> explicitFragmentOutputLayouts =
		collectExplicitFragmentOutputLayouts(fsText);
	const bool fragmentUsesFragCoord = usesFragmentFragCoord(fsText);
	const bool fragmentUsesUpperLeftOrigin = declaresFragCoordOriginUpperLeft(fsText);
	const bool fixFragmentFragCoordY = fragmentUsesFragCoord && !fragmentUsesUpperLeftOrigin;
	out.uses_gl_frag_coord = false;

	// The GLSL parse is performed by glCompileShader. TProgram now does only
	// cross-stage validation/location mapping; no normal first-link GLSL parse is repeated.
	LinkShaderStage vertexLinkStage;
	LinkShaderStage fragmentLinkStage;
	std::string stageDiagnostics;
	if (!acquireShaderForLink(*vertexStage, vertexLinkStage, stageDiagnostics)) {
		out.log += "vertex shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}
	if (!acquireShaderForLink(*fragmentStage, fragmentLinkStage, stageDiagnostics)) {
		out.log += "fragment shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}

	const EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
	glslang::TProgram program;
	program.addShader(vertexLinkStage.shader);
	program.addShader(fragmentLinkStage.shader);
	if (!program.link(messages)) {
		out.log += std::string("link:\n") + program.getInfoLog() + program.getInfoDebugLog();
		return false;
	}
	if (!program.mapIO()) {
		out.log += std::string("mapIO:\n") + program.getInfoLog() + program.getInfoDebugLog();
		return false;
	}

	const EShLanguage languages[2] = { EShLangVertex, EShLangFragment };
	std::vector<unsigned int> spirv[2];
	for (int i = 0; i < 2; i++) {
		glslang::TIntermediate *intermediate = program.getIntermediate(languages[i]);
		if (!intermediate) {
			out.log += "no intermediate representation for a stage\n";
			return false;
		}
		spv::SpvBuildLogger logger;
		glslang::GlslangToSpv(*intermediate, spirv[i], &logger);
		if (spirv[i].empty()) {
			out.log += "SPIR-V generation failed: " + logger.getAllMessages() + "\n";
			return false;
		}
	}

	// mapIO() handles ordinary linked interfaces, but compatibility-generated
	// outputs such as OptiFine's unused outColor0 can still leave the two SPIR-V
	// stages with independent locations. Only repair shaders without explicit
	// location qualifiers; explicit GLSL interfaces must retain their declared ABI.
	const std::string vsInterfaceMasked = maskShaderComments(vsText);
	const std::string fsInterfaceMasked = maskShaderComments(fsText);
	const bool alignFragmentInputs =
		!hasLayoutQualifiedStorage(vsInterfaceMasked, "out") &&
		!hasLayoutQualifiedStorage(fsInterfaceMasked, "in");
	std::unordered_map<std::string, StageVaryingInfo> vertexOutputLocations;
	if (alignFragmentInputs) {
		std::string interfaceError;
		if (!collectVertexOutputLocations(spirv[VS], vertexOutputLocations, interfaceError)) {
			out.log += "stage interface: " + interfaceError + "\n";
			return false;
		}
	}

	// Narrow only inter-stage values that are explicitly RelaxedPrecision in both
	// GLSL stages and whose semantics are normalized coordinates/directions.
	std::unordered_set<std::string> vertexHalfVaryings;
	std::unordered_set<std::string> fragmentHalfVaryings;
	buildHalfVaryingNameSets(spirv[VS], spirv[FS], vertexHalfVaryings, fragmentHalfVaryings);
	if (!vertexHalfVaryings.empty()) {
		out.log += std::to_string(vertexHalfVaryings.size()) + " explicitly relaxed UV/normal varyings lowered to MSL half\n";
	}

	// Keep name-to-index maps for the complete linked program. SPIRV-Cross resource
	// reflection visits both stages; linear vector searches here used to become O(N^2)
	// for shader packs with many UBO members and samplers.
	TranslationLookup lookup;
	lookup.uniform_indices.reserve(64);
	lookup.block_indices.reserve(16);
	lookup.block_member_indices.reserve(128);
	lookup.storage_buffer_indices.reserve(16);

	// Compile each GLSL stage once. The vertex function constant produces normal and
	// texture-flipped variants from one Metal library at program-link time.
	const std::unordered_map<std::string, StageVaryingInfo> noVertexOutputLocations;
	const std::unordered_map<std::string, uint32_t> noFragmentOutputBindings;
	const std::unordered_map<std::string, uint32_t> noFragmentOutputBindingIndices;
	const std::vector<std::pair<std::string, uint32_t>> noExplicitFragmentOutputLayouts;
	const auto vertexStorageBindings = collectStorageBlockBindings(vertexGLSL);
	const auto fragmentStorageBindings = collectStorageBlockBindings(fragmentGLSL);
	if (!compileStage(std::move(spirv[VS]), spv::ExecutionModelVertex, VS, vertexHalfVaryings, false,
		noVertexOutputLocations, false, noExplicitFragmentOutputLayouts, noFragmentOutputBindings,
		noFragmentOutputBindingIndices, vertexStorageBindings, out, lookup) ||
		!compileStage(std::move(spirv[FS]), spv::ExecutionModelFragment, FS, fragmentHalfVaryings,
		fixFragmentFragCoordY, vertexOutputLocations, alignFragmentInputs,
		explicitFragmentOutputLayouts, fragDataBindings, fragDataBindingIndices,
		fragmentStorageBindings, out, lookup)) {
		return false;
	}
	// Resource-level SPIR-V alignment cannot see interface-block members; align the
	// final MSL stage-in/stage-out fields by name as a post-translation link step.
	if (alignFragmentInputs && !alignMslStageVaryingsByFieldName(out.msl[VS], out.msl[FS], out.log))
		return false;
	// Vulkan SPIR-V legalization may represent GLSL bool uniforms as 32-bit uints.
	// Preserve their original desktop-GL type for glGetActiveUniform / GL_UNIFORM_TYPE.
	// Likewise keep the exact samplerBuffer variant for integer/unsigned buffer samplers.
	applySourceUniformTypes(out, vertexGLSL, fragmentGLSL);
	return true;
}




static bool parseMeshOutputLayout(const std::string &source, TranslatedProgram &out, std::string &error) {
	const std::string masked = maskShaderComments(source);
	std::unordered_map<std::string, uint32_t> integerDefines;
	static const std::regex definePattern(
		R"(^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([0-9]+)[uU]?\s*$)",
		std::regex::ECMAScript | std::regex::multiline);
	for (std::sregex_iterator it(masked.begin(), masked.end(), definePattern), end; it != end; ++it) {
		try {
			const unsigned long long value = std::stoull((*it)[2].str());
			if (value <= UINT32_MAX) integerDefines[(*it)[1].str()] = (uint32_t)value;
		} catch (...) {
		}
	}

	auto parseLayoutInteger = [&integerDefines](const std::string &expression, uint32_t &value) -> bool {
		std::string token;
		for (char ch : expression) {
			if (!std::isspace((unsigned char)ch)) token.push_back(ch);
		}
		while (!token.empty() && (token.back() == 'u' || token.back() == 'U')) token.pop_back();
		if (token.empty()) return false;
		if (token.find_first_not_of("0123456789") == std::string::npos) {
			try {
				const unsigned long long parsed = std::stoull(token);
				if (parsed > UINT32_MAX) return false;
				value = (uint32_t)parsed;
				return true;
			} catch (...) { return false; }
		}
		auto define = integerDefines.find(token);
		if (define == integerDefines.end()) return false;
		value = define->second;
		return true;
	};

	static const std::regex layoutPattern(R"(layout\s*\(([^)]*)\)\s*out\s*;)");
	static const std::regex verticesPattern(R"(\bmax_vertices\s*=\s*([^,]+))");
	static const std::regex primitivesPattern(R"(\bmax_primitives\s*=\s*([^,]+))");
	static const std::regex pointsPattern(R"(\bpoints\b)");
	static const std::regex linesPattern(R"(\blines\b)");
	static const std::regex trianglesPattern(R"(\btriangles\b)");
	bool hasVertices = false;
	bool hasPrimitives = false;
	bool hasTopology = false;
	for (std::sregex_iterator it(masked.begin(), masked.end(), layoutPattern), end; it != end; ++it) {
		const std::string qualifiers = (*it)[1].str();
		std::smatch match;
		if (std::regex_search(qualifiers, match, verticesPattern)) {
			uint32_t parsed = 0;
			if (!parseLayoutInteger(match[1].str(), parsed)) {
				error = "mesh max_vertices must resolve to a literal integer or a simple numeric #define";
				return false;
			}
			if (hasVertices && out.mesh_vertices_out != parsed) {
				error = "mesh shader declares conflicting max_vertices layout values";
				return false;
			}
			out.mesh_vertices_out = parsed;
			hasVertices = true;
		}
		if (std::regex_search(qualifiers, match, primitivesPattern)) {
			uint32_t parsed = 0;
			if (!parseLayoutInteger(match[1].str(), parsed)) {
				error = "mesh max_primitives must resolve to a literal integer or a simple numeric #define";
				return false;
			}
			if (hasPrimitives && out.mesh_primitives_out != parsed) {
				error = "mesh shader declares conflicting max_primitives layout values";
				return false;
			}
			out.mesh_primitives_out = parsed;
			hasPrimitives = true;
		}
		// GL_POINTS is zero, so do not use the enum value as a "not found"
		// sentinel. Also reject ambiguous layouts containing more than one
		// primitive topology instead of silently letting the last regex win.
		const bool hasPoints = std::regex_search(qualifiers, pointsPattern);
		const bool hasLines = std::regex_search(qualifiers, linesPattern);
		const bool hasTriangles = std::regex_search(qualifiers, trianglesPattern);
		const unsigned topologyMatches = (unsigned)hasPoints + (unsigned)hasLines + (unsigned)hasTriangles;
		if (topologyMatches > 1) {
			error = "mesh shader output layout declares more than one primitive topology";
			return false;
		}
		if (topologyMatches == 1) {
			const uint32_t topology = hasPoints ? GL_POINTS : (hasLines ? GL_LINES : GL_TRIANGLES);
			if (hasTopology && out.mesh_output_type != topology) {
				error = "mesh shader declares conflicting output primitive topologies";
				return false;
			}
			out.mesh_output_type = topology;
			hasTopology = true;
		}
	}
	if (!hasVertices || !hasPrimitives || !hasTopology || out.mesh_vertices_out == 0 || out.mesh_primitives_out == 0) {
		error = "mesh shader output layout must declare points/lines/triangles, max_vertices and max_primitives";
		return false;
	}
	if (out.mesh_vertices_out > 256 || out.mesh_primitives_out > 256) {
		error = "mesh shader output counts exceed the conservative Metal 3 limits (256 vertices/primitives)";
		return false;
	}
	return true;
}

bool translateMeshProgram(const std::shared_ptr<CompiledShaderStage> &taskStage,
	const std::shared_ptr<CompiledShaderStage> &meshStage,
	const std::shared_ptr<CompiledShaderStage> &fragmentStage, TranslatedProgram &out,
	const std::unordered_map<std::string, uint32_t> &fragDataBindings,
	const std::unordered_map<std::string, uint32_t> &fragDataBindingIndices) {
	std::lock_guard<std::mutex> compilerLock(glslangMutex());
	out = TranslatedProgram();
	if (!gl4metalSupportsMeshShaders()) {
		out.log = "GL_EXT_mesh_shader is unavailable on this Metal device (requires Apple7 mesh shading support)\n";
		return false;
	}
	if (!initGlslang()) {
		out.log = "glslang initialization failed\n";
		return false;
	}
	if (!meshStage || meshStage->gl_type != GL_MESH_SHADER_EXT || !meshStage->shader ||
		(taskStage && (taskStage->gl_type != GL_TASK_SHADER_EXT || !taskStage->shader)) ||
		(fragmentStage && (fragmentStage->gl_type != GL_FRAGMENT_SHADER || !fragmentStage->shader))) {
		out.log = "mesh program requires one compiled mesh stage, optional task stage, and optional fragment stage\n";
		return false;
	}

	LinkShaderStage taskLinkStage;
	LinkShaderStage meshLinkStage;
	LinkShaderStage fragmentLinkStage;
	std::string stageDiagnostics;
	if (taskStage && !acquireShaderForLink(*taskStage, taskLinkStage, stageDiagnostics)) {
		out.log = "task shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}
	if (!acquireShaderForLink(*meshStage, meshLinkStage, stageDiagnostics)) {
		out.log = "mesh shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}
	if (fragmentStage && !acquireShaderForLink(*fragmentStage, fragmentLinkStage, stageDiagnostics)) {
		out.log = "fragment shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}

	const EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
	glslang::TProgram program;
	if (taskStage) program.addShader(taskLinkStage.shader);
	program.addShader(meshLinkStage.shader);
	if (fragmentStage) program.addShader(fragmentLinkStage.shader);
	if (!program.link(messages)) {
		out.log += std::string("mesh program link:\n") + program.getInfoLog() + program.getInfoDebugLog();
		return false;
	}
	if (!program.mapIO()) {
		out.log += std::string("mesh program mapIO:\n") + program.getInfoLog() + program.getInfoDebugLog();
		return false;
	}

	struct StageSpirv {
		int stage;
		EShLanguage language;
		spv::ExecutionModel model;
		std::vector<unsigned int> words;
	};
	std::vector<StageSpirv> stages;
	if (taskStage) stages.push_back({ TS, EShLangTask, spv::ExecutionModelTaskEXT, {} });
	stages.push_back({ MS, EShLangMesh, spv::ExecutionModelMeshEXT, {} });
	if (fragmentStage) stages.push_back({ FS, EShLangFragment, spv::ExecutionModelFragment, {} });
	for (StageSpirv &stage : stages) {
		glslang::TIntermediate *intermediate = program.getIntermediate(stage.language);
		if (!intermediate) {
			out.log += std::string("no intermediate representation for ") + stageLabel(stage.stage) + " stage\n";
			return false;
		}
		spv::SpvBuildLogger logger;
		glslang::GlslangToSpv(*intermediate, stage.words, &logger);
		if (stage.words.empty()) {
			out.log += std::string("SPIR-V generation failed for ") + stageLabel(stage.stage) + ": " + logger.getAllMessages() + "\n";
			return false;
		}
	}

	TranslationLookup lookup;
	lookup.uniform_indices.reserve(64);
	lookup.block_indices.reserve(16);
	lookup.block_member_indices.reserve(128);
	lookup.storage_buffer_indices.reserve(16);
	const std::unordered_map<std::string, StageVaryingInfo> noVaryings;
	const std::vector<std::pair<std::string, uint32_t>> explicitFragmentOutputLayouts = fragmentStage
		? collectExplicitFragmentOutputLayouts(fragmentStage->translated_source)
		: std::vector<std::pair<std::string, uint32_t>>{};
	const bool fragmentUsesFragCoord = fragmentStage && usesFragmentFragCoord(fragmentStage->translated_source);
	const bool fragmentUsesUpperLeftOrigin = fragmentStage && declaresFragCoordOriginUpperLeft(fragmentStage->translated_source);
	const bool fixFragmentFragCoordY = fragmentUsesFragCoord && !fragmentUsesUpperLeftOrigin;
	const std::unordered_map<std::string, uint32_t> noFragmentBindings;
	const std::unordered_map<std::string, uint32_t> noFragmentBindingIndices;
	std::string meshLayoutError;
	if (!parseMeshOutputLayout(meshStage->translated_source, out, meshLayoutError)) {
		out.log += "mesh output layout reflection failed: " + meshLayoutError + "\n";
		return false;
	}
	for (StageSpirv &stage : stages) {
		const std::string *source = stage.stage == TS ? &taskStage->original_source :
			(stage.stage == MS ? &meshStage->original_source : &fragmentStage->original_source);
		const auto storageBindings = collectStorageBlockBindings(*source);
		const bool isFragment = stage.stage == FS;
		if (!compileStage(std::move(stage.words), stage.model, stage.stage, {},
			isFragment && fixFragmentFragCoordY, noVaryings, false,
			isFragment ? explicitFragmentOutputLayouts : std::vector<std::pair<std::string, uint32_t>>{},
			isFragment ? fragDataBindings : noFragmentBindings,
			isFragment ? fragDataBindingIndices : noFragmentBindingIndices,
			storageBindings, out, lookup)) {
			return false;
		}
	}

	// OpenGL's EXT mesh stage has no vertex attribute array. Reject an unexpected
	// stage-input reflection rather than accidentally treating it as a vertex stage.
	if (!out.attribs.empty()) {
		out.log += "mesh shader translation unexpectedly produced vertex attributes\n";
		return false;
	}
	std::string taskAndMeshSource;
	if (taskStage) taskAndMeshSource += taskStage->original_source + "\n";
	taskAndMeshSource += meshStage->original_source;
	applySourceUniformTypes(out, taskAndMeshSource,
		fragmentStage ? fragmentStage->original_source : std::string());
	return true;
}

bool translateComputeProgram(const std::shared_ptr<CompiledShaderStage> &computeStage, TranslatedProgram &out) {
	std::lock_guard<std::mutex> compilerLock(glslangMutex());
	out = TranslatedProgram();
	if (!initGlslang()) {
		out.log = "glslang initialization failed\n";
		return false;
	}
	if (!computeStage || computeStage->gl_type != GL_COMPUTE_SHADER || !computeStage->shader) {
		out.log = "compute program requires one successfully compiled compute shader\n";
		return false;
	}
	const std::string &computeGLSL = computeStage->original_source;
	LinkShaderStage computeLinkStage;
	std::string stageDiagnostics;
	if (!acquireShaderForLink(*computeStage, computeLinkStage, stageDiagnostics)) {
		out.log = "compute shader relink preparation failed:\n" + stageDiagnostics;
		return false;
	}
	const EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
	glslang::TProgram program;
	program.addShader(computeLinkStage.shader);
	if (!program.link(messages)) {
		out.log += std::string("compute link:\n") + program.getInfoLog() + program.getInfoDebugLog();
		return false;
	}
	glslang::TIntermediate *intermediate = program.getIntermediate(EShLangCompute);
	if (!intermediate) {
		out.log += "no intermediate representation for compute stage\n";
		return false;
	}
	std::vector<unsigned int> spirv;
	spv::SpvBuildLogger logger;
	glslang::GlslangToSpv(*intermediate, spirv, &logger);
	if (spirv.empty()) {
		out.log += "compute SPIR-V generation failed: " + logger.getAllMessages() + "\n";
		return false;
	}
	TranslationLookup lookup;
	lookup.uniform_indices.reserve(64);
	lookup.block_indices.reserve(16);
	lookup.block_member_indices.reserve(128);
	const ComputeSourceBindings sourceBindings = collectComputeSourceBindings(computeGLSL);
	if (!compileComputeStage(std::move(spirv), out, lookup, sourceBindings)) return false;
	applySourceUniformTypes(out, computeGLSL, std::string());
	return true;
}
