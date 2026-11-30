"""The port's rewrites of Warp's C++ to Metal Shading Language."""

import pytest

from warp_on_metal import lambdas, loops, port


def test_generic_lambdas_become_hoisted_functors():
    source = "namespace wp {\ninline void f(int a) { auto r = tile_map([](auto x) { return sin(x); }, a); }\n}\n"
    out, stats = lambdas.transform(source)
    assert stats["hoisted"] == 1
    assert "[]" not in out
    assert out.index("struct wp_lambda_0") < out.index("inline void f")
    assert "tile_map(wp_lambda_0(), a)" in out


def test_typed_lambdas_become_local_structs():
    source = "void f() { auto idx = [](int row, int col) { return row * 2 + col; }; idx(1, 2); }\n"
    out, stats = lambdas.transform(source)
    assert stats["local"] == 1
    assert "struct wp_lambda_0 { auto operator()(int row, int col) const" in out
    assert "} idx;" in out


def test_loops_become_structured():
    source = "start_for_3:;\n    if (iter_cmp(var_1) == 0) goto end_for_3;\n    goto start_for_3;\nend_for_3:;\n"
    out = port.structured_loops(source)
    assert "goto" not in out
    assert out.startswith("for (;;) { // for_3")
    assert "break;" in out and "continue;" in out


def test_the_generated_variables_are_initialized():
    source = "    wp::int32 var_5;\n    device wp::float32* var_22;\n    const wp::int32 var_1 = 0;\n    int x;\n"
    out = port.initialized_locals(source)
    assert "wp::int32 var_5{};" in out
    assert "device wp::float32* var_22{};" in out
    assert "const wp::int32 var_1 = 0;" in out  # set where declared
    assert "int x;" in out  # not the generated code's
    assert port.initialized_locals("    return var_5;\n") == "    return var_5;\n"


def test_references_name_their_address_space():
    out = port.address_spaces("inline void f(const vec3& a, vec3& b, float* c) { }")
    assert "const vec3 a" in out  # by value: a thread reference can't bind to an array's element
    assert "vec3 thread& b" in out
    assert "float thread* c" in out


def test_const_values_before_a_mutable_reference_keep_it_a_reference():
    # wp.eig3's jacobiConjugation: s11 is updated, after const ints.
    out = port.address_spaces("inline void f(const int x, const int z, Type& s11, Type& s21, Type* qV) { }")
    assert "const int x, const int z, Type thread& s11, Type thread& s21, Type thread* qV" in out
    # Commas inside template brackets are one parameter's type.
    out = port.address_spaces("inline void g(const mat_t<3, 3, Type>& A, mat_t<3, 3, Type>& Q) { }")
    assert "const mat_t<3, 3, Type> A, mat_t<3, 3, Type> thread& Q" in out


def test_generic_assignments_keep_their_source_a_reference():
    # An owning tile can't be copied: MuJoCo Warp's blocked Cholesky assigns shared tiles.
    out = port.address_spaces("template <typename T> inline void assign(T& dest, const T& src) { dest = src; }")
    assert "const T thread& src" in out


def test_generated_pointers_take_their_target_space():
    source = (
        "kernel void k() {\n"
        "    device wp::vec3* var_1;\n"
        "    device wp::vec3* var_2;\n"
        "    var_1 = wp::address(var_a, var_0);\n"
        "    var_2 = &((var_s).rot);\n"
        "}\n"
    )
    out = port.pointer_spaces(source)
    assert "device wp::vec3* var_1;" in out
    assert "wp::vec3 thread* var_2;" in out


def test_kernels_using_host_objects_are_found():
    cuda = (
        "static CUDA_CALLABLE wp::float32 closest_0(\n    wp::uint64 var_mesh)\n{\n"
        "    var_1 = wp::mesh_query_point(var_mesh, var_p);\n}\n"
        "static CUDA_CALLABLE wp::float32 twice_0(\n    wp::float32 var_x)\n{\n    return wp::mul(2.0, var_x);\n}\n"
        'extern "C" __global__ void uses_mesh_cuda_kernel_forward(\n    wp::uint64 var_mesh)\n{\n'
        "    var_2 = closest_0(var_mesh);\n}\n"
        'extern "C" __global__ void plain_cuda_kernel_forward(\n    wp::float32 var_x)\n{\n'
        "    var_2 = twice_0(var_x);\n}\n"
    )
    assert port.host_object_kernels(cuda) == {"uses_mesh_cuda_kernel_forward": "wp::mesh_query_point"}


def test_atomics_metal_cannot_do_are_found():
    cuda = (
        "static CUDA_CALLABLE wp::int32 insert_0(\n    wp::array_t<wp::uint64> var_keys,\n    wp::uint64 var_key)\n{\n"
        "    var_1 = wp::atomic_cas(var_keys, var_0, var_2, var_key);\n}\n"
        'extern "C" __global__ void hashes_cuda_kernel_forward(\n    wp::array_t<wp::uint64> var_keys)\n{\n'
        "    var_3 = insert_0(var_keys, var_4);\n}\n"
        'extern "C" __global__ void counts_cuda_kernel_forward(\n    wp::array_t<wp::int32> var_counts)\n{\n'
        "    var_5 = wp::atomic_add(var_counts, var_0, var_6);\n}\n"
    )
    assert port.unsupported_atomic_kernels(cuda) == {
        "hashes_cuda_kernel_forward": "wp::atomic_cas on wp::array_t<wp::uint64>"
    }


def test_every_loop_after_the_prelude_is_bounded():
    source = (
        "inline void prelude() { for (;;) {} }\n"
        '#pragma wp_section "builtin.h"\n'
        "inline void f(int n) {\n"
        "    for (int i = 0; i < n; ++i) {}\n"
        "    while (n > 0) { n--; }\n"
        "    do { n++; } while (n < 3);\n"
        "    for (;;) { break; }\n"
        '    const char* s = "for (;;) while (1)";\n'
        "    for (auto x : range) {}\n"
        "}\n"
    )
    out, bounded, unguarded = loops.guard(source, tag=5)
    assert out.startswith("inline void prelude() { for (;;) {} }")  # the port's own
    base = 5 << loops.ID_BITS
    assert [loop.id - base for loop in bounded] == [0, 1, 2, 3]
    assert {loop.section for loop in bounded} == {"builtin.h"}
    assert f"for (int i = 0, _wp_loop_0 = 0; (i < n) && wp_loop(_wp_loop_0, {base}u); ++i)" in out
    assert f"for (int _wp_loop_1 = 0; (n > 0) && wp_loop(_wp_loop_1, {base + 1}u);)" in out
    assert (
        f"for (int _wp_loop_2 = 0, _wp_first_2 = 1; (_wp_first_2 || (n < 3)) && wp_loop(_wp_loop_2, {base + 2}u); "
        "_wp_first_2 = 0) { n++; }\n"
    ) in out
    assert f"for (int _wp_loop_3 = 0; (true) && wp_loop(_wp_loop_3, {base + 3}u); )" in out
    assert '"for (;;) while (1)"' in out and "for (auto x : range)" in out
    assert unguarded == []


def test_loops_of_any_init_are_bounded():
    source = (
        '#pragma wp_section "m"\n'
        "void f(int i, float x) {\n"
        "    for (i = 0; i < 3; ++i) {}\n"
        "    for (float y = x; y < 1; y += x) { x = y; }\n"
        "    for (float y = x; y < 1; y += x) x = y;\n"
        "    constexpr int g() { for (int k = 0; k < 2; ++k) {} return 1; }\n"
        "    if constexpr (true) { for (uint32 k = 0; k < 2; ++k) {} }\n"
        "}\n"
    )
    out, bounded, unguarded = loops.guard(source)
    assert "for (int _wp_loop_0 = ((i = 0), 0); (i < 3) && wp_loop(_wp_loop_0, 0u); ++i) {}" in out
    assert "{ int _wp_loop_1 = 0; for (float y = x; (y < 1) && wp_loop(_wp_loop_1, 1u); y += x) { x = y; }}" in out
    assert "for (uint32 k = 0, _wp_loop_2 = 0; (k < 2) && wp_loop(_wp_loop_2, 2u); ++k)" in out
    assert len(bounded) == 3
    # Without braces, its end isn't known; in a constexpr function, it can't call wp_loop.
    assert unguarded == ["for (float y = x; y < 1; y += x)", "constexpr: for (int k = 0; k < 2; ++k)"]


def test_a_do_without_braces_fails():
    with pytest.raises(ValueError, match="without braces"):
        loops.guard('#pragma wp_section "m"\nvoid f(int n) { do n++; while (n < 3); }\n')


def test_only_a_kernels_continue_returns():
    # A kernel's `continue;` is its grid-stride loop's (one thread runs one index here: a return); a function's, as a
    # native snippet's C loop, is that loop's own.
    source = """static CUDA_CALLABLE float sum_0(float* x, int n)
{
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) { if (x[i] < 0.0f) continue; acc += x[i]; }
    return acc;
}
kernel void k_cuda_kernel_forward(device const k_args& _args [[buffer(0)]], uint _tid [[thread_position_in_grid]])
{
    if (_tid > 3) { continue; }
}
"""
    out = port.kernel_returns(source)
    assert "if (x[i] < 0.0f) continue;" in out
    assert "if (_tid > 3) { return; }" in out
