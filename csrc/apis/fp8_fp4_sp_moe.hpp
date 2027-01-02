#pragma once

#include <torch/csrc/autograd/python_variable.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <pybind11/stl.h>
#include <sp_moe/common/types.cuh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <cmath>
#include <sp_moe/layout/fp8_fp4_sp_moe.cuh>

namespace sp_moe {
namespace py = pybind11;

class SPPlan final {
    using Tensor = at::Tensor;
    using Entry = int (*)(const FP8Launch*, hggcStream_t, hggcStream_t, hggcEvent_t, hggcEvent_t);
    using Configure = int (*)(decltype(FP8Launch::options.grids)*, int);

    FP8Launch params{};
    Entry entry;
    hggcStream_t side, spare;
    hggcEvent_t start, done;
    at::Device device{c10::kCPU};
    const uint8_t* buffer = nullptr;
    int hidden = 0, intermediate = 0, experts = 0, topk = 0;
    // Retain the actual tensors, never the Python workspace itself.
    std::vector<Tensor> storage;

    template <class Ptr>
    void pin(Ptr& field, py::handle value) {
        auto t = value.cast<Tensor>();
        if (t.device() != device || !t.is_contiguous())
            throw py::value_error("Expected a contiguous workspace tensor on the selected device");
        field = reinterpret_cast<Ptr>(t.data_ptr());
        storage.push_back(std::move(t));
    }

    // Decode receives borrowed handles. Automatic argument conversion can read a
    // device scalar or print every tensor when reporting a signature mismatch.
    static const Tensor& tensor(py::handle value) {
        if (!THPVariable_Check(value.ptr())) throw py::type_error("Expected a torch.Tensor");
        const auto& t = THPVariable_Unpack(value.ptr());
        if (t.is_neg()) throw py::value_error("SP MoE does not support negative views");
        return t;
    }

    static bool sequence_of_size(py::handle value, int size) {
        return (PyTuple_Check(value.ptr()) || PyList_Check(value.ptr())) && PySequence_Fast_GET_SIZE(value.ptr()) == size;
    }

    static std::pair<const Tensor&, py::handle> weight_pair(py::handle value) {
        if (!sequence_of_size(value, 2)) throw py::type_error("Expected a packed weight and scale pair");
        auto items = PySequence_Fast_ITEMS(value.ptr());
        return {tensor(items[0]), items[1]};
    }

    static int64_t host_integer(py::handle value, const char* name) {
        if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
            throw py::type_error(std::string(name) + " must be a Python integer");
        const auto result = PyLong_AsLongLong(value.ptr());
        if (result == -1 && PyErr_Occurred()) throw py::error_already_set();
        return result;
    }

    static double host_number(py::handle value, const char* name) {
        if (PyFloat_Check(value.ptr())) return PyFloat_AS_DOUBLE(value.ptr());
        if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
            throw py::type_error(std::string(name) + " must be a Python float or integer");
        const auto result = PyLong_AsDouble(value.ptr());
        if (result == -1 && PyErr_Occurred()) throw py::error_already_set();
        return result;
    }

    static void check_recipe(py::handle recipe) {
        if (sequence_of_size(recipe, 3)) {
            auto items = PySequence_Fast_ITEMS(recipe.ptr());
            if (host_integer(items[0], "recipe") == 1 && host_integer(items[1], "recipe") == 1 &&
                host_integer(items[2], "recipe") == 32) return;
        }
        throw py::value_error("Expected recipe (1, 1, 32)");
    }

    static void check_status(int status, const char* operation) {
        if (status)
            throw std::runtime_error(std::string(operation) + " failed with HGGC status " + std::to_string(status));
    }

    // Contiguous views can start in the middle of a vector.
    template <class T>
    T* data(const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, size_t alignment = alignof(T)) const {
        if (t.device() != device || t.scalar_type() != dtype || !t.sizes().equals(shape) || !t.is_contiguous())
            throw py::value_error("Unexpected tensor device, dtype, shape or strides");
        auto ptr = t.data_ptr();
        if (reinterpret_cast<uintptr_t>(ptr) % alignment)
            throw py::value_error("Tensor must be aligned to " + std::to_string(alignment) + " bytes");
        return static_cast<T*>(ptr);
    }

    void check_routed_storage(const FP8Launch& p) const {
        const size_t tokens = p.tokens;
        if (!tokens)
            return;

        // All views are contiguous. Only the active rows participate in this call.
        struct Range {
            const void* data;
            size_t bytes;

            bool overlaps(Range other) const {
                const auto a = reinterpret_cast<uintptr_t>(data);
                const auto b = reinterpret_cast<uintptr_t>(other.data);
                return a <= b ? b - a < bytes : a - b < other.bytes;
            }
        };
        const size_t elements = tokens * hidden;
        const Range ids{p.topk_idx, tokens * topk * sizeof(*p.topk_idx)};
        const Range weights{p.topk_weights, tokens * topk * sizeof(*p.topk_weights)};
        const Range output{p.out, elements * sizeof(*p.out)};
        // Combine still needs the routes when it writes y.
        if (output.overlaps(ids) || output.overlaps(weights))
            throw py::value_error("y must not overlap topk_idx or topk_weights");

        if (p.input) {
            // Dispatch writes one E4M3 byte per value and one FP32 scale per token.
            const Range x{buffer + p.x_offset, elements};
            const Range sf{buffer + p.sf_offset, tokens * sizeof(float)};
            auto overlaps_packed = [&](Range src) { return src.overlaps(x) || src.overlaps(sf); };
            if (overlaps_packed({p.input, elements * sizeof(*p.input)}) ||
                overlaps_packed(ids) || overlaps_packed(weights))
                throw py::value_error("routed_inputs must not overlap buffer.x[:T] or buffer.x_sf[:T]");
        }
    }

    void set_output(FP8Launch& p, py::handle output, py::handle stats, py::handle recipe, py::handle activation,
                    py::handle clamp, py::handle shared_recipe) const {
        if (!params.capacity) throw py::value_error("Workspace has not been bound");
        check_recipe(recipe);
        if (!PyUnicode_Check(activation.ptr()) || PyUnicode_CompareWithASCIIString(activation.ptr(), "swiglu") != 0)
            throw py::value_error("Expected swiglu activation");
        if (!shared_recipe.is_none()) throw py::value_error("Expected shared_recipe=None");

        const auto& y = tensor(output);
        if (y.dim() != 2 || y.size(0) > p.capacity)
            throw py::value_error("Invalid output shape");
        p.tokens = int(y.size(0));
        p.clamp = std::numeric_limits<float>::infinity();
        if (!clamp.is_none()) {
            const auto cap = host_number(clamp, "activation_clamp");
            if (!(cap >= 0 && cap <= std::numeric_limits<float>::max()))
                throw py::value_error("Expected activation_clamp in the nonnegative finite FP32 range");
            p.clamp = float(cap);
        }
        p.out = data<bf16>(y, at::kBFloat16, {p.tokens, hidden});
        if (!stats.is_none()) p.stats = data<int>(tensor(stats), at::kInt, {experts});
    }

    void set_shared(FP8Launch& p, py::handle up, py::handle down, py::handle shared_x, py::handle shared_sf) const {
        if (up.is_none() && down.is_none()) {
            p.shared_act = p.shared_out = nullptr;
            p.shared_mid = nullptr;
            p.shared_mid_sf = nullptr;
            return;
        }
        if (up.is_none() || down.is_none() || !p.shared_out || shared_x.is_none() || shared_sf.is_none())
            throw py::value_error("Expected both shared weight pairs and a PTPC workspace");
        const auto [w1, sf1] = weight_pair(up);
        const auto [w2, sf2] = weight_pair(down);
        p.shared_x = data<uint8_t>(tensor(shared_x), at::kFloat8_e4m3fn, {p.capacity, hidden});
        p.shared_x_sf = data<float>(tensor(shared_sf), at::kFloat, {p.capacity, 1});
        p.shared_w1 = data<uint4>(w1, at::kByte, {2 * intermediate / 128, hidden / 64, 8192});
        p.shared_w1_sf = data<float>(tensor(sf1), at::kFloat, {2 * intermediate, 1}, alignof(float2));
        p.shared_w2 = data<uint4>(w2, at::kByte, {hidden / 128, intermediate / 64, 8192});
        p.shared_w2_sf = data<float>(tensor(sf2), at::kFloat, {hidden, 1}, alignof(float2));
    }

    void submit(FP8Launch& p) {
        const c10::impl::VirtualGuardImpl guard(device.type());
        if (guard.getDevice() != device)
            throw py::value_error("Expected the workspace device to be current");
        // Only the per-call copy can change. The caller can alias at most one role.
        auto stream = static_cast<hggcStream_t>(guard.getStream(device).native_handle());
        const auto compute = stream == side ? spare : side;
        if (p.shared_x && stream == p.options.shared_stream) p.options.shared_stream = spare;
        {
            py::gil_scoped_release release;
            check_status(entry(&p, stream, compute, start, done), "SP MoE decode");
        }
        launched = true;
        shared_launched |= p.shared_out != nullptr && p.tokens > 0;
    }

    const uint4* routed(py::handle pair, int e, int n, int k,
                        float& inverse, bool& compact) const {
        const auto [payload, scale] = weight_pair(pair);
        inverse = float(host_number(scale, "W4A8 inverse scale"));
        if (!(inverse > 0.f) || !std::isfinite(inverse))
            throw py::value_error("Expected a finite positive W4A8 inverse scale");
        if ((payload.dim() == 2 && payload.size(1) == legacy_compact_expert_bytes(n, k)) ||
            (payload.dim() == 3 && payload.sizes().equals({e, n / 128, int64_t(k / 64) * (4096 + 256)})))
            throw py::value_error(
                "Legacy W4A8 packed weight format (v1) is incompatible with v2; "
                "repack from original weights using transform_weights_for_sp_moe()");
        compact = payload.dim() == 2;
        if (compact)
            return data<uint4>(payload, at::kByte, {e, compact_expert_bytes(n, k)});
        return data<uint4>(payload, at::kByte, {e, n / 128, k / 64, 4096 + 256});
    }

public:
    bool launched = false, shared_launched = false;

    // Python owns the cached library. Check its layout before writing any grids.
    SPPlan(const py::object& module, int show) {
        if (module.attr("abi").cast<uint64_t>() != FP8Launch::abi())
            throw std::runtime_error("SP MoE launch ABI mismatch. Rebuild with bash build.sh.");
        entry = reinterpret_cast<Entry>(module.attr("decode").cast<uintptr_t>());
        auto configure = reinterpret_cast<Configure>(module.attr("configure").cast<uintptr_t>());
        if (!entry || !configure) throw py::value_error("Missing SP MoE entry point");
        params.options.show_occupancy = show;
        check_status(configure(&params.options.grids, show), "CE partitioning");
    }

    std::vector<int> routed_blocks() const {
        std::vector<int> result;
        for (const auto& tile : params.options.grids.tiles) result.push_back(tile.routed);
        return result;
    }

    void bind(const py::object& w, int observed_dispatch_units) {
        if (!storage.empty()) throw py::value_error("Workspace is already bound");
        const auto local = w.attr("buffer").cast<Tensor>();
        device = local.device();
        buffer = local.data_ptr<uint8_t>();
        auto& p = params;
        // Helpers only claim dynamic work. Scale each tile's helper grid
        // by its own CTA residency, leaving the main and SE bounds intact.
        auto& grids = p.options.grids;
        if (observed_dispatch_units > grids.dispatch_units) {
            for (auto& tile : grids.tiles)
                tile.helper = (tile.helper / grids.dispatch_units) * observed_dispatch_units;
        }
        const auto layout = w.attr("layout");
        hidden = layout.attr("hidden").cast<int>();
        intermediate = w.attr("intermediate_hidden").cast<int>();
        experts = layout.attr("local_experts").cast<int>();
        p.rank = w.attr("rank_idx").cast<int>();
        p.ranks = layout.attr("ranks").cast<int>();
        auto offsets = w.attr("_offsets").cast<std::array<int64_t, 6>>();
        p.x_offset = offsets[0];
        p.sf_offset = offsets[1];
        topk = layout.attr("topk").cast<int>();
        pin(p.topk_idx, w.attr("topk_idx"));
        pin(p.topk_weights, w.attr("topk_weights"));
        p.return_offset = offsets[4];
        p.options.routes_offset = offsets[5];
        p.options.ring_rows = w.attr("_ring_rows").cast<int>();
        pin(p.peers, w.attr("_peers"));
        auto scratch = w.attr("_scratch").cast<py::tuple>();
        pin(p.grouped_x, scratch[0]);
        pin(p.grouped_sf, scratch[1]);
        pin(p.return_rows, scratch[2]);
        pin(p.tiles, scratch[3]);
        pin(p.mid, scratch[4]);
        pin(p.mid_sf, scratch[5]);
        auto routes = w.attr("_route_index").cast<py::tuple>();
        pin(p.route_index, routes[0]);
        pin(p.route_counts, routes[1]);
        pin(p.finished_first, w.attr("_finished_first"));
        pin(p.tile_ready, w.attr("_tile_ready"));
        pin(p.role_meta, w.attr("_role_meta"));
        pin(p.options.retired, w.attr("_retired"));
        if (!w.attr("_placement").is_none()) pin(p.options.placement, w.attr("_placement"));

        auto pipe = w.attr("_pipeline").cast<py::tuple>();
        side = reinterpret_cast<hggcStream_t>(pipe[0].attr("cuda_stream").cast<uintptr_t>());
        spare = reinterpret_cast<hggcStream_t>(pipe[3].attr("cuda_stream").cast<uintptr_t>());
        start = reinterpret_cast<hggcEvent_t>(pipe[1].attr("cuda_event").cast<uintptr_t>());
        done = reinterpret_cast<hggcEvent_t>(pipe[2].attr("cuda_event").cast<uintptr_t>());

        if (!w.attr("_shared_pipeline").is_none()) {
            auto shared = w.attr("_shared_scratch").cast<py::tuple>();
            pin(p.silu_table, w.attr("_silu_table"));
            pin(p.shared_act, shared[0]);
            pin(p.shared_mid, shared[1]);
            pin(p.shared_mid_sf, shared[2]);
            pin(p.shared_out, shared[3]);
            auto se = w.attr("_shared_pipeline").cast<py::tuple>();
            p.options.shared_stream = reinterpret_cast<hggcStream_t>(se[0].attr("cuda_stream").cast<uintptr_t>());
            p.options.shared_done = reinterpret_cast<hggcEvent_t>(se[1].attr("cuda_event").cast<uintptr_t>());
        }
        p.capacity = layout.attr("capacity").cast<int>();
    }

    void decode(py::handle y, py::handle w1, py::handle w2, py::handle stats, py::handle recipe,
                py::handle activation, py::handle clamp, py::handle fast_math,
                py::handle up, py::handle down, py::handle shared_recipe, py::handle shared_x, py::handle shared_sf,
                py::handle routed_inputs) {
        auto p = params;
        set_output(p, y, stats, recipe, activation, clamp, shared_recipe);
        if (!routed_inputs.is_none()) {
            if (!sequence_of_size(routed_inputs, 3))
                throw py::type_error("Expected routed_inputs=(x, topk_idx, topk_weights)");
            auto inputs = PySequence_Fast_ITEMS(routed_inputs.ptr());
            p.input = data<bf16>(tensor(inputs[0]), at::kBFloat16, {p.tokens, hidden}, 16);
            p.topk_idx = data<int64_t>(tensor(inputs[1]), at::kLong, {p.tokens, topk});
            p.topk_weights = data<float>(tensor(inputs[2]), at::kFloat, {p.tokens, topk});
        }
        if (!PyBool_Check(fast_math.ptr())) throw py::type_error("fast_math must be a Python bool");
        p.options.fast_math = fast_math.ptr() == Py_True;
        check_routed_storage(p);
        p.w1 = routed(w1, experts, 2 * intermediate, hidden, p.options.w1_inv_scale, p.options.w1_compact);
        p.w2 = routed(w2, experts, hidden, intermediate, p.options.w2_inv_scale, p.options.w2_compact);
        set_shared(p, up, down, shared_x, shared_sf);
        submit(p);
    }
};

}  // namespace sp_moe
