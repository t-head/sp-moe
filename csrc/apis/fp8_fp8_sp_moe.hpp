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

#include <sp_moe/layout/fp8_fp8_sp_moe.cuh>

namespace sp_moe {
namespace py = pybind11;

class FP8SPPlan final {
    using Tensor = at::Tensor;
    using Entry = int (*)(const FP8W8Launch*, hggcStream_t, hggcStream_t, hggcEvent_t, hggcEvent_t);
    using Configure = int (*)(decltype(FP8W8Launch::options.grids)*, int);

    FP8W8Launch params{};
    Entry entry;
    hggcStream_t side, spare;
    hggcEvent_t start, done;
    at::Device device{c10::kCPU};
    const uint8_t* buffer = nullptr;
    int hidden = 0, intermediate = 0, experts = 0, topk = 0;
    bool blockwise = false, shared_blockwise = false;
    std::vector<Tensor> storage;

    template <class Ptr>
    void pin(Ptr& field, py::handle value) {
        auto t = value.cast<Tensor>();
        if (t.device() != device || !t.is_contiguous())
            throw py::value_error("Expected a contiguous workspace tensor on the selected device");
        field = reinterpret_cast<Ptr>(t.data_ptr());
        storage.push_back(std::move(t));
    }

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

    static double host_number(py::handle value, const char* name) {
        if (PyFloat_Check(value.ptr())) return PyFloat_AS_DOUBLE(value.ptr());
        if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
            throw py::type_error(std::string(name) + " must be a Python float or integer");
        const auto result = PyLong_AsDouble(value.ptr());
        if (result == -1 && PyErr_Occurred()) throw py::error_already_set();
        return result;
    }

    static void check_status(int status, const char* operation) {
        if (status)
            throw std::runtime_error(std::string(operation) + " failed with HGGC status " + std::to_string(status));
    }

    template <class T>
    T* data(const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, size_t alignment = alignof(T)) const {
        if (t.device() != device || t.scalar_type() != dtype || !t.sizes().equals(shape) || !t.is_contiguous())
            throw py::value_error("Unexpected tensor device, dtype, shape or strides");
        auto ptr = t.data_ptr();
        if (reinterpret_cast<uintptr_t>(ptr) % alignment)
            throw py::value_error("Tensor must be aligned to " + std::to_string(alignment) + " bytes");
        return static_cast<T*>(ptr);
    }

    void check_routed_storage(const FP8W8Launch& p) const {
        const size_t tokens = p.tokens;
        if (!tokens)
            return;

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
        const Range x{buffer + p.x_offset, elements};
        const size_t sf_elems = blockwise ? (tokens * (hidden / 128)) : tokens;
        const Range sf{buffer + p.sf_offset, sf_elems * sizeof(float)};
        const Range returns{buffer + p.return_offset, tokens * topk * hidden * sizeof(bf16)};
        if (output.overlaps(ids) || output.overlaps(weights) ||
            output.overlaps(x) || output.overlaps(sf) || output.overlaps(returns))
            throw py::value_error("y must not overlap topk_idx, topk_weights, buffer.x[:T], buffer.x_sf[:T] or _returns[:T]");

        if (p.input) {
            auto overlaps_packed = [&](Range src) { return src.overlaps(x) || src.overlaps(sf); };
            if (overlaps_packed({p.input, elements * sizeof(*p.input)}) ||
                overlaps_packed(ids) || overlaps_packed(weights))
                throw py::value_error("routed_inputs must not overlap buffer.x[:T] or buffer.x_sf[:T]");
        }
    }

    void set_output(FP8W8Launch& p, py::handle output, py::handle stats, py::handle activation,
                    py::handle clamp, py::handle fast_math, py::handle shared_recipe) const {
        if (!params.capacity) throw py::value_error("Workspace has not been bound");
        if (!PyUnicode_Check(activation.ptr()) || PyUnicode_CompareWithASCIIString(activation.ptr(), "swiglu") != 0)
            throw py::value_error("Expected swiglu activation");
        if (!shared_recipe.is_none()) throw py::value_error("Expected shared_recipe=None");
        if (!PyBool_Check(fast_math.ptr())) throw py::type_error("fast_math must be a Python bool");
        p.options.fast_math = fast_math.ptr() == Py_True;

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

    void set_shared(FP8W8Launch& p, py::handle up, py::handle down, py::handle shared_x, py::handle shared_sf) const {
        if (up.is_none() && down.is_none()) {
            p.shared_act = p.shared_out = nullptr;
            p.shared_mid = nullptr;
            p.shared_mid_sf = nullptr;
            return;
        }
        if (up.is_none() || down.is_none() || !p.shared_out || shared_x.is_none() || shared_sf.is_none())
            throw py::value_error("Expected both shared weight pairs and a shared-expert workspace");
        const auto [w1, sf1] = weight_pair(up);
        const auto [w2, sf2] = weight_pair(down);
        p.shared_x = data<uint8_t>(tensor(shared_x), at::kFloat8_e4m3fn, {p.capacity, hidden});
        p.shared_w1 = data<uint4>(w1, at::kByte, {2 * intermediate / 128, hidden / 64, 8192});
        p.shared_w2 = data<uint4>(w2, at::kByte, {hidden / 128, intermediate / 64, 8192});
        if (shared_blockwise) {
            p.shared_x_sf = data<float>(tensor(shared_sf), at::kFloat, {p.capacity, hidden / 128});
            p.shared_w1_sf = data<float>(tensor(sf1), at::kFloat, {2 * intermediate / 128, hidden / 128});
            p.shared_w2_sf = data<float>(tensor(sf2), at::kFloat, {hidden / 128, intermediate / 128});
        } else {
            p.shared_x_sf = data<float>(tensor(shared_sf), at::kFloat, {p.capacity, 1});
            p.shared_w1_sf = data<float>(tensor(sf1), at::kFloat, {2 * intermediate, 1}, alignof(float2));
            p.shared_w2_sf = data<float>(tensor(sf2), at::kFloat, {hidden, 1}, alignof(float2));
        }
    }

    void submit(FP8W8Launch& p) {
        const c10::impl::VirtualGuardImpl guard(device.type());
        if (guard.getDevice() != device)
            throw py::value_error("Expected the workspace device to be current");
        auto stream = static_cast<hggcStream_t>(guard.getStream(device).native_handle());
        const auto compute = stream == side ? spare : side;
        if (p.shared_x && stream == p.options.shared_stream) p.options.shared_stream = spare;
        {
            py::gil_scoped_release release;
            check_status(entry(&p, stream, compute, start, done), "W8A8 SP MoE decode");
        }
        launched = true;
        shared_launched |= p.shared_out != nullptr && p.tokens > 0;
    }

    void set_routed(py::handle pair, int e, int n, int k,
                    const uint4*& weight_out, const float*& scale_out) const {
        const auto [payload, sf] = weight_pair(pair);
        const auto& scale = tensor(sf);
        weight_out = data<uint4>(payload, at::kByte, {e, n / 128, k / 64, 8192});
        if (blockwise) {
            scale_out = data<float>(scale, at::kFloat, {e, n / 128, k / 128});
        } else {
            scale_out = data<float>(scale, at::kFloat, {e, n, 1}, alignof(float2));
        }
    }

public:
    bool launched = false, shared_launched = false;

    FP8SPPlan(const py::object& module, int show) {
        if (module.attr("abi").cast<uint64_t>() != FP8W8Launch::abi())
            throw std::runtime_error("W8A8 SP MoE launch ABI mismatch. Rebuild with bash build.sh.");
        entry = reinterpret_cast<Entry>(module.attr("decode").cast<uintptr_t>());
        auto configure = reinterpret_cast<Configure>(module.attr("configure").cast<uintptr_t>());
        if (!entry || !configure) throw py::value_error("Missing W8A8 SP MoE entry point");
        params.options.show_occupancy = show;
        check_status(configure(&params.options.grids, show), "CE partitioning");
    }

    int dispatch_units() const { return params.options.grids.dispatch_units; }

    std::vector<int> routed_blocks() const {
        std::vector<int> result;
        for (const auto& tile : params.options.grids.tiles) result.push_back(tile.routed);
        return result;
    }

    void bind(const py::object& w) {
        if (!storage.empty()) throw py::value_error("Workspace is already bound");
        const auto local = w.attr("buffer").cast<Tensor>();
        device = local.device();
        buffer = local.data_ptr<uint8_t>();
        auto& p = params;
        const auto layout = w.attr("layout");
        hidden = layout.attr("hidden").cast<int>();
        intermediate = w.attr("intermediate_hidden").cast<int>();
        experts = layout.attr("local_experts").cast<int>();
        blockwise = layout.attr("blockwise").cast<bool>();
        shared_blockwise = w.attr("_shared_blockwise").cast<bool>();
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
        if (!scratch[4].is_none()) pin(p.mid_act, scratch[4]);
        pin(p.mid, scratch[5]);
        pin(p.mid_sf, scratch[6]);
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
            if (!shared[0].is_none()) pin(p.shared_act, shared[0]);
            pin(p.shared_mid, shared[1]);
            pin(p.shared_mid_sf, shared[2]);
            pin(p.shared_out, shared[3]);
            auto se = w.attr("_shared_pipeline").cast<py::tuple>();
            p.options.shared_stream = reinterpret_cast<hggcStream_t>(se[0].attr("cuda_stream").cast<uintptr_t>());
            p.options.shared_done = reinterpret_cast<hggcEvent_t>(se[1].attr("cuda_event").cast<uintptr_t>());
        }
        p.capacity = layout.attr("capacity").cast<int>();
    }

    void decode(py::handle y, py::handle w1, py::handle w2, py::handle stats,
                py::handle activation, py::handle clamp, py::handle fast_math,
                py::handle up, py::handle down, py::handle shared_recipe,
                py::handle shared_x, py::handle shared_sf, py::handle routed_inputs) {
        auto p = params;
        set_output(p, y, stats, activation, clamp, fast_math, shared_recipe);
        if (!routed_inputs.is_none()) {
            if (!sequence_of_size(routed_inputs, 3))
                throw py::type_error("Expected routed_inputs=(x, topk_idx, topk_weights)");
            auto inputs = PySequence_Fast_ITEMS(routed_inputs.ptr());
            p.input = data<bf16>(tensor(inputs[0]), at::kBFloat16, {p.tokens, hidden}, 16);
            p.topk_idx = data<int64_t>(tensor(inputs[1]), at::kLong, {p.tokens, topk});
            p.topk_weights = data<float>(tensor(inputs[2]), at::kFloat, {p.tokens, topk});
        }
        check_routed_storage(p);
        set_routed(w1, experts, 2 * intermediate, hidden, p.w1, p.w1_sf);
        set_routed(w2, experts, hidden, intermediate, p.w2, p.w2_sf);
        set_shared(p, up, down, shared_x, shared_sf);
        submit(p);
    }
};

}  // namespace sp_moe
