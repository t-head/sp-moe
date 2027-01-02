#include "apis/fp4_fp4_sp_moe.hpp"
#include "apis/fp8_fp4_sp_moe.hpp"
#include "apis/fp8_fp8_sp_moe.hpp"

namespace {

template <class Plan>
pybind11::class_<Plan> register_plan(pybind11::module_& m, const char* name) {
    return pybind11::class_<Plan>(m, name)
        .def(pybind11::init<const pybind11::object&, int>())
        .def("routed_blocks", &Plan::routed_blocks)
        .def("bind", &Plan::bind)
        .def("decode", &Plan::decode)
        .def_readonly("launched", &Plan::launched)
        .def_readonly("shared_launched", &Plan::shared_launched);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    register_plan<sp_moe::SPPlan>(m, "SPPlan");
    register_plan<sp_moe::FP4SPPlan>(m, "FP4SPPlan")
        .def_property_readonly("dispatch_units", &sp_moe::FP4SPPlan::dispatch_units);
    register_plan<sp_moe::FP8SPPlan>(m, "FP8SPPlan")
        .def_property_readonly("dispatch_units", &sp_moe::FP8SPPlan::dispatch_units);
}
