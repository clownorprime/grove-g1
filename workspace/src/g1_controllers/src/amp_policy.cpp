#include "g1_controllers/amp_policy.hpp"

#include <stdexcept>

namespace g1_controllers
{
AmpPolicy::AmpPolicy(const std::string& model_path)
  : session_(nullptr)
{
    options_.SetIntraOpNumThreads(1);
    options_.SetInterOpNumThreads(1);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, model_path.c_str(), options_);
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
        throw std::runtime_error("AMP model must have one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    auto                             input  = session_.GetInputNameAllocated(0, allocator);
    auto                             output = session_.GetOutputNameAllocated(0, allocator);
    if (std::string(input.get()) != "obs" || std::string(output.get()) != "actions")
        throw std::runtime_error("AMP model tensor names must be obs/actions");
}

bool AmpPolicy::run(const AmpObservation& observation, AmpAction& action) noexcept
{
    observation_ = observation;
    for (std::size_t i = 0; i < observation_.velocity_command.size(); ++i)
    {
        observation_.values[96 + i] = observation_.velocity_command[i];
    }
    // The controller packs the previous raw action in the YAML-defined observation slot.
    constexpr std::array<int64_t, 2> in_shape{ 1, 99 }, out_shape{ 1, 29 };
    try
    {
        auto in = Ort::Value::CreateTensor<float>(
            memory_,
            observation_.values.data(),
            99,
            in_shape.data(),
            in_shape.size());
        auto out = Ort::Value::CreateTensor<float>(
            memory_,
            output_.data(),
            29,
            out_shape.data(),
            out_shape.size());
        const char* in_names[]  = { "obs" };
        const char* out_names[] = { "actions" };
        session_.Run(Ort::RunOptions{ nullptr }, in_names, &in, 1, out_names, &out, 1);
        action.values    = output_;
        previous_action_ = output_;
        return true;
    }
    catch (...)
    {
        return false;
    }
}
}  // namespace g1_controllers
