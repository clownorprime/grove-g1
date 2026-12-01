#ifndef G1_CONTROLLERS__AMP_POLICY_HPP_
#define G1_CONTROLLERS__AMP_POLICY_HPP_

#include <onnxruntime_cxx_api.h>

#include <array>
#include <string>

namespace g1_controllers
{
inline constexpr std::size_t kAmpJointCount = 29;
struct AmpObservation
{
    std::array<float, 99> values{};
    /// Body-frame commanded vx, vy (m/s) and yaw rate (rad/s).
    std::array<float, 3> velocity_command{};
};
struct AmpAction
{
    std::array<float, kAmpJointCount> values{};
};

class AmpPolicy
{
public:
    explicit AmpPolicy(const std::string& model_path);
    bool run(const AmpObservation& observation, AmpAction& action) noexcept;
    void reset() noexcept { previous_action_.fill(0.0F); }

private:
    Ort::Env            env_{ ORT_LOGGING_LEVEL_WARNING, "g1_amp_policy" };
    Ort::SessionOptions options_;
    Ort::Session        session_{ nullptr };
    Ort::MemoryInfo     memory_{ Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault) };
    AmpObservation      observation_{};
    std::array<float, 29> previous_action_{};
    std::array<float, 29> output_{};
};
}  // namespace g1_controllers

#endif
