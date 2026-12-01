#ifndef G1_CONTROLLERS__G1_AMP_CONTROLLER_HPP_
#define G1_CONTROLLERS__G1_AMP_CONTROLLER_HPP_
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "g1_controllers/amp_policy.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "realtime_tools/realtime_buffer.hpp"
namespace g1_controllers
{
class G1AmpController : public controller_interface::ControllerInterface
{
public:
    controller_interface::CallbackReturn         on_init() override;
    controller_interface::InterfaceConfiguration command_interface_configuration() const override;
    controller_interface::InterfaceConfiguration state_interface_configuration() const override;
    controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State&) override;
    controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State&) override;
    controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override;
    controller_interface::return_type update(const rclcpp::Time&, const rclcpp::Duration&) override;

private:
    bool        resolveInterfaces();
    void        packObservation();
    std::string model_path_, cmd_vel_topic_{ "/cmd_vel" }, imu_sensor_name_{ "imu" };
    int         decimation_{ 4 }, decimation_count_{ 0 };
    double      timeout_{ 0.5 }, max_linear_{ 0.6 }, max_angular_{ 0.9 };
    realtime_tools::RealtimeBuffer<geometry_msgs::msg::TwistStamped>  base_velocity_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_sub_;
    std::optional<AmpPolicy>                                          policy_;
    AmpObservation                                                    observation_{};
    AmpAction                                                         action_{};
    std::array<double, 29>   kp_{}, kd_{}, default_position_{}, action_scale_{};
    std::array<float, 29>    previous_action_{};
    std::vector<std::size_t> pos_state_, vel_state_, imu_state_;
    std::vector<std::size_t> pos_cmd_, vel_cmd_, effort_cmd_, kp_cmd_, kd_cmd_;
    realtime_tools::RealtimeBuffer<geometry_msgs::msg::Twist>  command_buffer_;
    std::atomic<double>                                        last_command_seconds_{ 0.0 };
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr subscriber_;
};
}  // namespace g1_controllers
#endif
