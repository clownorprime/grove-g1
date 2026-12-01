#include "g1_controllers/g1_amp_controller.hpp"

#include <algorithm>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cmath>
#include <pluginlib/class_list_macros.hpp>
#include <stdexcept>

#include "g1_controllers/interface_naming.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
namespace g1_controllers
{
namespace
{
const std::array<std::string, 29> joints = {
    "left_hip_pitch_joint",      "left_hip_roll_joint",        "left_hip_yaw_joint",
    "left_knee_joint",           "left_ankle_pitch_joint",     "left_ankle_roll_joint",
    "right_hip_pitch_joint",     "right_hip_roll_joint",       "right_hip_yaw_joint",
    "right_knee_joint",          "right_ankle_pitch_joint",    "right_ankle_roll_joint",
    "waist_yaw_joint",           "waist_roll_joint",           "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",   "left_shoulder_yaw_joint",
    "left_elbow_joint",          "left_wrist_roll_joint",      "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",      "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",  "right_elbow_joint",          "right_wrist_roll_joint",
    "right_wrist_pitch_joint",   "right_wrist_yaw_joint"
};
constexpr const char*    imu_names[] = { "orientation.w",      "orientation.x",
                                         "orientation.y",      "orientation.z",
                                         "angular_velocity.x", "angular_velocity.y",
                                         "angular_velocity.z" };
std::vector<std::string> names(const std::array<std::string, 29>& js, std::string_view type)
{
    auto result = suffixed(std::vector<std::string>(js.begin(), js.end()), type);
    for (auto& name : result)
        name = "locomotion_safety_controller/" + name + "_raw";
    return result;
}
double clamp(double x, double m) { return m > 0 ? std::clamp(x, -m, m) : x; }
}  // namespace
controller_interface::CallbackReturn G1AmpController::on_init()
{
    auto_declare<std::string>("model_path", "");
    auto_declare<std::string>("cmd_vel_topic", "/cmd_vel");
    auto_declare<std::string>("base_velocity_topic", "");
    auto_declare<std::string>("imu_sensor_name", "imu");
    auto_declare<int>("decimation", 4);
    for (const auto* name : { "kp", "kd", "default_joint_position", "action_scale" })
    {
        auto_declare<std::vector<double>>(name, {});
    }
    auto_declare<std::vector<std::string>>("joints", {});
    auto_declare<double>("cmd_vel_timeout", 0.5);
    auto_declare<double>("max_linear_speed", 0.6);
    auto_declare<double>("max_angular_speed", 0.9);
    return controller_interface::CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn G1AmpController::on_configure(const rclcpp_lifecycle::State&)
{
    auto n      = get_node();
    model_path_ = n->get_parameter("model_path").as_string();
    if (model_path_.empty())
        model_path_ = ament_index_cpp::get_package_share_directory("g1_controllers") +
                      "/policy/unitree_g1_amp_velocity.onnx";
    cmd_vel_topic_               = n->get_parameter("cmd_vel_topic").as_string();
    imu_sensor_name_             = n->get_parameter("imu_sensor_name").as_string();
    decimation_                  = static_cast<int>(n->get_parameter("decimation").as_int());
    timeout_                     = n->get_parameter("cmd_vel_timeout").as_double();
    max_linear_                  = n->get_parameter("max_linear_speed").as_double();
    max_angular_                 = n->get_parameter("max_angular_speed").as_double();
    const auto configured_joints = n->get_parameter("joints").as_string_array();
    if (configured_joints != std::vector<std::string>(joints.begin(), joints.end()))
    {
        RCLCPP_ERROR(n->get_logger(), "AMP joints must match the policy joint order");
        return controller_interface::CallbackReturn::ERROR;
    }
    for (const auto& entry : { std::pair{ "kp", &kp_ },
                               std::pair{ "kd", &kd_ },
                               std::pair{ "default_joint_position", &default_position_ },
                               std::pair{ "action_scale", &action_scale_ } })
    {
        const auto values = n->get_parameter(entry.first).as_double_array();
        if (values.size() != 29 || !std::all_of(values.begin(), values.end(), [&](double value) {
                return std::isfinite(value) &&
                       (std::string_view(entry.first) == "default_joint_position" || value > 0.0);
            }))
        {
            RCLCPP_ERROR(
                n->get_logger(),
                "%s requires 29 finite values (gains/scales > 0)",
                entry.first);
            return controller_interface::CallbackReturn::ERROR;
        }
        std::copy(values.begin(), values.end(), entry.second->begin());
    }
    if (decimation_ < 1)
    {
        RCLCPP_ERROR(n->get_logger(), "decimation must be >= 1");
        return controller_interface::CallbackReturn::ERROR;
    }
    try
    {
        policy_.emplace(model_path_);
    }
    catch (const std::exception& e)
    {
        RCLCPP_ERROR(
            n->get_logger(),
            "failed loading AMP model %s: %s",
            model_path_.c_str(),
            e.what());
        return controller_interface::CallbackReturn::ERROR;
    }
    base_velocity_.writeFromNonRT(geometry_msgs::msg::TwistStamped{});
    auto velocity_topic = get_node()->get_parameter("base_velocity_topic").as_string();
    if (!velocity_topic.empty())
        velocity_sub_ = get_node()->create_subscription<geometry_msgs::msg::TwistStamped>(
            velocity_topic,
            rclcpp::QoS(1).reliable(),
            [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) {
                base_velocity_.writeFromNonRT(*msg);
            });
    command_buffer_.writeFromNonRT(geometry_msgs::msg::Twist{});
    subscriber_ = n->create_subscription<geometry_msgs::msg::Twist>(
        cmd_vel_topic_,
        rclcpp::QoS(1).reliable().durability_volatile(),
        [this](const geometry_msgs::msg::Twist::ConstSharedPtr& m) {
            command_buffer_.writeFromNonRT(*m);
            last_command_seconds_.store(get_node()->now().seconds());
        });
    RCLCPP_INFO(n->get_logger(), "loaded AMP policy %s", model_path_.c_str());
    return controller_interface::CallbackReturn::SUCCESS;
}
controller_interface::InterfaceConfiguration G1AmpController::state_interface_configuration() const
{
    controller_interface::InterfaceConfiguration c;
    c.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (auto& j : joints)
        c.names.push_back(j + "/position");
    for (auto& j : joints)
        c.names.push_back(j + "/velocity");
    for (auto* i : imu_names)
        c.names.push_back(imu_sensor_name_ + "/" + i);
    return c;
}
controller_interface::InterfaceConfiguration G1AmpController::command_interface_configuration() const
{
    controller_interface::InterfaceConfiguration c;
    c.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (auto t : { std::string_view("position"),
                    std::string_view("velocity"),
                    std::string_view("effort"),
                    kHwIfKp,
                    kHwIfKd })
    {
        auto ns = names(joints, t);
        c.names.insert(c.names.end(), ns.begin(), ns.end());
    }
    return c;
}
bool G1AmpController::resolveInterfaces()
{
    auto                     l = get_node()->get_logger();
    std::vector<std::string> js(joints.begin(), joints.end()), im;
    for (auto* i : imu_names)
        im.push_back(imu_sensor_name_ + "/" + i);
    return indexInterfaces(l, suffixed(js, "position"), state_interfaces_, pos_state_) &&
           indexInterfaces(l, suffixed(js, "velocity"), state_interfaces_, vel_state_) &&
           indexInterfaces(l, im, state_interfaces_, imu_state_) &&
           indexInterfaces(l, names(joints, "position"), command_interfaces_, pos_cmd_) &&
           indexInterfaces(l, names(joints, "velocity"), command_interfaces_, vel_cmd_) &&
           indexInterfaces(l, names(joints, "effort"), command_interfaces_, effort_cmd_) &&
           indexInterfaces(l, names(joints, kHwIfKp), command_interfaces_, kp_cmd_) &&
           indexInterfaces(l, names(joints, kHwIfKd), command_interfaces_, kd_cmd_);
}
controller_interface::CallbackReturn G1AmpController::on_activate(const rclcpp_lifecycle::State&)
{
    if (!resolveInterfaces())
        return controller_interface::CallbackReturn::ERROR;
    policy_->reset();
    previous_action_.fill(0.0F);
    decimation_count_ = 0;
    last_command_seconds_.store(0);
    command_buffer_.writeFromNonRT(geometry_msgs::msg::Twist{});
    return controller_interface::CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn G1AmpController::on_deactivate(const rclcpp_lifecycle::State&)
{
    pos_state_.clear();
    vel_state_.clear();
    imu_state_.clear();
    pos_cmd_.clear();
    vel_cmd_.clear();
    effort_cmd_.clear();
    kp_cmd_.clear();
    kd_cmd_.clear();
    return controller_interface::CallbackReturn::SUCCESS;
}
void G1AmpController::packObservation()
{
    for (size_t i = 0; i < 29; ++i)
    {
        observation_.values[9 + i] = static_cast<float>(
            state_interfaces_[pos_state_[i]].get_optional().value_or(0) - default_position_[i]);
        observation_.values[38 + i] =
            static_cast<float>(state_interfaces_[vel_state_[i]].get_optional().value_or(0));
    }
    for (size_t i = 0; i < 3; ++i)
        observation_.values[3 + i] =
            static_cast<float>(state_interfaces_[imu_state_[4 + i]].get_optional().value_or(0));
    // Project world gravity into the body frame using the IMU quaternion (w,x,y,z).
    const double w         = state_interfaces_[imu_state_[0]].get_optional().value_or(1),
                 x         = state_interfaces_[imu_state_[1]].get_optional().value_or(0),
                 y         = state_interfaces_[imu_state_[2]].get_optional().value_or(0),
                 z         = state_interfaces_[imu_state_[3]].get_optional().value_or(0);
    observation_.values[6] = static_cast<float>(-2 * (x * z - w * y));
    observation_.values[7] = static_cast<float>(-2 * (w * x + y * z));
    observation_.values[8] = static_cast<float>(-(w * w - x * x - y * y + z * z));
}
controller_interface::return_type
G1AmpController::update(const rclcpp::Time& t, const rclcpp::Duration&)
{
    if (++decimation_count_ < decimation_)
        return controller_interface::return_type::OK;
    decimation_count_ = 0;
    auto&  c          = *command_buffer_.readFromRT();
    double stamp      = last_command_seconds_.load();
    bool   stale      = stamp <= 0 || (timeout_ > 0 && t.seconds() - stamp > timeout_);
    auto   put        = [&](size_t i, double v, double m) {
        observation_.velocity_command[i] = static_cast<float>(stale ? 0 : clamp(v, m));
    };
    put(0, c.linear.x, max_linear_);
    put(1, c.linear.y, max_linear_);
    put(2, c.angular.z, max_angular_);
    const auto& velocity = *base_velocity_.readFromRT();
    if (velocity.header.frame_id == "pelvis" &&
        std::abs(t.seconds() - rclcpp::Time(velocity.header.stamp).seconds()) < 0.25)
    {
        observation_.values[0] = static_cast<float>(velocity.twist.linear.x);
        observation_.values[1] = static_cast<float>(velocity.twist.linear.y);
        observation_.values[2] = static_cast<float>(velocity.twist.linear.z);
    }
    else
    {
        observation_.values[0] = observation_.values[1] = observation_.values[2] = 0.0F;
    }
    packObservation();
    // AMP observation carries the previous raw action in [67, 96).
    for (size_t i = 0; i < 29; ++i)
        observation_.values[67 + i] = previous_action_[i];
    if (!policy_->run(observation_, action_))
    {
        RCLCPP_ERROR(get_node()->get_logger(), "AMP inference failed");
        return controller_interface::return_type::ERROR;
    }
    for (size_t i = 0; i < 29; ++i)
    {
        auto set = [&](size_t idx, double v) { (void)command_interfaces_[idx].set_value(v); };
        set(pos_cmd_[i], default_position_[i] + action_scale_[i] * action_.values[i]);
        previous_action_[i] = action_.values[i];
        set(vel_cmd_[i], 0);
        set(effort_cmd_[i], 0);
        set(kp_cmd_[i], kp_[i]);
        set(kd_cmd_[i], kd_[i]);
    }
    return controller_interface::return_type::OK;
}
}  // namespace g1_controllers
PLUGINLIB_EXPORT_CLASS(g1_controllers::G1AmpController, controller_interface::ControllerInterface)
