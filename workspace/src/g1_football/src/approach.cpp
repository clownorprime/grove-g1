#include <yaml-cpp/yaml.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <controller_manager_msgs/srv/switch_controller.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "g1_football/motion.hpp"
using namespace g1_football;
class Approach : public rclcpp::Node
{
    Eigen::Vector3d                                                previous_base_{ 0, 0, 0 };
    double                                                         previous_time_{ -1 };
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_pub_;
    std::vector<Motion>                                            motions_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr        cmd_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr plan_;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr sub_;
    rclcpp::Client<controller_manager_msgs::srv::SwitchController>::SharedPtr client_;
    rclcpp::TimerBase::SharedPtr                                              timer_;
    bool               initialized_{ false }, pending_{ false }, done_{ false };
    size_t             selected_{};
    Eigen::Vector3d    goal_, target_, ball_, base_, anchor_;
    Eigen::Quaterniond q_;
    Eigen::Vector2d    integral_{ 0, 0 };
    double heading_{}, last_{}, settled_{}, rotation_weight_, translation_weight_, contact_offset_;
    void   tick()
    {
        geometry_msgs::msg::Twist cmd;
        if (done_ || pending_)
        {
            cmd_->publish(cmd);
            return;
        }
        if (!initialized_ || now().seconds() - last_ > 0.25)
        {
            cmd_->publish(cmd);
            return;
        }
        Eigen::Vector3d delta = q_.conjugate() * (target_ - anchor_);
        double          angle = std::remainder(heading_ - yaw(q_), 2 * M_PI);
        RCLCPP_INFO_THROTTLE(
            get_logger(),
            *get_clock(),
            200,
            "Approach position=(%.3f,%.3f), error=%.3f m error.x=%.3f error.y=%.3f yaw_error=%.3f rad",
            base_.x(),
            base_.y(),
            delta.head<2>().norm(),
            delta.x(),
            delta.y(),
            angle);
        if (delta.head<2>().norm() < 0.08 && std::abs(angle) < 0.08)
        {
            cmd_->publish(cmd);
            if (settled_ == 0)
                settled_ = now().seconds();
            if (now().seconds() - settled_ < 0.5 || !client_->service_is_ready())
                return;
            auto req = std::make_shared<controller_manager_msgs::srv::SwitchController::Request>();
            req->activate_controllers   = { "kick_controller" };
            req->deactivate_controllers = { "amp_controller" };
            req->strictness             = req->STRICT;
            pending_                    = true;
            client_->async_send_request(
                req,
                [this](rclcpp::Client<controller_manager_msgs::srv::SwitchController>::SharedFuture
                           future) {
                    pending_ = false;
                    if (future.get()->ok)
                    {
                        done_ = true;
                        RCLCPP_INFO(get_logger(), "AMP approach complete: kick_controller active");
                    }
                    else
                    {
                        RCLCPP_ERROR(get_logger(), "Kick switch refused; holding zero command");
                        settled_ = now().seconds();
                    }
                });
            return;
        }
        settled_ = 0;
        integral_ += delta.head<2>() * 0.05;
        integral_     = integral_.cwiseMax(-0.6).cwiseMin(0.6);
        cmd.linear.x  = std::clamp(delta.x() * 2.8 + integral_.x() * 0.5, -0.3, 0.3);
        cmd.linear.y  = std::clamp(delta.y() * 3.8 + integral_.y() * 0.5, -0.4, 0.4);
        cmd.angular.z = std::clamp(angle * 4, -0.3, 0.3);
        cmd_->publish(cmd);
    }

public:
    Approach()
      : Node("football_approach")
    {
        rotation_weight_    = declare_parameter("rotation_weight_m_per_rad", 1.0);
        translation_weight_ = declare_parameter("translation_weight", 0.5);
        if (!std::isfinite(rotation_weight_) || rotation_weight_ < 0 ||
            !std::isfinite(translation_weight_) || translation_weight_ <= 0)
            throw std::runtime_error("Invalid motion selection weights");
        contact_offset_ = declare_parameter("foot_ball_contact_offset", 0.11);
        auto share      = ament_index_cpp::get_package_share_directory("g1_football");
        auto cfg        = YAML::LoadFile(share + "/policy/soccer.yaml");
        auto js = cfg["semantic"]["actions"][0]["joint_names"].as<std::vector<std::string>>();
        std::vector<std::filesystem::path> files;
        for (auto& f : std::filesystem::directory_iterator(share + "/soccer_standard_data"))
            if (f.path().extension() == ".npz")
                files.push_back(f.path());
        std::sort(files.begin(), files.end());
        for (auto& f : files)
            motions_.emplace_back(f, js);
        velocity_pub_ =
            create_publisher<geometry_msgs::msg::TwistStamped>("/football/base_velocity", 1);
        cmd_  = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 1);
        plan_ = create_publisher<std_msgs::msg::Float64MultiArray>(
            "/football/kick_plan",
            rclcpp::QoS(1).transient_local().reliable());
        client_ = create_client<controller_manager_msgs::srv::SwitchController>(
            "/controller_manager/switch_controller");
        sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
            "/football/truth",
            1,
            [this](geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
                if (msg->poses.size() != 4)
                    return;
                auto p = [](auto& v) {
                    return Eigen::Vector3d(v.position.x, v.position.y, v.position.z);
                };
                auto& pbase = msg->poses[1];
                base_       = p(pbase);
                anchor_     = p(msg->poses[0]);
                q_          = Eigen::Quaterniond(
                         pbase.orientation.w,
                         pbase.orientation.x,
                         pbase.orientation.y,
                         pbase.orientation.z)
                         .normalized();
                last_          = now().seconds();
                double simtime = rclcpp::Time(msg->header.stamp).seconds();
                if (previous_time_ >= 0 && simtime > previous_time_)
                {
                    Eigen::Vector3d v =
                        q_.conjugate() * ((base_ - previous_base_) / (simtime - previous_time_));
                    geometry_msgs::msg::TwistStamped velocity;
                    velocity.header.stamp    = now();
                    velocity.header.frame_id = "pelvis";
                    velocity.twist.linear.x  = v.x();
                    velocity.twist.linear.y  = v.y();
                    velocity.twist.linear.z  = v.z();
                    velocity_pub_->publish(velocity);
                }
                previous_base_ = base_;
                previous_time_ = simtime;
                if (initialized_)
                    return;
                ball_            = p(msg->poses[2]);
                goal_            = p(msg->poses[3]);
                auto   direction = (goal_ - ball_).head<2>().normalized().eval();
                double best      = 1e9;
                for (size_t i = 0; i < motions_.size(); ++i)
                {
                    auto&           m         = motions_[i];
                    auto            foot      = m.position(m.frames - 1, m.foot);
                    double          final_yaw = yaw(m.orientation(m.frames - 1, m.foot));
                    double          rotate  = std::atan2(direction.y(), direction.x()) - final_yaw;
                    auto            R       = yawRotation(rotate);
                    Eigen::Vector3d contact = ball_;
                    contact.x() -= contact_offset_ * direction.x();
                    contact.y() -= contact_offset_ * direction.y();
                    Eigen::Vector3d start = contact - R * (foot - m.position(0, m.anchor));
                    start.z()             = m.position(0, m.anchor).z();
                    double desired        = yaw(R * m.orientation(0, m.anchor));
                    double distance       = (start - p(msg->poses[0])).head<2>().norm();
                    double turn           = std::abs(std::remainder(desired - yaw(q_), 2 * M_PI));
                    double score = translation_weight_ * distance + rotation_weight_ * turn;
                    RCLCPP_INFO(
                        get_logger(),
                        "%s move=%.3f m turn=%.3f rad cost=%.3f",
                        m.name.c_str(),
                        distance,
                        turn,
                        score);
                    if (score < best)
                    {
                        best      = score;
                        selected_ = i;
                        target_   = start;
                        heading_  = desired;
                    }
                }
                auto&  m      = motions_[selected_];
                double rotate = heading_ - yaw(m.orientation(0, m.anchor));
                std_msgs::msg::Float64MultiArray plan;
                plan.data = { double(selected_), target_.x(), target_.y(), heading_,
                              goal_.x(),         goal_.y(),   goal_.z(),   rotate };
                plan_->publish(plan);
                initialized_ = true;
                RCLCPP_INFO(
                    get_logger(),
                    "PLAN %s target=(%.3f, %.3f) heading=%.3f",
                    m.name.c_str(),
                    target_.x(),
                    target_.y(),
                    heading_);
            });
        timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { tick(); });
    }
};
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    try
    {
        rclcpp::spin(std::make_shared<Approach>());
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "approach: %s\n", e.what());
        return 1;
    }
    rclcpp::shutdown();
}
