#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <controller_interface/controller_interface.hpp>
#include <g1_controllers/interface_naming.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <limits>
#include <memory>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_buffer.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "g1_football/motion.hpp"
namespace g1_football
{
struct Truth
{
    bool            valid{ false };
    double          sim_time{}, arrival{};
    Eigen::Vector3d anchor{ 0, 0, 0 }, base{ 0, 0, 0 }, ball{ 0, 0, 0 }, base_velocity{ 0, 0, 0 },
        ball_velocity{ 0, 0, 0 };
    Eigen::Quaterniond anchor_q{ 1, 0, 0, 0 }, base_q{ 1, 0, 0, 0 };
};
class SoccerController : public controller_interface::ControllerInterface
{
    std::vector<std::string>                            joints_;
    std::vector<double>                                 defaults_, scale_, kp_, kd_;
    std::vector<Motion>                                 motions_;
    std::vector<size_t>                                 positions_, velocities_, commands_, gyro_;
    std::string                                         selection_mode_;
    realtime_tools::RealtimeBuffer<std::vector<double>> plan_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr plan_sub_;
    Ort::Env                      env_{ ORT_LOGGING_LEVEL_WARNING, "soccer" };
    Ort::SessionOptions           options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_{ Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault) };
    std::array<float, 170>                                         obs_{};
    std::array<float, 29>                                          actions_{};
    realtime_tools::RealtimeBuffer<Truth>                          truth_;
    Truth                                                          previous_truth_;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr subscription_;
    size_t                                                         selected_{ 0 };
    bool            selected_valid_{ false }, finished_{ false };
    Alignment       alignment_;
    Eigen::Vector3d goal_{ 0, 0, 0 };
    int             decimation_{ 4 }, ticks_{};
    double          startup_time_{}, motion_start_{}, warmup_{ 0.6 }, truth_timeout_{ 0.25 };
    std::vector<std::string> commandNames() const
    {
        std::vector<std::string> ns;
        for (auto type : { "position", "velocity", "effort", "kp", "kd" })
            for (const auto& j : joints_)
                ns.push_back("locomotion_safety_controller/" + j + "/" + type + "_raw");
        return ns;
    }
    void writeTargets(bool hold)
    {
        for (size_t i = 0; i < 29; ++i)
        {
            (void)command_interfaces_[commands_[i]].set_value(
                defaults_[i] + (hold ? 0 : scale_[i] * actions_[i]));
            (void)command_interfaces_[commands_[29 + i]].set_value(0.0);
            (void)command_interfaces_[commands_[58 + i]].set_value(0.0);
            (void)command_interfaces_[commands_[87 + i]].set_value(kp_[i]);
            (void)command_interfaces_[commands_[116 + i]].set_value(kd_[i]);
        }
    }
    void freeze()
    {
        finished_ = true;
        RCLCPP_WARN(
            get_node()->get_logger(),
            "Motion complete: retaining final targets; use stop service/controller switch for a "
            "full freeze");
    }
    static Eigen::Vector3d position(const geometry_msgs::msg::Pose& p)
    {
        return { p.position.x, p.position.y, p.position.z };
    }
    static Eigen::Quaterniond rotation(const geometry_msgs::msg::Pose& p)
    {
        return Eigen::Quaterniond(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
            .normalized();
    }

public:
    controller_interface::CallbackReturn on_init() override
    {
        auto_declare<std::string>("model_path", "");
        auto_declare<std::string>("motion_directory", "");
        auto_declare<std::string>("semantic_path", "");
        auto_declare<std::string>("selection_mode", "foot_endpoint");
        auto_declare<int>("decimation", 4);
        auto_declare<double>("warmup_seconds", 0.6);
        auto_declare<double>("truth_timeout", 0.25);
        for (auto n : { "kp", "kd" })
            auto_declare<std::vector<double>>(n, {});
        return controller_interface::CallbackReturn::SUCCESS;
    }
    controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State&) override
    {
        try
        {
            auto share = ament_index_cpp::get_package_share_directory("g1_football");
            auto path  = [&](const char* n, const char* rel) {
                auto s = get_node()->get_parameter(n).as_string();
                return s.empty() ? share + rel : s;
            };
            auto sem  = YAML::LoadFile(path("semantic_path", "/policy/soccer.yaml"));
            auto a    = sem["semantic"]["actions"][0];
            joints_   = a["joint_names"].as<std::vector<std::string>>();
            defaults_ = a["default_joint_pos"].as<std::vector<double>>();
            scale_    = a["action_scale"].as<std::vector<double>>();
            kp_       = get_node()->get_parameter("kp").as_double_array();
            kd_       = get_node()->get_parameter("kd").as_double_array();
            if (joints_.size() != 29 || defaults_.size() != 29 || scale_.size() != 29 ||
                kp_.size() != 29 || kd_.size() != 29)
                throw std::runtime_error("Expected 29 joints/defaults/scales/gains");
            for (size_t i = 0; i < 29; ++i)
                if (!std::isfinite(defaults_[i]) || !std::isfinite(scale_[i]) || scale_[i] <= 0 ||
                    !std::isfinite(kp_[i]) || kp_[i] <= 0 || !std::isfinite(kd_[i]) || kd_[i] <= 0)
                    throw std::runtime_error("Invalid joint parameter");
            selection_mode_ = get_node()->get_parameter("selection_mode").as_string();
            if (selection_mode_ != "foot_endpoint" && selection_mode_ != "anchor_endpoint")
                throw std::runtime_error("selection_mode must be foot_endpoint or anchor_endpoint");
            decimation_    = get_node()->get_parameter("decimation").as_int();
            warmup_        = get_node()->get_parameter("warmup_seconds").as_double();
            truth_timeout_ = get_node()->get_parameter("truth_timeout").as_double();
            if (decimation_ < 1 || warmup_ < 0 || truth_timeout_ <= 0)
                throw std::runtime_error("Invalid timing configuration");
            if (std::abs(double(get_update_rate()) / decimation_ - 50) > 1)
                throw std::runtime_error("Soccer policy requires 50 Hz inference");
            motions_.clear();
            std::vector<std::filesystem::path> files;
            for (auto& f : std::filesystem::directory_iterator(
                     path("motion_directory", "/soccer_standard_data")))
                if (f.path().extension() == ".npz")
                    files.push_back(f.path());
            std::sort(files.begin(), files.end());
            for (auto& f : files)
                motions_.emplace_back(f, joints_);
            if (motions_.size() != 10)
                throw std::runtime_error("Expected exactly ten soccer motions");
            options_.SetIntraOpNumThreads(1);
            options_.SetInterOpNumThreads(1);
            session_ = std::make_unique<Ort::Session>(
                env_,
                path("model_path", "/policy/soccer.onnx").c_str(),
                options_);
            Ort::AllocatorWithDefaultOptions allocator;
            if (session_->GetInputCount() != 2 || session_->GetOutputCount() != 7 ||
                std::string(session_->GetInputNameAllocated(0, allocator).get()) != "obs" ||
                std::string(session_->GetInputNameAllocated(1, allocator).get()) != "time_step" ||
                session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<int64_t>{ 1, 170 } ||
                session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<int64_t>{ 1, 29 })
                throw std::runtime_error("Soccer ONNX signature mismatch");
            plan_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
                "/football/kick_plan",
                rclcpp::QoS(1).transient_local().reliable(),
                [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr msg) {
                    if (msg->data.size() == 8)
                        plan_.writeFromNonRT(msg->data);
                });
            truth_.writeFromNonRT(Truth{});
            previous_truth_ = Truth{};
            subscription_   = get_node()->create_subscription<geometry_msgs::msg::PoseArray>(
                "/football/truth",
                rclcpp::QoS(1).reliable(),
                [this](geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
                    if (msg->poses.size() < 3 || msg->header.frame_id != "world")
                        return;
                    Truth t;
                    t.sim_time = rclcpp::Time(msg->header.stamp).seconds();
                    t.arrival  = get_node()->now().seconds();
                    t.anchor   = position(msg->poses[0]);
                    t.anchor_q = rotation(msg->poses[0]);
                    t.base     = position(msg->poses[1]);
                    t.base_q   = rotation(msg->poses[1]);
                    t.ball     = position(msg->poses[2]);
                    if (!t.anchor.allFinite() || !t.base.allFinite() || !t.ball.allFinite() ||
                        !t.anchor_q.coeffs().allFinite() || !t.base_q.coeffs().allFinite())
                        return;
                    double dt = t.sim_time - previous_truth_.sim_time;
                    if (previous_truth_.valid && dt > 1e-6 && dt < 0.2)
                    {
                        t.base_velocity = (t.base - previous_truth_.base) / dt;
                        t.ball_velocity = (t.ball - previous_truth_.ball) / dt;
                    }
                    t.valid         = true;
                    previous_truth_ = t;
                    truth_.writeFromNonRT(t);
                });
            RCLCPP_INFO(
                get_node()->get_logger(),
                "Loaded soccer actor and %zu motions, selection=%s",
                motions_.size(),
                selection_mode_.c_str());
            return controller_interface::CallbackReturn::SUCCESS;
        }
        catch (const std::exception& e)
        {
            RCLCPP_ERROR(get_node()->get_logger(), "Soccer configuration: %s", e.what());
            return controller_interface::CallbackReturn::ERROR;
        }
    }
    controller_interface::InterfaceConfiguration command_interface_configuration() const override
    {
        return { controller_interface::interface_configuration_type::INDIVIDUAL, commandNames() };
    }
    controller_interface::InterfaceConfiguration state_interface_configuration() const override
    {
        std::vector<std::string> ns;
        for (auto t : { "position", "velocity" })
            for (auto& j : joints_)
                ns.push_back(j + "/" + t);
        for (auto t : { "angular_velocity.x", "angular_velocity.y", "angular_velocity.z" })
            ns.push_back("imu/" + std::string(t));
        return { controller_interface::interface_configuration_type::INDIVIDUAL, ns };
    }
    controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State&) override
    {
        auto l = get_node()->get_logger();
        if (!g1_controllers::indexInterfaces(
                l,
                g1_controllers::suffixed(joints_, "position"),
                state_interfaces_,
                positions_) ||
            !g1_controllers::indexInterfaces(
                l,
                g1_controllers::suffixed(joints_, "velocity"),
                state_interfaces_,
                velocities_) ||
            !g1_controllers::indexInterfaces(l, commandNames(), command_interfaces_, commands_) ||
            !g1_controllers::indexInterfaces(
                l,
                std::vector<std::string>{ "imu/angular_velocity.x",
                                          "imu/angular_velocity.y",
                                          "imu/angular_velocity.z" },
                state_interfaces_,
                gyro_))
            return controller_interface::CallbackReturn::ERROR;
        ticks_          = 0;
        selected_valid_ = false;
        finished_       = false;
        startup_time_   = -1;
        obs_.fill(0);
        actions_.fill(0);
        writeTargets(true);
        return controller_interface::CallbackReturn::SUCCESS;
    }
    controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override
    {
        selected_valid_ = false;
        return controller_interface::CallbackReturn::SUCCESS;
    }
    controller_interface::return_type
    update(const rclcpp::Time& time, const rclcpp::Duration&) override
    {
        if (++ticks_ < decimation_)
            return controller_interface::return_type::OK;
        ticks_          = 0;
        const Truth t   = *truth_.readFromRT();
        double      now = time.seconds();
        if (startup_time_ < 0)
            startup_time_ = now;
        if (!t.valid || now - t.arrival > truth_timeout_)
        {
            if (now - startup_time_ < 5)
            {
                writeTargets(true);
                return controller_interface::return_type::OK;
            }
            RCLCPP_ERROR(get_node()->get_logger(), "MuJoCo truth missing/stale: refusing to infer");
            return controller_interface::return_type::ERROR;
        }
        if (now - startup_time_ < warmup_)
        {
            writeTargets(true);
            return controller_interface::return_type::OK;
        }
        if (!selected_valid_)
        {
            const auto& plan = *plan_.readFromRT();
            if (plan.size() != 8)
            {
                writeTargets(true);
                return controller_interface::return_type::OK;
            }
            selected_ = size_t(plan[0]);
            if (selected_ >= motions_.size())
                return controller_interface::return_type::ERROR;
            auto first      = motions_[selected_].position(0, motions_[selected_].anchor);
            alignment_      = { yawRotation(plan[7]),
                                Eigen::Vector3d(plan[1], plan[2], first.z()),
                                first };
            goal_           = Eigen::Vector3d(plan[4], plan[5], plan[6]);
            motion_start_   = t.sim_time;
            selected_valid_ = true;
            RCLCPP_INFO(
                get_node()->get_logger(),
                "START_KICK motion_idx=%zu file=%s (using the motion selected before approach)",
                selected_,
                motions_[selected_].name.c_str());
        }
        auto&  m     = motions_[selected_];
        double frame = std::clamp((t.sim_time - motion_start_) * m.fps, 0.0, double(m.frames - 1));
        size_t f = size_t(frame), next = std::min(f + 1, m.frames - 1);
        double alpha = frame - f;
        if (f == m.frames - 1 && !finished_)
            freeze();
        for (size_t i = 0; i < 29; ++i)
        {
            obs_[i] =
                float((1 - alpha) * m.pos.number(f * 29 + i) + alpha * m.pos.number(next * 29 + i));
            obs_[29 + i] =
                float((1 - alpha) * m.vel.number(f * 29 + i) + alpha * m.vel.number(next * 29 + i));
            auto q = state_interfaces_[positions_[i]].get_optional();
            auto v = state_interfaces_[velocities_[i]].get_optional();
            if (!q || !v || !std::isfinite(*q) || !std::isfinite(*v))
                return controller_interface::return_type::ERROR;
            obs_[73 + i]  = float(*q - defaults_[i]);
            obs_[102 + i] = float(*v);
            obs_[131 + i] = actions_[i];
        }
        auto ref = alignment_.apply(
            (1 - alpha) * m.position(f, m.anchor) + alpha * m.position(next, m.anchor));
        auto refq = alignment_.rotation *
                    m.orientation(f, m.anchor).slerp(alpha, m.orientation(next, m.anchor));
        auto            rel = t.anchor_q.conjugate() * (ref - t.anchor);
        Eigen::Matrix3d r   = (t.anchor_q.conjugate() * refq).toRotationMatrix();
        for (int i = 0; i < 3; ++i)
            obs_[58 + i] = float(rel[i]);
        // Training's matrix[..., :2].reshape(-1): row-major flatten of the first two columns.
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 2; ++col)
                obs_[61 + 2 * row + col] = float(r(row, col));
        Eigen::Vector3d lin     = t.base_q.conjugate() * t.base_velocity,
                        ball    = t.base_q.conjugate() * (t.ball - t.base),
                        ballvel = t.base_q.conjugate() * (t.ball_velocity - t.base_velocity),
                        goal    = t.base_q.conjugate() * (goal_ - t.base);
        for (int i = 0; i < 3; ++i)
        {
            obs_[67 + i]  = float(lin[i]);
            obs_[70 + i]  = float(state_interfaces_[gyro_[i]].get_optional().value_or(0));
            obs_[160 + i] = float(ball[i]);
            obs_[163 + i] = float(ballvel[i]);
            obs_[167 + i] = float(goal[i]);
        }
        obs_[166] = 1;
        if (!std::all_of(obs_.begin(), obs_.end(), [](float v) { return std::isfinite(v); }))
            return controller_interface::return_type::ERROR;
        try
        {
            std::array<int64_t, 2>    shape{ 1, 170 }, idxshape{ 1, 1 };
            float                     index = float(selected_);
            std::array<Ort::Value, 2> inputs{
                Ort::Value::CreateTensor<float>(memory_, obs_.data(), 170, shape.data(), 2),
                Ort::Value::CreateTensor<float>(memory_, &index, 1, idxshape.data(), 2)
            };
            const char* names[]    = { "obs", "time_step" };
            const char* outnames[] = { "actions" };
            auto        output =
                session_->Run(Ort::RunOptions{ nullptr }, names, inputs.data(), 2, outnames, 1);
            auto* data = output[0].GetTensorData<float>();
            for (size_t i = 0; i < 29; ++i)
            {
                if (!std::isfinite(data[i]))
                    throw std::runtime_error("Nonfinite action");
                actions_[i] = data[i];
            }
            writeTargets(false);
        }
        catch (const std::exception& e)
        {
            RCLCPP_ERROR(get_node()->get_logger(), "Soccer inference: %s", e.what());
            return controller_interface::return_type::ERROR;
        }
        return controller_interface::return_type::OK;
    }
};
}  // namespace g1_football
PLUGINLIB_EXPORT_CLASS(g1_football::SoccerController, controller_interface::ControllerInterface)
