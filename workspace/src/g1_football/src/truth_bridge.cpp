#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <thread>
#include <vector>

#include "g1_football/sensor_frame.hpp"
using namespace grove_g1;
class TruthBridge : public rclcpp::Node
{
    int                                                         server_{ -1 };
    std::thread                                                 worker_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pub_;
    std::atomic<bool>                                           running_{ true };
    bool readAll(int fd, void* dst, size_t count)
    {
        auto* p = static_cast<char*>(dst);
        while (count && running_ && rclcpp::ok())
        {
            pollfd f{ fd, POLLIN, 0 };
            int    ready = poll(&f, 1, 100);
            if (ready == 0)
                continue;
            if (ready < 0)
                return false;
            auto n = recv(fd, p, count, 0);
            if (n <= 0)
                return false;
            p += n;
            count -= n;
        }
        return count == 0;
    }

public:
    explicit TruthBridge()
      : Node("soccer_truth")
    {
        auto path = declare_parameter<std::string>("socket_path", "/tmp/g1_football.sock");
        if (path.size() >= sizeof(sockaddr_un::sun_path))
            throw std::runtime_error("Socket path too long");
        pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
            "/football/truth",
            rclcpp::QoS(1).reliable());
        server_ = socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strcpy(addr.sun_path, path.c_str());
        // Each launch uses its own directory; never unlink another simulation's socket.
        if (bind(server_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) || listen(server_, 1))
            throw std::runtime_error("Cannot bind truth socket " + path);
        worker_ = std::thread([this]() {
            while (running_ && rclcpp::ok())
            {
                pollfd p{ server_, POLLIN, 0 };
                if (poll(&p, 1, 100) <= 0)
                    continue;
                int fd = accept(server_, nullptr, nullptr);
                if (fd < 0)
                    continue;
                while (running_ && rclcpp::ok())
                {
                    SensorFrameHeader h{};
                    if (!readAll(fd, &h, sizeof(h)))
                        break;
                    if (h.magic != kSensorFrameMagic || h.version != kSensorFrameVersion ||
                        h.payload_bytes > 16000000)
                    {
                        RCLCPP_ERROR(get_logger(), "Incompatible MuJoCo sensor protocol");
                        break;
                    }
                    std::vector<char> payload(h.payload_bytes);
                    if (!readAll(fd, payload.data(), payload.size()))
                        break;
                    if (h.kind != uint32_t(SensorFrameKind::ObjectPoses))
                        continue;
                    if (payload.size() % sizeof(ObjectPoseRecord) != 0)
                        break;
                    geometry_msgs::msg::PoseArray msg;
                    msg.header.frame_id = "world";
                    msg.header.stamp    = rclcpp::Time(int64_t(h.sim_time_s * 1e9));
                    msg.poses.resize(4);
                    std::array<bool, 4> found{};
                    for (size_t offset = 0; offset < payload.size();
                         offset += sizeof(ObjectPoseRecord))
                    {
                        ObjectPoseRecord r{};
                        std::memcpy(&r, payload.data() + offset, sizeof(r));
                        r.name[31] = 0;
                        int i      = std::strcmp(r.name, "torso_link") == 0 ? 0 :
                                     std::strcmp(r.name, "pelvis") == 0     ? 1 :
                                     std::strcmp(r.name, "ball") == 0       ? 2 :
                                     std::strcmp(r.name, "goal") == 0       ? 3 :
                                                                              -1;
                        if (i < 0)
                            continue;
                        auto& q         = msg.poses[i];
                        q.position.x    = r.pos[0];
                        q.position.y    = r.pos[1];
                        q.position.z    = r.pos[2];
                        q.orientation.w = r.quat[0];
                        q.orientation.x = r.quat[1];
                        q.orientation.y = r.quat[2];
                        q.orientation.z = r.quat[3];
                        found[i]        = true;
                    }
                    if (found[0] && found[1] && found[2] && found[3])
                        pub_->publish(msg);
                }
                close(fd);
            }
        });
    }
    ~TruthBridge() override
    {
        running_ = false;
        if (worker_.joinable())
            worker_.join();
        if (server_ >= 0)
            close(server_);
    }
};
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    try
    {
        rclcpp::spin(std::make_shared<TruthBridge>());
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "truth bridge: %s\n", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
}
