#pragma once
#include <Eigen/Geometry>
#include <array>
#include <filesystem>
#include <string>
#include <vector>
namespace g1_football
{
struct Array
{
    std::vector<size_t>        shape;
    std::string                dtype;
    std::vector<unsigned char> bytes;
    float                      number(size_t i) const;
    std::vector<std::string>   strings() const;
};
Array loadArray(const std::filesystem::path& file, const std::string& key);
struct Motion
{
    std::string        name;
    double             fps;
    size_t             frames, bodies, anchor, foot;
    Array              pos, vel, body_pos, body_quat;
    Eigen::Vector3d    position(size_t frame, size_t body) const;
    Eigen::Quaterniond orientation(size_t frame, size_t body) const;
    Motion(const std::filesystem::path& path, const std::vector<std::string>& joints);
};
double             yaw(const Eigen::Quaterniond& q);
Eigen::Quaterniond yawRotation(double angle);
struct Alignment
{
    Eigen::Quaterniond rotation;
    Eigen::Vector3d    origin;
    Eigen::Vector3d    motion_origin;
    Eigen::Vector3d    apply(const Eigen::Vector3d& p) const;
};
Alignment
align(const Motion& motion, const Eigen::Vector3d& position, const Eigen::Quaterniond& orientation);
double endpointDistance(
    const Motion& motion, const Alignment& alignment, const Eigen::Vector3d& ball, bool use_foot);
}  // namespace g1_football
