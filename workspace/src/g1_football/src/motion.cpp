#include "g1_football/motion.hpp"

#include <minizip/unzip.h>

#include <algorithm>
#include <cstring>
#include <regex>
#include <stdexcept>
namespace g1_football
{
Array loadArray(const std::filesystem::path& file, const std::string& key)
{
    unzFile z = unzOpen64(file.c_str());
    if (!z)
        throw std::runtime_error("Cannot open NPZ: " + file.string());
    struct Guard
    {
        unzFile z;
        ~Guard() { unzClose(z); }
    } guard{ z };
    if (unzLocateFile(z, (key + ".npy").c_str(), 1) != UNZ_OK)
        throw std::runtime_error("Missing NPZ key " + key);
    unz_file_info64 info{};
    unzGetCurrentFileInfo64(z, &info, nullptr, 0, nullptr, 0, nullptr, 0);
    if (info.uncompressed_size > 100000000 || unzOpenCurrentFile(z) != UNZ_OK)
        throw std::runtime_error("Invalid NPZ member");
    std::vector<unsigned char> raw(info.uncompressed_size);
    size_t                     done = 0;
    while (done < raw.size())
    {
        int n = unzReadCurrentFile(z, raw.data() + done, raw.size() - done);
        if (n <= 0)
            throw std::runtime_error("Truncated NPZ");
        done += n;
    }
    if (unzCloseCurrentFile(z) != UNZ_OK)
        throw std::runtime_error("NPZ CRC mismatch");
    if (raw.size() < 12 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("Invalid NPY");
    size_t offset = raw[6] == 1 ? 10 : 12;
    size_t length = raw[8] + (size_t(raw[9]) << 8);
    if (offset == 12)
        length += (size_t(raw[10]) << 16) + (size_t(raw[11]) << 24);
    if (offset + length > raw.size())
        throw std::runtime_error("Invalid NPY header length");
    std::string h(reinterpret_cast<char*>(raw.data() + offset), length);
    std::smatch match;
    Array       a;
    if (!std::regex_search(h, match, std::regex("'descr':\\s*'([^']+)'")))
        throw std::runtime_error("Missing dtype");
    a.dtype      = match[1];
    bool fortran = h.find("True") != std::string::npos;
    if (!std::regex_search(h, match, std::regex("'shape':\\s*\\(([^)]*)\\)")))
        throw std::runtime_error("Missing shape");
    std::string dims = match[1];
    std::regex  number("[0-9]+");
    for (auto i = std::sregex_iterator(dims.begin(), dims.end(), number);
         i != std::sregex_iterator();
         ++i)
        a.shape.push_back(std::stoul(i->str()));
    a.bytes.assign(raw.begin() + offset + length, raw.end());
    if (fortran && a.shape.size() > 1)
    {
        size_t count = 1;
        for (auto d : a.shape)
            count *= d;
        if (count == 0 || a.bytes.size() % count)
            throw std::runtime_error("Invalid Fortran NPY length");
        size_t width = a.bytes.size() / count;
        auto   src   = a.bytes;
        for (size_t c = 0; c < count; ++c)
        {
            size_t              rem = c, f = 0;
            std::vector<size_t> coords(a.shape.size());
            for (size_t j = a.shape.size(); j-- > 0;)
            {
                coords[j] = rem % a.shape[j];
                rem /= a.shape[j];
            }
            size_t stride = 1;
            for (size_t j = 0; j < a.shape.size(); ++j)
            {
                f += coords[j] * stride;
                stride *= a.shape[j];
            }
            std::memcpy(a.bytes.data() + c * width, src.data() + f * width, width);
        }
    }
    return a;
}
float Array::number(size_t i) const
{
    if (dtype != "<f4" && dtype != "<i8")
        throw std::runtime_error("Unexpected numeric dtype " + dtype);
    const size_t width = dtype == "<f4" ? 4 : 8;
    if ((i + 1) * width > bytes.size())
        throw std::out_of_range("NPY index");
    if (width == 4)
    {
        float v;
        std::memcpy(&v, bytes.data() + i * width, width);
        return v;
    }
    int64_t v;
    std::memcpy(&v, bytes.data() + i * width, width);
    return static_cast<float>(v);
}
std::vector<std::string> Array::strings() const
{
    if (dtype.substr(0, 2) != "<U")
        throw std::runtime_error("Expected Unicode NPY");
    size_t                   width = std::stoul(dtype.substr(2));
    std::vector<std::string> out;
    for (size_t start = 0; start < bytes.size(); start += width * 4)
    {
        std::string s;
        for (size_t j = 0; j < width; ++j)
        {
            uint32_t c;
            std::memcpy(&c, bytes.data() + start + 4 * j, 4);
            if (c == 0)
                break;
            if (c > 127)
                throw std::runtime_error("Non-ASCII motion name");
            s += char(c);
        }
        out.push_back(s);
    }
    return out;
}
Motion::Motion(const std::filesystem::path& path, const std::vector<std::string>& joints)
  : name(path.filename())
  , fps(loadArray(path, "fps").number(0))
  , pos(loadArray(path, "joint_pos"))
  , vel(loadArray(path, "joint_vel"))
  , body_pos(loadArray(path, "body_pos_w"))
  , body_quat(loadArray(path, "body_quat_w"))
{
    if (loadArray(path, "joint_names").strings() != joints)
        throw std::runtime_error("Motion joint order differs: " + name);
    auto ns    = loadArray(path, "body_names").strings();
    auto index = [&](const std::string& n) {
        auto it = std::find(ns.begin(), ns.end(), n);
        if (it == ns.end())
            throw std::runtime_error("Missing body " + n);
        return size_t(it - ns.begin());
    };
    anchor = index("torso_link");
    foot   = index(loadArray(path, "kick_leg").strings().at(0) + "_ankle_roll_link");
    frames = pos.shape.at(0);
    bodies = ns.size();
    if (frames < 2 || fps <= 0 || pos.shape != std::vector<size_t>{ frames, 29 } ||
        vel.shape != pos.shape || body_pos.shape != std::vector<size_t>{ frames, bodies, 3 } ||
        body_quat.shape != std::vector<size_t>{ frames, bodies, 4 })
        throw std::runtime_error("Invalid motion shape");
}
Eigen::Vector3d Motion::position(size_t f, size_t b) const
{
    size_t o = (f * bodies + b) * 3;
    return { body_pos.number(o), body_pos.number(o + 1), body_pos.number(o + 2) };
}
Eigen::Quaterniond Motion::orientation(size_t f, size_t b) const
{
    size_t o = (f * bodies + b) * 4;
    return Eigen::Quaterniond(
               body_quat.number(o),
               body_quat.number(o + 1),
               body_quat.number(o + 2),
               body_quat.number(o + 3))
        .normalized();
}
double yaw(const Eigen::Quaterniond& q)
{
    return std::atan2(2 * (q.w() * q.z() + q.x() * q.y()), 1 - 2 * (q.y() * q.y() + q.z() * q.z()));
}
Eigen::Quaterniond yawRotation(double a)
{
    return Eigen::Quaterniond(Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()));
}
Eigen::Vector3d Alignment::apply(const Eigen::Vector3d& p) const
{
    return origin + rotation * (p - motion_origin);
}
Alignment align(const Motion& m, const Eigen::Vector3d& p, const Eigen::Quaterniond& q)
{
    auto first = m.position(0, m.anchor);
    return { yawRotation(yaw(q) - yaw(m.orientation(0, m.anchor))),
             Eigen::Vector3d(p.x(), p.y(), first.z()),
             first };
}
double endpointDistance(const Motion& m, const Alignment& a, const Eigen::Vector3d& ball, bool foot)
{
    auto endpoint = a.apply(m.position(m.frames - 1, foot ? m.foot : m.anchor));
    return (endpoint - ball).head<2>().norm();
}
}  // namespace g1_football
