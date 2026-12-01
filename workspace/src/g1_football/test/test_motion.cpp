#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include "g1_football/motion.hpp"
using namespace g1_football;
TEST(Motion, EveryArchiveLoadsAndMatchesJointOrder)
{
    auto   sem   = YAML::LoadFile(FOOTBALL_SOURCE "/policy/soccer.yaml");
    auto   js    = sem["semantic"]["actions"][0]["joint_names"].as<std::vector<std::string>>();
    size_t count = 0;
    for (auto& entry : std::filesystem::directory_iterator(FOOTBALL_SOURCE "/soccer_standard_data"))
    {
        Motion m(entry.path(), js);
        EXPECT_EQ(m.fps, 50);
        EXPECT_EQ(m.bodies, 30);
        EXPECT_TRUE(m.position(0, m.anchor).allFinite());
        EXPECT_NEAR(m.orientation(0, m.anchor).norm(), 1, 1e-6);
        ++count;
    }
    EXPECT_EQ(count, 10);
}
TEST(Motion, EndpointSelectionIsInvariantToWorldYawAndTranslation)
{
    auto   sem = YAML::LoadFile(FOOTBALL_SOURCE "/policy/soccer.yaml");
    auto   js  = sem["semantic"]["actions"][0]["joint_names"].as<std::vector<std::string>>();
    Motion m(FOOTBALL_SOURCE "/soccer_standard_data/soccer-standard-001_right.npz", js);
    auto   a    = align(m, { 3, -4, 0.9 }, yawRotation(1.3));
    auto   ball = a.apply(m.position(m.frames - 1, m.foot));
    EXPECT_NEAR(endpointDistance(m, a, ball, true), 0, 1e-9);
    auto origin = a.apply(m.position(0, m.anchor));
    EXPECT_NEAR(origin.x(), 3, 1e-9);
    EXPECT_NEAR(origin.y(), -4, 1e-9);
    EXPECT_THROW(
        Motion(FOOTBALL_SOURCE "/soccer_standard_data/soccer-standard-001_right.npz", {}),
        std::runtime_error);
}
