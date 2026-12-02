#include <mujoco/mujoco.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <regex>
#include <sstream>
std::string read(const std::filesystem::path& p)
{
    std::ifstream in(p);
    if (!in)
        throw std::runtime_error("Cannot read " + p.string());
    return { std::istreambuf_iterator<char>(in), {} };
}
void write(const std::filesystem::path& p, const std::string& s)
{
    std::ofstream out(p);
    out << s;
    if (!out)
        throw std::runtime_error("Cannot write " + p.string());
}
int main(int argc, char** argv)
{
    try
    {
        if (argc != 6)
            throw std::runtime_error(
                "usage: spawn_ball run_directory model_xml package_share seed config_yaml");
        std::filesystem::path run = argv[1], model = argv[2], share = argv[3];
        std::filesystem::create_directories(run);
        auto cfg   = YAML::LoadFile(argv[5]);
        auto robot = read(model);
        robot      = std::regex_replace(
            robot,
            std::regex("meshdir=\"meshes\""),
            "meshdir=\"" + (model.parent_path() / "meshes").string() + "\"");
        robot = std::regex_replace(
            robot,
            std::regex("(<body name=\"pelvis\" pos=\")[^\"]+"),
            "<body name=\"pelvis\" pos=\"0 0 0.76");
        write(run / "robot.xml", robot);
        auto               p        = cfg["kick_controller"]["ros__parameters"];
        auto               js       = p["joints"].as<std::vector<std::string>>();
        auto               defaults = p["default_joint_position"].as<std::vector<double>>();
        std::ostringstream eq;
        eq << "<equality><weld name=\"pelvis_startup_hold\" body1=\"pelvis\"/>";
        for (size_t i = 0; i < js.size(); ++i)
            eq << "<joint name=\"startup_hold_" << js[i] << "\" joint1=\"" << js[i]
               << "\" polycoef=\"" << defaults[i] << " 0 0 0 0\"/>";
        eq << "</equality>";
        std::string scene = "<mujoco model=\"football\"><include file=\"robot.xml\"/><option "
                            "timestep=\"0.002\"/><worldbody><light pos=\"0 0 3\"/><geom "
                            "name=\"floor\" type=\"plane\" size=\"10 10 0.1\" rgba=\"0.12 0.4 0.16 "
                            "1\" friction=\"0.6 0.005 0.0001\"/></worldbody>" +
                            eq.str() + "</mujoco>";
        write(run / "initial.xml", scene);
        char     error[2048]{};
        mjModel* m = mj_loadXML((run / "initial.xml").c_str(), nullptr, error, sizeof(error));
        if (!m)
            throw std::runtime_error(error);
        mjData* d = mj_makeData(m);
        for (size_t i = 0; i < js.size(); ++i)
        {
            int j = mj_name2id(m, mjOBJ_JOINT, js[i].c_str());
            if (j < 0)
                throw std::runtime_error("Missing robot joint");
            d->qpos[m->jnt_qposadr[j]] = defaults[i];
        }
        mj_forward(m, d);
        int                body = mj_name2id(m, mjOBJ_BODY, "pelvis");
        Eigen::Quaterniond q(
            d->xquat[4 * body],
            d->xquat[4 * body + 1],
            d->xquat[4 * body + 2],
            d->xquat[4 * body + 3]);
        double heading =
            std::atan2(2 * (q.w() * q.z() + q.x() * q.y()), 1 - 2 * (q.y() * q.y() + q.z() * q.z()));
        long         seed = std::stol(argv[4]);
        std::mt19937 gen(seed < 0 ? std::random_device{}() : unsigned(seed));
        double       x = std::uniform_real_distribution<double>(2.0, 3.0)(gen),
               y       = std::uniform_real_distribution<double>(-1.0, 1.0)(gen);
        double wx      = d->xpos[3 * body] + std::cos(heading) * x - std::sin(heading) * y,
               wy      = d->xpos[3 * body + 1] + std::sin(heading) * x + std::cos(heading) * y;
        auto               ball = read(share / "football_description/ball.xml");
        std::ostringstream pos;
        pos << "<body name=\"ball\" pos=\"" << wx << " " << wy << " 0.11\"";
        ball =
            std::regex_replace(ball, std::regex("<body name=\"ball\" pos=\"[^\"]+\""), pos.str());
        write(run / "ball.xml", ball);
        scene.insert(scene.rfind("</mujoco>"), "<include file=\"ball.xml\"/>");
        // Visual-only world goal: initial pelvis + 5 m along its heading, no contact forces.
        double             gx = d->xpos[3 * body] + 5.0 * std::cos(heading);
        double             gy = d->xpos[3 * body + 1] + 5.0 * std::sin(heading);
        std::ostringstream goal;
        goal << "<worldbody><body name=\"goal\" pos=\"" << gx << " " << gy << " 0\">"
             << "<geom name=\"goal_marker\" type=\"cylinder\" size=\"0.25 0.008\" pos=\"0 0 "
                "0.012\" rgba=\"1 0.6 0 0.8\" contype=\"0\" conaffinity=\"0\"/>"
             << "<geom name=\"goal_flagpole\" type=\"cylinder\" size=\"0.012 0.5\" pos=\"0 0 0.5\" "
                "rgba=\"1 0.6 0 0.8\" contype=\"0\" conaffinity=\"0\"/>"
             << "<geom name=\"goal_flag\" type=\"box\" size=\"0.15 0.01 0.09\" pos=\"0.15 0 0.9\" "
                "rgba=\"1 0.2 0 1\" contype=\"0\" conaffinity=\"0\"/>"
             << "</body></worldbody>";
        scene.insert(scene.rfind("</mujoco>"), goal.str());
        write(run / "scene.xml", scene);
        mj_deleteData(d);
        mj_deleteModel(m);
        m = mj_loadXML((run / "scene.xml").c_str(), nullptr, error, sizeof(error));
        if (!m)
            throw std::runtime_error(error);
        mj_deleteModel(m);
        std::ostringstream sensor;
        sensor << "enabled: true\nrate_hz: 50.0\nazimuth_steps: 1\nelevation_steps: 1\nrange_max: "
                  "1.0\nimu_rate_hz: 200.0\ncameras: []\nobject_bodies: [torso_link, pelvis, "
                  "ball, goal]\nsocket_path: "
               << (run / "truth.sock").string() << "\n";
        write(run / "sensors.yaml", sensor.str());
        std::cout << "Ball spawned: body xy=(" << x << ", " << y << "), world=(" << wx << ", " << wy
                  << ", 0.11), scene=" << (run / "scene.xml") << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "spawn_ball: " << e.what() << std::endl;
        return 1;
    }
}
