// Shoots at random points between the posts and measures how smoothly the robot moves.
// The same test as aim_test in smoothkick/evaluate.py, with none of its code.
//
//   ./smoothness models 1000        (folder, number of shots)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "player.hpp"

namespace {

constexpr double kHandBack = 0.5;  // seconds after the kick until which the policy is in control
constexpr double kBackMin = 1.0, kBackMax = 3.5, kSide = 2.5, kJointNoise = 0.03;
constexpr double kAimHalfWidth = 3.0;

using Targets = std::array<double, kJoints>;

struct Shot {
    bool fell = false;
    double crossed_at = NAN;        // y of the ball on the goal line
    std::vector<Targets> targets;   // one per decision of the policy
};

struct Jitter {
    double sum = 0;
    long count = 0;

    void add(const std::vector<Targets>& x) {
        const double dt3 = kControlStep * kControlStep * kControlStep;
        for (std::size_t t = 3; t < x.size(); ++t)
            for (int j = 0; j < kJoints; ++j, ++count)
                sum += std::abs(x[t][j] - 3 * x[t - 1][j] + 3 * x[t - 2][j] - x[t - 3][j]) / dt3;
    }
};

double largest_step(const std::vector<Targets>& x) {
    double largest = 0;
    for (std::size_t t = 1; t < x.size(); ++t)
        for (int j = 0; j < kJoints; ++j) largest = std::max(largest, std::abs(x[t][j] - x[t - 1][j]));
    return largest;
}

double median(std::vector<double> x) {
    if (x.empty()) return NAN;
    std::sort(x.begin(), x.end());
    const std::size_t half = x.size() / 2;
    return x.size() % 2 ? x[half] : (x[half - 1] + x[half]) / 2;
}

bool fallen(const mjData* d) {
    const double x = d->qpos[4], y = d->qpos[5];
    return d->qpos[2] < 0.45 || 2 * (x * x + y * y) - 1 > -0.6;
}

Shot shoot(const mjModel* m, mjData* d, Player& player, double aim) {
    const int physics_steps = static_cast<int>(std::lround(kControlStep / m->opt.timestep));
    Shot shot;
    double since_kick = 0;
    for (int step = 0; step * kControlStep < kTimeLimit; ++step) {
        player.act(d, aim);
        if (since_kick <= kHandBack) {
            Targets now;
            std::copy_n(d->ctrl, kJoints, now.begin());
            shot.targets.push_back(now);
        }
        if (player.kicked()) since_kick += kControlStep;
        for (int k = 0; k < physics_steps; ++k) mj_step(m, d);
        player.observe_result(d, aim);

        const double* ball = d->qpos + kBallPos;
        const double* v = d->qvel + kBallVel;
        shot.fell = fallen(d);
        if (ball[0] >= kGoalDistance) shot.crossed_at = ball[1];
        const bool stopped = player.kicked() && std::hypot(v[0], v[1], v[2]) < 0.3;
        if (shot.fell || stopped || ball[0] >= kGoalDistance) break;
    }
    return shot;
}

int number_of_shots(const std::string& text) {
    std::size_t used = 0;
    int shots = 0;
    try {
        shots = std::stoi(text, &used);
    } catch (const std::logic_error&) {
    }
    if (used != text.size() || shots < 1)
        throw std::runtime_error("The number of shots must be 1 or more, not " + text);
    return shots;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string folder = argc > 1 ? argv[1] : "models";
    const int shots = number_of_shots(argc > 2 ? argv[2] : "1000");

    char error[500];
    const std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
        mj_loadXML((folder + "/scene.xml").c_str(), nullptr, error, sizeof error), mj_deleteModel);
    if (!m) throw std::runtime_error(error);
    const std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()), mj_deleteData);

    Player player(folder);
    std::mt19937_64 engine(0);
    const auto uniform = [&engine](double low, double high) {
        return std::uniform_real_distribution<double>(low, high)(engine);
    };

    Jitter jitter;
    std::vector<double> errors, largest;
    int fell = 0, close = 0;
    for (int i = 0; i < shots; ++i) {
        mj_resetDataKeyframe(m.get(), d.get(), 0);
        d->qpos[0] = -uniform(kBackMin, kBackMax);
        d->qpos[1] = uniform(-kSide, kSide);
        for (int j = 0; j < kJoints; ++j) d->qpos[7 + j] += uniform(-kJointNoise, kJointNoise);
        player.reset(uniform(0, 0.8));
        const double aim = uniform(-kAimHalfWidth, kAimHalfWidth);

        const Shot shot = shoot(m.get(), d.get(), player, aim);
        jitter.add(shot.targets);
        largest.push_back(largest_step(shot.targets));
        fell += shot.fell;
        if (std::isfinite(shot.crossed_at)) {
            errors.push_back(std::abs(shot.crossed_at - aim));
            close += errors.back() < 0.5;
        }
    }

    std::printf("{\"shots\": %d, \"arrived\": %.4f, \"aim_error\": %.4f, \"within_half_metre\": %.4f, "
                "\"fell\": %.4f, \"target_jitter\": %.1f, \"largest_step\": %.4f}\n",
                shots, static_cast<double>(errors.size()) / shots, median(errors),
                static_cast<double>(close) / shots, static_cast<double>(fell) / shots,
                jitter.sum / jitter.count, median(largest));
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
