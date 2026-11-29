// Generated from XML; do not edit.
#pragma once
#include <array>
namespace football_amp {
struct Bone { const char* name; int parent; std::array<double, 3> offset; };
inline constexpr std::array<Bone, 15> bones = {{
    {"pelvis", -1, {0, 0, 0}},
    {"torso", 0, {0.0, 0.0, 0.236151}},
    {"head", 1, {0.0, 0.0, 0.223894}},
    {"right_upper_arm", 1, {-0.02405, -0.18311, 0.2435}},
    {"right_lower_arm", 3, {0.0, 0.0, -0.274788}},
    {"right_hand", 4, {0.0, 0.0, -0.258947}},
    {"left_upper_arm", 1, {-0.02405, 0.18311, 0.2435}},
    {"left_lower_arm", 6, {0.0, 0.0, -0.274788}},
    {"left_hand", 7, {0.0, 0.0, -0.258947}},
    {"right_thigh", 0, {0.0, -0.084887, 0.0}},
    {"right_shin", 9, {0.0, 0.0, -0.421546}},
    {"right_foot", 10, {0.0, 0.0, -0.40987}},
    {"left_thigh", 0, {0.0, 0.084887, 0.0}},
    {"left_shin", 12, {0.0, 0.0, -0.421546}},
    {"left_foot", 13, {0.0, 0.0, -0.40987}},
}};
inline constexpr std::array<double, 3> initial_placement = {0.0, 0.0, 1.0};
}
