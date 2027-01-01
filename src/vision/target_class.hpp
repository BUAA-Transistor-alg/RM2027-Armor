#pragma once

#include <array>
#include <string_view>

namespace armor {

// A physical robot number, an old training label and a class-head index
// belong to distinct domains. Do not cast any of them to TargetClass.
enum class TargetClass { Unknown, Robot1, Robot3, Robot4, Robot7, Outpost, Base };

inline constexpr std::array<TargetClass, 6> kTargetClasses{TargetClass::Robot1,  TargetClass::Robot3,
                                                           TargetClass::Robot4,  TargetClass::Robot7,
                                                           TargetClass::Outpost, TargetClass::Base};
inline constexpr std::array<std::string_view, 6> kTargetNames{"1", "3", "4", "7", "outpost", "base"};

constexpr TargetClass from_class_index(int i) noexcept {
    return i >= 0 && i < int(kTargetClasses.size()) ? kTargetClasses[i] : TargetClass::Unknown;
}

constexpr TargetClass from_robot_number(int number) noexcept {
    switch (number) {
    case 1:
        return TargetClass::Robot1;
    case 3:
        return TargetClass::Robot3;
    case 4:
        return TargetClass::Robot4;
    case 7:
        return TargetClass::Robot7;
    default:
        return TargetClass::Unknown;
    }
}

constexpr std::string_view class_name(TargetClass type) noexcept {
    for (int i = 0; i < int(kTargetClasses.size()); ++i)
        if (kTargetClasses[i] == type)
            return kTargetNames[i];
    return "unknown";
}

constexpr bool is_vehicle(TargetClass type) noexcept {
    return type == TargetClass::Robot1 || type == TargetClass::Robot3 || type == TargetClass::Robot4 ||
           type == TargetClass::Robot7;
}

// The frozen 41-channel network only has these four outputs.
constexpr bool is_trained(TargetClass type) noexcept {
    return is_vehicle(type);
}

} // namespace armor
