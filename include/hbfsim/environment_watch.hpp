#pragma once

// Notices changes of a few environment variables without calling getenv() for
// each of them on every kernel launch. changed() reads only the entries it
// remembered: the environ array, its last entry, its terminator and the entry
// of every watched variable that is set. setenv() of a new variable appends an
// entry, setenv() of an existing one replaces its entry, and unsetenv() moves
// later entries down, so each of them changes at least one of these words.
// Only a string modified in place by its owner (putenv) is not noticed.
//
// Not synchronized: use one object per thread, as getenv() itself must not run
// concurrently with setenv().

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>

extern "C" char** environ;

namespace hbfsim {

template <std::size_t Count>
class EnvironmentWatch {
  public:
    explicit constexpr EnvironmentWatch(std::array<const char*, Count> names) noexcept
        : names_(names)
    {
    }

    // True on the first call and whenever a watched variable may have changed
    // since the previous call.
    bool changed() noexcept
    {
        char** const entries = ::environ;
        if (seen_ && entries == entries_ &&
            (entries == nullptr ||
             (entries[count_] == nullptr &&
              (count_ == 0 || entries[count_ - 1] == last_)))) {
            bool same = true;
            for (std::size_t index = 0; index < Count; ++index)
                same = same && (positions_[index] == kAbsent ||
                                entries[positions_[index]] == values_[index]);
            if (same) return false;
        }
        scan(entries);
        return true;
    }

    // Value of the watched variable, or nullptr; as of the last changed().
    const char* value(std::size_t index) const noexcept
    {
        return positions_[index] == kAbsent
                   ? nullptr
                   : values_[index] + std::strlen(names_[index]) + 1;
    }

  private:
    static constexpr std::size_t kAbsent = static_cast<std::size_t>(-1);

    void scan(char** entries) noexcept
    {
        seen_ = true;
        entries_ = entries;
        count_ = 0;
        last_ = nullptr;
        positions_.fill(kAbsent);
        values_.fill(nullptr);
        if (entries == nullptr) return;
        for (; entries[count_] != nullptr; ++count_) {
            last_ = entries[count_];
            for (std::size_t index = 0; index < Count; ++index) {
                const std::size_t length = std::strlen(names_[index]);
                if (positions_[index] == kAbsent &&
                    std::strncmp(last_, names_[index], length) == 0 &&
                    last_[length] == '=') {
                    positions_[index] = count_;
                    values_[index] = last_;
                }
            }
        }
    }

    std::array<const char*, Count> names_;
    std::array<std::size_t, Count> positions_{};
    std::array<const char*, Count> values_{};
    char** entries_{nullptr};
    const char* last_{nullptr};
    std::size_t count_{0};
    bool seen_{false};
};

}  // namespace hbfsim
