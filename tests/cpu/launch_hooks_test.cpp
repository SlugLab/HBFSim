#include "../../src/cuda_runtime/launch_hooks.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "launch_hooks CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

struct Recorder {
    std::vector<std::string> calls;
    std::string tag;
    int result{0};
    std::string kernel_seen;
};

int record(const hbfsim_launch_hook_info_v1* info, void* state)
{
    auto* recorder = static_cast<Recorder*>(state);
    recorder->calls.push_back(recorder->tag);
    recorder->kernel_seen = info->kernel != nullptr ? info->kernel : "";
    return recorder->result;
}

int throwing(const hbfsim_launch_hook_info_v1*, void*)
{
    throw std::runtime_error("hook failure");
}

hbfsim::launch_hooks::Registry* nested_registry = nullptr;
int nested_add_result = 0;
int nested_remove_result = 0;

int nested(const hbfsim_launch_hook_info_v1*, void*)
{
    std::uint64_t id = 0;
    nested_add_result = nested_registry->add("inner", record, nullptr, &id);
    nested_remove_result = nested_registry->remove(1);
    return 0;
}

std::atomic<bool> slow_entered{false};
std::atomic<bool> slow_in_flight{false};

int slow(const hbfsim_launch_hook_info_v1*, void*)
{
    slow_in_flight = true;
    slow_entered = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    slow_in_flight = false;
    return 0;
}

hbfsim_launch_hook_info_v1 info_for(const char* kernel)
{
    hbfsim_launch_hook_info_v1 info{};
    info.struct_bytes = sizeof(info);
    info.module_id = "ptx:test";
    info.kernel = kernel;
    return info;
}

}  // namespace

int main()
{
    using hbfsim::launch_hooks::Registry;
    {
        Registry registry;
        CHECK(registry.empty());
        CHECK(registry.run(info_for("k"), nullptr));
    }
    {
        Registry registry;
        Recorder shared;
        Recorder first{.tag = "first"};
        Recorder second{.tag = "second"};
        std::uint64_t first_id = 0;
        std::uint64_t second_id = 0;
        CHECK(registry.add("first", record, &first, &first_id) == 0);
        CHECK(registry.add("second", record, &second, &second_id) == 0);
        CHECK(first_id != 0 && second_id != 0 && first_id != second_id);
        CHECK(!registry.empty());
        CHECK(registry.run(info_for("kernel_a"), nullptr));
        CHECK(first.calls.size() == 1 && second.calls.size() == 1);
        CHECK(first.kernel_seen == "kernel_a");

        // The first failing hook stops the run and is named.
        first.result = 7;
        std::string failed;
        CHECK(!registry.run(info_for("kernel_b"), &failed));
        CHECK(failed == "first");
        CHECK(first.calls.size() == 2 && second.calls.size() == 1);

        // Removal.
        CHECK(registry.remove(first_id) == 0);
        CHECK(registry.remove(first_id) == -1);
        CHECK(registry.run(info_for("kernel_c"), nullptr));
        CHECK(first.calls.size() == 2 && second.calls.size() == 2);
        CHECK(registry.remove(second_id) == 0);
        CHECK(registry.empty());
        (void)shared;
    }
    {
        Registry registry;
        CHECK(registry.add("null", nullptr, nullptr, nullptr) == -1);
        Recorder recorder;
        CHECK(registry.add(nullptr, record, &recorder, nullptr) == -1);
        CHECK(registry.add("no-id", record, &recorder, nullptr) == 0);
        CHECK(registry.run(info_for("k"), nullptr));
        CHECK(recorder.calls.size() == 1);
    }
    {
        // A throwing hook counts as a failure.
        Registry registry;
        CHECK(registry.add("thrower", throwing, nullptr, nullptr) == 0);
        std::string failed;
        CHECK(!registry.run(info_for("k"), &failed));
        CHECK(failed == "thrower");
    }
    {
        // Hooks cannot change the registry while it runs them.
        Registry registry;
        nested_registry = &registry;
        CHECK(registry.add("nested", nested, nullptr, nullptr) == 0);
        CHECK(registry.run(info_for("k"), nullptr));
        CHECK(nested_add_result == -2);
        CHECK(nested_remove_result == -2);
    }
    {
        // remove() waits for calls in flight.
        Registry registry;
        std::uint64_t id = 0;
        CHECK(registry.add("slow", slow, nullptr, &id) == 0);
        std::thread runner([&] { (void)registry.run(info_for("k"), nullptr); });
        while (!slow_entered) std::this_thread::yield();
        CHECK(registry.remove(id) == 0);
        CHECK(!slow_in_flight);
        runner.join();
    }
    {
        // The exported C entry points use the process registry.
        Recorder recorder{.tag = "c"};
        std::uint64_t id = 0;
        CHECK(hbfsim_launch_hook_register_v1("c-api", record, &recorder, &id) == 0);
        CHECK(hbfsim::launch_hooks::process_registry().run(info_for("k"), nullptr));
        CHECK(recorder.calls.size() == 1);
        CHECK(hbfsim_launch_hook_unregister_v1(id) == 0);
        CHECK(hbfsim::launch_hooks::process_registry().empty());
    }
    if (failures != 0) {
        std::cerr << failures << " launch_hooks check(s) failed\n";
        return 1;
    }
    std::cout << "launch_hooks: all checks passed\n";
    return 0;
}
