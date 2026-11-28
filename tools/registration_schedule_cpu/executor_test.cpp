#include "wbpp_registration_frame_executor.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <string>

int main() {
  if (wbpp_registration_requested_threads(nullptr) != 1 || wbpp_registration_requested_threads("0") != 0 ||
      wbpp_registration_requested_threads("18") != 18) throw std::runtime_error("thread configuration parse failed");
  for (const char* invalid : {"", "-1", " -1", "+2", "1x", "2.0", "18446744073709551616"}) {
    bool rejected = false;
    try { wbpp_registration_requested_threads(invalid); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid thread configuration accepted");
  }
  for (std::size_t threads : std::initializer_list<std::size_t>{1, 2, 4, 8, 18}) {
    constexpr std::size_t frames = 18;
    WbppRegistrationFrameExecutor executor(frames, threads);
    std::vector<std::thread::id> owners(frames);
    std::vector<int> visits(frames);
    std::atomic<int> running{0}, maximum{0};
    for (int phase = 0; phase < 100; ++phase) {
      executor.run([&](std::size_t frame) {
        const auto id = std::this_thread::get_id();
        if (phase == 0) owners[frame] = id;
        else if (owners[frame] != id) throw std::runtime_error("frame migrated PTDS");
        const int live = ++running;
        int old = maximum.load();
        while (old < live && !maximum.compare_exchange_weak(old, live)) {}
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        ++visits[frame]; --running;
      });
      if (running != 0) throw std::runtime_error("phase returned before tasks completed");
    }
    for (int n : visits) if (n != 100) throw std::runtime_error("lost frame task");
    if (maximum > int(threads)) throw std::runtime_error("executor exceeded bound");
    // Frame 11 fails first in wall time, but frame 2 must be rethrown after all
    // 18 tasks complete. The same pool then remains usable for cleanup phases.
    std::atomic<int> completed{0};
    bool expected = false;
    try {
      executor.run([&](std::size_t frame) {
        if (frame == 2) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        ++completed;
        if (frame == 2 || frame == 11) throw std::runtime_error(std::to_string(frame));
      });
    } catch (const std::runtime_error& e) { expected = std::string(e.what()) == "2"; }
    if (!expected || completed != int(frames)) throw std::runtime_error("exception order or drain failed");
    executor.run([&](std::size_t) { ++completed; });
    if (completed != int(frames * 2)) throw std::runtime_error("pool did not recover");
  }
  for (auto invalid : std::initializer_list<std::size_t>{0, 19, 189}) {
    bool rejected = false;
    try { WbppRegistrationFrameExecutor invalid_pool(18, invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid thread count accepted");
  }
  std::cout << "executor: 5 thread counts x 100 phases; affinity, bounds, ordered failures and recovery passed\n";
}
