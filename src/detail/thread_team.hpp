// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace hjb {
namespace detail {

/// Threads that share the iterations of a loop.
class ThreadTeam {
public:
    /// 0 threads: one per processor.
    explicit ThreadTeam(unsigned threads) {
        if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
        helpers_.reserve(threads);
        try {
            for (unsigned i = 1; i < threads; ++i) helpers_.emplace_back([this] { help(); });
        } catch (const std::system_error&) {   // no more threads to be had: go on with fewer
        }
    }
    ~ThreadTeam() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : helpers_) t.join();
    }
    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;

    /// Calls body(begin, end) for parts of [0, n) until all are done. The parts are the
    /// same for any number of threads: a compiler may treat the first and the last
    /// iterations of a loop differently, and a result must not depend on the computer
    /// that it was made on more than it has to. `body` must not throw. Parts of 1024 suit
    /// iterations that take nanoseconds; give fewer for longer ones.
    template <class Body>
    void run(int n, const Body& body, int part = 1024) {
        std::unique_lock<std::mutex> lock(mutex_);
        call_ = [](const void* b, int begin, int end) { (*static_cast<const Body*>(b))(begin, end); };
        body_ = &body;
        n_ = n;
        next_ = 0;
        part_ = part;
        if (n > part) wake_.notify_all();
        work(lock);
        done_.wait(lock, [this] { return busy_ == 0; });
    }

private:
    /// Takes parts until none is left. Called and left with the lock held.
    void work(std::unique_lock<std::mutex>& lock) {
        ++busy_;
        while (next_ < n_) {
            const int begin = int(next_), end = int(std::min<long long>(n_, next_ + part_));
            next_ = end;
            lock.unlock();
            call_(body_, begin, end);
            lock.lock();
        }
        if (--busy_ == 0) done_.notify_one();
    }
    void help() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            wake_.wait(lock, [this] { return stop_ || next_ < n_; });
            if (stop_) return;
            work(lock);
        }
    }

    std::mutex mutex_;   // guards everything below
    std::condition_variable wake_, done_;
    void (*call_)(const void*, int, int) = nullptr;
    const void* body_ = nullptr;
    long long n_ = 0, next_ = 0;
    int part_ = 1, busy_ = 0;
    bool stop_ = false;
    std::vector<std::thread> helpers_;
};

} // namespace detail
} // namespace hjb
