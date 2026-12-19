#ifndef PS3_PORT_RUNTIME_PS3_STD_THREAD_SHIM_H
#define PS3_PORT_RUNTIME_PS3_STD_THREAD_SHIM_H

// =============================================================================
// C++20 <thread> / <mutex> / <condition_variable> Native PS3 LV2 Shim
// for powerpc64-ps3-elf GCC 13.2.0 (single-threaded libstdc++ configuration)
// =============================================================================
//
// Background:
//   The PSL1GHT ppu-g++ 13.2.0 toolchain builds libstdc++ with thread model
//   "single" (_GLIBCXX_HAS_GTHREADS is undefined). As a result:
//     - <mutex> omits std::mutex, std::recursive_mutex, std::timed_mutex,
//       std::recursive_timed_mutex, and provides a non-thread-safe std::once_flag.
//     - <condition_variable> omits std::cv_status, std::condition_variable,
//       and std::condition_variable_any.
//     - <thread> provides only a stub std::thread that cannot spawn threads and
//       always returns thread::id(1) from this_thread::get_id().
//
// Usage:
//   Force-include this header on the compiler command line:
//     -include /path/to/ps3-port/runtime/ps3_std_thread_shim.h
//   (or #include it BEFORE <thread>, <mutex>, or <condition_variable>).
//
// Linker requirements:
//   Links directly against PSL1GHT's native LV2 library: -llv2 (and -lrt for
//   gettimeofday used by std::chrono). Does NOT require -lpthread or
//   pthread_init().
//
// Implementation notes:
//   - std::mutex / std::recursive_mutex / std::timed_mutex /
//     std::recursive_timed_mutex use PS3 LV2 lightweight mutexes (sys_lwmutex_t),
//     providing a user-space atomic fast path on uncontended locks and constexpr
//     default construction via atomic lazy initialization.
//   - std::condition_variable / std::condition_variable_any use an internal
//     sys_lwmutex_t + sys_lwcond_t pair (lock order: user_mutex -> internal_mtx),
//     preventing lost wakeups, supporting sequential mutex reuse and arbitrary
//     lockables, and making immediate destroy-after-wake race-free.
//   - std::thread uses sysThreadCreate / sysThreadJoin / sysThreadDetach /
//     sysThreadExit with 256 KiB default stack (override via
//     -DPS3_STD_THREAD_STACK_SIZE=...) and inherits the caller's PPU priority.
// =============================================================================

#if defined(__cplusplus) && (defined(__PS3__) || defined(__PPU__))

#include <bits/c++config.h>

#ifndef _GLIBCXX_HAS_GTHREADS

#ifdef _GLIBCXX_THREAD_H
#  error "ps3_std_thread_shim.h must be included before <thread> (use -include ps3_std_thread_shim.h)"
#endif

// Include standard headers that do not pull in <thread>, <mutex>, or <condition_variable>.
#include <atomic>
#include <cerrno>
#include <chrono>
#include <compare>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iosfwd>
#include <memory>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

#include <bits/functexcept.h>
#include <bits/functional_hash.h>
#include <bits/invoke.h>
#include <bits/std_mutex.h>    // defer_lock, try_to_lock, adopt_lock, lock_guard
#include <bits/unique_lock.h>  // unique_lock, swap(unique_lock&, unique_lock&)

// Include PSL1GHT native LV2 thread, lightweight mutex/condvar, and time APIs.
#if defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wuninitialized"
#  pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <lv2/mutex.h>
#include <lv2/cond.h>
#include <sys/thread.h>
#include <sys/systime.h>
#if defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif

// Prevent libstdc++ single-threaded stubs from redefining std::thread,
// std::this_thread, std::condition_variable, or non-thread-safe std::once_flag.
#ifndef _GLIBCXX_THREAD_H
#  define _GLIBCXX_THREAD_H 1
#endif
#ifndef _GLIBCXX_THIS_THREAD_SLEEP_H
#  define _GLIBCXX_THIS_THREAD_SLEEP_H 1
#endif
#ifndef _GLIBCXX_THREAD
#  define _GLIBCXX_THREAD 1
#endif
#ifndef _GLIBCXX_CONDITION_VARIABLE
#  define _GLIBCXX_CONDITION_VARIABLE 1
#endif
#ifndef _GLIBCXX_MUTEX
#  define _GLIBCXX_MUTEX 1
#  define _PS3_SHIM_DEFINE_MUTEX_ALGO 1
#endif

#ifndef PS3_STD_THREAD_STACK_SIZE
#  define PS3_STD_THREAD_STACK_SIZE (256u * 1024u)
#endif

#ifndef PS3_STD_THREAD_DEFAULT_PRIORITY
#  define PS3_STD_THREAD_DEFAULT_PRIORITY 1001
#endif

namespace __ps3_thread_detail
{

constexpr u32 kLv2TimedOut = 0x8001000Bu;
constexpr double kMaxWaitSliceSeconds = 3600.0 * 24.0 * 365.0; // 1 year cap

template<typename _Rep, typename _Period>
inline u64 duration_to_usec_clamped(const std::chrono::duration<_Rep, _Period>& __d) noexcept
{
    const double __sec_f = std::chrono::duration<double>(__d).count();
    if (__sec_f <= 0.0)
        return 0ull;
    if (__sec_f >= kMaxWaitSliceSeconds)
        return static_cast<u64>(3600ull * 24ull * 365ull * 1000000ull);
    const auto __s = std::chrono::duration_cast<std::chrono::seconds>(__d);
    const auto __ns = std::chrono::duration_cast<std::chrono::nanoseconds>(__d - __s);
    const int64_t __sc = __s.count();
    const int64_t __nsc = __ns.count();
    u64 __us = ((__sc > 0) ? static_cast<u64>(__sc) * 1000000ull : 0ull)
             + ((__nsc > 0) ? static_cast<u64>((__nsc + 999ll) / 1000ll) : 0ull);
    return (__us == 0ull) ? 1ull : __us;
}

template<typename _Clock, typename _Rep, typename _Period>
inline typename _Clock::time_point
make_clamped_deadline(const std::chrono::duration<_Rep, _Period>& __rtime) noexcept
{
    const auto __now = _Clock::now();
    const double __sec_f = std::chrono::duration<double>(__rtime).count();
    if (__sec_f <= 0.0)
        return __now;
    if (__sec_f >= kMaxWaitSliceSeconds)
    {
        return __now + std::chrono::duration_cast<typename _Clock::duration>(
                           std::chrono::seconds(3600ll * 24ll * 365ll));
    }
    const auto __dur = std::chrono::duration_cast<typename _Clock::duration>(__rtime);
    auto __deadline = __now + __dur;
    if (__deadline == __now)
        __deadline += typename _Clock::duration(1);
    return __deadline;
}

inline void lv2_sleep_usec(u64 __total_us) noexcept
{
    while (__total_us >= 1000000ull)
    {
        const u64 __secs = __total_us / 1000000ull;
        const u32 __chunk = (__secs > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<u32>(__secs);
        ::sysSleep(__chunk);
        __total_us -= static_cast<u64>(__chunk) * 1000000ull;
    }
    if (__total_us > 0ull)
    {
        ::sysUsleep(static_cast<u32>(__total_us));
    }
}

} // namespace __ps3_thread_detail

namespace std _GLIBCXX_VISIBILITY(default)
{
_GLIBCXX_BEGIN_NAMESPACE_VERSION

// =============================================================================
// Mutexes: std::mutex, std::recursive_mutex, std::timed_mutex,
//          std::recursive_timed_mutex
// =============================================================================

class __ps3_lwmutex_base
{
protected:
    sys_lwmutex_t _M_mutex{};
    std::atomic<uint32_t> _M_init{0u}; // 0 = uninit, 1 = initializing, 2 = ready

    constexpr __ps3_lwmutex_base() noexcept = default;

    ~__ps3_lwmutex_base() noexcept
    {
        if (_M_init.load(std::memory_order_acquire) == 2u)
        {
            ::sysLwMutexDestroy(&_M_mutex);
        }
    }

    __ps3_lwmutex_base(const __ps3_lwmutex_base&) = delete;
    __ps3_lwmutex_base& operator=(const __ps3_lwmutex_base&) = delete;

    void _M_ensure_init(u32 __recursive_attr) noexcept
    {
        if (_M_init.load(std::memory_order_acquire) == 2u) [[likely]]
            return;
        _M_init_slow(__recursive_attr);
    }

    void _M_init_slow(u32 __recursive_attr) noexcept
    {
        while (true)
        {
            uint32_t __expected = 0u;
            if (_M_init.compare_exchange_strong(
                    __expected, 1u,
                    std::memory_order_acq_rel, std::memory_order_acquire))
            {
                sys_lwmutex_attr_t __attr{};
                __attr.attr_protocol = SYS_LWMUTEX_PROTOCOL_PRIO;
                __attr.attr_recursive = __recursive_attr;
                __attr.name[0] = 'm';
                __attr.name[1] = 't';
                __attr.name[2] = 'x';
                __attr.name[3] = '\0';
                const s32 __rc = ::sysLwMutexCreate(&_M_mutex, &__attr);
                _M_init.store((__rc == 0) ? 2u : 0u, std::memory_order_release);
                return;
            }
            if (__expected == 2u)
                return;
            ::sysThreadYield();
        }
    }
};

class mutex : private __ps3_lwmutex_base
{
public:
    typedef sys_lwmutex_t* native_handle_type;

    constexpr mutex() noexcept = default;
    ~mutex() noexcept = default;

    mutex(const mutex&) = delete;
    mutex& operator=(const mutex&) = delete;

    void lock()
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        const s32 __rc = ::sysLwMutexLock(&_M_mutex, 0ull);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    [[nodiscard]] bool try_lock() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        return ::sysLwMutexTryLock(&_M_mutex) == 0;
    }

    void unlock() noexcept
    {
        ::sysLwMutexUnlock(&_M_mutex);
    }

    native_handle_type native_handle() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        return &_M_mutex;
    }
};

class recursive_mutex : private __ps3_lwmutex_base
{
public:
    typedef sys_lwmutex_t* native_handle_type;

    constexpr recursive_mutex() noexcept = default;
    ~recursive_mutex() noexcept = default;

    recursive_mutex(const recursive_mutex&) = delete;
    recursive_mutex& operator=(const recursive_mutex&) = delete;

    void lock()
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        const s32 __rc = ::sysLwMutexLock(&_M_mutex, 0ull);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    [[nodiscard]] bool try_lock() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        return ::sysLwMutexTryLock(&_M_mutex) == 0;
    }

    void unlock() noexcept
    {
        ::sysLwMutexUnlock(&_M_mutex);
    }

    native_handle_type native_handle() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        return &_M_mutex;
    }
};

class timed_mutex : private __ps3_lwmutex_base
{
public:
    typedef sys_lwmutex_t* native_handle_type;

    constexpr timed_mutex() noexcept = default;
    ~timed_mutex() noexcept = default;

    timed_mutex(const timed_mutex&) = delete;
    timed_mutex& operator=(const timed_mutex&) = delete;

    void lock()
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        const s32 __rc = ::sysLwMutexLock(&_M_mutex, 0ull);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    [[nodiscard]] bool try_lock() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        return ::sysLwMutexTryLock(&_M_mutex) == 0;
    }

    template<typename _Rep, typename _Period>
    [[nodiscard]] bool try_lock_for(const chrono::duration<_Rep, _Period>& __rtime)
    {
        return try_lock_until(__ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime));
    }

    template<typename _Clock, typename _Duration>
    [[nodiscard]] bool try_lock_until(const chrono::time_point<_Clock, _Duration>& __atime)
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        if (::sysLwMutexTryLock(&_M_mutex) == 0)
            return true;
        while (true)
        {
            const auto __now = _Clock::now();
            if (__now >= __atime)
                return ::sysLwMutexTryLock(&_M_mutex) == 0;
            const u64 __us = __ps3_thread_detail::duration_to_usec_clamped(__atime - __now);
            if (__us == 0ull)
                return ::sysLwMutexTryLock(&_M_mutex) == 0;
            const s32 __rc = ::sysLwMutexLock(&_M_mutex, __us);
            if (__rc == 0)
                return true;
            if (static_cast<u32>(__rc) != __ps3_thread_detail::kLv2TimedOut)
                return false;
        }
    }

    void unlock() noexcept
    {
        ::sysLwMutexUnlock(&_M_mutex);
    }

    native_handle_type native_handle() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_NOT_RECURSIVE);
        return &_M_mutex;
    }
};

class recursive_timed_mutex : private __ps3_lwmutex_base
{
public:
    typedef sys_lwmutex_t* native_handle_type;

    constexpr recursive_timed_mutex() noexcept = default;
    ~recursive_timed_mutex() noexcept = default;

    recursive_timed_mutex(const recursive_timed_mutex&) = delete;
    recursive_timed_mutex& operator=(const recursive_timed_mutex&) = delete;

    void lock()
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        const s32 __rc = ::sysLwMutexLock(&_M_mutex, 0ull);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    [[nodiscard]] bool try_lock() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        return ::sysLwMutexTryLock(&_M_mutex) == 0;
    }

    template<typename _Rep, typename _Period>
    [[nodiscard]] bool try_lock_for(const chrono::duration<_Rep, _Period>& __rtime)
    {
        return try_lock_until(__ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime));
    }

    template<typename _Clock, typename _Duration>
    [[nodiscard]] bool try_lock_until(const chrono::time_point<_Clock, _Duration>& __atime)
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        if (::sysLwMutexTryLock(&_M_mutex) == 0)
            return true;
        while (true)
        {
            const auto __now = _Clock::now();
            if (__now >= __atime)
                return ::sysLwMutexTryLock(&_M_mutex) == 0;
            const u64 __us = __ps3_thread_detail::duration_to_usec_clamped(__atime - __now);
            if (__us == 0ull)
                return ::sysLwMutexTryLock(&_M_mutex) == 0;
            const s32 __rc = ::sysLwMutexLock(&_M_mutex, __us);
            if (__rc == 0)
                return true;
            if (static_cast<u32>(__rc) != __ps3_thread_detail::kLv2TimedOut)
                return false;
        }
    }

    void unlock() noexcept
    {
        ::sysLwMutexUnlock(&_M_mutex);
    }

    native_handle_type native_handle() noexcept
    {
        _M_ensure_init(SYS_LWMUTEX_ATTR_RECURSIVE);
        return &_M_mutex;
    }
};

// =============================================================================
// Generic Locking Algorithms, std::scoped_lock, std::once_flag, std::call_once
// =============================================================================

#ifdef _PS3_SHIM_DEFINE_MUTEX_ALGO

namespace __detail
{

template<typename _L0>
inline int __ps3_try_lock_impl(_L0& __l0)
{
    return __l0.try_lock() ? -1 : 0;
}

template<typename _L0, typename _L1, typename... _L2>
inline int __ps3_try_lock_impl(_L0& __l0, _L1& __l1, _L2&... __l2)
{
    unique_lock<_L0> __u(__l0, try_to_lock);
    if (!__u.owns_lock())
        return 0;
    const int __idx = __ps3_try_lock_impl(__l1, __l2...);
    if (__idx == -1)
    {
        __u.release();
        return -1;
    }
    return __idx + 1;
}

template<typename _L0, typename... _L1>
inline void __ps3_lock_impl(int& __i, int __depth, _L0& __l0, _L1&... __l1)
{
    while (__i >= __depth)
    {
        if (__i == __depth)
        {
            int __failed = 1;
            {
                unique_lock<_L0> __first(__l0);
                __failed += __ps3_try_lock_impl(__l1...);
                if (__failed == 0)
                {
                    __i = -1;
                    __first.release();
                    return;
                }
            }
            ::sysThreadYield();
            constexpr int __n = 1 + static_cast<int>(sizeof...(_L1));
            __i = (__depth + __failed) % __n;
        }
        else
        {
            __ps3_lock_impl(__i, __depth + 1, __l1..., __l0);
        }
    }
}

} // namespace __detail

template<typename _L1, typename _L2, typename... _L3>
inline int try_lock(_L1& __l1, _L2& __l2, _L3&... __l3)
{
    return __detail::__ps3_try_lock_impl(__l1, __l2, __l3...);
}

template<typename _L1, typename _L2, typename... _L3>
inline void lock(_L1& __l1, _L2& __l2, _L3&... __l3)
{
    int __i = 0;
    __detail::__ps3_lock_impl(__i, 0, __l1, __l2, __l3...);
}

#ifndef __cpp_lib_scoped_lock
#  define __cpp_lib_scoped_lock 201703L
#endif

template<typename... _MutexTypes>
class scoped_lock
{
public:
    explicit scoped_lock(_MutexTypes&... __m) : _M_devices(std::tie(__m...))
    {
        std::lock(__m...);
    }

    explicit scoped_lock(adopt_lock_t, _MutexTypes&... __m) noexcept
        : _M_devices(std::tie(__m...))
    {
    }

    ~scoped_lock()
    {
        std::apply([](auto&... __m) { (__m.unlock(), ...); }, _M_devices);
    }

    scoped_lock(const scoped_lock&) = delete;
    scoped_lock& operator=(const scoped_lock&) = delete;

private:
    tuple<_MutexTypes&...> _M_devices;
};

template<>
class scoped_lock<>
{
public:
    explicit scoped_lock() = default;
    explicit scoped_lock(adopt_lock_t) noexcept {}
    ~scoped_lock() = default;

    scoped_lock(const scoped_lock&) = delete;
    scoped_lock& operator=(const scoped_lock&) = delete;
};

template<typename _Mutex>
class scoped_lock<_Mutex>
{
public:
    using mutex_type = _Mutex;

    explicit scoped_lock(mutex_type& __m) : _M_device(__m)
    {
        _M_device.lock();
    }

    explicit scoped_lock(adopt_lock_t, mutex_type& __m) noexcept : _M_device(__m) {}

    ~scoped_lock()
    {
        _M_device.unlock();
    }

    scoped_lock(const scoped_lock&) = delete;
    scoped_lock& operator=(const scoped_lock&) = delete;

private:
    mutex_type& _M_device;
};

struct once_flag
{
    constexpr once_flag() noexcept = default;
    once_flag(const once_flag&) = delete;
    once_flag& operator=(const once_flag&) = delete;

private:
    // 0 = uninitialized, 1 = active execution, 2 = completed
    std::atomic<uint32_t> _M_state{0u};

    template<typename _Callable, typename... _Args>
    friend void call_once(once_flag& __flag, _Callable&& __f, _Args&&... __args);
};

template<typename _Callable, typename... _Args>
inline void call_once(once_flag& __flag, _Callable&& __f, _Args&&... __args)
{
    if (__flag._M_state.load(std::memory_order_acquire) == 2u) [[likely]]
        return;

    while (true)
    {
        uint32_t __expected = 0u;
        if (__flag._M_state.compare_exchange_strong(
                __expected, 1u,
                std::memory_order_acq_rel, std::memory_order_acquire))
        {
            struct _OnceGuard
            {
                std::atomic<uint32_t>& state;
                bool completed = false;
                ~_OnceGuard() noexcept
                {
                    state.store(completed ? 2u : 0u, std::memory_order_release);
                }
            } __guard{__flag._M_state};

            std::__invoke(std::forward<_Callable>(__f), std::forward<_Args>(__args)...);
            __guard.completed = true;
            return;
        }
        if (__expected == 2u)
            return;
        ::sysThreadYield();
    }
}

#endif // _PS3_SHIM_DEFINE_MUTEX_ALGO

// =============================================================================
// Condition Variables: std::cv_status, std::condition_variable,
//                      std::condition_variable_any
// =============================================================================

enum class cv_status
{
    no_timeout,
    timeout
};

class __ps3_condvar_core
{
protected:
    sys_lwmutex_t _M_mtx{};
    sys_lwcond_t _M_cond{};
    std::atomic<uint32_t> _M_init{0u}; // 0 = uninit, 1 = initing, 2 = ready

    constexpr __ps3_condvar_core() noexcept = default;

    ~__ps3_condvar_core() noexcept
    {
        if (_M_init.load(std::memory_order_acquire) == 2u)
        {
            ::sysLwCondDestroy(&_M_cond);
            ::sysLwMutexDestroy(&_M_mtx);
        }
    }

    __ps3_condvar_core(const __ps3_condvar_core&) = delete;
    __ps3_condvar_core& operator=(const __ps3_condvar_core&) = delete;

    void _M_ensure_init() noexcept
    {
        if (_M_init.load(std::memory_order_acquire) == 2u) [[likely]]
            return;
        _M_init_slow();
    }

    void _M_init_slow() noexcept
    {
        while (true)
        {
            uint32_t __expected = 0u;
            if (_M_init.compare_exchange_strong(
                    __expected, 1u,
                    std::memory_order_acq_rel, std::memory_order_acquire))
            {
                sys_lwmutex_attr_t __mattr{};
                __mattr.attr_protocol = SYS_LWMUTEX_PROTOCOL_PRIO;
                __mattr.attr_recursive = SYS_LWMUTEX_ATTR_NOT_RECURSIVE;
                __mattr.name[0] = 'c';
                __mattr.name[1] = 'v';
                __mattr.name[2] = 'm';
                __mattr.name[3] = '\0';
                const s32 __mrc = ::sysLwMutexCreate(&_M_mtx, &__mattr);

                sys_lwcond_attr_t __cattr{};
                __cattr.name[0] = 'c';
                __cattr.name[1] = 'v';
                __cattr.name[2] = '\0';
                const s32 __crc = (__mrc == 0)
                                      ? ::sysLwCondCreate(&_M_cond, &_M_mtx, &__cattr)
                                      : -1;
                if (__mrc == 0 && __crc != 0)
                {
                    ::sysLwMutexDestroy(&_M_mtx);
                }
                _M_init.store((__mrc == 0 && __crc == 0) ? 2u : 0u, std::memory_order_release);
                return;
            }
            if (__expected == 2u)
                return;
            ::sysThreadYield();
        }
    }

    void _M_notify_one() noexcept
    {
        uint32_t __st = _M_init.load(std::memory_order_acquire);
        if (__st == 0u)
            return;
        while (__st == 1u)
        {
            ::sysThreadYield();
            __st = _M_init.load(std::memory_order_acquire);
        }
        if (__st != 2u)
            return;
        ::sysLwMutexLock(&_M_mtx, 0ull);
        ::sysLwCondSignal(&_M_cond);
        ::sysLwMutexUnlock(&_M_mtx);
    }

    void _M_notify_all() noexcept
    {
        uint32_t __st = _M_init.load(std::memory_order_acquire);
        if (__st == 0u)
            return;
        while (__st == 1u)
        {
            ::sysThreadYield();
            __st = _M_init.load(std::memory_order_acquire);
        }
        if (__st != 2u)
            return;
        ::sysLwMutexLock(&_M_mtx, 0ull);
        ::sysLwCondSignalAll(&_M_cond);
        ::sysLwMutexUnlock(&_M_mtx);
    }

    template<typename _Lock>
    void _M_wait_generic(_Lock& __lock)
    {
        _M_ensure_init();
        // Acquire internal lock BEFORE releasing user lock to prevent lost wakeups.
        ::sysLwMutexLock(&_M_mtx, 0ull);
        __lock.unlock();
        struct _RelockGuard
        {
            _Lock& lock;
            ~_RelockGuard() { lock.lock(); }
        } __relock{__lock};
        ::sysLwCondWait(&_M_cond, 0ull);
        ::sysLwMutexUnlock(&_M_mtx);
    }

    template<typename _Lock, typename _Clock, typename _Duration>
    cv_status _M_wait_until_generic(_Lock& __lock,
                                    const chrono::time_point<_Clock, _Duration>& __atime)
    {
        const auto __now = _Clock::now();
        if (__now >= __atime)
            return cv_status::timeout;
        const u64 __us = __ps3_thread_detail::duration_to_usec_clamped(__atime - __now);
        if (__us == 0ull)
            return cv_status::timeout;

        _M_ensure_init();
        ::sysLwMutexLock(&_M_mtx, 0ull);
        __lock.unlock();
        s32 __rc = 0;
        {
            struct _RelockGuard
            {
                _Lock& lock;
                ~_RelockGuard() { lock.lock(); }
            } __relock{__lock};
            __rc = ::sysLwCondWait(&_M_cond, __us);
            ::sysLwMutexUnlock(&_M_mtx);
        }
        if (__rc == 0)
            return cv_status::no_timeout;
        return (_Clock::now() < __atime) ? cv_status::no_timeout : cv_status::timeout;
    }
};

class condition_variable : private __ps3_condvar_core
{
public:
    typedef sys_lwcond_t* native_handle_type;

    constexpr condition_variable() noexcept = default;
    ~condition_variable() noexcept = default;

    condition_variable(const condition_variable&) = delete;
    condition_variable& operator=(const condition_variable&) = delete;

    void notify_one() noexcept
    {
        _M_notify_one();
    }

    void notify_all() noexcept
    {
        _M_notify_all();
    }

    void wait(unique_lock<mutex>& __lock)
    {
        _M_wait_generic(__lock);
    }

    template<typename _Predicate>
    void wait(unique_lock<mutex>& __lock, _Predicate __p)
    {
        while (!__p())
            wait(__lock);
    }

    template<typename _Clock, typename _Duration>
    cv_status wait_until(unique_lock<mutex>& __lock,
                         const chrono::time_point<_Clock, _Duration>& __atime)
    {
        return _M_wait_until_generic(__lock, __atime);
    }

    template<typename _Clock, typename _Duration, typename _Predicate>
    bool wait_until(unique_lock<mutex>& __lock,
                    const chrono::time_point<_Clock, _Duration>& __atime,
                    _Predicate __p)
    {
        while (!__p())
        {
            if (wait_until(__lock, __atime) == cv_status::timeout)
                return __p();
        }
        return true;
    }

    template<typename _Rep, typename _Period>
    cv_status wait_for(unique_lock<mutex>& __lock,
                       const chrono::duration<_Rep, _Period>& __rtime)
    {
        if (__rtime <= chrono::duration<_Rep, _Period>::zero())
            return cv_status::timeout;
        const auto __deadline =
            __ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime);
        return wait_until(__lock, __deadline);
    }

    template<typename _Rep, typename _Period, typename _Predicate>
    bool wait_for(unique_lock<mutex>& __lock,
                  const chrono::duration<_Rep, _Period>& __rtime,
                  _Predicate __p)
    {
        if (__p())
            return true;
        if (__rtime <= chrono::duration<_Rep, _Period>::zero())
            return false;
        const auto __deadline =
            __ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime);
        return wait_until(__lock, __deadline, std::move(__p));
    }

    native_handle_type native_handle() noexcept
    {
        _M_ensure_init();
        return &_M_cond;
    }
};

class condition_variable_any : private __ps3_condvar_core
{
public:
    constexpr condition_variable_any() noexcept = default;
    ~condition_variable_any() noexcept = default;

    condition_variable_any(const condition_variable_any&) = delete;
    condition_variable_any& operator=(const condition_variable_any&) = delete;

    void notify_one() noexcept
    {
        _M_notify_one();
    }

    void notify_all() noexcept
    {
        _M_notify_all();
    }

    template<typename _Lock>
    void wait(_Lock& __lock)
    {
        _M_wait_generic(__lock);
    }

    template<typename _Lock, typename _Predicate>
    void wait(_Lock& __lock, _Predicate __p)
    {
        while (!__p())
            wait(__lock);
    }

    template<typename _Lock, typename _Clock, typename _Duration>
    cv_status wait_until(_Lock& __lock,
                         const chrono::time_point<_Clock, _Duration>& __atime)
    {
        return _M_wait_until_generic(__lock, __atime);
    }

    template<typename _Lock, typename _Clock, typename _Duration, typename _Predicate>
    bool wait_until(_Lock& __lock,
                    const chrono::time_point<_Clock, _Duration>& __atime,
                    _Predicate __p)
    {
        while (!__p())
        {
            if (wait_until(__lock, __atime) == cv_status::timeout)
                return __p();
        }
        return true;
    }

    template<typename _Lock, typename _Rep, typename _Period>
    cv_status wait_for(_Lock& __lock,
                       const chrono::duration<_Rep, _Period>& __rtime)
    {
        if (__rtime <= chrono::duration<_Rep, _Period>::zero())
            return cv_status::timeout;
        const auto __deadline =
            __ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime);
        return wait_until(__lock, __deadline);
    }

    template<typename _Lock, typename _Rep, typename _Period, typename _Predicate>
    bool wait_for(_Lock& __lock,
                  const chrono::duration<_Rep, _Period>& __rtime,
                  _Predicate __p)
    {
        if (__p())
            return true;
        if (__rtime <= chrono::duration<_Rep, _Period>::zero())
            return false;
        const auto __deadline =
            __ps3_thread_detail::make_clamped_deadline<chrono::steady_clock>(__rtime);
        return wait_until(__lock, __deadline, std::move(__p));
    }
};

// =============================================================================
// Threads: std::thread, std::thread::id, std::this_thread
// =============================================================================

class thread
{
public:
    using native_handle_type = sys_ppu_thread_t;

    class id
    {
        native_handle_type _M_thread;

    public:
        id() noexcept : _M_thread(0ull) {}
        explicit id(native_handle_type __id) noexcept : _M_thread(__id) {}

    private:
        friend class thread;
        friend struct hash<id>;

        friend bool operator==(id __x, id __y) noexcept
        {
            return __x._M_thread == __y._M_thread;
        }

#if __cpp_lib_three_way_comparison
        friend strong_ordering operator<=>(id __x, id __y) noexcept
        {
            return __x._M_thread <=> __y._M_thread;
        }
#else
        friend bool operator!=(id __x, id __y) noexcept { return __x._M_thread != __y._M_thread; }
        friend bool operator<(id __x, id __y) noexcept { return __x._M_thread < __y._M_thread; }
        friend bool operator<=(id __x, id __y) noexcept { return __x._M_thread <= __y._M_thread; }
        friend bool operator>(id __x, id __y) noexcept { return __x._M_thread > __y._M_thread; }
        friend bool operator>=(id __x, id __y) noexcept { return __x._M_thread >= __y._M_thread; }
#endif

        template<class _CharT, class _Traits>
        friend basic_ostream<_CharT, _Traits>&
        operator<<(basic_ostream<_CharT, _Traits>& __out, id __id)
        {
            if (__id == id())
                return __out << "thread::id of a non-executing thread";
            return __out << __id._M_thread;
        }
    };

private:
    id _M_id;

    template<typename _Tp>
    using __not_same = __not_<is_same<__remove_cvref_t<_Tp>, thread>>;

    struct _State
    {
        virtual ~_State() = default;
        virtual void _M_run() = 0;
    };

    template<typename _Tuple>
    struct _Invoker
    {
        template<typename... _Args>
        explicit _Invoker(_Args&&... __args) : _M_t(std::forward<_Args>(__args)...) {}

        _Tuple _M_t;

        template<size_t... _Ind>
        void _M_invoke(std::index_sequence<_Ind...>)
        {
            std::__invoke(std::get<_Ind>(std::move(_M_t))...);
        }

        void operator()()
        {
            _M_invoke(std::make_index_sequence<tuple_size<_Tuple>::value>{});
        }
    };

    template<typename _Callable>
    struct _State_impl final : _State
    {
        _Callable _M_func;

        template<typename... _Args>
        explicit _State_impl(_Args&&... __args) : _M_func(std::forward<_Args>(__args)...) {}

        void _M_run() override
        {
            _M_func();
        }
    };

    static void _S_thread_trampoline(void* __arg) noexcept
    {
        {
            unique_ptr<_State> __state(static_cast<_State*>(__arg));
#if defined(__cpp_exceptions)
            try
            {
                __state->_M_run();
            }
            catch (...)
            {
                std::terminate();
            }
#else
            __state->_M_run();
#endif
        }
        ::sysThreadExit(0ull);
    }

    void _M_start_thread(unique_ptr<_State> __state)
    {
        s32 __prio = PS3_STD_THREAD_DEFAULT_PRIORITY;
        sys_ppu_thread_t __self = 0ull;
        if (::sysThreadGetId(&__self) == 0)
        {
            s32 __cur_prio = 0;
            if (::sysThreadGetPriority(__self, &__cur_prio) == 0 && __cur_prio >= 0)
                __prio = __cur_prio;
        }

        sys_ppu_thread_t __tid = 0ull;
        char __name[] = "std_thr";
        _State* __raw = __state.get();
        const s32 __rc = ::sysThreadCreate(
            &__tid,
            &_S_thread_trampoline,
            __raw,
            __prio,
            static_cast<u64>(PS3_STD_THREAD_STACK_SIZE),
            THREAD_JOINABLE,
            __name);
        if (__rc != 0)
        {
            std::__throw_system_error(EAGAIN);
        }
        __state.release();
        _M_id = id(__tid);
    }

public:
    thread() noexcept = default;

    template<typename _Callable, typename... _Args,
             typename = _Require<__not_same<_Callable>>>
    explicit thread(_Callable&& __f, _Args&&... __args)
    {
        static_assert(
            __is_invocable<typename decay<_Callable>::type,
                           typename decay<_Args>::type...>::value,
            "std::thread arguments must be invocable after conversion to rvalues");

        using _Wrapper = _Invoker<tuple<typename decay<_Callable>::type,
                                        typename decay<_Args>::type...>>;
        _M_start_thread(unique_ptr<_State>(new _State_impl<_Wrapper>(
            std::forward<_Callable>(__f), std::forward<_Args>(__args)...)));
    }

    ~thread()
    {
        if (joinable())
            std::terminate();
    }

    thread(const thread&) = delete;
    thread& operator=(const thread&) = delete;

    thread(thread&& __t) noexcept
    {
        swap(__t);
    }

    thread& operator=(thread&& __t) noexcept
    {
        if (joinable())
            std::terminate();
        swap(__t);
        return *this;
    }

    void swap(thread& __t) noexcept
    {
        std::swap(_M_id, __t._M_id);
    }

    [[nodiscard]] bool joinable() const noexcept
    {
        return !(_M_id == id());
    }

    void join()
    {
        if (!joinable())
            std::__throw_system_error(EINVAL);

        sys_ppu_thread_t __self = 0ull;
        if (::sysThreadGetId(&__self) == 0 && __self == _M_id._M_thread)
            std::__throw_system_error(EDEADLK);

        const sys_ppu_thread_t __tid = _M_id._M_thread;
        _M_id = id();
        u64 __retval = 0ull;
        const s32 __rc = ::sysThreadJoin(__tid, &__retval);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    void detach()
    {
        if (!joinable())
            std::__throw_system_error(EINVAL);

        const sys_ppu_thread_t __tid = _M_id._M_thread;
        _M_id = id();
        const s32 __rc = ::sysThreadDetach(__tid);
        if (__rc != 0)
            std::__throw_system_error(EINVAL);
    }

    [[nodiscard]] id get_id() const noexcept
    {
        return _M_id;
    }

    [[nodiscard]] native_handle_type native_handle() const noexcept
    {
        return _M_id._M_thread;
    }

    // Cell Broadband Engine PPE has 2 SMT hardware threads.
    [[nodiscard]] static unsigned int hardware_concurrency() noexcept
    {
        return 2u;
    }
};

inline void swap(thread& __x, thread& __y) noexcept
{
    __x.swap(__y);
}

template<>
struct hash<thread::id> : public __hash_base<size_t, thread::id>
{
    size_t operator()(const thread::id& __id) const noexcept
    {
        return std::_Hash_impl::hash(__id._M_thread);
    }
};

namespace this_thread
{

inline thread::id get_id() noexcept
{
    sys_ppu_thread_t __tid = 0ull;
    if (::sysThreadGetId(&__tid) != 0)
        return thread::id();
    return thread::id(__tid);
}

inline void yield() noexcept
{
    ::sysThreadYield();
}

template<typename _Rep, typename _Period>
inline void sleep_for(const chrono::duration<_Rep, _Period>& __rtime)
{
    const u64 __us = __ps3_thread_detail::duration_to_usec_clamped(__rtime);
    if (__us == 0ull)
        return;
    __ps3_thread_detail::lv2_sleep_usec(__us);
}

template<typename _Clock, typename _Duration>
inline void sleep_until(const chrono::time_point<_Clock, _Duration>& __atime)
{
    auto __now = _Clock::now();
    while (__now < __atime)
    {
        sleep_for(__atime - __now);
        __now = _Clock::now();
    }
}

} // namespace this_thread

_GLIBCXX_END_NAMESPACE_VERSION
} // namespace std

#undef _PS3_SHIM_DEFINE_MUTEX_ALGO

#endif // !defined(_GLIBCXX_HAS_GTHREADS)
#endif // defined(__cplusplus) && (defined(__PS3__) || defined(__PPU__))

#endif // PS3_PORT_RUNTIME_PS3_STD_THREAD_SHIM_H
