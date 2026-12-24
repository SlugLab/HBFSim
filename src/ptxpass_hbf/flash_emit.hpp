#pragma once

// PTX of the flash effects of a claim (include/hbfsim/fast_flash.hpp), shared
// by the in-kernel wait (wait_pages_emit.cpp) and the settle modules
// (transform.cpp).

#include <string>

namespace hbfsim::ptx {

// Between the claim and its fold. The lanes with 'claimed' true replace their
// entry's service by the page's own. clock: the claim time, or empty to read it
// into %hbfsim_fl_c_<n>. settle_area: the register that holds the area.
std::string flash_claim(const std::string& claimed, const std::string& entry,
                        const std::string& page, const std::string& n, bool slack,
                        const std::string& clock, const std::string& settle_area = "%hbfsim_sl_area");

// After the fold: store the claim time and the page's ready time. need: the
// register that holds the claim's own need after the fold (ns after
// %hbfsim_cw_t0), or empty (the ready time is then the entry's service only).
std::string flash_trace(const std::string& claimed, const std::string& entry,
                        const std::string& page, const std::string& n, const std::string& need,
                        bool slack);

namespace wait {
// In-kernel wait: %hwx_rk = the page's ready time, in ready units. In: %hwx_rk
// from the pool's queue and %hwx_svc. start: the claim time.
std::string flash_ready(const std::string& page, const std::string& start, const std::string& claimed,
                        const std::string& n);
}  // namespace wait

}  // namespace hbfsim::ptx
