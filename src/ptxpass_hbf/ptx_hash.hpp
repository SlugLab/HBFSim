#pragma once

#include <array>
#include <openssl/sha.h>
#include <stdexcept>
#include <string_view>

namespace hbfsim::ptx {
inline std::array<unsigned char, SHA256_DIGEST_LENGTH> sha256(std::string_view text)
{
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
    // bpftime uses dlmopen(LM_ID_NEWLM). The OpenSSL 3 one-shot API
    // fetches a provider across library namespaces, which can fail or
    // free memory in the wrong namespace. Keep all hash state local.
    SHA256_CTX ctx{};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const bool ok = SHA256_Init(&ctx) == 1 &&
                    SHA256_Update(&ctx, text.data(), text.size()) == 1 &&
                    SHA256_Final(digest.data(), &ctx) == 1;
#pragma GCC diagnostic pop
    if (!ok) {
        throw std::runtime_error("cannot hash PTX module");
    }
    return digest;
}
} // namespace hbfsim::ptx
