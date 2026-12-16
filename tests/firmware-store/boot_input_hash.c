/* Actual C wrapper/helper with counted crypto and allocation boundaries.
 * This checks error/output ownership, not the SHA-256 algorithm or hardware. */
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
#define IS_REACHABLE(x) (x)
#define GFP_KERNEL 0
#define module_param(name, type, mode) _Static_assert((mode) == 0444, "read-only option")
#define MODULE_PARM_DESC(name, description)

static bool process = true;
static int alloc_error, descriptor_error, digest_error;
static unsigned int alloc_calls, descriptor_calls, digest_calls, descriptor_frees, tfm_frees;
static const void *expected_input;
static size_t expected_size;
static bool nv_rs_clock_store_process_context(void) { return process; }

#if CONFIG_CRYPTO_HASH
struct crypto_shash { int marker; };
struct shash_desc { struct crypto_shash *tfm; };
static struct crypto_shash transform;
static void *descriptor;
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095)
#define PTR_ERR(p) ((int)(intptr_t)(p))
static struct crypto_shash *crypto_alloc_shash(const char *name, unsigned int type,
                                              unsigned int mask)
{
    ++alloc_calls;
    assert(strcmp(name, "sha256") == 0 && type == 0 && mask == 0);
    return alloc_error ? (void *)(intptr_t)alloc_error : &transform;
}
static unsigned int crypto_shash_descsize(struct crypto_shash *tfm)
{ assert(tfm == &transform); return 16; }
static void *kmalloc(size_t bytes, unsigned int flags)
{
    ++descriptor_calls;
    assert(bytes == sizeof(struct shash_desc) + 16 && flags == GFP_KERNEL);
    assert(descriptor == NULL);
    if (descriptor_error) return NULL;
    descriptor = malloc(bytes);
    assert(descriptor != NULL);
    return descriptor;
}
static void kfree(void *ptr)
{
    ++descriptor_frees;
    assert(ptr == descriptor && ptr != NULL);
    free(ptr);
    descriptor = NULL;
}
static void crypto_free_shash(struct crypto_shash *tfm)
{ assert(tfm == &transform); ++tfm_frees; }
static int crypto_shash_digest(struct shash_desc *desc, const u8 *data,
                               unsigned int size, u8 *digest)
{
    ++digest_calls;
    assert(desc == descriptor && desc->tfm == &transform);
    assert(data == expected_input && size == expected_size);
    /* Deliberately modify output even on failure, as permitted by the backend. */
    for (unsigned int i = 0; i < 32; ++i) digest[i] = (u8)(i ^ data[0]);
    return digest_error;
}
#endif

#include "boot_input_hash_production.inc"

static void reset(void)
{
    process = true;
    alloc_error = descriptor_error = digest_error = 0;
    alloc_calls = descriptor_calls = digest_calls = descriptor_frees = tfm_frees = 0;
#if CONFIG_CRYPTO_HASH
    assert(descriptor == NULL);
#endif
}

static void refused(const void *input, size_t size, int expected)
{
    u8 output[34], original[34];
    memset(output, 0xa5, sizeof(output));
    memcpy(original, output, sizeof(output));
    expected_input = input;
    expected_size = size;
    assert(nv_rs_boot_input_sha256(input, size, output + 1) == expected);
    assert(memcmp(output, original, sizeof(output)) == 0);
}

int main(void)
{
    u8 input[32], original[32];
    memset(input, 0x53, sizeof(input));
    memcpy(original, input, sizeof(input));
    assert(!nv_rs_preserve_tu106_bar1());
    preserve_tu106_bar1 = true;
    assert(nv_rs_preserve_tu106_bar1());
    preserve_tu106_bar1 = false;
    assert(!nv_rs_preserve_tu106_bar1());
    reset();
    refused(NULL, 1, -EINVAL);
    refused(input, 0, -EINVAL);
    refused(input, 64 * 1024 * 1024 + 1, -EINVAL);
    refused(input, SIZE_MAX, -EINVAL);
    assert(nv_rs_boot_input_sha256(input, sizeof(input), NULL) == -EINVAL);
    assert(alloc_calls == 0 && descriptor_calls == 0 && digest_calls == 0);
    process = false;
    refused(input, sizeof(input), -EWOULDBLOCK);
    refused(NULL, 0, -EINVAL); /* Argument checks precede context. */
    assert(alloc_calls == 0 && descriptor_calls == 0 && digest_calls == 0);
    reset();
#if CONFIG_CRYPTO_HASH
    alloc_error = -ENOENT;
    refused(input, sizeof(input), -ENOENT);
    assert(alloc_calls == 1 && descriptor_calls == 0 && digest_calls == 0 && tfm_frees == 0);
    reset();
    descriptor_error = 1;
    refused(input, sizeof(input), -ENOMEM);
    assert(alloc_calls == 1 && descriptor_calls == 1 && digest_calls == 0 &&
           descriptor_frees == 0 && tfm_frees == 1);
    reset();
    digest_error = -EIO;
    refused(input, sizeof(input), -EIO);
    assert(alloc_calls == 1 && descriptor_calls == 1 && digest_calls == 1 &&
           descriptor_frees == 1 && tfm_frees == 1);
    reset();
    u8 output[34];
    memset(output, 0xa5, sizeof(output));
    expected_input = input;
    expected_size = sizeof(input);
    assert(nv_rs_boot_input_sha256(input, sizeof(input), output + 1) == 0);
    assert(output[0] == 0xa5 && output[33] == 0xa5);
    for (unsigned int i = 0; i < 32; ++i) assert(output[i + 1] == (u8)(i ^ input[0]));
    assert(alloc_calls == 1 && descriptor_calls == 1 && digest_calls == 1 &&
           descriptor_frees == 1 && tfm_frees == 1);
    reset();
    expected_size = 64 * 1024 * 1024;
    void *large = calloc(1, expected_size);
    assert(large != NULL);
    expected_input = large;
    assert(nv_rs_boot_input_sha256(large, expected_size, output + 1) == 0);
    free(large);
    assert(digest_calls == 1 && descriptor_frees == 1 && tfm_frees == 1);
#else
    refused(input, sizeof(input), -EOPNOTSUPP);
    assert(alloc_calls == 0 && descriptor_calls == 0 && digest_calls == 0);
#endif
    assert(memcmp(input, original, sizeof(input)) == 0);
    puts("boot input hash: argument/context, option, error/output and backend custody checks pass");
    return 0;
}
