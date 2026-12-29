/* Optional C11 validator for a canonical sequence of 64-byte hex keys.
 * No allocation, retained state, external libraries or engine dependency.
 * 1 = valid and unique, 0 = duplicate, -1 = use the standard decoder.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { MAX_KEYS = 16384, CAPACITY = MAX_KEYS * 2 };

int kv_wire_scan_v1(const unsigned char *raw, size_t bytes, size_t begin,
                    size_t stop, size_t width, size_t verified) {
    if (!raw || bytes > (2u << 20) || begin >= stop || stop > bytes ||
        (width != 64 && width != 67 && width != 68))
        return -1;
    size_t extent = stop - begin + (width - 64);
    size_t n = extent / width;
    if (extent % width || !n || n > MAX_KEYS || verified > n)
        return -1;

    const unsigned char *base = raw + begin;
    uint16_t slots[CAPACITY] = {0};
    for (size_t i = 0; i < n; ++i) {
        const unsigned char *p = base + width * i;
        /* Python already compared the retained prefix byte-for-byte with
         * validated syntax. Include those keys in the duplicate check. */
        if (i >= verified) {
            if (i && width != 64) {
                size_t gap = width - 64;
                if (p[-1] != '"' || *(p-gap) != '"' || *(p-gap+1) != ',' ||
                    (width == 68 && p[-2] != ' '))
                    return -1;
            }
            /* Keep range tests byte-wide for ordinary C11 compilers. */
            uint8_t invalid = 0;
            for (size_t j = 0; j < 64; ++j)
                invalid |= ((uint8_t)(p[j] - '0') > 9) & ((uint8_t)(p[j] - 'a') > 5);
            if (invalid)
                return -1;
        }

        /* Placement only. Equality always compares all 64 bytes. Cap
         * probing so unfavorable input takes the normal Python path. */
        uint32_t a, b, c;
        memcpy(&a, p, 4);
        memcpy(&b, p + 28, 4);
        memcpy(&c, p + 60, 4);
        uint32_t placement = a * 2654435761u ^ b * 2246822519u ^ c * 3266489917u;
        uint32_t bucket = placement >> 17;
        for (unsigned probes = 0; ; ++probes) {
            if (probes >= 64)
                return -1;
            uint16_t id = slots[bucket];
            if (id == 0) {
                slots[bucket] = (uint16_t)(i + 1);
                break;
            }
            if (memcmp(base + (id - 1) * width, p, 64) == 0)
                return 0;
            bucket = (bucket + 1) & (CAPACITY - 1);
        }
    }
    return 1;
}
